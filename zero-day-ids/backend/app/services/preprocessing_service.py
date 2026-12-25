
from __future__ import annotations

import json
import pickle
import shutil
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd
from fastapi import status
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OrdinalEncoder, RobustScaler, StandardScaler
from sqlalchemy import func
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings
from app.core.exceptions import AppException
from app.core.logging import get_logger
from app.database.session import SessionLocal
from app.models.traffic import PreprocessingRun, TrafficDataset
from app.services.artifact_store import (
    ParquetArtifactWriter,
    cleanup_staging_dir,
    promote_staged_artifacts,
)
from app.services.csv_ingestor import (
    LABEL_COLUMN_ALIASES,
    CsvFlowIngestor,
    validate_csv_encoding_choice,
)
from app.services.flow_extractor import FlowSourceType, PcapFlowExtractor

if TYPE_CHECKING:
    from app.ml.dataset_profiles import DatasetIngestionProfile

logger = get_logger(__name__)

PREPROCESSOR_ARTIFACT_VERSION = "1.0.0"

METADATA_COLUMNS: tuple[str, ...] = (
    "flow_id",
    "source_row_index",
    "src_ip",
    "dst_ip",
    "src_port",
    "dst_port",
    "flow_start_ts",
    "flow_end_ts",
)

CATEGORICAL_FEATURE_COLUMNS: tuple[str, ...] = ("protocol",)

NUMERIC_FEATURE_COLUMNS: tuple[str, ...] = (
    "flow_duration_sec",
    "fwd_packets",
    "bwd_packets",
    "fwd_bytes",
    "bwd_bytes",
    "total_packets",
    "total_bytes",
    "pkt_len_min",
    "pkt_len_max",
    "pkt_len_mean",
    "pkt_len_std",
    "iat_min",
    "iat_max",
    "iat_mean",
    "iat_std",
    "syn_count",
    "ack_count",
    "fin_count",
    "rst_count",
    "psh_count",
    "urg_count",
)

ScalerType = Literal["standard", "robust"]

@dataclass(frozen=True)
class FittedPreprocessorArtifact:

    artifact_version: str
    numeric_columns: tuple[str, ...]
    categorical_columns: tuple[str, ...]
    output_feature_names: tuple[str, ...]
    scaler_type: ScalerType
    imputer: SimpleImputer
    scaler: StandardScaler | RobustScaler
    encoder: OrdinalEncoder
    fitted_row_count: int
    created_at: str

def _to_dataframe(data: pd.DataFrame | list[dict[str, Any]]) -> pd.DataFrame:
    if isinstance(data, pd.DataFrame):
        return data.copy()
    if isinstance(data, list):
        return pd.DataFrame(data)
    raise AppException(
        message="Input data must be a pandas DataFrame or list of canonical flow dicts.",
        status_code=status.HTTP_400_BAD_REQUEST,
        error_code="INVALID_PREPROCESSING_INPUT",
    )

def _prepare_numeric_matrix(df: pd.DataFrame, numeric_cols: tuple[str, ...]) -> np.ndarray:
    numeric_df = pd.DataFrame(index=df.index)
    for col in numeric_cols:
        series = pd.to_numeric(df[col], errors="coerce")
        numeric_df[col] = series.replace([np.inf, -np.inf], np.nan).astype(np.float64)
    return numeric_df.to_numpy(dtype=np.float64)

def _prepare_categorical_matrix(df: pd.DataFrame, cat_cols: tuple[str, ...]) -> np.ndarray:
    cat_df = pd.DataFrame(index=df.index)
    for col in cat_cols:
        series = df[col].fillna("UNKNOWN").astype(str).str.strip()
        series = series.replace({"": "UNKNOWN", "nan": "UNKNOWN", "None": "UNKNOWN"})
        cat_df[col] = series
    return cat_df.to_numpy(dtype=object)

def _validate_artifact(artifact: object) -> FittedPreprocessorArtifact:
    if not isinstance(artifact, FittedPreprocessorArtifact):
        raise AppException(
            message="Invalid or corrupt preprocessor artifact object.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="CORRUPT_PREPROCESSOR_ARTIFACT",
        )
    if artifact.artifact_version != PREPROCESSOR_ARTIFACT_VERSION:
        raise AppException(
            message=(
                f"Incompatible preprocessor artifact version '{artifact.artifact_version}'. "
                f"Expected '{PREPROCESSOR_ARTIFACT_VERSION}'."
            ),
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="CORRUPT_PREPROCESSOR_ARTIFACT",
        )
    expected_out = artifact.categorical_columns + artifact.numeric_columns
    if artifact.output_feature_names != expected_out:
        raise AppException(
            message="Corrupt preprocessor artifact: feature name ordering mismatch.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="CORRUPT_PREPROCESSOR_ARTIFACT",
        )
    if (
        not hasattr(artifact.imputer, "statistics_")
        or not hasattr(artifact.scaler, "scale_")
        or not hasattr(artifact.encoder, "categories_")
    ):
        raise AppException(
            message="Corrupt preprocessor artifact: missing fitted transformer state.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="CORRUPT_PREPROCESSOR_ARTIFACT",
        )
    return artifact

def fit_preprocessor(
    training_data: pd.DataFrame | list[dict[str, Any]],
    *,
    numeric_columns: tuple[str, ...] = NUMERIC_FEATURE_COLUMNS,
    categorical_columns: tuple[str, ...] = CATEGORICAL_FEATURE_COLUMNS,
    scaler_type: ScalerType = "standard",
) -> FittedPreprocessorArtifact:
    df = _to_dataframe(training_data)
    if df.empty:
        raise AppException(
            message="Cannot fit preprocessor on empty training data.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="EMPTY_TRAINING_DATA",
        )

    requested_features = categorical_columns + numeric_columns
    leaked_labels = [col for col in requested_features if col.lower() in LABEL_COLUMN_ALIASES]
    if leaked_labels:
        raise AppException(
            message=f"Label columns cannot be included in preprocessor features: {leaked_labels}",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="LABEL_LEAKAGE_PREVENTED",
        )

    missing_cols = [col for col in requested_features if col not in df.columns]
    if missing_cols:
        raise AppException(
            message=f"Training data is missing required canonical columns: {missing_cols}",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INCOMPATIBLE_FEATURES",
            details={"missing_columns": missing_cols},
        )

    cat_raw = _prepare_categorical_matrix(df, categorical_columns)
    num_raw = _prepare_numeric_matrix(df, numeric_columns)

    encoder = OrdinalEncoder(
        handle_unknown="use_encoded_value",
        unknown_value=-1,
        encoded_missing_value=-1,
        dtype=np.float64,
    )
    encoder.fit(cat_raw)

    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    num_imputed = imputer.fit_transform(num_raw)

    scaler: StandardScaler | RobustScaler = (
        RobustScaler() if scaler_type == "robust" else StandardScaler()
    )
    scaler.fit(num_imputed)

    return FittedPreprocessorArtifact(
        artifact_version=PREPROCESSOR_ARTIFACT_VERSION,
        numeric_columns=numeric_columns,
        categorical_columns=categorical_columns,
        output_feature_names=requested_features,
        scaler_type=scaler_type,
        imputer=imputer,
        scaler=scaler,
        encoder=encoder,
        fitted_row_count=len(df),
        created_at=datetime.now(UTC).isoformat(),
    )

def transform_dataset(
    data: pd.DataFrame | list[dict[str, Any]],
    fitted_artifact: FittedPreprocessorArtifact,
) -> pd.DataFrame:
    artifact = _validate_artifact(fitted_artifact)
    df = _to_dataframe(data)

    required_cols = artifact.categorical_columns + artifact.numeric_columns
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise AppException(
            message=f"Input dataset is incompatible with fitted preprocessor: missing {missing_cols}",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INCOMPATIBLE_FEATURES",
            details={"missing_columns": missing_cols},
        )

    if df.empty:
        return pd.DataFrame(columns=list(artifact.output_feature_names), dtype=np.float64)

    cat_raw = _prepare_categorical_matrix(df, artifact.categorical_columns)
    num_raw = _prepare_numeric_matrix(df, artifact.numeric_columns)

    cat_encoded = artifact.encoder.transform(cat_raw)
    num_imputed = artifact.imputer.transform(num_raw)
    num_scaled = artifact.scaler.transform(num_imputed)

    combined = np.hstack([cat_encoded, num_scaled])
    return pd.DataFrame(
        combined,
        columns=list(artifact.output_feature_names),
        index=df.index,
        dtype=np.float64,
    )

def save_preprocessor_artifact(
    artifact: FittedPreprocessorArtifact,
    target_path: Path,
) -> Path:
    validated = _validate_artifact(artifact)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = target_path.parent / f".{target_path.name}.{uuid4().hex}.tmp"
    try:
        joblib.dump(validated, temp_path)
        temp_path.replace(target_path)
    except Exception:
        if temp_path.exists():
            temp_path.unlink(missing_ok=True)
        raise
    return target_path

def load_preprocessor_artifact(artifact_path: Path) -> FittedPreprocessorArtifact:
    if not artifact_path.exists():
        raise AppException(
            message="Preprocessor artifact file does not exist.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="CORRUPT_PREPROCESSOR_ARTIFACT",
        )
    try:
        loaded = joblib.load(artifact_path)
    except (
        OSError,
        ValueError,
        EOFError,
        KeyError,
        AttributeError,
        ImportError,
        pickle.UnpicklingError,
        TypeError,
    ) as exc:
        raise AppException(
            message=f"Failed to load preprocessor artifact: {exc}",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="CORRUPT_PREPROCESSOR_ARTIFACT",
        ) from exc
    return _validate_artifact(loaded)

def _resolve_profile(
    dataset_profile: str | DatasetIngestionProfile | None,
    *,
    expected_source_format: Literal["csv", "pcap"] | None = None,
    raw_file_path: Path | None = None,
    encoding: str | None = None,
) -> DatasetIngestionProfile | None:
    if dataset_profile is None:
        if expected_source_format == "csv" and raw_file_path is not None:
            from app.ml.dataset_profiles import detect_csv_ingestion_profile

            return detect_csv_ingestion_profile(raw_file_path, encoding=encoding)
        return None
    if isinstance(dataset_profile, str):
        from app.ml.dataset_profiles import get_dataset_profile

        profile = get_dataset_profile(dataset_profile)
    else:
        profile = dataset_profile
    if expected_source_format is not None and profile.source_format != expected_source_format:
        raise AppException(
            message=(
                f"Dataset profile '{profile.profile_name}' expects source format "
                f"'{profile.source_format}', not '{expected_source_format}'."
            ),
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_DATASET_PROFILE",
        )
    return profile

def _stream_csv_to_writer(
    raw_file_path: Path,
    writer: ParquetArtifactWriter,
    *,
    csv_chunk_size: int,
    column_mapping: dict[str, str] | None,
    label_column: str | None,
    deduplicate: bool,
    profile_obj: DatasetIngestionProfile | None,
    encoding: str | None,
    track_duplicates: bool,
) -> tuple[int, int, int, dict[str, Any]]:
    ingestor = CsvFlowIngestor(chunk_size=csv_chunk_size)
    iter_kwargs: dict[str, Any] = {
        "column_mapping": column_mapping,
        "label_column": label_column,
        "deduplicate": deduplicate,
    }
    if profile_obj is not None:
        iter_kwargs["profile"] = profile_obj
    if encoding is not None:
        iter_kwargs["encoding"] = encoding
    if not track_duplicates:
        iter_kwargs["track_duplicates"] = False

    schema, chunk_iter, counters = ingestor.iter_chunks(raw_file_path, **iter_kwargs)
    for chunk in chunk_iter:
        writer.write_chunk(
            canonical_flows=chunk.canonical_flows,
            labels=chunk.labels,
            extra_features=chunk.extra_features,
        )
    input_count = counters["total_rows_read"]
    output_count = counters["valid_rows"]
    skipped_count = counters["malformed_rows_skipped"] + counters["duplicate_rows_removed"]
    if input_count == 0 or output_count == 0:
        raise AppException(
            message="CSV file contains no valid flow records.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="EMPTY_CSV_DATASET",
        )
    extra_meta: dict[str, Any] = {
        "direction_available": schema.direction_available,
        "graph_capable": schema.graph_capable,
        "graph_capability_reason": schema.graph_capability_reason,
        "duplicate_rows_detected": counters["duplicate_rows_detected"],
        "duplicate_rows_removed": counters["duplicate_rows_removed"],
        "chunks_processed": counters["chunks_processed"],
        "dataset_profile": (
            profile_obj.profile_name if profile_obj is not None else "canonical_csv"
        ),
    }
    return input_count, output_count, skipped_count, extra_meta

def canonicalize_dataset_to_parquet(
    dataset: TrafficDataset,
    settings: Settings,
    db: Session,
    *,
    column_mapping: dict[str, str] | None = None,
    label_column: str | None = None,
    deduplicate: bool = False,
    dataset_profile: str | None = None,
    encoding: str | None = None,
    track_duplicates: bool = True,
    csv_chunk_size: int = 50_000,
    pcap_chunk_size: int = 10_000,
    run_id: int | None = None,
) -> PreprocessingRun:
    if run_id is not None:
        run = (
            db.query(PreprocessingRun)
            .filter(
                PreprocessingRun.id == run_id,
                PreprocessingRun.dataset_id == dataset.id,
            )
            .first()
        )
        if run is None:
            raise AppException(
                message=f"PreprocessingRun {run_id} not found for dataset {dataset.id}.",
                status_code=status.HTTP_404_NOT_FOUND,
                error_code="RUN_NOT_FOUND",
            )
        run.status = "running"
        db.commit()
        db.refresh(run)
    else:
        max_run = (
            db.query(func.max(PreprocessingRun.run_number))
            .filter(PreprocessingRun.dataset_id == dataset.id)
            .scalar()
        )
        next_run_num = (max_run or 0) + 1

        config_payload = {
            "file_type": dataset.file_type,
            "deduplicate": deduplicate,
            "label_column": label_column,
            "column_mapping": column_mapping,
            "dataset_profile": dataset_profile,
            "encoding": encoding,
            "track_duplicates": track_duplicates,
            "csv_chunk_size": csv_chunk_size,
            "pcap_chunk_size": pcap_chunk_size,
        }
        run = PreprocessingRun(
            dataset_id=dataset.id,
            run_number=next_run_num,
            status="running",
            config_version=PREPROCESSOR_ARTIFACT_VERSION,
            config_json=json.dumps(config_payload),
        )
        db.add(run)
        db.commit()
        db.refresh(run)

    processed_root = Path(settings.processed_data_dir).resolve()
    dataset_dir = (processed_root / f"dataset_{dataset.id}").resolve()
    staging_dir = (dataset_dir / f".staging_run_{run.id}").resolve()
    final_dir = (dataset_dir / f"run_{run.id}").resolve()
    raw_root = Path(settings.raw_data_dir).resolve()
    raw_file_path = (raw_root / dataset.stored_path).resolve()

    writer: ParquetArtifactWriter | None = None
    try:
        if raw_file_path.parent != raw_root or dataset_dir.parent != processed_root:
            raise AppException(
                message="Invalid dataset storage path.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="INVALID_STORAGE_PATH",
            )
        if not raw_file_path.exists():
            raise AppException(
                message="Raw source dataset file not found on disk.",
                status_code=status.HTTP_404_NOT_FOUND,
                error_code="RAW_FILE_MISSING",
            )

        writer = ParquetArtifactWriter(staging_dir=staging_dir)
        input_count = 0
        output_count = 0
        skipped_count = 0

        if dataset.file_type == "csv":
            if encoding is not None:
                validate_csv_encoding_choice(encoding)
            profile_obj = _resolve_profile(
                dataset_profile,
                expected_source_format="csv",
                raw_file_path=raw_file_path,
                encoding=encoding,
            )
            input_count, output_count, skipped_count, extra_meta = _stream_csv_to_writer(
                raw_file_path,
                writer,
                csv_chunk_size=csv_chunk_size,
                column_mapping=column_mapping,
                label_column=label_column,
                deduplicate=deduplicate,
                profile_obj=profile_obj,
                encoding=encoding,
                track_duplicates=track_duplicates,
            )
        elif dataset.file_type in {"pcap", "pcapng"}:
            profile_obj = _resolve_profile(dataset_profile, expected_source_format="pcap")
            source_type: FlowSourceType = "pcapng" if dataset.file_type == "pcapng" else "pcap"
            extraction = PcapFlowExtractor().extract_flows(raw_file_path, source_type)
            input_count = extraction.stats.total_packets_read
            output_count = extraction.stats.extracted_flow_count
            if output_count == 0:
                raise AppException(
                    message="No supported IP network flows were extracted from the capture.",
                    status_code=status.HTTP_400_BAD_REQUEST,
                    error_code="NO_FLOWS_EXTRACTED",
                )
            for idx in range(0, len(extraction.flows), pcap_chunk_size):
                batch = [
                    {**asdict(flow), "source_row_index": flow.flow_id}
                    for flow in extraction.flows[idx : idx + pcap_chunk_size]
                ]
                writer.write_chunk(canonical_flows=batch)
            skipped_count = (
                extraction.stats.skipped_non_ip_packets
                + extraction.stats.fragmented_packets_skipped
                + extraction.stats.malformed_packets_skipped
            )
            extra_meta = {
                "direction_available": True,
                "graph_capable": output_count > 0,
                "extraction_stats": asdict(extraction.stats),
            }
        else:
            raise AppException(
                message=f"Unsupported dataset file type '{dataset.file_type}'.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="UNSUPPORTED_FILE_TYPE",
            )

        writer.write_metadata(
            {
                "dataset_id": dataset.id,
                "run_id": run.id,
                "run_number": run.run_number,
                "config_version": run.config_version,
                "source_filename": dataset.filename,
                "file_type": dataset.file_type,
                "input_record_count": input_count,
                "output_record_count": output_count,
                "skipped_record_count": skipped_count,
                **extra_meta,
            }
        )
        writer.close()
        writer = None

        promote_staged_artifacts(staging_dir, final_dir)

        run.status = "completed"
        run.input_record_count = input_count
        run.output_record_count = output_count
        run.skipped_record_count = skipped_count
        run.artifact_dir = f"dataset_{dataset.id}/run_{run.id}"
        run.error_code = None
        run.error_message = None
        run.completed_at = datetime.now(UTC)
        db.commit()
        db.refresh(run)
        return run

    except AppException as exc:
        if writer is not None:
            writer.close()
        cleanup_staging_dir(staging_dir)
        run.status = "failed"
        run.error_code = exc.error_code
        run.error_message = exc.message
        run.completed_at = datetime.now(UTC)
        db.commit()
        db.refresh(run)
        raise
    except Exception as exc:
        if writer is not None:
            writer.close()
        cleanup_staging_dir(staging_dir)
        logger.exception("Unexpected error during canonicalization run %s", run.id)
        run.status = "failed"
        run.error_code = "PREPROCESSING_FAILED"
        run.error_message = str(exc)
        run.completed_at = datetime.now(UTC)
        db.commit()
        db.refresh(run)
        raise AppException(
            message=f"Preprocessing failed: {exc}",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="PREPROCESSING_FAILED",
        ) from exc

ALLOWED_PREPROCESS_STATES: tuple[str, ...] = ("uploaded", "failed", "preprocessed")

def prepare_dataset_preprocessing(
    dataset_id: int,
    settings: Settings,
    db: Session,
    *,
    column_mapping: dict[str, str] | None = None,
    label_column: str | None = None,
    deduplicate: bool = False,
    dataset_profile: str | None = None,
    encoding: str | None = None,
) -> tuple[TrafficDataset, PreprocessingRun]:
    dataset = db.query(TrafficDataset).filter(TrafficDataset.id == dataset_id).first()
    if dataset is None or dataset.deleted_at is not None:
        raise AppException(
            message=f"Traffic dataset {dataset_id} not found.",
            status_code=status.HTTP_404_NOT_FOUND,
            error_code="DATASET_NOT_FOUND",
        )

    if dataset.status == "processing":
        raise AppException(
            message=f"Dataset {dataset_id} is already processing.",
            status_code=status.HTTP_409_CONFLICT,
            error_code="DATASET_ALREADY_PROCESSING",
        )
    if dataset.status == "graph_ready":
        raise AppException(
            message=(
                f"Dataset {dataset_id} is in 'graph_ready' state; reprocessing from "
                "graph_ready is not currently supported."
            ),
            status_code=status.HTTP_409_CONFLICT,
            error_code="REPROCESSING_NOT_SUPPORTED",
        )
    if dataset.status not in ALLOWED_PREPROCESS_STATES:
        raise AppException(
            message=f"Dataset {dataset_id} cannot be preprocessed from status '{dataset.status}'.",
            status_code=status.HTTP_409_CONFLICT,
            error_code="INVALID_DATASET_STATE",
        )

    raw_root = Path(settings.raw_data_dir).resolve()
    raw_file_path = (raw_root / dataset.stored_path).resolve()
    if raw_file_path.parent != raw_root or not raw_file_path.exists():
        raise AppException(
            message="Raw source dataset file not found on disk.",
            status_code=status.HTTP_404_NOT_FOUND,
            error_code="RAW_FILE_MISSING",
        )

    if dataset.file_type == "csv":
        if encoding is not None:
            validate_csv_encoding_choice(encoding)
        profile_obj = _resolve_profile(
            dataset_profile,
            expected_source_format="csv",
            raw_file_path=raw_file_path,
            encoding=encoding,
        )
        preflight_kwargs: dict[str, Any] = {
            "column_mapping": column_mapping,
            "label_column": label_column,
            "deduplicate": deduplicate,
        }
        if profile_obj is not None:
            preflight_kwargs["profile"] = profile_obj
        if encoding is not None:
            preflight_kwargs["encoding"] = encoding
        CsvFlowIngestor().iter_chunks(raw_file_path, **preflight_kwargs)
    elif dataset.file_type in {"pcap", "pcapng"}:
        _resolve_profile(dataset_profile, expected_source_format="pcap")

    updated_rows = (
        db.query(TrafficDataset)
        .filter(
            TrafficDataset.id == dataset_id,
            TrafficDataset.status.in_(ALLOWED_PREPROCESS_STATES),
        )
        .update(
            {"status": "processing", "error_message": None},
            synchronize_session=False,
        )
    )
    if updated_rows != 1:
        db.rollback()
        refreshed = db.query(TrafficDataset).filter(TrafficDataset.id == dataset_id).first()
        current_status = refreshed.status if refreshed else "unknown"
        if current_status == "graph_ready":
            raise AppException(
                message=(
                    f"Dataset {dataset_id} is in 'graph_ready' state; reprocessing from "
                    "graph_ready is not currently supported."
                ),
                status_code=status.HTTP_409_CONFLICT,
                error_code="REPROCESSING_NOT_SUPPORTED",
            )
        raise AppException(
            message=f"Dataset {dataset_id} is already processing.",
            status_code=status.HTTP_409_CONFLICT,
            error_code="DATASET_ALREADY_PROCESSING",
        )

    max_run = (
        db.query(func.max(PreprocessingRun.run_number))
        .filter(PreprocessingRun.dataset_id == dataset.id)
        .scalar()
    )
    next_run_num = (max_run or 0) + 1
    config_payload = {
        "file_type": dataset.file_type,
        "deduplicate": deduplicate,
        "label_column": label_column,
        "column_mapping": column_mapping,
        "dataset_profile": dataset_profile,
        "encoding": encoding,
    }
    run = PreprocessingRun(
        dataset_id=dataset.id,
        run_number=next_run_num,
        status="pending",
        config_version=PREPROCESSOR_ARTIFACT_VERSION,
        config_json=json.dumps(config_payload),
    )
    db.add(run)
    db.commit()
    db.refresh(dataset)
    db.refresh(run)
    return dataset, run

def _finalize_dataset_status(
    db: Session,
    dataset_id: int,
    new_status: str,
    error_message: str | None,
) -> None:
    db.query(TrafficDataset).filter(
        TrafficDataset.id == dataset_id,
        TrafficDataset.status == "processing",
    ).update(
        {"status": new_status, "error_message": error_message},
        synchronize_session=False,
    )
    db.commit()

def run_preprocessing_background(
    dataset_id: int,
    run_id: int,
    settings: Settings,
    *,
    column_mapping: dict[str, str] | None = None,
    label_column: str | None = None,
    deduplicate: bool = False,
    dataset_profile: str | None = None,
    encoding: str | None = None,
    session_factory: sessionmaker[Session] = SessionLocal,
) -> None:
    db = session_factory()
    try:
        dataset = db.query(TrafficDataset).filter(TrafficDataset.id == dataset_id).first()
        if dataset is None or dataset.deleted_at is not None:
            logger.error("Background preprocessing skipped: dataset %s not found or deleted", dataset_id)
            run = db.query(PreprocessingRun).filter(PreprocessingRun.id == run_id).first()
            if run is not None:
                run.status = "failed"
                run.error_code = "DATASET_NOT_FOUND"
                run.error_message = f"Traffic dataset {dataset_id} not found."
                run.completed_at = datetime.now(UTC)
                db.commit()
            return

        try:
            canon_kwargs: dict[str, Any] = {
                "column_mapping": column_mapping,
                "label_column": label_column,
                "deduplicate": deduplicate,
                "run_id": run_id,
            }
            if dataset_profile is not None:
                canon_kwargs["dataset_profile"] = dataset_profile
            if encoding is not None:
                canon_kwargs["encoding"] = encoding
            canonicalize_dataset_to_parquet(
                dataset=dataset,
                settings=settings,
                db=db,
                **canon_kwargs,
            )
            _finalize_dataset_status(
                db=db,
                dataset_id=dataset_id,
                new_status="preprocessed",
                error_message=None,
            )
        except AppException as exc:
            _finalize_dataset_status(
                db=db,
                dataset_id=dataset_id,
                new_status="failed",
                error_message=exc.message,
            )
        except Exception as exc:
            logger.exception("Unhandled background preprocessing error for dataset %s", dataset_id)
            _finalize_dataset_status(
                db=db,
                dataset_id=dataset_id,
                new_status="failed",
                error_message=str(exc),
            )
    finally:
        db.close()

def get_dataset_processing_status(
    dataset_id: int,
    db: Session,
) -> tuple[TrafficDataset, PreprocessingRun | None]:
    dataset = db.query(TrafficDataset).filter(TrafficDataset.id == dataset_id).first()
    if dataset is None or dataset.deleted_at is not None:
        raise AppException(
            message=f"Traffic dataset {dataset_id} not found.",
            status_code=status.HTTP_404_NOT_FOUND,
            error_code="DATASET_NOT_FOUND",
        )
    latest_run = (
        db.query(PreprocessingRun)
        .filter(PreprocessingRun.dataset_id == dataset_id)
        .order_by(PreprocessingRun.run_number.desc(), PreprocessingRun.id.desc())
        .first()
    )
    return dataset, latest_run

def list_dataset_runs(dataset_id: int, db: Session) -> list[PreprocessingRun]:
    dataset = db.query(TrafficDataset).filter(TrafficDataset.id == dataset_id).first()
    if dataset is None or dataset.deleted_at is not None:
        raise AppException(
            message=f"Traffic dataset {dataset_id} not found.",
            status_code=status.HTTP_404_NOT_FOUND,
            error_code="DATASET_NOT_FOUND",
        )
    return (
        db.query(PreprocessingRun)
        .filter(PreprocessingRun.dataset_id == dataset_id)
        .order_by(PreprocessingRun.run_number.desc(), PreprocessingRun.id.desc())
        .all()
    )

def recover_interrupted_processing(db: Session, settings: Settings) -> dict[str, int]:
    now = datetime.now(UTC)
    interrupted_msg = "Processing was interrupted by server restart before completion."

    interrupted_runs = (
        db.query(PreprocessingRun)
        .filter(PreprocessingRun.status.in_(("pending", "running")))
        .all()
    )
    for run in interrupted_runs:
        run.status = "failed"
        run.error_code = "INTERRUPTED_BY_RESTART"
        run.error_message = interrupted_msg
        run.completed_at = now

    interrupted_datasets = (
        db.query(TrafficDataset)
        .filter(TrafficDataset.status == "processing")
        .all()
    )
    for dataset in interrupted_datasets:
        dataset.status = "failed"
        dataset.error_message = interrupted_msg

    if interrupted_runs or interrupted_datasets:
        db.commit()

    staging_removed = 0
    processed_root = Path(settings.processed_data_dir).resolve()
    if processed_root.exists():
        for dataset_dir in processed_root.glob("dataset_*"):
            if not dataset_dir.is_dir():
                continue
            for staging_dir in dataset_dir.glob(".staging_run_*"):
                if staging_dir.is_dir():
                    cleanup_staging_dir(staging_dir)
                    staging_removed += 1

    if interrupted_runs or interrupted_datasets or staging_removed:
        logger.warning(
            "Startup recovery cleaned %s runs, %s datasets, %s staging dirs",
            len(interrupted_runs),
            len(interrupted_datasets),
            staging_removed,
        )

    return {
        "runs_recovered": len(interrupted_runs),
        "datasets_recovered": len(interrupted_datasets),
        "staging_dirs_removed": staging_removed,
    }

@dataclass(frozen=True)
class LocalCanonicalizationResult:

    source_path: Path
    artifact_dir: Path
    metadata: dict[str, Any]
    profile_name: str
    input_record_count: int
    output_record_count: int
    skipped_record_count: int

def canonicalize_local_csv(
    csv_path: str | Path,
    output_dir: str | Path,
    *,
    dataset_profile: str | DatasetIngestionProfile | None = None,
    encoding: str | None = None,
    column_mapping: dict[str, str] | None = None,
    label_column: str | None = None,
    deduplicate: bool = False,
    track_duplicates: bool = True,
    csv_chunk_size: int = 50_000,
    overwrite: bool = False,
) -> LocalCanonicalizationResult:
    source_path = Path(csv_path).resolve()
    if not source_path.exists() or not source_path.is_file():
        raise AppException(
            message=f"Local CSV source file not found: {source_path.name}",
            status_code=status.HTTP_404_NOT_FOUND,
            error_code="RAW_FILE_MISSING",
        )

    if encoding is not None:
        validate_csv_encoding_choice(encoding)
    profile_obj = _resolve_profile(dataset_profile, expected_source_format="csv")

    final_dir = Path(output_dir).resolve()
    if final_dir.exists() and not overwrite:
        raise AppException(
            message=f"Target canonical artifact directory already exists: {final_dir.name}",
            status_code=status.HTTP_409_CONFLICT,
            error_code="ARTIFACT_TARGET_EXISTS",
        )

    final_dir.parent.mkdir(parents=True, exist_ok=True)
    staging_dir = (final_dir.parent / f".staging_{final_dir.name}_{uuid4().hex[:8]}").resolve()
    backup_dir = (final_dir.parent / f".backup_{final_dir.name}_{uuid4().hex[:8]}").resolve()

    writer: ParquetArtifactWriter | None = None
    try:
        writer = ParquetArtifactWriter(staging_dir=staging_dir)
        input_count, output_count, skipped_count, extra_meta = _stream_csv_to_writer(
            source_path,
            writer,
            csv_chunk_size=csv_chunk_size,
            column_mapping=column_mapping,
            label_column=label_column,
            deduplicate=deduplicate,
            profile_obj=profile_obj,
            encoding=encoding,
            track_duplicates=track_duplicates,
        )
        metadata_payload: dict[str, Any] = {
            "source_filename": source_path.name,
            "file_type": "csv",
            "config_version": PREPROCESSOR_ARTIFACT_VERSION,
            "input_record_count": input_count,
            "output_record_count": output_count,
            "skipped_record_count": skipped_count,
            "created_at": datetime.now(UTC).isoformat(),
            **extra_meta,
        }
        writer.write_metadata(metadata_payload)
        writer.close()
        writer = None

        moved_existing = False
        if overwrite and final_dir.exists():
            final_dir.replace(backup_dir)
            moved_existing = True

        try:
            promote_staged_artifacts(staging_dir, final_dir)
        except Exception:
            if moved_existing and backup_dir.exists() and not final_dir.exists():
                backup_dir.replace(final_dir)
            raise

        if moved_existing and backup_dir.exists():
            shutil.rmtree(backup_dir, ignore_errors=True)

        return LocalCanonicalizationResult(
            source_path=source_path,
            artifact_dir=final_dir,
            metadata=metadata_payload,
            profile_name=str(extra_meta["dataset_profile"]),
            input_record_count=input_count,
            output_record_count=output_count,
            skipped_record_count=skipped_count,
        )
    except AppException:
        if writer is not None:
            writer.close()
        cleanup_staging_dir(staging_dir)
        raise
    except Exception as exc:
        if writer is not None:
            writer.close()
        cleanup_staging_dir(staging_dir)
        raise AppException(
            message=f"Local CSV canonicalization failed: {exc}",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="PREPROCESSING_FAILED",
        ) from exc
