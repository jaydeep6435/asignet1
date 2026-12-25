
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from fastapi import status

from app.core.exceptions import AppException
from app.core.logging import get_logger

logger = get_logger(__name__)

CANONICAL_ARROW_SCHEMA = pa.schema(
    [
        ("flow_id", pa.int64()),
        ("source_row_index", pa.int64()),
        ("src_ip", pa.string()),
        ("dst_ip", pa.string()),
        ("src_port", pa.int64()),
        ("dst_port", pa.int64()),
        ("protocol", pa.string()),
        ("flow_start_ts", pa.float64()),
        ("flow_end_ts", pa.float64()),
        ("flow_duration_sec", pa.float64()),
        ("fwd_packets", pa.int64()),
        ("bwd_packets", pa.int64()),
        ("fwd_bytes", pa.int64()),
        ("bwd_bytes", pa.int64()),
        ("total_packets", pa.int64()),
        ("total_bytes", pa.int64()),
        ("pkt_len_min", pa.float64()),
        ("pkt_len_max", pa.float64()),
        ("pkt_len_mean", pa.float64()),
        ("pkt_len_std", pa.float64()),
        ("iat_min", pa.float64()),
        ("iat_max", pa.float64()),
        ("iat_mean", pa.float64()),
        ("iat_std", pa.float64()),
        ("syn_count", pa.int64()),
        ("ack_count", pa.int64()),
        ("fin_count", pa.int64()),
        ("rst_count", pa.int64()),
        ("psh_count", pa.int64()),
        ("urg_count", pa.int64()),
    ]
)

def _dicts_to_arrow_table(
    records: list[dict[str, Any]],
    schema: pa.Schema | None = None,
) -> pa.Table:
    if schema is not None:
        columns = {
            field.name: [rec.get(field.name) for rec in records]
            for field in schema
        }
        return pa.table(columns, schema=schema)
    return pa.Table.from_pylist(records)

class ParquetArtifactWriter:

    def __init__(self, staging_dir: Path) -> None:
        self.staging_dir = staging_dir
        self.staging_dir.mkdir(parents=True, exist_ok=True)
        self._flow_writer: pq.ParquetWriter | None = None
        self._label_writer: pq.ParquetWriter | None = None
        self._extra_writer: pq.ParquetWriter | None = None
        self._label_schema: pa.Schema | None = None
        self._extra_schema: pa.Schema | None = None

    def write_chunk(
        self,
        canonical_flows: list[dict[str, Any]],
        labels: list[dict[str, Any]] | None = None,
        extra_features: list[dict[str, Any]] | None = None,
    ) -> None:
        if canonical_flows:
            flow_table = _dicts_to_arrow_table(canonical_flows, schema=CANONICAL_ARROW_SCHEMA)
            if self._flow_writer is None:
                self._flow_writer = pq.ParquetWriter(
                    self.staging_dir / "canonical_flows.parquet",
                    CANONICAL_ARROW_SCHEMA,
                    compression="snappy",
                )
            self._flow_writer.write_table(flow_table)

        if labels and any(len(rec.keys()) > 2 for rec in labels):
            if self._label_schema is None:
                sample_table = pa.Table.from_pylist(labels)
                self._label_schema = pa.schema(
                    [
                        pa.field(
                            name,
                            pa.int64() if name in {"flow_id", "source_row_index"} else pa.string(),
                        )
                        for name in sample_table.column_names
                    ]
                )
            norm_labels = [
                {
                    k: (v if k in {"flow_id", "source_row_index"} else (None if v is None else str(v)))
                    for k, v in rec.items()
                }
                for rec in labels
            ]
            label_table = _dicts_to_arrow_table(norm_labels, schema=self._label_schema)
            if self._label_writer is None:
                self._label_writer = pq.ParquetWriter(
                    self.staging_dir / "labels.parquet",
                    self._label_schema,
                    compression="snappy",
                )
            self._label_writer.write_table(label_table)

        if extra_features and any(len(rec.keys()) > 2 for rec in extra_features):
            if self._extra_schema is None:
                sample_table = pa.Table.from_pylist(extra_features)
                self._extra_schema = pa.schema(
                    [
                        pa.field(
                            name,
                            pa.int64() if name in {"flow_id", "source_row_index"} else pa.string(),
                        )
                        for name in sample_table.column_names
                    ]
                )
            norm_extras = [
                {
                    k: (v if k in {"flow_id", "source_row_index"} else (None if v is None else str(v)))
                    for k, v in rec.items()
                }
                for rec in extra_features
            ]
            extra_table = _dicts_to_arrow_table(norm_extras, schema=self._extra_schema)
            if self._extra_writer is None:
                self._extra_writer = pq.ParquetWriter(
                    self.staging_dir / "extra_features.parquet",
                    self._extra_schema,
                    compression="snappy",
                )
            self._extra_writer.write_table(extra_table)

    def write_metadata(self, metadata: dict[str, Any]) -> None:
        meta_path = self.staging_dir / "metadata.json"
        meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    def close(self) -> None:
        for writer in (self._flow_writer, self._label_writer, self._extra_writer):
            if writer is not None:
                writer.close()
        self._flow_writer = None
        self._label_writer = None
        self._extra_writer = None

def validate_staged_artifacts(staging_dir: Path) -> None:
    flows_path = staging_dir / "canonical_flows.parquet"
    meta_path = staging_dir / "metadata.json"

    if not flows_path.exists():
        raise AppException(
            message="Staged canonical_flows.parquet artifact is missing.",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="ARTIFACT_VALIDATION_FAILED",
        )
    if not meta_path.exists():
        raise AppException(
            message="Staged metadata.json artifact is missing.",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="ARTIFACT_VALIDATION_FAILED",
        )

    try:
        flow_meta = pq.read_metadata(flows_path)
        if flow_meta.num_rows < 1:
            raise ValueError("canonical_flows.parquet contains 0 rows")
        for optional_name in ("labels.parquet", "extra_features.parquet"):
            opt_path = staging_dir / optional_name
            if opt_path.exists():
                pq.read_metadata(opt_path)
        json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, pa.ArrowInvalid, ValueError, json.JSONDecodeError) as exc:
        raise AppException(
            message=f"Staged artifact validation failed: {exc}",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="ARTIFACT_VALIDATION_FAILED",
        ) from exc

def promote_staged_artifacts(staging_dir: Path, final_dir: Path) -> None:
    validate_staged_artifacts(staging_dir)
    final_dir.parent.mkdir(parents=True, exist_ok=True)
    if final_dir.exists():
        raise AppException(
            message=f"Target artifact directory already exists: {final_dir.name}",
            status_code=status.HTTP_409_CONFLICT,
            error_code="ARTIFACT_TARGET_EXISTS",
        )
    staging_dir.replace(final_dir)

def cleanup_staging_dir(staging_dir: Path | None) -> None:
    if staging_dir is not None and staging_dir.exists():
        try:
            shutil.rmtree(staging_dir, ignore_errors=False)
        except OSError as exc:
            logger.warning("Failed to clean staging directory %s: %s", staging_dir, exc)
