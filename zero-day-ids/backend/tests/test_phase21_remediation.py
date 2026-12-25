
from __future__ import annotations

from pathlib import Path

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings
from app.core.exceptions import AppException
from app.database.base import Base
from app.ml.dataset_profiles import detect_csv_ingestion_profile
from app.models.traffic import PreprocessingRun, TrafficDataset
from app.services.preprocessing_service import (
    _resolve_profile,
    canonicalize_dataset_to_parquet,
)


def _make_session(tmp_path: Path) -> tuple[sessionmaker[Session], Settings]:
    db_path = tmp_path / "phase21.db"
    engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    session_local = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    settings = Settings(
        database_url=f"sqlite:///{db_path}",
        raw_data_dir=str(tmp_path / "raw"),
        processed_data_dir=str(tmp_path / "processed"),
        upload_temp_dir=str(tmp_path / "tmp"),
    )
    Path(settings.raw_data_dir).mkdir(parents=True, exist_ok=True)
    Path(settings.processed_data_dir).mkdir(parents=True, exist_ok=True)
    return session_local, settings

def test_detect_cic_ids2017_profile_with_duplicate_fwd_header_length(tmp_path: Path) -> None:
    cols = [
        "Flow ID",
        " Source IP",
        " Source Port",
        " Destination IP",
        " Destination Port",
        " Protocol",
        " Timestamp",
        " Flow Duration",
        " Total Fwd Packets",
        " Total Backward Packets",
        " Fwd Header Length",
        " Fwd Header Length",
        " Label",
    ] + [f"ExtraCol{i}" for i in range(72)]
    csv_path = tmp_path / "cic_thursday.csv"
    csv_path.write_text(",".join(cols) + "\n", encoding="utf-8")

    detected = detect_csv_ingestion_profile(csv_path)
    assert detected is not None
    assert detected.profile_name == "cic_ids2017_traffic_labelling"

def test_canonical_and_ambiguous_csv_do_not_trigger_cic_profile(tmp_path: Path) -> None:
    canonical_path = tmp_path / "canonical.csv"
    canonical_path.write_text(
        "src_ip,dst_ip,protocol,flow_duration_sec,total_packets,total_bytes\n"
        "10.0.0.1,10.0.0.2,TCP,1.0,4,256\n",
        encoding="utf-8",
    )
    assert detect_csv_ingestion_profile(canonical_path) is None

    explicit = _resolve_profile(
        "canonical_csv",
        expected_source_format="csv",
        raw_file_path=canonical_path,
    )
    assert explicit is not None
    assert explicit.profile_name == "canonical_csv"

    ambig_path = tmp_path / "ambig.csv"
    ambig_path.write_text(
        "src_ip,dst_ip,protocol,Fwd Header Length,Fwd Header Length\n"
        "10.0.0.1,10.0.0.2,TCP,20,20\n",
        encoding="utf-8",
    )
    assert detect_csv_ingestion_profile(ambig_path) is None

def test_successful_completion_clears_stale_error_fields_while_failure_preserves(
    tmp_path: Path,
) -> None:
    session_local, settings = _make_session(tmp_path)
    raw_dir = Path(settings.raw_data_dir)
    valid_csv = raw_dir / "ok.csv"
    valid_csv.write_text(
        "src_ip,dst_ip,protocol,flow_duration_sec,fwd_packets,bwd_packets,fwd_bytes,bwd_bytes,total_packets,total_bytes\n"
        "10.0.0.1,10.0.0.2,TCP,1.0,2,2,128,128,4,256\n",
        encoding="utf-8",
    )
    bad_csv = raw_dir / "bad.csv"
    bad_csv.write_text(
        "src_ip,dst_ip,protocol,Fwd Header Length,Fwd Header Length\n"
        "10.0.0.1,10.0.0.2,TCP,20,20\n",
        encoding="utf-8",
    )

    with session_local() as db:
        ds_ok = TrafficDataset(
            filename="ok.csv",
            stored_path="ok.csv",
            file_hash="h1",
            file_type="csv",
            file_size_bytes=valid_csv.stat().st_size,
            status="uploaded",
        )
        ds_bad = TrafficDataset(
            filename="bad.csv",
            stored_path="bad.csv",
            file_hash="h2",
            file_type="csv",
            file_size_bytes=bad_csv.stat().st_size,
            status="uploaded",
        )
        db.add_all([ds_ok, ds_bad])
        db.commit()
        db.refresh(ds_ok)
        db.refresh(ds_bad)

        stale_run = PreprocessingRun(
            dataset_id=ds_ok.id,
            run_number=1,
            status="running",
            error_code="INTERRUPTED_BY_RESTART",
            error_message="stale error",
        )
        db.add(stale_run)
        db.commit()
        db.refresh(stale_run)

        completed = canonicalize_dataset_to_parquet(
            dataset=ds_ok,
            settings=settings,
            db=db,
            run_id=stale_run.id,
        )
        assert completed.status == "completed"
        assert completed.error_code is None
        assert completed.error_message is None

        with pytest.raises(AppException) as exc_info:
            canonicalize_dataset_to_parquet(
                dataset=ds_bad,
                settings=settings,
                db=db,
            )
        assert exc_info.value.error_code == "AMBIGUOUS_COLUMN_MAPPING"
        failed_run = (
            db.query(PreprocessingRun)
            .filter(PreprocessingRun.dataset_id == ds_bad.id)
            .first()
        )
        assert failed_run is not None
        assert failed_run.status == "failed"
        assert failed_run.error_code == "AMBIGUOUS_COLUMN_MAPPING"
        assert failed_run.error_message is not None
