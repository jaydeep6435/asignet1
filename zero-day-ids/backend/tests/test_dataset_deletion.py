
from __future__ import annotations

import hashlib
import json
from collections.abc import Generator
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings, get_settings
from app.database.base import Base
from app.database.session import get_db
from app.main import app
from app.models.alert import Alert, AlertAuditEvent, DetectionRunProvenance
from app.models.detection import DetectionRun
from app.models.traffic import (
    DatasetDeletionAudit,
    PreprocessingRun,
    TrafficDataset,
    TrafficGraph,
)


@pytest.fixture()
def isolated_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Generator[tuple[TestClient, sessionmaker[Session], Settings], None, None]:
    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    exp_dir = tmp_path / "experiments"
    ckpt_dir = tmp_path / "checkpoints"
    raw_dir.mkdir()
    processed_dir.mkdir()
    exp_dir.mkdir()
    ckpt_dir.mkdir()

    (exp_dir / "m462_manifest.json").write_text('{"model": "m462"}', encoding="utf-8")
    (ckpt_dir / "best.pt").write_bytes(b"frozen-weights")

    db_path = tmp_path / "delete_test.db"
    test_settings = Settings(
        raw_data_dir=str(raw_dir),
        processed_data_dir=str(processed_dir),
        experiments_dir=str(exp_dir),
        checkpoints_dir=str(ckpt_dir),
        database_url=f"sqlite:///{db_path}",
        default_baseline_experiment_id=None,
    )

    engine = create_engine(
        test_settings.database_url,
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(bind=engine)
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

    def _override_db() -> Generator[Session, None, None]:
        session = TestingSessionLocal()
        try:
            session.execute(text("PRAGMA foreign_keys=ON"))
            yield session
        finally:
            session.close()

    monkeypatch.setattr("app.main.settings", test_settings)
    app.dependency_overrides[get_settings] = lambda: test_settings
    app.dependency_overrides[get_db] = _override_db

    with TestClient(app) as client:
        yield client, TestingSessionLocal, test_settings

    app.dependency_overrides.clear()
    engine.dispose()

def _seed_dataset(
    db: Session,
    settings: Settings,
    *,
    name: str = "sample.csv",
    status: str = "uploaded",
) -> tuple[TrafficDataset, Path]:
    raw_file = Path(settings.raw_data_dir) / f"{name}_stored.csv"
    raw_file.write_text("a,b\n1,2\n", encoding="utf-8")
    ds = TrafficDataset(
        filename=name,
        stored_path=raw_file.name,
        file_hash=hashlib.sha256(f"{name}-{status}".encode()).hexdigest(),
        file_type="csv",
        file_size_bytes=raw_file.stat().st_size,
        status=status,
    )
    db.add(ds)
    db.commit()
    db.refresh(ds)
    return ds, raw_file

def test_delete_uploaded_only_dataset_and_repeat(
    isolated_env: tuple[TestClient, sessionmaker[Session], Settings],
) -> None:
    client, SessionLocal, settings = isolated_env
    with SessionLocal() as db:
        ds, raw_file = _seed_dataset(db, settings, name="uploaded_only.csv", status="uploaded")
        ds_id = ds.id

    resp = client.delete(
        f"/api/v1/traffic/datasets/{ds_id}",
        headers={"X-Aegis-Operator-Id": "analyst_qa"},
    )
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["status"] == "deleted"
    assert payload["dataset_id"] == ds_id
    assert payload["deleted_files_count"] == 1
    assert payload["audit_record_id"] >= 1
    assert not raw_file.exists()

    list_resp = client.get("/api/v1/traffic/datasets")
    assert list_resp.status_code == 200
    assert all(item["id"] != ds_id for item in list_resp.json()["datasets"])

    repeat_resp = client.delete(f"/api/v1/traffic/datasets/{ds_id}")
    assert repeat_resp.status_code == 404
    assert repeat_resp.json()["error"] == "DATASET_NOT_FOUND"

    with SessionLocal() as db:
        row = db.query(TrafficDataset).filter(TrafficDataset.id == ds_id).first()
        assert row is not None
        assert row.deleted_at is not None
        audit = db.query(DatasetDeletionAudit).filter(DatasetDeletionAudit.dataset_id == ds_id).first()
        assert audit is not None
        assert audit.actor_id == "analyst_qa"
        assert audit.filename == "uploaded_only.csv"

def test_delete_preprocessed_dataset_purges_parquet(
    isolated_env: tuple[TestClient, sessionmaker[Session], Settings],
) -> None:
    client, SessionLocal, settings = isolated_env
    with SessionLocal() as db:
        ds, raw_file = _seed_dataset(db, settings, name="prepped.csv", status="preprocessed")
        ds_id = ds.id
        prep_dir = Path(settings.processed_data_dir) / f"dataset_{ds_id}" / "prep_1"
        prep_dir.mkdir(parents=True)
        (prep_dir / "flows.parquet").write_bytes(b"PAR1")
        prep = PreprocessingRun(
            dataset_id=ds_id,
            run_number=1,
            status="completed",
            artifact_dir=f"dataset_{ds_id}/prep_1",
        )
        db.add(prep)
        db.commit()

    resp = client.delete(f"/api/v1/traffic/datasets/{ds_id}")
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["deleted_files_count"] == 2
    assert not raw_file.exists()
    assert not (Path(settings.processed_data_dir) / f"dataset_{ds_id}").exists()

    assert client.post(f"/api/v1/traffic/datasets/{ds_id}/preprocess", json={}).status_code == 404
    assert client.post(f"/api/v1/traffic/datasets/{ds_id}/build-graph", json={}).status_code == 404

def test_delete_graph_ready_dataset_preserves_audit_provenance_and_models(
    isolated_env: tuple[TestClient, sessionmaker[Session], Settings],
) -> None:
    client, SessionLocal, settings = isolated_env
    with SessionLocal() as db:
        ds_target, raw_target = _seed_dataset(db, settings, name="target.csv", status="graph_ready")
        ds_other, raw_other = _seed_dataset(db, settings, name="other.csv", status="uploaded")
        target_id = ds_target.id
        other_id = ds_other.id

        base_dir = Path(settings.processed_data_dir) / f"dataset_{target_id}"
        (base_dir / "prep_1").mkdir(parents=True)
        (base_dir / "prep_1" / "flows.parquet").write_bytes(b"PAR1")
        (base_dir / "graphs" / "g_1").mkdir(parents=True)
        (base_dir / "graphs" / "g_1" / "edges.parquet").write_bytes(b"PAR1")
        (base_dir / "detections" / "run_1").mkdir(parents=True)
        (base_dir / "detections" / "run_1" / "predictions.parquet").write_bytes(b"PAR1")

        prep = PreprocessingRun(
            dataset_id=target_id,
            run_number=1,
            status="completed",
            artifact_dir=f"dataset_{target_id}/prep_1",
        )
        db.add(prep)
        db.flush()

        graph = TrafficGraph(
            dataset_id=target_id,
            preprocessing_run_id=prep.id,
            graph_number=1,
            status="completed",
            artifact_dir=f"dataset_{target_id}/graphs/g_1",
        )
        db.add(graph)
        db.flush()
        graph_id = graph.id

        det = DetectionRun(
            dataset_id=target_id,
            graph_id=graph_id,
            preprocessing_run_id=prep.id,
            run_number=1,
            experiment_id="m462_cic_webattacks_src",
            experiment_name="m462",
            zero_day_protocol="strict_unseen",
            threshold=0.14,
            status="completed",
            artifact_dir=f"dataset_{target_id}/detections/run_1",
        )
        db.add(det)
        db.flush()

        prov = DetectionRunProvenance(
            detection_run_id=det.id,
            dataset_id=target_id,
            graph_id=graph_id,
            preprocessing_run_id=prep.id,
            experiment_id="m462_cic_webattacks_src",
            experiment_name="m462",
            inference_mode="stage_a",
            zero_day_protocol="strict_unseen",
            threshold=0.14,
            bundle_provenance_sha256="a" * 64,
            predictions_sha256="b" * 64,
            summary_sha256="d" * 64,
            alerts_generated_count=1,
            alerts_suppressed_count=0,
            alert_policy_version="1.0.0",
        )
        db.add(prov)

        alert = Alert(
            alert_uid="alert-del-1",
            detection_run_id=det.id,
            dataset_id=target_id,
            graph_id=graph_id,
            preprocessing_run_id=prep.id,
            flow_id=1,
            edge_id=1,
            dedup_fingerprint="c" * 64,
            src_ip="10.0.0.1",
            dst_ip="10.0.0.2",
            src_port=1234,
            dst_port=80,
            protocol="TCP",
            alert_type="KNOWN_ATTACK",
            predicted_category="KNOWN_ATTACK",
            predicted_class="Web Attack – Brute Force",
            is_model_confirmed_attack=True,
            max_similarity=0.8,
            threshold=0.14,
            score_margin=0.66,
            triage_priority="HIGH",
            priority_basis="model_similarity_margin",
            priority_rationale="test",
            experiment_id="m462_cic_webattacks_src",
            inference_mode="stage_a",
            bundle_provenance_sha256="a" * 64,
        )
        db.add(alert)
        db.flush()
        alert_id = alert.id

        audit = AlertAuditEvent(
            alert_id=alert_id,
            event_type="CREATED",
            old_status=None,
            new_status="NEW",
            actor_id="system",
        )
        db.add(audit)
        db.commit()

    resp = client.delete(f"/api/v1/traffic/datasets/{target_id}")
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["preserved_detection_runs"] == 1
    assert payload["preserved_alerts"] == 1
    assert payload["preserved_audit_events"] == 1
    assert payload["preserved_provenance_records"] == 1
    assert payload["deleted_files_count"] == 4

    assert not raw_target.exists()
    assert not (Path(settings.processed_data_dir) / f"dataset_{target_id}").exists()
    assert raw_other.exists()
    assert (Path(settings.experiments_dir) / "m462_manifest.json").exists()
    assert (Path(settings.checkpoints_dir) / "best.pt").exists()

    assert client.get(f"/api/v1/traffic/graphs/{graph_id}/explore").status_code == 404

    alert_detail = client.get(f"/api/v1/alerts/{alert_id}")
    assert alert_detail.status_code == 200
    assert alert_detail.json()["run_provenance"]["dataset_filename"] == "target.csv (Deleted)"

    runs_list = client.get("/api/v1/detection/runs")
    assert runs_list.status_code == 200
    assert runs_list.json()["runs"][0]["dataset_filename"] == "target.csv (Deleted)"

    with SessionLocal() as db:
        assert db.query(TrafficDataset).filter(TrafficDataset.id == other_id, TrafficDataset.deleted_at.is_(None)).first() is not None
        assert db.query(Alert).count() == 1
        assert db.query(AlertAuditEvent).count() == 1
        assert db.query(DetectionRunProvenance).count() == 1
        del_audit = db.query(DatasetDeletionAudit).filter(DatasetDeletionAudit.dataset_id == target_id).first()
        assert del_audit is not None
        summary = json.loads(del_audit.artifact_cleanup_summary_json)
        assert summary["preserved_audit_events"] == 1

        triggers = {
            r[0]
            for r in db.execute(text("SELECT name FROM sqlite_master WHERE type='trigger'")).fetchall()
        }
        assert "trg_alerts_no_delete" in triggers
        assert "trg_alert_audit_events_no_delete" in triggers
        assert "trg_detection_run_provenances_no_delete" in triggers
        assert "trg_dataset_deletion_audits_no_delete" in triggers

def test_delete_rejects_active_operation_and_missing_dataset(
    isolated_env: tuple[TestClient, sessionmaker[Session], Settings],
) -> None:
    client, SessionLocal, settings = isolated_env
    with SessionLocal() as db:
        ds, raw_file = _seed_dataset(db, settings, name="busy.csv", status="processing")
        ds_id = ds.id

    busy_resp = client.delete(f"/api/v1/traffic/datasets/{ds_id}")
    assert busy_resp.status_code == 409
    assert busy_resp.json()["error"] == "DATASET_IN_USE"
    assert raw_file.exists()

    missing_resp = client.delete("/api/v1/traffic/datasets/99999")
    assert missing_resp.status_code == 404
    assert missing_resp.json()["error"] == "DATASET_NOT_FOUND"

def test_delete_rolls_back_when_filesystem_cleanup_fails(
    isolated_env: tuple[TestClient, sessionmaker[Session], Settings],
) -> None:
    client, SessionLocal, settings = isolated_env
    with SessionLocal() as db:
        ds, raw_file = _seed_dataset(db, settings, name="rollback.csv", status="uploaded")
        ds_id = ds.id

    with patch.object(Path, "rename", side_effect=OSError("Simulated permission denied")):
        resp = client.delete(f"/api/v1/traffic/datasets/{ds_id}")

    assert resp.status_code == 500
    assert resp.json()["error"] == "DATASET_FILESYSTEM_CLEANUP_FAILED"
    assert raw_file.exists()
    with SessionLocal() as db:
        row = db.query(TrafficDataset).filter(TrafficDataset.id == ds_id).first()
        assert row is not None
        assert row.deleted_at is None
        assert db.query(DatasetDeletionAudit).count() == 0
