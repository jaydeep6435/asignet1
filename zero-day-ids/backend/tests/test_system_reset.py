
from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Generator
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings, get_settings
from app.database.base import Base
from app.database.session import get_db, get_session_factory
from app.main import app
from app.ml.baseline_pipeline import BaselineTrainingConfig, run_baseline_training
from app.models.alert import Alert, AlertAuditEvent, DetectionRunProvenance
from app.models.detection import DetectionRun
from app.models.traffic import (
    DatasetDeletionAudit,
    PreprocessingRun,
    SystemResetAudit,
    TrafficDataset,
    TrafficGraph,
)


def _write_cic_csv(path: Path) -> Path:
    header = (
        " Source IP , Destination IP , Source Port , Destination Port , Protocol ,"
        " Timestamp , Flow Duration , Total Fwd Packets , Total Backward Packets ,"
        " Total Length of Fwd Packets , Total Length of Bwd Packets ,"
        " Flow IAT Mean , Fwd Header Length , Fwd Header Length , Label \n"
    )
    rows: list[str] = [header]
    specs = [
        ("BENIGN", 16, 80, "03/07/2017 09:00:"),
        ("Web Attack \u2013 Brute Force", 16, 443, "03/07/2017 09:02:"),
        ("PortScan", 12, 22, "03/07/2017 09:05:"),
    ]
    idx = 0
    for label, count, dport, ts_prefix in specs:
        for k in range(count):
            rows.append(
                f"192.168.10.{(idx % 5) + 1},172.16.0.{(idx % 4) + 10},{50000 + idx},{dport},6,"
                f"{ts_prefix}{k % 60:02d},{150_000 + k * 10_000},{3 + (k % 4)},{1 + (k % 2)},"
                f"{300 + k * 20},{120 + k * 10},{5000 + k * 100},40,40,{label}\n"
            )
            idx += 1
    path.write_bytes("".join(rows).encode("cp1252"))
    return path

@pytest.fixture()
def isolated_reset_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Generator[tuple[TestClient, sessionmaker[Session], Settings], None, None]:
    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    backups_dir = tmp_path / "backups"
    exp_dir = tmp_path / "experiments"
    ckpt_dir = tmp_path / "checkpoints"
    for d in (raw_dir, processed_dir, backups_dir, exp_dir, ckpt_dir):
        d.mkdir(parents=True, exist_ok=True)

    train_csv = _write_cic_csv(tmp_path / "train_cic.csv")
    run_baseline_training(
        BaselineTrainingConfig(
            csv_path=train_csv,
            dataset_profile="cic_ids2017_traffic_labelling",
            experiment_name="m462_reset_test",
            experiment_id="m462_cic_webattacks_src",
            normal_labels=("BENIGN",),
            withheld_classes=("PortScan",),
            zero_day_protocol="strict_unseen",
            max_window_flows=20_000,
            min_window_flows=10,
            target_min_window_flows=10,
            min_distinct_classes=2,
            required_classes=("BENIGN", "Web Attack \u2013 Brute Force"),
            seed=42,
            split_seed=42,
            episode_seeds=(42,),
            epochs=2,
            max_negatives=128,
            k_shots=(1,),
            experiments_dir=exp_dir,
            checkpoints_dir=ckpt_dir,
        )
    )

    db_path = tmp_path / "reset_test.db"
    test_settings = Settings(
        raw_data_dir=str(raw_dir),
        processed_data_dir=str(processed_dir),
        backups_dir=str(backups_dir),
        experiments_dir=str(exp_dir),
        checkpoints_dir=str(ckpt_dir),
        database_url=f"sqlite:///{db_path}",
        default_baseline_experiment_id="m462_cic_webattacks_src",
        operator_auth_enabled=True,
        operator_credentials_json='{"soc_admin":"secret-reset-token"}',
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
    app.dependency_overrides[get_session_factory] = lambda: TestingSessionLocal

    with TestClient(app) as client:
        yield client, TestingSessionLocal, test_settings

    app.dependency_overrides.clear()
    engine.dispose()

def _seed_operational_records(db: Session, settings: Settings) -> int:
    raw_file = Path(settings.raw_data_dir) / "seed.csv"
    raw_file.write_text("a,b\n1,2\n", encoding="utf-8")
    ds = TrafficDataset(
        filename="seed.csv",
        stored_path=raw_file.name,
        file_hash=hashlib.sha256(b"seed-reset").hexdigest(),
        file_type="csv",
        file_size_bytes=raw_file.stat().st_size,
        status="graph_ready",
    )
    db.add(ds)
    db.flush()

    ds_dir = Path(settings.processed_data_dir) / f"dataset_{ds.id}" / "prep_1"
    ds_dir.mkdir(parents=True)
    (ds_dir / "flows.parquet").write_bytes(b"PAR1")

    prep = PreprocessingRun(
        dataset_id=ds.id,
        run_number=1,
        status="completed",
        artifact_dir=f"dataset_{ds.id}/prep_1",
    )
    db.add(prep)
    db.flush()

    graph = TrafficGraph(
        dataset_id=ds.id,
        preprocessing_run_id=prep.id,
        graph_number=1,
        status="completed",
    )
    db.add(graph)
    db.flush()

    det = DetectionRun(
        dataset_id=ds.id,
        graph_id=graph.id,
        preprocessing_run_id=prep.id,
        run_number=1,
        experiment_id="m462_cic_webattacks_src",
        experiment_name="m462_reset_test",
        zero_day_protocol="strict_unseen",
        threshold=0.14,
        status="completed",
    )
    db.add(det)
    db.flush()

    prov = DetectionRunProvenance(
        detection_run_id=det.id,
        dataset_id=ds.id,
        graph_id=graph.id,
        preprocessing_run_id=prep.id,
        experiment_id="m462_cic_webattacks_src",
        experiment_name="m462_reset_test",
        inference_mode="stage_a",
        zero_day_protocol="strict_unseen",
        threshold=0.14,
        bundle_provenance_sha256="a" * 64,
        predictions_sha256="b" * 64,
        summary_sha256="c" * 64,
        alerts_generated_count=1,
        alerts_suppressed_count=0,
        alert_policy_version="1.0.0",
    )
    db.add(prov)

    alert = Alert(
        alert_uid="alert-reset-1",
        detection_run_id=det.id,
        dataset_id=ds.id,
        graph_id=graph.id,
        preprocessing_run_id=prep.id,
        flow_id=1,
        edge_id=1,
        dedup_fingerprint="d" * 64,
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
        priority_rationale="seed",
        experiment_id="m462_cic_webattacks_src",
        inference_mode="stage_a",
        bundle_provenance_sha256="a" * 64,
    )
    db.add(alert)
    db.flush()

    db.add(
        AlertAuditEvent(
            alert_id=alert.id,
            event_type="CREATED",
            old_status=None,
            new_status="NEW",
            actor_id="system",
        )
    )
    db.add(
        DatasetDeletionAudit(
            dataset_id=ds.id,
            filename="seed.csv",
            file_hash=ds.file_hash,
            actor_id="system",
            artifact_cleanup_summary_json="{}",
        )
    )
    db.commit()
    return int(ds.id)

def test_reset_rejects_unauthorized_and_wrong_phrase(
    isolated_reset_env: tuple[TestClient, sessionmaker[Session], Settings],
) -> None:
    client, SessionLocal, settings = isolated_reset_env
    with SessionLocal() as db:
        _seed_operational_records(db, settings)

    unauth = client.post(
        "/api/v1/system/reset",
        json={"confirmation_phrase": "RESET AEGISNET"},
        headers={"X-Aegis-Operator-Id": "soc_admin"},
    )
    assert unauth.status_code == 401

    bad_phrase = client.post(
        "/api/v1/system/reset",
        json={"confirmation_phrase": "reset aegisnet"},
        headers={
            "X-Aegis-Operator-Id": "soc_admin",
            "X-Aegis-Operator-Token": "secret-reset-token",
        },
    )
    assert bad_phrase.status_code == 400
    assert bad_phrase.json()["error"] == "INVALID_CONFIRMATION_PHRASE"

    with SessionLocal() as db:
        assert db.query(TrafficDataset).count() == 1
        assert db.query(Alert).count() == 1

def test_reset_archives_immutable_backup_clears_data_preserves_model_and_infers(
    isolated_reset_env: tuple[TestClient, sessionmaker[Session], Settings],
    tmp_path: Path,
) -> None:
    client, SessionLocal, settings = isolated_reset_env
    with SessionLocal() as db:
        _seed_operational_records(db, settings)

    resp = client.post(
        "/api/v1/system/reset",
        json={
            "confirmation_phrase": "RESET AEGISNET",
            "idempotency_key": "reset-key-1",
        },
        headers={
            "X-Aegis-Operator-Id": "soc_admin",
            "X-Aegis-Operator-Token": "secret-reset-token",
        },
    )
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["status"] == "reset"
    assert payload["cleanup_pending"] is False
    assert payload["active_model_preserved"] is True
    assert payload["deleted_counts"]["traffic_datasets"] == 1
    assert payload["deleted_counts"]["alerts"] == 1
    assert payload["deleted_counts"]["alert_audit_events"] == 1
    assert payload["deleted_files_count"] >= 2

    dup = client.post(
        "/api/v1/system/reset",
        json={
            "confirmation_phrase": "RESET AEGISNET",
            "idempotency_key": "reset-key-1",
        },
        headers={
            "X-Aegis-Operator-Id": "soc_admin",
            "X-Aegis-Operator-Token": "secret-reset-token",
        },
    )
    assert dup.status_code == 409
    assert dup.json()["error"] == "DUPLICATE_RESET_REQUEST"

    assert list(Path(settings.raw_data_dir).iterdir()) == []
    assert list(Path(settings.processed_data_dir).iterdir()) == []
    assert (Path(settings.experiments_dir) / "m462_cic_webattacks_src").is_dir()
    assert any((Path(settings.experiments_dir) / "m462_cic_webattacks_src").iterdir())

    backup_file = Path(settings.backups_dir) / payload["backup_filename"]
    assert backup_file.exists()
    with sqlite3.connect(str(backup_file)) as bconn:
        assert bconn.execute("SELECT COUNT(*) FROM alerts").fetchone()[0] == 1
        assert bconn.execute("SELECT COUNT(*) FROM alert_audit_events").fetchone()[0] == 1

    with SessionLocal() as db:
        assert db.query(TrafficDataset).count() == 0
        assert db.query(Alert).count() == 0
        assert db.query(AlertAuditEvent).count() == 0
        assert db.query(SystemResetAudit).count() == 1
        triggers = {
            r[0]
            for r in db.execute(text("SELECT name FROM sqlite_master WHERE type='trigger'")).fetchall()
        }
        assert "trg_alerts_no_delete" in triggers
        assert "trg_alert_audit_events_no_delete" in triggers
        assert "trg_system_reset_audits_no_delete" in triggers

    model_status = client.get("/api/v1/models/status")
    assert model_status.status_code == 200
    assert model_status.json()["status"] == "loaded"
    assert model_status.json()["experiment_id"] == "m462_cic_webattacks_src"

    new_csv = _write_cic_csv(tmp_path / "post_reset_upload.csv")
    with new_csv.open("rb") as fh:
        up = client.post(
            "/api/v1/traffic/upload",
            params={"dataset_profile": "cic_ids2017_traffic_labelling"},
            files={"file": ("post_reset_upload.csv", fh, "text/csv")},
        )
    assert up.status_code == 201
    new_ds_id = up.json()["id"]

    prep_resp = client.post(
        f"/api/v1/traffic/datasets/{new_ds_id}/preprocess",
        json={"dataset_profile": "cic_ids2017_traffic_labelling"},
    )
    assert prep_resp.status_code == 202

    graph_resp = client.post(
        f"/api/v1/traffic/datasets/{new_ds_id}/build-graph",
        json={"window_strategy": "full"},
    )
    assert graph_resp.status_code == 201
    new_graph_id = graph_resp.json()["id"]

    det_resp = client.post(
        "/api/v1/detection/runs",
        json={"dataset_id": new_ds_id, "graph_id": new_graph_id},
    )
    assert det_resp.status_code == 200
    assert det_resp.json()["status"] == "completed"
    assert det_resp.json()["summary"]["total_flows"] > 0

def test_reset_rolls_back_on_staging_failure(
    isolated_reset_env: tuple[TestClient, sessionmaker[Session], Settings],
) -> None:
    client, SessionLocal, settings = isolated_reset_env
    with SessionLocal() as db:
        _seed_operational_records(db, settings)

    with patch.object(Path, "rename", side_effect=OSError("Staging failure")):
        resp = client.post(
            "/api/v1/system/reset",
            json={"confirmation_phrase": "RESET AEGISNET"},
            headers={
                "X-Aegis-Operator-Id": "soc_admin",
                "X-Aegis-Operator-Token": "secret-reset-token",
            },
        )
    assert resp.status_code == 500
    assert resp.json()["error"] == "RESET_FILESYSTEM_STAGING_FAILED"
    with SessionLocal() as db:
        assert db.query(TrafficDataset).count() == 1
        assert db.query(Alert).count() == 1
        assert db.query(SystemResetAudit).count() == 0

def test_reset_reports_partial_cleanup_pending_on_post_commit_error(
    isolated_reset_env: tuple[TestClient, sessionmaker[Session], Settings],
) -> None:
    client, SessionLocal, settings = isolated_reset_env
    with SessionLocal() as db:
        _seed_operational_records(db, settings)

    with patch("app.services.system_service.shutil.rmtree", side_effect=OSError("Locked dir")), patch.object(
        Path, "unlink", side_effect=OSError("Locked file")
    ):
        resp = client.post(
            "/api/v1/system/reset",
            json={"confirmation_phrase": "RESET AEGISNET"},
            headers={
                "X-Aegis-Operator-Id": "soc_admin",
                "X-Aegis-Operator-Token": "secret-reset-token",
            },
        )

    assert resp.status_code == 200
    payload = resp.json()
    assert payload["status"] == "partial_cleanup_pending"
    assert payload["cleanup_pending"] is True
    assert payload["pending_cleanup_count"] >= 1
    assert payload["recovery_manifest_filename"] is not None
    manifest_path = Path(settings.backups_dir) / payload["recovery_manifest_filename"]
    assert manifest_path.exists()
    manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert len(manifest_data["pending_items"]) == payload["pending_cleanup_count"]
