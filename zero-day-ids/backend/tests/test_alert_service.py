
from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.exc import IntegrityError, OperationalError
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings
from app.core.exceptions import AppException
from app.database.base import Base
from app.database.session import enable_sqlite_foreign_keys
from app.database.session import engine as session_engine
from app.ml.baseline_pipeline import BaselineTrainingConfig, run_baseline_training
from app.ml.forgetting_evaluator import RegressionGateConfig
from app.models.adaptation import AdaptationProposal
from app.models.alert import Alert, AlertAuditEvent, DetectionRunProvenance
from app.models.detection import DetectionRun
from app.models.traffic import PreprocessingRun, TrafficDataset, TrafficGraph
from app.schemas.alert import AlertTriageUpdateRequest
from app.schemas.detection import RunDetectionRequest
from app.schemas.models import (
    AdaptationApprovalRequest,
    AdaptationProposalCreateRequest,
    LineageBootstrapRequest,
)
from app.services.adaptation_service import AdaptationService
from app.services.alert_service import (
    PRIORITY_BASIS,
    SYSTEM_ACTOR_ID,
    AlertService,
    validate_triage_state_transition,
)
from app.services.detection_service import (
    PREDICTIONS_ARROW_SCHEMA,
    PREDICTIONS_FILENAME,
    SUMMARY_FILENAME,
    DetectionService,
    recover_interrupted_detections,
)
from app.services.graph_builder import build_dataset_graph
from app.services.model_lifecycle_service import ModelLifecycleManager
from app.services.preprocessing_service import canonicalize_dataset_to_parquet

_ALICE_ID = "alice"
_ALICE_TOK = "alice-api-token-123456"
_BOB_ID = "bob"
_BOB_TOK = "bob-api-token-78901234"
_CREDS_JSON = json.dumps({_ALICE_ID: _ALICE_TOK, _BOB_ID: _BOB_TOK})

def _write_csv(path: Path, specs: list[tuple[str, int, int]]) -> bytes:
    header = (
        "src_ip,dst_ip,src_port,dst_port,protocol,timestamp,flow_end_ts,"
        "flow_duration_sec,fwd_packets,bwd_packets,fwd_bytes,bwd_bytes,label\n"
    )
    rows: list[str] = [header]
    idx = 0
    for label, count, ts_offset in specs:
        for k in range(count):
            if label == "BENIGN":
                src, dst, dport, proto = f"192.168.1.{(k % 3) + 1}", f"172.16.0.{(k % 3) + 1}", 80, "TCP"
                dur, fpkt, bpkt, fbyt, bbyt = 0.40 + k * 0.01, 4, 4, 400 + k * 5, 420 + k * 5
            elif label == "Web Attack - Brute Force":
                src, dst, dport, proto = f"192.168.50.{(k % 3) + 1}", f"172.16.5.{(k % 3) + 1}", 443, "TCP"
                dur, fpkt, bpkt, fbyt, bbyt = 2.50 + k * 0.02, 14, 12, 3200 + k * 10, 2600 + k * 10
            elif label == "PortScan":
                src, dst, dport, proto = f"10.20.0.{(k % 2) + 1}", "10.20.99.10", 22, "TCP"
                dur, fpkt, bpkt, fbyt, bbyt = 0.02, 20, 1, 1400, 60
            else:
                src, dst, dport, proto = f"198.51.100.{10 + k}", "203.0.113.99", 9999, "ICMP"
                dur, fpkt, bpkt, fbyt, bbyt = 120.0 + k, 900, 0, 1_500_000, 0
            ts_start = 1_500_000_000 + ts_offset + k
            ts_end = ts_start + dur
            rows.append(
                f"{src},{dst},{40000 + idx},{dport},{proto},{ts_start},{ts_end:.4f},"
                f"{dur:.4f},{fpkt},{bpkt},{fbyt},{bbyt},{label}\n"
            )
            idx += 1
    raw_bytes = "".join(rows).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw_bytes)
    return raw_bytes

def _build_env(root: Path, *, exp_id: str = "exp_alert") -> dict[str, Any]:
    raw_dir = root / "raw"
    processed_dir = root / "processed"
    experiments_dir = root / "experiments"
    checkpoints_dir = root / "checkpoints"
    versions_dir = root / "versions"
    for d in (raw_dir, processed_dir, experiments_dir, checkpoints_dir, versions_dir):
        d.mkdir(parents=True, exist_ok=True)

    train_csv = root / "train.csv"
    _write_csv(
        train_csv,
        [("BENIGN", 18, 0), ("Web Attack - Brute Force", 18, 120), ("PortScan", 12, 300)],
    )
    run_baseline_training(
        BaselineTrainingConfig(
            csv_path=train_csv,
            dataset_profile="canonical_csv",
            label_column="label",
            experiment_name="alert_test_exp",
            experiment_id=exp_id,
            normal_labels=("BENIGN",),
            withheld_classes=("PortScan",),
            zero_day_protocol="strict_unseen",
            max_window_flows=20_000,
            min_window_flows=10,
            target_min_window_flows=10,
            min_distinct_classes=2,
            required_classes=("BENIGN", "Web Attack - Brute Force"),
            seed=42,
            split_seed=42,
            episode_seeds=(42,),
            epochs=2,
            max_negatives=128,
            k_shots=(1,),
            experiments_dir=experiments_dir,
            checkpoints_dir=checkpoints_dir,
        )
    )

    db_path = root / "alerts_test.db"
    engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
    sf = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)

    settings = Settings(
        raw_data_dir=str(raw_dir),
        processed_data_dir=str(processed_dir),
        experiments_dir=str(experiments_dir),
        checkpoints_dir=str(checkpoints_dir),
        model_versions_dir=str(versions_dir),
        database_url=f"sqlite:///{db_path}",
        environment="production",
        operator_credentials_json=_CREDS_JSON,
    )
    lifecycle = ModelLifecycleManager()
    lifecycle.load_model(experiment_id=exp_id, lineage_id=None, settings=settings, verify_checksums=True)
    return {
        "engine": engine,
        "session_factory": sf,
        "settings": settings,
        "lifecycle": lifecycle,
        "db_path": db_path,
    }

def _ingest_and_graph(
    *,
    db: Session,
    settings: Settings,
    filename: str,
    raw_bytes: bytes,
) -> TrafficDataset:
    raw_path = Path(settings.raw_data_dir) / filename
    raw_path.write_bytes(raw_bytes)
    import hashlib

    ds = TrafficDataset(
        filename=filename,
        stored_path=filename,
        file_hash=hashlib.sha256(raw_bytes).hexdigest(),
        file_type="csv",
        file_size_bytes=len(raw_bytes),
        status="uploaded",
    )
    db.add(ds)
    db.commit()
    db.refresh(ds)
    canonicalize_dataset_to_parquet(ds, settings, db)
    ds.status = "preprocessed"
    db.commit()
    build_dataset_graph(dataset_id=ds.id, settings=settings, db=db)
    return ds

def test_atomic_stage_a_and_b_detection_persists_provenance_alerts_and_audit_without_label_leakage(
    tmp_path: Path,
) -> None:
    env = _build_env(tmp_path / "atomic")
    settings: Settings = env["settings"]
    sf = env["session_factory"]
    lifecycle: ModelLifecycleManager = env["lifecycle"]
    det_svc = DetectionService(session_factory=sf)

    try:
        with sf() as db:
            q_bytes = _write_csv(
                tmp_path / "q.csv",
                [("BENIGN", 6, 1000), ("Web Attack - Brute Force", 5, 1100), ("PortScan", 4, 1200)],
            )
            q_ds = _ingest_and_graph(db=db, settings=settings, filename="q.csv", raw_bytes=q_bytes)
            prep = db.query(PreprocessingRun).filter(PreprocessingRun.dataset_id == q_ds.id).first()
            assert prep is not None and prep.artifact_dir is not None
            labels_path = Path(settings.processed_data_dir) / prep.artifact_dir / "labels.parquet"
            if labels_path.exists():
                labels_path.unlink()

            res_a = det_svc.run_detection(
                request=RunDetectionRequest(dataset_id=q_ds.id, prediction_limit=100),
                settings=settings,
                db=db,
                lifecycle_manager=lifecycle,
            )
            assert res_a.status == "completed"
            assert res_a.summary is not None

            prov = (
                db.query(DetectionRunProvenance)
                .filter(DetectionRunProvenance.detection_run_id == res_a.run_id)
                .first()
            )
            assert prov is not None
            assert prov.dataset_id == q_ds.id
            assert prov.graph_id == res_a.graph_id
            assert prov.preprocessing_run_id == res_a.preprocessing_run_id
            assert prov.inference_mode == "stage_a"
            assert prov.bundle_provenance_sha256 is not None and len(prov.bundle_provenance_sha256) == 64
            assert len(prov.predictions_sha256) == 64
            assert len(prov.summary_sha256) == 64
            assert prov.alerts_suppressed_count == 0

            alerts = (
                db.query(Alert)
                .filter(Alert.detection_run_id == res_a.run_id)
                .order_by(Alert.flow_id.asc())
                .all()
            )
            expected_flagged = int(res_a.summary.known_attack_count + res_a.summary.unknown_count)
            assert expected_flagged >= 2
            assert len(alerts) == expected_flagged
            assert prov.alerts_generated_count == len(alerts)
            assert all(a.predicted_category != "NORMAL" for a in alerts)

            known_alerts = [a for a in alerts if a.predicted_category == "KNOWN_ATTACK"]
            unknown_alerts = [a for a in alerts if a.predicted_category == "UNKNOWN"]
            assert len(known_alerts) >= 1
            assert len(unknown_alerts) >= 1

            for ka in known_alerts:
                assert ka.alert_type == "KNOWN_ATTACK"
                assert ka.is_model_confirmed_attack is True
                assert ka.predicted_class == "Web Attack - Brute Force"
                assert ka.triage_priority in {"MEDIUM", "HIGH", "CRITICAL"}
                assert ka.priority_basis == PRIORITY_BASIS
                assert "not real-world attack impact" in ka.priority_rationale
                assert ka.status == "NEW"
                assert ka.analyst_verdict == "UNREVIEWED"

            for ua in unknown_alerts:
                assert ua.alert_type == "ZERO_DAY_CANDIDATE"
                assert ua.is_model_confirmed_attack is False
                assert ua.predicted_class is None
                assert ua.triage_priority in {"LOW", "MEDIUM", "HIGH"}
                assert ua.priority_basis == PRIORITY_BASIS
                assert "not automatically treated as a confirmed attack" in ua.priority_rationale
                assert ua.bundle_provenance_sha256 == prov.bundle_provenance_sha256

            for alert_row in alerts:
                events = (
                    db.query(AlertAuditEvent)
                    .filter(AlertAuditEvent.alert_id == alert_row.id)
                    .all()
                )
                assert len(events) == 1
                assert events[0].event_type == "CREATED"
                assert events[0].actor_id == SYSTEM_ACTOR_ID
                assert events[0].new_status == "NEW"
                assert events[0].new_verdict == "UNREVIEWED"

            adapt_bytes = _write_csv(
                tmp_path / "adapt.csv",
                [("BENIGN", 10, 2000), ("Web Attack - Brute Force", 10, 2100), ("PortScan", 12, 2200)],
            )
            adapt_ds = _ingest_and_graph(db=db, settings=settings, filename="adapt.csv", raw_bytes=adapt_bytes)
            adapt_prep = db.query(PreprocessingRun).filter(PreprocessingRun.dataset_id == adapt_ds.id).first()
            assert adapt_prep is not None and adapt_prep.artifact_dir is not None
            lbl_df = pq.read_table(Path(settings.processed_data_dir) / adapt_prep.artifact_dir / "labels.parquet").to_pandas()
            by_cls: dict[str, list[int]] = {}
            for row in lbl_df.to_dict(orient="records"):
                by_cls.setdefault(str(row["label"]), []).append(int(row["flow_id"]))

            adapt_svc = AdaptationService()
            adapt_svc.initialize_lineage(
                db=db,
                request=LineageBootstrapRequest(lineage_id="lin_al", experiment_id="exp_alert"),
                operator_id=_ALICE_ID,
                operator_token=_ALICE_TOK,
                settings=settings,
                lifecycle_manager=lifecycle,
            )
            prop = adapt_svc.propose_adaptation(
                db=db,
                request=AdaptationProposalCreateRequest(
                    lineage_id="lin_al",
                    new_class_name="PortScan",
                    support_dataset_id=adapt_ds.id,
                    support_flow_ids=by_cls["PortScan"][:6],
                    evaluation_dataset_id=adapt_ds.id,
                    evaluation_flow_ids=by_cls["BENIGN"][:5] + by_cls["Web Attack - Brute Force"][:5] + by_cls["PortScan"][6:12],
                    reason="Promote PortScan",
                ),
                operator_id=_ALICE_ID,
                operator_token=_ALICE_TOK,
                settings=settings,
                lifecycle_manager=lifecycle,
            )
            assert prop.regression_passed is True
            adapt_svc.approve_adaptation(
                db=db,
                proposal_uuid=prop.proposal_uuid,
                request=AdaptationApprovalRequest(reason="Approve Stage B", activate=True),
                operator_id=_BOB_ID,
                operator_token=_BOB_TOK,
                settings=settings,
                lifecycle_manager=lifecycle,
            )

            res_b = det_svc.run_detection(
                request=RunDetectionRequest(dataset_id=q_ds.id, prediction_limit=100),
                settings=settings,
                db=db,
                lifecycle_manager=lifecycle,
            )
            alerts_b = (
                db.query(Alert)
                .filter(Alert.detection_run_id == res_b.run_id)
                .all()
            )
            novel_alerts = [a for a in alerts_b if a.predicted_category == "NOVEL_ATTACK"]
            assert len(novel_alerts) >= 1
            for na in novel_alerts:
                assert na.alert_type == "NOVEL_ATTACK"
                assert na.predicted_class == "PortScan"
                assert na.is_model_confirmed_attack is True
                assert na.triage_priority in {"HIGH", "CRITICAL"}
                assert na.inference_mode == "stage_b"
                assert na.model_version_id == "v0002"

            lifecycle.unload_model()
            prov_a_end = db.query(DetectionRunProvenance).filter_by(detection_run_id=res_a.run_id).first()
            prov_b_end = db.query(DetectionRunProvenance).filter_by(detection_run_id=res_b.run_id).first()
            assert prov_a_end is not None and prov_b_end is not None
            assert prov_a_end.bundle_provenance_sha256 != prov_b_end.bundle_provenance_sha256
            assert db.query(Alert).filter_by(detection_run_id=res_a.run_id).count() == len(alerts)
            assert db.query(Alert).filter_by(detection_run_id=res_b.run_id).count() == len(alerts_b)

            assert db.query(AdaptationProposal).filter_by(proposal_uuid=prop.proposal_uuid).count() == 1
            assert RegressionGateConfig().min_new_class_recall > 0.0
    finally:
        env["engine"].dispose()

def test_per_run_alert_cap_priority_ranking_and_unknown_min_deficit(tmp_path: Path) -> None:
    env = _build_env(tmp_path / "cap")
    settings: Settings = env["settings"]
    sf = env["session_factory"]
    lifecycle: ModelLifecycleManager = env["lifecycle"]
    det_svc = DetectionService(session_factory=sf)

    try:
        with sf() as db:
            q_bytes = _write_csv(
                tmp_path / "cap_q.csv",
                [("BENIGN", 4, 3000), ("Web Attack - Brute Force", 8, 3100), ("ZeroDayX", 5, 3200)],
            )
            q_ds = _ingest_and_graph(db=db, settings=settings, filename="cap_q.csv", raw_bytes=q_bytes)

            capped_settings = settings.model_copy(update={"max_alerts_per_detection_run": 3})
            res = det_svc.run_detection(
                request=RunDetectionRequest(dataset_id=q_ds.id, prediction_limit=100),
                settings=capped_settings,
                db=db,
                lifecycle_manager=lifecycle,
            )
            prov = db.query(DetectionRunProvenance).filter_by(detection_run_id=res.run_id).first()
            alerts = db.query(Alert).filter_by(detection_run_id=res.run_id).all()
            assert prov is not None
            assert len(alerts) == 3
            assert prov.alerts_generated_count == 3
            assert res.summary is not None
            expected_total_flagged = int(res.summary.known_attack_count + res.summary.unknown_count)
            assert prov.alerts_suppressed_count == max(0, expected_total_flagged - 3)
            assert int(res.summary.known_attack_count) >= 3
            assert all(a.predicted_category == "KNOWN_ATTACK" for a in alerts)

            strict_unknown_settings = settings.model_copy(update={"unknown_alert_min_deficit": 1.99})
            res2 = det_svc.run_detection(
                request=RunDetectionRequest(dataset_id=q_ds.id, prediction_limit=100),
                settings=strict_unknown_settings,
                db=db,
                lifecycle_manager=lifecycle,
            )
            alerts2 = db.query(Alert).filter_by(detection_run_id=res2.run_id).all()
            prov2 = db.query(DetectionRunProvenance).filter_by(detection_run_id=res2.run_id).first()
            assert prov2 is not None
            assert all(a.predicted_category != "UNKNOWN" for a in alerts2)
            assert prov2.alerts_suppressed_count >= int(res2.summary.unknown_count)
    finally:
        env["engine"].dispose()

def test_sqlite_fk_restrict_immutability_triggers_and_check_constraints(tmp_path: Path) -> None:
    env = _build_env(tmp_path / "db_lock")
    engine = env["engine"]
    settings: Settings = env["settings"]
    sf = env["session_factory"]
    lifecycle: ModelLifecycleManager = env["lifecycle"]
    det_svc = DetectionService(session_factory=sf)

    try:
        assert enable_sqlite_foreign_keys(engine) is True
        with sf() as db:
            pragma_val = db.execute(text("PRAGMA foreign_keys")).scalar()
            assert pragma_val == 1

            q_ds = _ingest_and_graph(
                db=db,
                settings=settings,
                filename="lock_q.csv",
                raw_bytes=_write_csv(
                    tmp_path / "lock_q.csv",
                    [("BENIGN", 4, 4000), ("Web Attack - Brute Force", 4, 4050), ("ZeroDayX", 4, 4100)],
                ),
            )
            res = det_svc.run_detection(
                request=RunDetectionRequest(dataset_id=q_ds.id),
                settings=settings,
                db=db,
                lifecycle_manager=lifecycle,
            )
            alert_row = db.query(Alert).filter_by(detection_run_id=res.run_id).first()
            prov_row = db.query(DetectionRunProvenance).filter_by(detection_run_id=res.run_id).first()
            audit_row = db.query(AlertAuditEvent).filter_by(alert_id=alert_row.id).first()
            assert alert_row is not None and prov_row is not None and audit_row is not None
            alert_id = int(alert_row.id)
            audit_id = int(audit_row.id)
            prov_id = int(prov_row.id)
            run_id = int(res.run_id)
            ds_id = int(q_ds.id)
            graph_id = int(res.graph_id)

            for sql_stmt, params, msg_pattern in (
                ("DELETE FROM alert_audit_events WHERE id = :id", {"id": audit_id}, "cannot be deleted"),
                ("DELETE FROM alerts WHERE id = :id", {"id": alert_id}, "cannot be deleted"),
                ("DELETE FROM detection_run_provenances WHERE id = :id", {"id": prov_id}, "cannot be deleted"),
                ("DELETE FROM detection_runs WHERE id = :id", {"id": run_id}, "FOREIGN KEY constraint failed"),
                ("DELETE FROM traffic_graphs WHERE id = :id", {"id": graph_id}, "FOREIGN KEY constraint failed"),
                ("DELETE FROM traffic_datasets WHERE id = :id", {"id": ds_id}, "FOREIGN KEY constraint failed"),
            ):
                with pytest.raises(IntegrityError, match=msg_pattern):
                    db.execute(text(sql_stmt), params)
                db.rollback()

            with pytest.raises(IntegrityError, match="append-only and immutable"):
                db.execute(
                    text("UPDATE alert_audit_events SET note = 'tampered' WHERE id = :id"),
                    {"id": audit_id},
                )
            db.rollback()

            with pytest.raises(IntegrityError, match="immutable once persisted"):
                db.execute(
                    text("UPDATE detection_run_provenances SET predictions_sha256 = :h WHERE id = :id"),
                    {"h": "0" * 64, "id": prov_id},
                )
            db.rollback()

            for col, val in (
                ("predicted_category", "'NOVEL_ATTACK'"),
                ("predicted_class", "'InjectedClass'"),
                ("is_model_confirmed_attack", "0" if alert_row.is_model_confirmed_attack else "1"),
                ("max_similarity", "0.999"),
                ("triage_priority", "'LOW'" if alert_row.triage_priority != "LOW" else "'CRITICAL'"),
                ("src_ip", "'1.2.3.4'"),
                ("bundle_provenance_sha256", f"'{ 'f' * 64 }'"),
            ):
                with pytest.raises(IntegrityError, match="Immutable model prediction"):
                    db.execute(text(f"UPDATE alerts SET {col} = {val} WHERE id = :id"), {"id": alert_id})
                db.rollback()

            db.execute(
                text("UPDATE alerts SET status = 'ACKNOWLEDGED', analyst_notes = 'Valid update' WHERE id = :id"),
                {"id": alert_id},
            )
            db.commit()

            for bad_update in (
                "UPDATE alerts SET status = 'FALSE_POSITIVE', analyst_verdict = 'UNREVIEWED' WHERE id = :id",
                "UPDATE alerts SET status = 'RESOLVED', analyst_verdict = 'UNREVIEWED' WHERE id = :id",
                "UPDATE alerts SET status = 'ACKNOWLEDGED', confirmed_attack_label = 'PortScan', analyst_verdict = 'INCONCLUSIVE' WHERE id = :id",
                "UPDATE alerts SET status = 'FALSE_POSITIVE', analyst_verdict = 'BENIGN_FALSE_POSITIVE', confirmed_attack_label = 'PortScan' WHERE id = :id",
            ):
                with pytest.raises(IntegrityError):
                    db.execute(text(bad_update), {"id": alert_id})
                db.rollback()

            for orm_obj in (audit_row, alert_row, prov_row):
                with pytest.raises(ValueError, match="cannot be deleted"):
                    db.delete(orm_obj)
                    db.flush()
                db.rollback()

            dup = Alert(
                alert_uid="00000000-0000-4000-8000-000000000001",
                detection_run_id=alert_row.detection_run_id,
                dataset_id=alert_row.dataset_id,
                graph_id=alert_row.graph_id,
                preprocessing_run_id=alert_row.preprocessing_run_id,
                flow_id=alert_row.flow_id,
                edge_id=99999,
                dedup_fingerprint="a" * 64,
                src_ip=alert_row.src_ip,
                dst_ip=alert_row.dst_ip,
                src_port=alert_row.src_port,
                dst_port=alert_row.dst_port,
                protocol=alert_row.protocol,
                alert_type=alert_row.alert_type,
                predicted_category=alert_row.predicted_category,
                predicted_class=alert_row.predicted_class,
                is_model_confirmed_attack=alert_row.is_model_confirmed_attack,
                max_similarity=alert_row.max_similarity,
                threshold=alert_row.threshold,
                score_margin=alert_row.score_margin,
                triage_priority=alert_row.triage_priority,
                priority_basis=PRIORITY_BASIS,
                priority_rationale="dup test",
                experiment_id=alert_row.experiment_id,
                inference_mode=alert_row.inference_mode,
                status="NEW",
                analyst_verdict="UNREVIEWED",
            )
            db.add(dup)
            with pytest.raises(IntegrityError):
                db.flush()
            db.rollback()
    finally:
        env["engine"].dispose()

def test_corrupt_or_missing_parquet_artifacts_fail_closed(tmp_path: Path) -> None:
    env = _build_env(tmp_path / "corrupt")
    settings: Settings = env["settings"]
    sf = env["session_factory"]
    lifecycle: ModelLifecycleManager = env["lifecycle"]
    det_svc = DetectionService(session_factory=sf)
    alert_svc = AlertService()

    try:
        with sf() as db:
            q_ds = _ingest_and_graph(
                db=db,
                settings=settings,
                filename="c_q.csv",
                raw_bytes=_write_csv(
                    tmp_path / "c_q.csv",
                    [("BENIGN", 4, 5000), ("Web Attack - Brute Force", 4, 5050), ("ZeroDayX", 4, 5100)],
                ),
            )
            res = det_svc.run_detection(
                request=RunDetectionRequest(dataset_id=q_ds.id),
                settings=settings,
                db=db,
                lifecycle_manager=lifecycle,
            )
            run_row = db.query(DetectionRun).filter_by(id=res.run_id).one()
            assert run_row.artifact_dir is not None
            det_dir = Path(settings.processed_data_dir) / run_row.artifact_dir
            pq_path = det_dir / PREDICTIONS_FILENAME
            orig_pq_bytes = pq_path.read_bytes()
            orig_table = pq.read_table(pq_path)
            orig_dict = orig_table.to_pydict()

            def _assert_backfill_fails(mutated_table: pa.Table, expected_code: str = "DETECTION_ARTIFACT_CORRUPT") -> None:
                pq.write_table(mutated_table, pq_path)
                with pytest.raises(AppException) as exc_info:
                    alert_svc.reconcile_detection_run_alerts(run_id=res.run_id, db=db, settings=settings)
                assert exc_info.value.error_code == expected_code
                pq_path.write_bytes(orig_pq_bytes)

            tampered_dict = {k: list(v) for k, v in orig_dict.items()}
            tampered_dict["max_similarity"][0] = float(tampered_dict["max_similarity"][0]) + 0.0001
            _assert_backfill_fails(pa.Table.from_pydict(tampered_dict, schema=PREDICTIONS_ARROW_SCHEMA))

            clone_dir_rel = f"dataset_{q_ds.id}/detections/detection_999"
            clone_dir = Path(settings.processed_data_dir) / clone_dir_rel
            clone_dir.mkdir(parents=True, exist_ok=True)
            (clone_dir / SUMMARY_FILENAME).write_text(
                (det_dir / SUMMARY_FILENAME).read_text(encoding="utf-8").replace(f'"run_id": {res.run_id}', '"run_id": 999'),
                encoding="utf-8",
            )
            pq.write_table(orig_table, clone_dir / PREDICTIONS_FILENAME)

            clone_run = DetectionRun(
                id=999,
                dataset_id=run_row.dataset_id,
                graph_id=run_row.graph_id,
                preprocessing_run_id=run_row.preprocessing_run_id,
                run_number=99,
                experiment_id=run_row.experiment_id,
                experiment_name=run_row.experiment_name,
                lineage_id=run_row.lineage_id,
                model_version_id=run_row.model_version_id,
                inference_mode=run_row.inference_mode,
                zero_day_protocol=run_row.zero_day_protocol,
                threshold=run_row.threshold,
                status="completed",
                total_flows=run_row.total_flows,
                normal_count=run_row.normal_count,
                known_attack_count=run_row.known_attack_count,
                unknown_count=run_row.unknown_count,
                novel_attack_count=run_row.novel_attack_count,
                class_counts_json=run_row.class_counts_json,
                artifact_dir=clone_dir_rel,
            )
            db.add(clone_run)
            db.commit()

            def _assert_clone_corrupt(cols: dict[str, list[Any]], schema: pa.Schema = PREDICTIONS_ARROW_SCHEMA) -> None:
                pq.write_table(pa.Table.from_pydict(cols, schema=schema), clone_dir / PREDICTIONS_FILENAME)
                with pytest.raises(AppException) as exc_info:
                    alert_svc.reconcile_detection_run_alerts(run_id=999, db=db, settings=settings)
                assert exc_info.value.error_code == "DETECTION_ARTIFACT_CORRUPT"
                assert db.query(Alert).filter_by(detection_run_id=999).count() == 0
                assert db.query(DetectionRunProvenance).filter_by(detection_run_id=999).count() == 0

            bad_port = {k: list(v) for k, v in orig_dict.items()}
            bad_port["src_port"][0] = None
            _assert_clone_corrupt(bad_port)

            huge_port = {k: list(v) for k, v in orig_dict.items()}
            huge_port["dst_port"][0] = 70000
            _assert_clone_corrupt(huge_port)

            unk_idx = orig_dict["category"].index("UNKNOWN")
            unk_cls = {k: list(v) for k, v in orig_dict.items()}
            unk_cls["predicted_class"][unk_idx] = "PortScan"
            _assert_clone_corrupt(unk_cls)

            norm_idx = orig_dict["category"].index("NORMAL")
            bad_thresh = {k: list(v) for k, v in orig_dict.items()}
            bad_thresh["max_similarity"][norm_idx] = float(bad_thresh["threshold"][norm_idx]) - 0.1
            _assert_clone_corrupt(bad_thresh)

            wrong_schema = orig_table.drop(["threshold"])
            pq.write_table(wrong_schema, clone_dir / PREDICTIONS_FILENAME)
            with pytest.raises(AppException) as sch_exc:
                alert_svc.reconcile_detection_run_alerts(run_id=999, db=db, settings=settings)
            assert sch_exc.value.error_code == "DETECTION_ARTIFACT_CORRUPT"

            (clone_dir / PREDICTIONS_FILENAME).unlink()
            with pytest.raises(AppException) as miss_exc:
                alert_svc.reconcile_detection_run_alerts(run_id=999, db=db, settings=settings)
            assert miss_exc.value.error_code == "DETECTION_ARTIFACT_MISSING"
    finally:
        env["engine"].dispose()

def test_idempotent_legacy_backfill_partial_reconcile_and_pre_m44_db_upgrade(tmp_path: Path) -> None:
    raw_dir = tmp_path / "upg" / "raw"
    proc_dir = tmp_path / "upg" / "processed"
    exp_dir = tmp_path / "upg" / "experiments"
    ckpt_dir = tmp_path / "upg" / "checkpoints"
    for d in (raw_dir, proc_dir, exp_dir, ckpt_dir):
        d.mkdir(parents=True, exist_ok=True)

    train_csv = tmp_path / "upg" / "train.csv"
    _write_csv(train_csv, [("BENIGN", 16, 0), ("Web Attack - Brute Force", 16, 100), ("PortScan", 10, 200)])
    run_baseline_training(
        BaselineTrainingConfig(
            csv_path=train_csv,
            dataset_profile="canonical_csv",
            label_column="label",
            experiment_name="upg_exp",
            experiment_id="exp_upg",
            normal_labels=("BENIGN",),
            withheld_classes=("PortScan",),
            zero_day_protocol="strict_unseen",
            max_window_flows=20_000,
            min_window_flows=10,
            target_min_window_flows=10,
            min_distinct_classes=2,
            required_classes=("BENIGN", "Web Attack - Brute Force"),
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

    legacy_db = tmp_path / "upg" / "legacy.db"
    pre_engine = create_engine(f"sqlite:///{legacy_db}", connect_args={"check_same_thread": False})
    for tbl in (
        TrafficDataset.__table__,
        PreprocessingRun.__table__,
        TrafficGraph.__table__,
        DetectionRun.__table__,
    ):
        tbl.create(bind=pre_engine)
    pre_engine.dispose()

    engine = create_engine(f"sqlite:///{legacy_db}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    sf = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    settings = Settings(
        raw_data_dir=str(raw_dir),
        processed_data_dir=str(proc_dir),
        experiments_dir=str(exp_dir),
        checkpoints_dir=str(ckpt_dir),
        database_url=f"sqlite:///{legacy_db}",
    )
    lifecycle = ModelLifecycleManager()
    lifecycle.load_model(experiment_id="exp_upg", lineage_id=None, settings=settings, verify_checksums=True)
    alert_svc = AlertService()

    try:
        with sf() as db:
            assert db.execute(text("PRAGMA foreign_keys")).scalar() == 1
            q_ds = _ingest_and_graph(
                db=db,
                settings=settings,
                filename="upg_q.csv",
                raw_bytes=_write_csv(
                    tmp_path / "upg_q.csv",
                    [("BENIGN", 4, 6000), ("Web Attack - Brute Force", 4, 6050), ("ZeroDayX", 4, 6100)],
                ),
            )
            res = DetectionService(session_factory=sf).run_detection(
                request=RunDetectionRequest(dataset_id=q_ds.id),
                settings=settings,
                db=db,
                lifecycle_manager=lifecycle,
            )

            src_run = db.query(DetectionRun).filter_by(id=res.run_id).one()
            assert src_run.artifact_dir is not None
            leg_dir_rel = f"dataset_{q_ds.id}/detections/detection_55"
            leg_dir = proc_dir / leg_dir_rel
            leg_dir.mkdir(parents=True, exist_ok=True)
            (leg_dir / PREDICTIONS_FILENAME).write_bytes((proc_dir / src_run.artifact_dir / PREDICTIONS_FILENAME).read_bytes())
            (leg_dir / SUMMARY_FILENAME).write_text(
                (proc_dir / src_run.artifact_dir / SUMMARY_FILENAME).read_text(encoding="utf-8").replace(f'"run_id": {res.run_id}', '"run_id": 55'),
                encoding="utf-8",
            )
            legacy_run = DetectionRun(
                id=55,
                dataset_id=src_run.dataset_id,
                graph_id=src_run.graph_id,
                preprocessing_run_id=src_run.preprocessing_run_id,
                run_number=55,
                experiment_id=src_run.experiment_id,
                experiment_name=src_run.experiment_name,
                lineage_id=src_run.lineage_id,
                model_version_id=src_run.model_version_id,
                inference_mode=src_run.inference_mode,
                zero_day_protocol=src_run.zero_day_protocol,
                threshold=src_run.threshold,
                status="completed",
                total_flows=src_run.total_flows,
                normal_count=src_run.normal_count,
                known_attack_count=src_run.known_attack_count,
                unknown_count=src_run.unknown_count,
                novel_attack_count=src_run.novel_attack_count,
                class_counts_json=src_run.class_counts_json,
                artifact_dir=leg_dir_rel,
            )
            db.add(legacy_run)
            db.commit()

            src_alerts = db.query(Alert).filter_by(detection_run_id=res.run_id).order_by(Alert.flow_id.asc()).all()
            assert len(src_alerts) >= 2
            keep_src = src_alerts[0]
            pre_existing = Alert(
                alert_uid="11111111-1111-4111-8111-111111111111",
                detection_run_id=55,
                dataset_id=keep_src.dataset_id,
                graph_id=keep_src.graph_id,
                preprocessing_run_id=keep_src.preprocessing_run_id,
                flow_id=keep_src.flow_id,
                edge_id=keep_src.edge_id,
                dedup_fingerprint=keep_src.dedup_fingerprint,
                src_ip=keep_src.src_ip,
                dst_ip=keep_src.dst_ip,
                src_port=keep_src.src_port,
                dst_port=keep_src.dst_port,
                protocol=keep_src.protocol,
                flow_start_ts=keep_src.flow_start_ts,
                flow_end_ts=keep_src.flow_end_ts,
                alert_type=keep_src.alert_type,
                predicted_category=keep_src.predicted_category,
                predicted_class=keep_src.predicted_class,
                is_model_confirmed_attack=keep_src.is_model_confirmed_attack,
                max_similarity=keep_src.max_similarity,
                threshold=keep_src.threshold,
                score_margin=keep_src.score_margin,
                triage_priority=keep_src.triage_priority,
                priority_basis=keep_src.priority_basis,
                priority_rationale=keep_src.priority_rationale,
                experiment_id=keep_src.experiment_id,
                lineage_id=keep_src.lineage_id,
                model_version_id=keep_src.model_version_id,
                inference_mode=keep_src.inference_mode,
                bundle_provenance_sha256=keep_src.bundle_provenance_sha256,
                status="INVESTIGATING",
                analyst_verdict="CONFIRMED_ZERO_DAY",
                confirmed_attack_label="PortScan",
                analyst_notes="Prior analyst triage note",
            )
            db.add(pre_existing)
            db.commit()

            rec1 = alert_svc.reconcile_detection_run_alerts(run_id=55, db=db, settings=settings)
            assert rec1.provenance_created is True
            assert rec1.existing_count == 1
            assert rec1.created_count == len(src_alerts) - 1
            assert rec1.total_alerts_for_run == len(src_alerts)

            reloaded = db.query(Alert).filter_by(detection_run_id=55, flow_id=keep_src.flow_id).one()
            assert reloaded.status == "INVESTIGATING"
            assert reloaded.analyst_verdict == "CONFIRMED_ZERO_DAY"
            assert reloaded.confirmed_attack_label == "PortScan"
            assert reloaded.analyst_notes == "Prior analyst triage note"

            rec2 = alert_svc.reconcile_detection_run_alerts(run_id=55, db=db, settings=settings)
            assert rec2.provenance_created is False
            assert rec2.created_count == 0
            assert rec2.existing_count == len(src_alerts)
            assert rec2.total_alerts_for_run == len(src_alerts)

            bad_run = DetectionRun(
                dataset_id=src_run.dataset_id,
                graph_id=src_run.graph_id,
                preprocessing_run_id=src_run.preprocessing_run_id,
                run_number=77,
                experiment_id="exp_upg",
                experiment_name="upg_exp",
                inference_mode="stage_a",
                zero_day_protocol="strict_unseen",
                threshold=0.5,
                status="running",
            )
            db.add(bad_run)
            db.commit()
            with pytest.raises(AppException) as run_exc:
                alert_svc.reconcile_detection_run_alerts(run_id=bad_run.id, db=db, settings=settings)
            assert run_exc.value.status_code == 409
            assert run_exc.value.error_code == "DETECTION_RUN_NOT_COMPLETED"

            rec_stats = recover_interrupted_detections(db=db, settings=settings)
            assert rec_stats["runs_recovered"] == 1
            assert rec_stats["non_completed_run_alerts"] == 0
            assert db.query(Alert).filter_by(detection_run_id=55).count() == len(src_alerts)

            assert sqlite3.connect(str(legacy_db)).close() is None
    finally:
        engine.dispose()

def test_complete_analyst_state_matrix_and_unknown_invariants(tmp_path: Path) -> None:
    env = _build_env(tmp_path / "matrix")
    sf = env["session_factory"]
    settings: Settings = env["settings"]
    lifecycle: ModelLifecycleManager = env["lifecycle"]
    det_svc = DetectionService(session_factory=sf)

    try:
        t1 = validate_triage_state_transition(
            current_status="NEW",
            current_verdict="UNREVIEWED",
            current_confirmed_attack_label=None,
            requested_status="ACKNOWLEDGED",
        )
        assert t1.next_status == "ACKNOWLEDGED"
        assert t1.next_verdict == "UNREVIEWED"
        assert t1.acknowledged_at is not None
        assert t1.resolved_at is None

        t2 = validate_triage_state_transition(
            current_status="ACKNOWLEDGED",
            current_verdict="UNREVIEWED",
            current_confirmed_attack_label=None,
            requested_status="INVESTIGATING",
            current_acknowledged_at=t1.acknowledged_at,
        )
        assert t2.next_status == "INVESTIGATING"
        assert t2.next_verdict == "UNREVIEWED"
        assert t2.resolved_at is None

        with pytest.raises(AppException) as fp_reopen_fail:
            validate_triage_state_transition(
                current_status="FALSE_POSITIVE",
                current_verdict="BENIGN_FALSE_POSITIVE",
                current_confirmed_attack_label=None,
                requested_status="INVESTIGATING",
            )
        assert fp_reopen_fail.value.status_code == 422
        assert fp_reopen_fail.value.error_code == "INVALID_ALERT_STATE_COMBINATION"

        t_reopen = validate_triage_state_transition(
            current_status="FALSE_POSITIVE",
            current_verdict="BENIGN_FALSE_POSITIVE",
            current_confirmed_attack_label=None,
            requested_status="INVESTIGATING",
            requested_verdict="CONFIRMED_ZERO_DAY",
            confirmed_attack_label_provided=True,
            requested_confirmed_attack_label="PortScan",
            current_acknowledged_at=t1.acknowledged_at,
            current_resolved_at=t1.acknowledged_at,
        )
        assert t_reopen.next_status == "INVESTIGATING"
        assert t_reopen.next_verdict == "CONFIRMED_ZERO_DAY"
        assert t_reopen.next_confirmed_attack_label == "PortScan"
        assert t_reopen.resolved_at is None

        with pytest.raises(AppException) as stale_lbl_fail:
            validate_triage_state_transition(
                current_status="INVESTIGATING",
                current_verdict="CONFIRMED_ZERO_DAY",
                current_confirmed_attack_label="PortScan",
                requested_status="RESOLVED",
                requested_verdict="INCONCLUSIVE",
                confirmed_attack_label_provided=False,
            )
        assert stale_lbl_fail.value.status_code == 422
        assert stale_lbl_fail.value.error_code == "INVALID_ALERT_STATE_COMBINATION"

        t_res = validate_triage_state_transition(
            current_status="INVESTIGATING",
            current_verdict="CONFIRMED_ZERO_DAY",
            current_confirmed_attack_label="PortScan",
            requested_status="RESOLVED",
            requested_verdict="INCONCLUSIVE",
            confirmed_attack_label_provided=True,
            requested_confirmed_attack_label=None,
            current_acknowledged_at=t1.acknowledged_at,
        )
        assert t_res.next_status == "RESOLVED"
        assert t_res.next_verdict == "INCONCLUSIVE"
        assert t_res.next_confirmed_attack_label is None
        assert t_res.resolved_at is not None

        for bad_kwargs in (
            {
                "current_status": "NEW",
                "current_verdict": "UNREVIEWED",
                "current_confirmed_attack_label": None,
                "requested_verdict": "CONFIRMED_KNOWN_ATTACK",
            },
            {
                "current_status": "INVESTIGATING",
                "current_verdict": "UNREVIEWED",
                "current_confirmed_attack_label": None,
                "requested_status": "RESOLVED",
            },
            {
                "current_status": "INVESTIGATING",
                "current_verdict": "UNREVIEWED",
                "current_confirmed_attack_label": None,
                "requested_status": "FALSE_POSITIVE",
                "requested_verdict": "INCONCLUSIVE",
            },
            {
                "current_status": "INVESTIGATING",
                "current_verdict": "INCONCLUSIVE",
                "current_confirmed_attack_label": None,
                "confirmed_attack_label_provided": True,
                "requested_confirmed_attack_label": "DoS",
            },
        ):
            with pytest.raises(AppException) as bad_exc:
                validate_triage_state_transition(**bad_kwargs)
            assert bad_exc.value.status_code == 422

        with pytest.raises(AppException) as trans_exc:
            validate_triage_state_transition(
                current_status="RESOLVED",
                current_verdict="INCONCLUSIVE",
                current_confirmed_attack_label=None,
                requested_status="ACKNOWLEDGED",
            )
        assert trans_exc.value.status_code == 409
        assert trans_exc.value.error_code == "INVALID_ALERT_STATUS_TRANSITION"

        with sf() as db:
            q_ds = _ingest_and_graph(
                db=db,
                settings=settings,
                filename="m_q.csv",
                raw_bytes=_write_csv(
                    tmp_path / "m_q.csv",
                    [("BENIGN", 4, 7000), ("Web Attack - Brute Force", 4, 7050), ("ZeroDayX", 4, 7100)],
                ),
            )
            det = det_svc.run_detection(
                request=RunDetectionRequest(dataset_id=q_ds.id),
                settings=settings,
                db=db,
                lifecycle_manager=lifecycle,
            )
            unk = (
                db.query(Alert)
                .filter_by(detection_run_id=det.run_id, predicted_category="UNKNOWN")
                .first()
            )
            assert unk is not None
            unk.status = "INVESTIGATING"
            unk.analyst_verdict = "CONFIRMED_ZERO_DAY"
            unk.confirmed_attack_label = "PortScan"
            db.commit()
            db.refresh(unk)
            assert unk.predicted_category == "UNKNOWN"
            assert unk.predicted_class is None
            assert unk.is_model_confirmed_attack is False
    finally:
        env["engine"].dispose()

def test_ambiguous_commit_and_pre_commit_failure_preserve_alert_atomicity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert enable_sqlite_foreign_keys(session_engine) is True
    env = _build_env(tmp_path / "atom")
    settings: Settings = env["settings"]
    sf = env["session_factory"]
    lifecycle: ModelLifecycleManager = env["lifecycle"]
    det_svc = DetectionService(session_factory=sf)

    try:
        with sf() as db:
            ds_ok = _ingest_and_graph(
                db=db,
                settings=settings,
                filename="a_ok.csv",
                raw_bytes=_write_csv(
                    tmp_path / "a_ok.csv",
                    [("BENIGN", 4, 8000), ("Web Attack - Brute Force", 4, 8050), ("ZeroDayX", 4, 8100)],
                ),
            )
            real_commit = db.commit
            calls = 0

            def _post_commit_drop() -> None:
                nonlocal calls
                calls += 1
                real_commit()
                if calls == 2:
                    raise OperationalError("COMMIT", {}, Exception("connection drop post-commit"))

            monkeypatch.setattr(db, "commit", _post_commit_drop)
            res_ok = det_svc.run_detection(
                request=RunDetectionRequest(dataset_id=ds_ok.id),
                settings=settings,
                db=db,
                lifecycle_manager=lifecycle,
            )
            monkeypatch.undo()
            assert res_ok.status == "completed"
            assert res_ok.summary is not None

            prov = db.query(DetectionRunProvenance).filter_by(detection_run_id=res_ok.run_id).first()
            alerts = db.query(Alert).filter_by(detection_run_id=res_ok.run_id).all()
            assert prov is not None
            expected = int(res_ok.summary.known_attack_count + res_ok.summary.unknown_count)
            assert len(alerts) == expected
            assert prov.alerts_generated_count == expected

        with sf() as db2:
            ds_fail = _ingest_and_graph(
                db=db2,
                settings=settings,
                filename="a_fail.csv",
                raw_bytes=_write_csv(
                    tmp_path / "a_fail.csv",
                    [("BENIGN", 4, 9000), ("Web Attack - Brute Force", 4, 9050), ("ZeroDayX", 4, 9100)],
                ),
            )
            real_commit2 = db2.commit
            calls2 = 0

            def _pre_commit_error() -> None:
                nonlocal calls2
                calls2 += 1
                if calls2 == 2:
                    raise OperationalError("COMMIT", {}, Exception("disk full pre-commit"))
                real_commit2()

            monkeypatch.setattr(db2, "commit", _pre_commit_error)
            with pytest.raises(AppException) as fail_exc:
                det_svc.run_detection(
                    request=RunDetectionRequest(dataset_id=ds_fail.id),
                    settings=settings,
                    db=db2,
                    lifecycle_manager=lifecycle,
                )
            monkeypatch.undo()
            assert fail_exc.value.error_code == "DETECTION_FINALIZATION_FAILED"

            failed_run = db2.query(DetectionRun).filter_by(dataset_id=ds_fail.id).one()
            assert failed_run.status == "failed"
            assert db2.query(DetectionRunProvenance).filter_by(detection_run_id=failed_run.id).count() == 0
            assert db2.query(Alert).filter_by(detection_run_id=failed_run.id).count() == 0
            assert (
                db2.query(AlertAuditEvent)
                .join(Alert, AlertAuditEvent.alert_id == Alert.id)
                .filter(Alert.detection_run_id == failed_run.id)
                .count()
                == 0
            )
    finally:
        env["engine"].dispose()

def test_optimistic_cas_concurrency_conflict_during_interleaved_triage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = _build_env(tmp_path / "cas")
    settings: Settings = env["settings"]
    sf = env["session_factory"]
    lifecycle: ModelLifecycleManager = env["lifecycle"]
    det_svc = DetectionService(session_factory=sf)
    alert_svc = AlertService()

    try:
        with sf() as db:
            q_ds = _ingest_and_graph(
                db=db,
                settings=settings,
                filename="cas_q.csv",
                raw_bytes=_write_csv(
                    tmp_path / "cas_q.csv",
                    [("BENIGN", 4, 10000), ("Web Attack - Brute Force", 4, 10050), ("ZeroDayX", 4, 10100)],
                ),
            )
            det = det_svc.run_detection(
                request=RunDetectionRequest(dataset_id=q_ds.id),
                settings=settings,
                db=db,
                lifecycle_manager=lifecycle,
            )
            alert_row = db.query(Alert).filter_by(detection_run_id=det.run_id).first()
            assert alert_row is not None
            aid = int(alert_row.id)

        with sf() as db_b:
            orig_execute = db_b.execute
            raced = False

            def _raced_execute(stmt: Any, *args: Any, **kwargs: Any) -> Any:
                nonlocal raced
                stmt_text = str(stmt)
                if not raced and "UPDATE alerts" in stmt_text:
                    raced = True
                    with sf() as db_a:
                        alert_svc.update_alert_triage(
                            alert_id=aid,
                            request=AlertTriageUpdateRequest(
                                status="ACKNOWLEDGED",
                                analyst_notes="Winner update from Alice",
                            ),
                            operator_id=_ALICE_ID,
                            operator_token=_ALICE_TOK,
                            settings=settings,
                            db=db_a,
                        )
                return orig_execute(stmt, *args, **kwargs)

            monkeypatch.setattr(db_b, "execute", _raced_execute)
            with pytest.raises(AppException) as cas_exc:
                alert_svc.update_alert_triage(
                    alert_id=aid,
                    request=AlertTriageUpdateRequest(
                        status="INVESTIGATING",
                        analyst_notes="Stale concurrent update from Bob",
                    ),
                    operator_id=_BOB_ID,
                    operator_token=_BOB_TOK,
                    settings=settings,
                    db=db_b,
                )
            monkeypatch.undo()
            assert raced is True
            assert cas_exc.value.status_code == 409
            assert cas_exc.value.error_code == "CONCURRENT_ALERT_MODIFICATION"

        with sf() as verify_db:
            detail = alert_svc.get_alert_detail(alert_id=aid, db=verify_db)
            assert detail.status == "ACKNOWLEDGED"
            assert detail.analyst_notes == "Winner update from Alice"
            assert [e.event_type for e in detail.audit_history] == ["CREATED", "STATUS_CHANGED"]
            assert detail.audit_history[-1].actor_id == _ALICE_ID
    finally:
        env["engine"].dispose()
