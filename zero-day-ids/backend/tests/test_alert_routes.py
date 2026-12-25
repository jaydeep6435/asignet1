
from __future__ import annotations

import hashlib
import json
from collections.abc import Generator
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings, get_settings
from app.database.base import Base
from app.database.session import get_db
from app.main import app
from app.ml.baseline_pipeline import BaselineTrainingConfig, run_baseline_training
from app.models.detection import DetectionRun
from app.models.traffic import PreprocessingRun, TrafficDataset
from app.services.detection_service import PREDICTIONS_FILENAME, SUMMARY_FILENAME
from app.services.graph_builder import build_dataset_graph
from app.services.preprocessing_service import canonicalize_dataset_to_parquet

_ALICE_HDR = {"X-Aegis-Operator-Id": "alice", "X-Aegis-Operator-Token": "alice-api-token-123456"}
_BOB_HDR = {"X-Aegis-Operator-Id": "bob", "X-Aegis-Operator-Token": "bob-api-token-78901234"}
_CREDS_JSON = json.dumps({"alice": "alice-api-token-123456", "bob": "bob-api-token-78901234"})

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

def _ingest_graph(db: Session, settings: Settings, filename: str, raw_bytes: bytes) -> tuple[int, int]:
    raw_path = Path(settings.raw_data_dir) / filename
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    raw_path.write_bytes(raw_bytes)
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
    prep = canonicalize_dataset_to_parquet(ds, settings, db)
    ds.status = "preprocessed"
    db.commit()
    build_dataset_graph(dataset_id=ds.id, settings=settings, db=db)
    return int(ds.id), int(prep.id)

@pytest.fixture()
def alert_routes_env(
    tmp_path: Path,
) -> Generator[tuple[TestClient, Settings, sessionmaker[Session], dict[str, Any]], None, None]:
    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    experiments_dir = tmp_path / "experiments"
    checkpoints_dir = tmp_path / "checkpoints"
    versions_dir = tmp_path / "versions"
    for d in (raw_dir, processed_dir, experiments_dir, checkpoints_dir, versions_dir):
        d.mkdir(parents=True, exist_ok=True)

    train_csv = tmp_path / "route_alert_train.csv"
    _write_csv(train_csv, [("BENIGN", 18, 0), ("Web Attack - Brute Force", 18, 120), ("PortScan", 12, 300)])
    run_baseline_training(
        BaselineTrainingConfig(
            csv_path=train_csv,
            dataset_profile="canonical_csv",
            label_column="label",
            experiment_name="route_alert_main",
            experiment_id="exp_al_main",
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

    db_path = tmp_path / "alert_routes.db"
    engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
    session_factory = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)

    test_settings = Settings(
        raw_data_dir=str(raw_dir),
        processed_data_dir=str(processed_dir),
        experiments_dir=str(experiments_dir),
        checkpoints_dir=str(checkpoints_dir),
        model_versions_dir=str(versions_dir),
        database_url=f"sqlite:///{db_path}",
        environment="production",
        operator_credentials_json=_CREDS_JSON,
    )

    with session_factory() as db:
        q1_ds, _ = _ingest_graph(
            db,
            test_settings,
            "query_alerts.csv",
            _write_csv(
                tmp_path / "q1.csv",
                [("BENIGN", 5, 1000), ("Web Attack - Brute Force", 5, 1100), ("PortScan", 4, 1200), ("ZeroDayX", 4, 1300)],
            ),
        )
        adapt_ds, _ = _ingest_graph(
            db,
            test_settings,
            "adapt_alerts.csv",
            _write_csv(
                tmp_path / "adapt.csv",
                [("BENIGN", 10, 2000), ("Web Attack - Brute Force", 10, 2100), ("PortScan", 12, 2200)],
            ),
        )
        prep_ad = db.query(PreprocessingRun).filter(PreprocessingRun.dataset_id == adapt_ds).first()
        assert prep_ad is not None and prep_ad.artifact_dir is not None
        lbl_df = pq.read_table(Path(test_settings.processed_data_dir) / prep_ad.artifact_dir / "labels.parquet").to_pandas()
        by_cls: dict[str, list[int]] = {}
        for row in lbl_df.to_dict(orient="records"):
            by_cls.setdefault(str(row["label"]), []).append(int(row["flow_id"]))

    def override_get_db() -> Generator[Session, None, None]:
        db = session_factory()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_settings] = lambda: test_settings

    with TestClient(app) as client:
        yield client, test_settings, session_factory, {"q1_ds": q1_ds, "adapt_ds": adapt_ds, "by_cls": by_cls}

    app.dependency_overrides.clear()
    engine.dispose()

def test_routes_alert_listing_filtering_sorting_summary_and_detection_run_filters(
    alert_routes_env: tuple[TestClient, Settings, sessionmaker[Session], dict[str, Any]],
) -> None:
    client, test_settings, _, info = alert_routes_env
    q1 = info["q1_ds"]

    assert client.post("/api/v1/models/load", json={"experiment_id": "exp_al_main"}).status_code == 200
    det_resp = client.post("/api/v1/detection/runs", json={"dataset_id": q1, "prediction_limit": 50})
    assert det_resp.status_code == 200
    det_body = det_resp.json()
    run_id = int(det_body["run_id"])
    assert det_body["dataset_filename"] == "query_alerts.csv"
    assert len(det_body["bundle_provenance_sha256"]) == 64
    assert len(det_body["predictions_sha256"]) == 64
    expected_total = int(det_body["alerts_generated_count"])
    assert expected_total >= 4
    assert det_body["alerts_suppressed_count"] == 0

    runs_resp = client.get(
        "/api/v1/detection/runs",
        params={"inference_mode": "stage_a", "experiment_id": "exp_al_main"},
    )
    assert runs_resp.status_code == 200
    assert runs_resp.json()["total"] == 1
    assert runs_resp.json()["runs"][0]["dataset_filename"] == "query_alerts.csv"
    assert runs_resp.json()["runs"][0]["alerts_generated_count"] == expected_total
    assert client.get("/api/v1/detection/runs", params={"inference_mode": "stage_b"}).json()["total"] == 0

    page1 = client.get(
        "/api/v1/alerts",
        params={"offset": 0, "limit": 3, "sort_by": "triage_priority", "sort_order": "desc"},
    )
    assert page1.status_code == 200
    p1_body = page1.json()
    assert p1_body["total"] == expected_total
    assert len(p1_body["alerts"]) == min(3, expected_total)
    rank_map = {"CRITICAL": 4, "HIGH": 3, "MEDIUM": 2, "LOW": 1}
    ranks = [rank_map[a["model_evidence"]["triage_priority"]] for a in p1_body["alerts"]]
    assert ranks == sorted(ranks, reverse=True)
    assert test_settings.processed_data_dir not in page1.text
    assert test_settings.experiments_dir not in page1.text

    unk_list = client.get(
        "/api/v1/alerts",
        params={"predicted_category": "UNKNOWN", "is_model_confirmed_attack": False},
    )
    assert unk_list.status_code == 200
    assert unk_list.json()["total"] >= 1
    assert all(
        a["model_evidence"]["predicted_category"] == "UNKNOWN"
        and a["model_evidence"]["predicted_class"] is None
        and a["model_evidence"]["is_model_confirmed_attack"] is False
        for a in unk_list.json()["alerts"]
    )
    assert client.get("/api/v1/alerts", params={"ip_query": "%"}).json()["total"] == 0
    assert client.get("/api/v1/alerts", params={"ip_query": "198.51.100"}).json()["total"] >= 1

    sum_resp = client.get("/api/v1/alerts/summary", params={"detection_run_id": run_id})
    assert sum_resp.status_code == 200
    s_body = sum_resp.json()
    assert s_body["total_alerts"] == expected_total
    assert s_body["by_status"]["NEW"] == expected_total
    assert s_body["model_confirmed_attack_count"] + s_body["zero_day_candidate_count"] == expected_total
    assert s_body["zero_day_candidate_count"] >= 1
    assert s_body["priority_basis"] == "model_score_margin_heuristic"

    page_score = client.get(
        "/api/v1/alerts",
        params={"offset": 1, "limit": 2, "sort_by": "score_margin", "sort_order": "asc"},
    )
    assert page_score.status_code == 200
    ps_body = page_score.json()
    margins = [a["model_evidence"]["score_margin"] for a in ps_body["alerts"]]
    assert margins == sorted(margins)
    assert ps_body["has_more"] is (expected_total > 3)

    assert client.get("/api/v1/alerts/99999").status_code == 404
    assert client.get("/api/v1/alerts/99999").json()["error"] == "ALERT_NOT_FOUND"
    assert client.post("/api/v1/detection/runs/99999/alerts/generate").status_code == 404

def test_routes_alert_triage_state_matrix_auth_concurrency_audit_and_historical_access(
    alert_routes_env: tuple[TestClient, Settings, sessionmaker[Session], dict[str, Any]],
) -> None:
    client, test_settings, session_factory, info = alert_routes_env
    q1 = info["q1_ds"]
    adapt_ds = info["adapt_ds"]
    by_cls = info["by_cls"]

    assert client.post("/api/v1/models/load", json={"experiment_id": "exp_al_main"}).status_code == 200
    det_a = client.post("/api/v1/detection/runs", json={"dataset_id": q1}).json()
    run_a = int(det_a["run_id"])

    unk_alerts = client.get("/api/v1/alerts", params={"detection_run_id": run_a, "predicted_category": "UNKNOWN"}).json()["alerts"]
    assert len(unk_alerts) >= 1
    unk_id = int(unk_alerts[0]["id"])

    assert client.patch(f"/api/v1/alerts/{unk_id}", json={"status": "ACKNOWLEDGED"}).status_code == 401
    bad_tok = client.patch(
        f"/api/v1/alerts/{unk_id}",
        headers={"X-Aegis-Operator-Id": "alice", "X-Aegis-Operator-Token": "wrong-token"},
        json={"status": "ACKNOWLEDGED"},
    )
    assert bad_tok.status_code == 401
    assert bad_tok.json()["error"] == "UNAUTHORIZED_OPERATOR"

    assert (
        client.patch(f"/api/v1/alerts/{unk_id}", headers=_ALICE_HDR, json={}).json()["error"]
        == "INVALID_ALERT_UPDATE"
    )
    assert (
        client.patch(
            f"/api/v1/alerts/{unk_id}",
            headers=_ALICE_HDR,
            json={"predicted_class": "Tamper"},
        ).status_code
        == 422
    )

    ack = client.patch(
        f"/api/v1/alerts/{unk_id}",
        headers=_ALICE_HDR,
        json={"status": "ACKNOWLEDGED", "analyst_notes": "Queued for triage"},
    )
    assert ack.status_code == 200
    ack_body = ack.json()
    assert ack_body["status"] == "ACKNOWLEDGED"
    assert ack_body["analyst_verdict"] == "UNREVIEWED"
    assert ack_body["acknowledged_at"] is not None
    assert ack_body["resolved_at"] is None
    assert ack_body["last_updated_by"] == "alice"

    inv = client.patch(
        f"/api/v1/alerts/{unk_id}",
        headers=_BOB_HDR,
        json={"status": "INVESTIGATING", "assigned_to": "bob"},
    )
    assert inv.status_code == 200
    inv_body = inv.json()
    assert inv_body["status"] == "INVESTIGATING"
    assert inv_body["analyst_verdict"] == "UNREVIEWED"
    assert inv_body["assigned_to"] == "bob"
    stale_ts = inv_body["updated_at"]

    fp_bad = client.patch(
        f"/api/v1/alerts/{unk_id}",
        headers=_BOB_HDR,
        json={"status": "FALSE_POSITIVE"},
    )
    assert fp_bad.status_code == 422
    assert fp_bad.json()["error"] == "INVALID_ALERT_STATE_COMBINATION"

    fp_ok = client.patch(
        f"/api/v1/alerts/{unk_id}",
        headers=_BOB_HDR,
        json={"status": "FALSE_POSITIVE", "analyst_verdict": "BENIGN_FALSE_POSITIVE"},
    )
    assert fp_ok.status_code == 200
    assert fp_ok.json()["resolved_at"] is not None

    stale_req = client.patch(
        f"/api/v1/alerts/{unk_id}",
        headers=_ALICE_HDR,
        json={
            "status": "INVESTIGATING",
            "analyst_verdict": "INCONCLUSIVE",
            "expected_updated_at": stale_ts,
        },
    )
    assert stale_req.status_code == 409
    assert stale_req.json()["error"] == "CONCURRENT_ALERT_MODIFICATION"

    reopen_bad = client.patch(
        f"/api/v1/alerts/{unk_id}",
        headers=_ALICE_HDR,
        json={"status": "INVESTIGATING"},
    )
    assert reopen_bad.status_code == 422

    reopen_ok = client.patch(
        f"/api/v1/alerts/{unk_id}",
        headers=_ALICE_HDR,
        json={
            "status": "INVESTIGATING",
            "analyst_verdict": "CONFIRMED_ZERO_DAY",
            "confirmed_attack_label": "PortScan",
            "analyst_notes": "Confirmed unknown probe matches PortScan signature",
        },
    )
    assert reopen_ok.status_code == 200
    reopen_body = reopen_ok.json()
    assert reopen_body["resolved_at"] is None
    assert reopen_body["analyst_verdict"] == "CONFIRMED_ZERO_DAY"
    assert reopen_body["confirmed_attack_label"] == "PortScan"
    assert reopen_body["model_evidence"]["predicted_category"] == "UNKNOWN"
    assert reopen_body["model_evidence"]["predicted_class"] is None
    assert reopen_body["model_evidence"]["is_model_confirmed_attack"] is False

    assert (
        client.patch(
            f"/api/v1/alerts/{unk_id}",
            headers=_ALICE_HDR,
            json={"status": "RESOLVED", "analyst_verdict": "INCONCLUSIVE"},
        ).status_code
        == 422
    )
    res_ok = client.patch(
        f"/api/v1/alerts/{unk_id}",
        headers=_ALICE_HDR,
        json={"status": "RESOLVED", "analyst_verdict": "INCONCLUSIVE", "confirmed_attack_label": None},
    )
    assert res_ok.status_code == 200
    assert res_ok.json()["confirmed_attack_label"] is None
    assert [e["actor_id"] for e in res_ok.json()["audit_history"]] == [
        "system:detection_engine",
        "alice",
        "bob",
        "bob",
        "alice",
        "alice",
    ]
    assert len(res_ok.json()["audit_history"]) == 6

    assert (
        client.post(
            "/api/v1/models/lineages",
            headers=_ALICE_HDR,
            json={"lineage_id": "lin_al_routes", "experiment_id": "exp_al_main"},
        ).status_code
        == 201
    )
    prop = client.post(
        "/api/v1/models/adaptations",
        headers=_ALICE_HDR,
        json={
            "lineage_id": "lin_al_routes",
            "new_class_name": "PortScan",
            "support_dataset_id": adapt_ds,
            "support_flow_ids": by_cls["PortScan"][:6],
            "evaluation_dataset_id": adapt_ds,
            "evaluation_flow_ids": by_cls["BENIGN"][:6]
            + by_cls["Web Attack - Brute Force"][:6]
            + by_cls["PortScan"][6:12],
            "reason": "Promote PortScan for alert route verification",
        },
    )
    assert prop.status_code == 201
    prop_uuid = prop.json()["proposal_uuid"]
    assert (
        client.post(
            f"/api/v1/models/adaptations/{prop_uuid}/approve",
            headers=_BOB_HDR,
            json={"reason": "Approved Stage B", "activate": True},
        ).status_code
        == 200
    )
    det_b = client.post("/api/v1/detection/runs", json={"dataset_id": q1}).json()
    run_b = int(det_b["run_id"])
    assert det_b["model"]["inference_mode"] == "stage_b"
    assert det_b["model"]["model_version_id"] == "v0002"

    assert (
        client.post(
            "/api/v1/models/lineages/lin_al_routes/rollback",
            headers=_BOB_HDR,
            json={"target_version_id": "v0001", "reason": "Rollback"},
        ).status_code
        == 200
    )
    assert client.post("/api/v1/models/unload").status_code == 200

    hist_detail = client.get(f"/api/v1/alerts/{unk_id}")
    assert hist_detail.status_code == 200
    assert hist_detail.json()["run_provenance"]["model_version_id"] is None
    assert test_settings.processed_data_dir not in hist_detail.text
    assert test_settings.experiments_dir not in hist_detail.text
    assert client.patch(
        f"/api/v1/alerts/{unk_id}",
        headers=_ALICE_HDR,
        json={"assigned_to": "bad@email"},
    ).status_code == 422
    assert client.get("/api/v1/detection/runs", params={"model_version_id": "v0002"}).json()["total"] == 1
    assert client.get("/api/v1/alerts", params={"detection_run_id": run_b, "predicted_category": "NOVEL_ATTACK"}).json()["total"] >= 1

    idemp_bf = client.post(f"/api/v1/detection/runs/{run_a}/alerts/generate")
    assert idemp_bf.status_code == 200
    assert idemp_bf.json()["provenance_created"] is False
    assert idemp_bf.json()["created_count"] == 0
    assert client.get(f"/api/v1/alerts/{unk_id}").json()["status"] == "RESOLVED"

    with session_factory() as db:
        r_a = db.query(DetectionRun).filter(DetectionRun.id == run_a).one()
        assert r_a.artifact_dir is not None
        leg_rel = f"dataset_{q1}/detections/detection_88"
        leg_dir = Path(test_settings.processed_data_dir) / leg_rel
        leg_dir.mkdir(parents=True, exist_ok=True)
        src_dir = Path(test_settings.processed_data_dir) / r_a.artifact_dir
        (leg_dir / PREDICTIONS_FILENAME).write_bytes((src_dir / PREDICTIONS_FILENAME).read_bytes())
        (leg_dir / SUMMARY_FILENAME).write_text(
            (src_dir / SUMMARY_FILENAME).read_text(encoding="utf-8").replace(f'"run_id": {run_a}', '"run_id": 88'),
            encoding="utf-8",
        )
        db.add(
            DetectionRun(
                id=88,
                dataset_id=r_a.dataset_id,
                graph_id=r_a.graph_id,
                preprocessing_run_id=r_a.preprocessing_run_id,
                run_number=88,
                experiment_id=r_a.experiment_id,
                experiment_name=r_a.experiment_name,
                lineage_id=r_a.lineage_id,
                model_version_id=r_a.model_version_id,
                inference_mode=r_a.inference_mode,
                zero_day_protocol=r_a.zero_day_protocol,
                threshold=r_a.threshold,
                status="completed",
                total_flows=r_a.total_flows,
                normal_count=r_a.normal_count,
                known_attack_count=r_a.known_attack_count,
                unknown_count=r_a.unknown_count,
                novel_attack_count=r_a.novel_attack_count,
                class_counts_json=r_a.class_counts_json,
                artifact_dir=leg_rel,
            )
        )
        db.commit()

    bf_leg = client.post("/api/v1/detection/runs/88/alerts/generate")
    assert bf_leg.status_code == 200
    assert bf_leg.json()["provenance_created"] is True
    assert bf_leg.json()["created_count"] >= 4
    bf_leg2 = client.post("/api/v1/detection/runs/88/alerts/generate")
    assert bf_leg2.status_code == 200
    assert bf_leg2.json()["created_count"] == 0

    with session_factory() as db:
        running_row = DetectionRun(
            id=89,
            dataset_id=q1,
            graph_id=int(det_a["graph_id"]),
            preprocessing_run_id=int(det_a["preprocessing_run_id"]),
            run_number=89,
            experiment_id="exp_al_main",
            experiment_name="route_alert_main",
            inference_mode="stage_a",
            zero_day_protocol="strict_unseen",
            threshold=0.5,
            status="running",
        )
        db.add(running_row)
        db.commit()
    bf_running = client.post("/api/v1/detection/runs/89/alerts/generate")
    assert bf_running.status_code == 409
    assert bf_running.json()["error"] == "DETECTION_RUN_NOT_COMPLETED"

    prod_missing_creds = test_settings.model_copy(update={"operator_credentials_json": None})
    app.dependency_overrides[get_settings] = lambda: prod_missing_creds
    assert client.patch(f"/api/v1/alerts/{unk_id}", headers=_ALICE_HDR, json={"analyst_notes": "fail"}).status_code == 503

    dev_settings = test_settings.model_copy(update={"environment": "development", "operator_credentials_json": None})
    app.dependency_overrides[get_settings] = lambda: dev_settings
    assert client.patch(f"/api/v1/alerts/{unk_id}", json={"analyst_notes": "no header"}).status_code == 401
    assert (
        client.patch(
            f"/api/v1/alerts/{unk_id}",
            headers={"X-Aegis-Operator-Id": "bad@email"},
            json={"analyst_notes": "bad id"},
        ).status_code
        == 401
    )
    dev_ok = client.patch(
        f"/api/v1/alerts/{unk_id}",
        headers={"X-Aegis-Operator-Id": "local_soc_analyst"},
        json={"analyst_notes": "Development note recorded cleanly"},
    )
    assert dev_ok.status_code == 200
    assert dev_ok.json()["last_updated_by"] == "local_soc_analyst"
    assert dev_ok.json()["audit_history"][-1]["actor_id"] == "local_soc_analyst"
