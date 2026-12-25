
from __future__ import annotations

import hashlib
import json
from collections.abc import Generator
from pathlib import Path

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
from app.models.traffic import PreprocessingRun, TrafficDataset
from app.services.graph_builder import build_dataset_graph
from app.services.preprocessing_service import canonicalize_dataset_to_parquet

_ALICE_HDR = {"X-Aegis-Operator-Id": "alice", "X-Aegis-Operator-Token": "alice-route-token-12345"}
_BOB_HDR = {"X-Aegis-Operator-Id": "bob", "X-Aegis-Operator-Token": "bob-route-token-67890ab"}
_CREDS_JSON = json.dumps(
    {
        "alice": "alice-route-token-12345",
        "bob": "bob-route-token-67890ab",
    }
)

def _write_canonical_rows_csv(path: Path, specs: list[tuple[str, int, int]]) -> bytes:
    header = (
        "src_ip,dst_ip,src_port,dst_port,protocol,timestamp,"
        "flow_duration_sec,fwd_packets,bwd_packets,fwd_bytes,bwd_bytes,label\n"
    )
    rows: list[str] = [header]
    idx = 0
    for label, count, ts_offset in specs:
        for k in range(count):
            if label == "BENIGN":
                src, dst, dport = f"192.168.1.{(k % 3) + 1}", f"172.16.0.{(k % 3) + 1}", 80
                dur, fpkt, bpkt, fbyt, bbyt = 0.40 + k * 0.01, 4, 4, 400 + k * 5, 420 + k * 5
            elif label == "Web Attack - Brute Force":
                src, dst, dport = f"192.168.50.{(k % 3) + 1}", f"172.16.5.{(k % 3) + 1}", 443
                dur, fpkt, bpkt, fbyt, bbyt = 2.50 + k * 0.02, 14, 12, 3200 + k * 10, 2600 + k * 10
            elif label == "PortScan":
                src, dst, dport = f"10.20.0.{(k % 2) + 1}", "10.20.99.10", 22
                dur, fpkt, bpkt, fbyt, bbyt = 0.02, 20, 1, 1400, 60
            else:
                src, dst, dport = f"10.99.0.{(k % 2) + 1}", "10.99.88.10", 8080
                dur, fpkt, bpkt, fbyt, bbyt = 6.00 + k * 0.01, 60, 45, 9500, 8200
            rows.append(
                f"{src},{dst},{40000 + idx},{dport},TCP,{1_500_000_000 + ts_offset + k},"
                f"{dur:.4f},{fpkt},{bpkt},{fbyt},{bbyt},{label}\n"
            )
            idx += 1
    raw_bytes = "".join(rows).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw_bytes)
    return raw_bytes

def _create_preprocessed_dataset(
    *,
    db: Session,
    settings: Settings,
    filename: str,
    raw_bytes: bytes,
) -> int:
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
    canonicalize_dataset_to_parquet(ds, settings, db)
    ds.status = "preprocessed"
    db.commit()
    build_dataset_graph(dataset_id=ds.id, settings=settings, db=db)
    return int(ds.id)

@pytest.fixture()
def adaptation_route_client(
    tmp_path: Path,
) -> Generator[tuple[TestClient, Settings, int, int, dict[str, list[int]]], None, None]:
    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    experiments_dir = tmp_path / "experiments"
    checkpoints_dir = tmp_path / "checkpoints"
    versions_dir = tmp_path / "versions"
    for d in (raw_dir, processed_dir, experiments_dir, checkpoints_dir, versions_dir):
        d.mkdir(parents=True, exist_ok=True)

    train_csv = tmp_path / "train.csv"
    _write_canonical_rows_csv(
        train_csv,
        [
            ("BENIGN", 18, 0),
            ("Web Attack - Brute Force", 18, 120),
            ("PortScan", 12, 300),
        ],
    )
    run_baseline_training(
        BaselineTrainingConfig(
            csv_path=train_csv,
            dataset_profile="canonical_csv",
            label_column="label",
            experiment_name="route_stageb_exp",
            experiment_id="exp_route_stageb",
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

    db_path = tmp_path / "adapt_routes.db"
    engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
    session_factory = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)

    test_settings = Settings(
        environment="production",
        operator_credentials_json=_CREDS_JSON,
        enforce_two_person_review=True,
        raw_data_dir=str(raw_dir),
        processed_data_dir=str(processed_dir),
        experiments_dir=str(experiments_dir),
        checkpoints_dir=str(checkpoints_dir),
        model_versions_dir=str(versions_dir),
        database_url=f"sqlite:///{db_path}",
    )

    adapt_bytes = _write_canonical_rows_csv(
        tmp_path / "adapt_pool.csv",
        [
            ("BENIGN", 8, 600),
            ("Web Attack - Brute Force", 8, 720),
            ("PortScan", 12, 900),
        ],
    )
    query_bytes = _write_canonical_rows_csv(
        tmp_path / "stageb_query.csv",
        [
            ("BENIGN", 4, 1200),
            ("Web Attack - Brute Force", 4, 1320),
            ("PortScan", 4, 1440),
            ("Infiltration", 2, 1560),
        ],
    )

    with session_factory() as db:
        adapt_ds_id = _create_preprocessed_dataset(
            db=db, settings=test_settings, filename="adapt_pool.csv", raw_bytes=adapt_bytes
        )
        query_ds_id = _create_preprocessed_dataset(
            db=db, settings=test_settings, filename="stageb_query.csv", raw_bytes=query_bytes
        )
        adapt_prep = (
            db.query(PreprocessingRun)
            .filter(PreprocessingRun.dataset_id == adapt_ds_id)
            .order_by(PreprocessingRun.id.desc())
            .first()
        )
        assert adapt_prep is not None and adapt_prep.artifact_dir is not None
        lbl_tbl = pq.read_table(processed_dir / adapt_prep.artifact_dir / "labels.parquet").to_pydict()
        lbl_col = next(c for c in lbl_tbl if c not in {"flow_id", "source_row_index"})
        by_cls: dict[str, list[int]] = {}
        for fid, lbl in zip(lbl_tbl["flow_id"], lbl_tbl[lbl_col], strict=True):
            by_cls.setdefault(str(lbl), []).append(int(fid))

    def _override_get_db() -> Generator[Session, None, None]:
        db = session_factory()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_settings] = lambda: test_settings
    app.dependency_overrides[get_db] = _override_get_db
    with TestClient(app) as client:
        yield client, test_settings, adapt_ds_id, query_ds_id, by_cls
    app.dependency_overrides.clear()

def test_http_stage_b_governance_detection_and_rollback(
    adaptation_route_client: tuple[TestClient, Settings, int, int, dict[str, list[int]]],
) -> None:
    client, test_settings, adapt_ds_id, query_ds_id, by_cls = adaptation_route_client

    unauth = client.post(
        "/api/v1/models/lineages",
        json={"lineage_id": "lin_http", "experiment_id": "exp_route_stageb"},
    )
    assert unauth.status_code == 401

    boot = client.post(
        "/api/v1/models/lineages",
        headers=_ALICE_HDR,
        json={"lineage_id": "lin_http", "experiment_id": "exp_route_stageb"},
    )
    assert boot.status_code == 201
    boot_body = boot.json()
    assert boot_body["active_version_id"] == "v0001"
    assert boot_body["baseline_origin"] == "offline_baseline"
    assert test_settings.model_versions_dir not in boot.text
    assert test_settings.raw_data_dir not in boot.text

    assert client.get("/api/v1/models/lineages").json()["total"] == 1
    assert client.get("/api/v1/models/lineages/lin_http").json()["active_version_id"] == "v0001"

    prop_payload = {
        "lineage_id": "lin_http",
        "new_class_name": "PortScan",
        "support_dataset_id": adapt_ds_id,
        "support_flow_ids": by_cls["PortScan"][:6],
        "evaluation_dataset_id": adapt_ds_id,
        "evaluation_flow_ids": by_cls["BENIGN"] + by_cls["Web Attack - Brute Force"] + by_cls["PortScan"][6:],
        "reason": "PortScan discovery adaptation",
    }
    p_rej = client.post("/api/v1/models/adaptations", headers=_ALICE_HDR, json=prop_payload)
    assert p_rej.status_code == 201
    rej_uuid = p_rej.json()["proposal_uuid"]

    rej_resp = client.post(
        f"/api/v1/models/adaptations/{rej_uuid}/reject",
        headers=_BOB_HDR,
        json={"reason": "Reject first draft"},
    )
    assert rej_resp.status_code == 200
    assert rej_resp.json()["approval_status"] == "REJECTED"

    app_after_rej = client.post(
        f"/api/v1/models/adaptations/{rej_uuid}/approve",
        headers=_BOB_HDR,
        json={"reason": "Cannot approve rejected"},
    )
    assert app_after_rej.status_code == 409
    assert app_after_rej.json()["error"] == "INVALID_PROPOSAL_STATE"

    p_ok = client.post("/api/v1/models/adaptations", headers=_ALICE_HDR, json=prop_payload)
    assert p_ok.status_code == 201
    prop_uuid = p_ok.json()["proposal_uuid"]
    assert p_ok.json()["regression_passed"] is True
    assert len(p_ok.json()["parent_model_fingerprint"]["composite_digest"]) == 64

    list_props = client.get("/api/v1/models/adaptations?lineage_id=lin_http")
    assert list_props.status_code == 200
    assert list_props.json()["total"] == 2
    assert client.get(f"/api/v1/models/adaptations/{prop_uuid}").status_code == 200

    self_app = client.post(
        f"/api/v1/models/adaptations/{prop_uuid}/approve",
        headers=_ALICE_HDR,
        json={"reason": "Self approve blocked"},
    )
    assert self_app.status_code == 409
    assert self_app.json()["error"] == "SAME_ACTOR_APPROVAL_FORBIDDEN"

    approved = client.post(
        f"/api/v1/models/adaptations/{prop_uuid}/approve",
        headers=_BOB_HDR,
        json={"reason": "Verified by second security analyst", "activate": True},
    )
    assert approved.status_code == 200
    app_body = approved.json()
    assert app_body["status"] == "promoted"
    assert app_body["promoted_version_id"] == "v0002"
    assert app_body["reviewed"] is True
    assert app_body["approved_by"] == "bob"

    status_resp = client.get("/api/v1/models/status")
    assert status_resp.status_code == 200
    st = status_resp.json()
    assert st["inference_mode"] == "stage_b"
    assert st["lineage_id"] == "lin_http"
    assert st["active_version_id"] == "v0002"
    assert st["novel_classes"] == ["PortScan"]

    det = client.post(
        "/api/v1/detection/runs",
        json={"dataset_id": query_ds_id, "prediction_limit": 20},
    )
    assert det.status_code == 200
    det_body = det.json()
    assert det_body["status"] == "completed"
    assert det_body["model"]["inference_mode"] == "stage_b"
    assert det_body["model"]["lineage_id"] == "lin_http"
    assert det_body["model"]["model_version_id"] == "v0002"
    assert det_body["summary"]["total_flows"] == 14
    assert det_body["summary"]["novel_attack_count"] >= 1
    assert (
        det_body["summary"]["normal_count"]
        + det_body["summary"]["known_attack_count"]
        + det_body["summary"]["novel_attack_count"]
        + det_body["summary"]["unknown_count"]
        == 14
    )

    rb = client.post(
        "/api/v1/models/lineages/lin_http/rollback",
        headers=_BOB_HDR,
        json={"target_version_id": "v0001", "reason": "Verify rollback over HTTP"},
    )
    assert rb.status_code == 200
    assert rb.json()["active_version_id"] == "v0001"
    assert rb.json()["idempotent_noop"] is False

    rb_idem = client.post(
        "/api/v1/models/lineages/lin_http/rollback",
        headers=_BOB_HDR,
        json={"target_version_id": "v0001", "reason": "Idempotent replay"},
    )
    assert rb_idem.status_code == 200
    assert rb_idem.json()["idempotent_noop"] is True

    reloaded = client.post(
        "/api/v1/models/load",
        json={"lineage_id": "lin_http"},
    )
    assert reloaded.status_code == 200
    assert reloaded.json()["lineage_id"] == "lin_http"
    assert reloaded.json()["active_version_id"] == "v0001"
    assert reloaded.json()["inference_mode"] == "stage_a"

def test_http_approve_rejects_raw_source_tamper_between_proposal_and_approval(
    adaptation_route_client: tuple[TestClient, Settings, int, int, dict[str, list[int]]],
) -> None:
    client, test_settings, adapt_ds_id, _, by_cls = adaptation_route_client

    client.post(
        "/api/v1/models/lineages",
        headers=_ALICE_HDR,
        json={"lineage_id": "lin_tamper_http", "experiment_id": "exp_route_stageb"},
    )
    prop = client.post(
        "/api/v1/models/adaptations",
        headers=_ALICE_HDR,
        json={
            "lineage_id": "lin_tamper_http",
            "new_class_name": "PortScan",
            "support_dataset_id": adapt_ds_id,
            "support_flow_ids": by_cls["PortScan"][:6],
            "evaluation_dataset_id": adapt_ds_id,
            "evaluation_flow_ids": by_cls["BENIGN"] + by_cls["Web Attack - Brute Force"] + by_cls["PortScan"][6:],
            "reason": "Tamper test proposal",
        },
    )
    assert prop.status_code == 201
    prop_uuid = prop.json()["proposal_uuid"]

    raw_file = Path(test_settings.raw_data_dir) / "adapt_pool.csv"
    saved = raw_file.read_bytes()
    try:
        raw_file.write_bytes(saved[:-4] + b"9999")
        resp = client.post(
            f"/api/v1/models/adaptations/{prop_uuid}/approve",
            headers=_BOB_HDR,
            json={"reason": "Should fail hash check"},
        )
        assert resp.status_code == 409
        assert resp.json()["error"] == "SOURCE_HASH_MISMATCH"
    finally:
        raw_file.write_bytes(saved)
