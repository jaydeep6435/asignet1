
from __future__ import annotations

import hashlib
import json
import threading
from collections.abc import Generator
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import pytest
import shap
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings, get_settings
from app.database.base import Base
from app.database.session import get_db
from app.main import app
from app.ml import shap_explainer as shap_explainer_mod
from app.ml.baseline_pipeline import BaselineTrainingConfig, run_baseline_training
from app.models.detection import DetectionRun
from app.models.traffic import PreprocessingRun, TrafficDataset
from app.services import explainability_service as explainability_service_mod
from app.services.detection_service import SUMMARY_FILENAME
from app.services.graph_builder import build_dataset_graph
from app.services.preprocessing_service import canonicalize_dataset_to_parquet

_ALICE_HDR = {"X-Aegis-Operator-Id": "alice", "X-Aegis-Operator-Token": "alice-api-token-123456"}
_BOB_HDR = {"X-Aegis-Operator-Id": "bob", "X-Aegis-Operator-Token": "bob-api-token-78901234"}
_CREDS_JSON = json.dumps(
    {
        "alice": "alice-api-token-123456",
        "bob": "bob-api-token-78901234",
    }
)

def _write_canonical_csv(path: Path, specs: list[tuple[str, int, int]]) -> bytes:
    header = (
        "src_ip,dst_ip,src_port,dst_port,protocol,timestamp,"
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
            rows.append(
                f"{src},{dst},{40000 + idx},{dport},{proto},{1_500_000_000 + ts_offset + k},"
                f"{dur:.4f},{fpkt},{bpkt},{fbyt},{bbyt},{label}\n"
            )
            idx += 1
    raw_bytes = "".join(rows).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw_bytes)
    return raw_bytes

def _create_preprocessed_graph(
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
def explain_routes_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Generator[tuple[TestClient, Settings, sessionmaker[Session], dict[str, Any]], None, None]:
    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    experiments_dir = tmp_path / "experiments"
    checkpoints_dir = tmp_path / "checkpoints"
    versions_dir = tmp_path / "versions"
    for d in (raw_dir, processed_dir, experiments_dir, checkpoints_dir, versions_dir):
        d.mkdir(parents=True, exist_ok=True)

    train_csv = tmp_path / "train_primary.csv"
    _write_canonical_csv(
        train_csv,
        [
            ("BENIGN", 18, 0),
            ("Web Attack - Brute Force", 18, 120),
            ("PortScan", 12, 300),
        ],
    )
    for exp_id, exp_name, seed in (
        ("exp_route_main", "route_main", 42),
        ("exp_route_other", "route_other", 77),
    ):
        run_baseline_training(
            BaselineTrainingConfig(
                csv_path=train_csv,
                dataset_profile="canonical_csv",
                label_column="label",
                experiment_name=exp_name,
                experiment_id=exp_id,
                normal_labels=("BENIGN",),
                withheld_classes=("PortScan",),
                zero_day_protocol="strict_unseen",
                max_window_flows=20_000,
                min_window_flows=10,
                target_min_window_flows=10,
                min_distinct_classes=2,
                required_classes=("BENIGN", "Web Attack - Brute Force"),
                seed=seed,
                split_seed=seed,
                episode_seeds=(seed,),
                epochs=2,
                max_negatives=128,
                k_shots=(1,),
                experiments_dir=experiments_dir,
                checkpoints_dir=checkpoints_dir,
            )
        )

    db_path = tmp_path / "explain_routes.db"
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
        default_baseline_experiment_id=None,
    )

    adapt_bytes = _write_canonical_csv(
        tmp_path / "adapt_pool.csv",
        [
            ("BENIGN", 8, 600),
            ("Web Attack - Brute Force", 8, 720),
            ("PortScan", 12, 900),
        ],
    )
    query_bytes = _write_canonical_csv(
        tmp_path / "query_eval.csv",
        [
            ("BENIGN", 4, 1200),
            ("Web Attack - Brute Force", 4, 1320),
            ("PortScan", 4, 1440),
            ("Anomaly", 2, 1560),
        ],
    )

    with session_factory() as db:
        adapt_ds_id = _create_preprocessed_graph(
            db=db, settings=test_settings, filename="adapt_pool.csv", raw_bytes=adapt_bytes
        )
        query_ds_id = _create_preprocessed_graph(
            db=db, settings=test_settings, filename="query_eval.csv", raw_bytes=query_bytes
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

    def _override_db() -> Generator[Session, None, None]:
        db = session_factory()
        try:
            yield db
        finally:
            db.close()

    monkeypatch.setattr("app.main.settings", test_settings)
    app.dependency_overrides[get_settings] = lambda: test_settings
    app.dependency_overrides[get_db] = _override_db

    with TestClient(app) as client:
        yield client, test_settings, session_factory, {
            "adapt_ds_id": adapt_ds_id,
            "query_ds_id": query_ds_id,
            "by_cls": by_cls,
        }

    app.dependency_overrides.clear()
    engine.dispose()

def test_routes_stage_a_explain_post_get_categories_and_historical_get_lifecycle(
    explain_routes_env: tuple[TestClient, Settings, sessionmaker[Session], dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, test_settings, session_factory, info = explain_routes_env
    qds = info["query_ds_id"]

    r_unload_post = client.post(
        "/api/v1/detection/runs/1/explanations/flows/1",
        json={"nsamples": 64},
    )
    assert r_unload_post.status_code == 409
    assert r_unload_post.json()["error"] == "MODEL_NOT_LOADED"

    assert client.post("/api/v1/models/load", json={"experiment_id": "exp_route_main"}).status_code == 200
    det = client.post("/api/v1/detection/runs", json={"dataset_id": qds, "prediction_limit": 50})
    assert det.status_code == 200
    det_body = det.json()
    run_id = int(det_body["run_id"])
    preds = det_body["predictions"]["items"]
    by_cat: dict[str, list[dict[str, Any]]] = {}
    for item in preds:
        by_cat.setdefault(item["category"], []).append(item)

    assert "NORMAL" in by_cat
    assert "KNOWN_ATTACK" in by_cat
    assert "UNKNOWN" in by_cat
    normal_fid = int(by_cat["NORMAL"][0]["flow_id"])
    known_atk_fid = int(by_cat["KNOWN_ATTACK"][0]["flow_id"])
    unknown_fid = int(by_cat["UNKNOWN"][0]["flow_id"])

    assert client.post("/api/v1/detection/runs/99999/explanations/flows/1", json={}).status_code == 404
    assert client.get(f"/api/v1/detection/runs/{run_id}/explanations/flows/999999").status_code == 404

    with session_factory() as db:
        bad_run = DetectionRun(
            dataset_id=qds,
            graph_id=det_body["graph_id"],
            preprocessing_run_id=det_body["preprocessing_run_id"],
            run_number=999,
            experiment_id="exp_route_main",
            experiment_name="route_main",
            inference_mode="stage_a",
            zero_day_protocol="strict_unseen",
            threshold=0.5,
            status="failed",
        )
        db.add(bad_run)
        db.commit()
        bad_run_id = int(bad_run.id)

    inc_resp = client.post(f"/api/v1/detection/runs/{bad_run_id}/explanations/flows/{normal_fid}", json={})
    assert inc_resp.status_code == 409
    assert inc_resp.json()["error"] == "DETECTION_RUN_NOT_COMPLETED"

    monkeypatch.setattr(
        shap_explainer_mod.shap,
        "KernelExplainer",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("GET must never run KernelExplainer")),
    )
    miss_get = client.get(
        f"/api/v1/detection/runs/{run_id}/explanations/flows/{normal_fid}",
        params={"nsamples": 64, "seed": 42},
    )
    assert miss_get.status_code == 404
    assert miss_get.json()["error"] == "EXPLANATION_NOT_FOUND"
    monkeypatch.undo()

    post_norm = client.post(
        f"/api/v1/detection/runs/{run_id}/explanations/flows/{normal_fid}",
        json={"nsamples": 64, "seed": 42},
    )
    assert post_norm.status_code == 200
    body_norm = post_norm.json()
    assert body_norm["category"] == "NORMAL"
    assert body_norm["cache"]["cache_hit"] is False
    assert body_norm["cache"]["shap_engine_version"] == shap.__version__
    assert "artifact_file_hashes" in body_norm["model"]
    assert "runtime_state_hashes" in body_norm["model"]
    assert test_settings.processed_data_dir not in post_norm.text
    assert test_settings.experiments_dir not in post_norm.text

    post_atk = client.post(
        f"/api/v1/detection/runs/{run_id}/explanations/flows/{known_atk_fid}",
        json={"target_mode": "attack_vs_normal_margin", "nsamples": 64, "seed": 42},
    )
    assert post_atk.status_code == 200
    assert post_atk.json()["category"] == "KNOWN_ATTACK"
    assert post_atk.json()["explained_target"] == "attack_vs_normal_margin"

    bad_unk_tgt = client.post(
        f"/api/v1/detection/runs/{run_id}/explanations/flows/{unknown_fid}",
        json={"target_mode": "predicted_similarity", "nsamples": 64, "seed": 42},
    )
    assert bad_unk_tgt.status_code == 400
    assert bad_unk_tgt.json()["error"] == "INVALID_EXPLANATION_TARGET"

    post_unk = client.post(
        f"/api/v1/detection/runs/{run_id}/explanations/flows/{unknown_fid}",
        json={"target_mode": "auto", "nsamples": 64, "seed": 42},
    )
    assert post_unk.status_code == 200
    assert post_unk.json()["category"] == "UNKNOWN"
    assert post_unk.json()["explained_target"] == "unknown_rejection_deficit"

    post_ref = client.post(
        f"/api/v1/detection/runs/{run_id}/explanations/flows/{normal_fid}",
        json={
            "background_mode": "reference_dataset",
            "reference_dataset_id": info["adapt_ds_id"],
            "max_background_samples": 6,
            "nsamples": 64,
            "seed": 42,
        },
    )
    assert post_ref.status_code == 200
    assert post_ref.json()["background_mode"] == "reference_dataset"
    assert post_ref.json()["is_synthetic_baseline"] is False

    assert client.post("/api/v1/models/unload").status_code == 200
    hist_unloaded = client.get(
        f"/api/v1/detection/runs/{run_id}/explanations/flows/{normal_fid}",
        params={"nsamples": 64, "seed": 42},
    )
    assert hist_unloaded.status_code == 200
    assert hist_unloaded.json()["cache"]["cache_hit"] is True

    assert client.post("/api/v1/models/load", json={"experiment_id": "exp_route_other"}).status_code == 200
    stale_post = client.post(
        f"/api/v1/detection/runs/{run_id}/explanations/flows/{normal_fid}",
        json={"nsamples": 64, "seed": 42},
    )
    assert stale_post.status_code == 409
    assert stale_post.json()["error"] == "EXPLANATION_MODEL_MISMATCH"

    hist_switched = client.get(
        f"/api/v1/detection/runs/{run_id}/explanations/flows/{normal_fid}",
        params={"nsamples": 64, "seed": 42},
    )
    assert hist_switched.status_code == 200
    assert hist_switched.json()["cache"]["cache_hit"] is True

def test_routes_stage_b_promotion_rollback_historical_get_and_legacy_rejection(
    explain_routes_env: tuple[TestClient, Settings, sessionmaker[Session], dict[str, Any]],
) -> None:
    client, test_settings, session_factory, info = explain_routes_env
    by_cls = info["by_cls"]
    adapt_ds_id = info["adapt_ds_id"]
    query_ds_id = info["query_ds_id"]

    assert (
        client.post(
            "/api/v1/models/lineages",
            headers=_ALICE_HDR,
            json={"lineage_id": "lin_exp", "experiment_id": "exp_route_main"},
        ).status_code
        == 201
    )
    prop = client.post(
        "/api/v1/models/adaptations",
        headers=_ALICE_HDR,
        json={
            "lineage_id": "lin_exp",
            "new_class_name": "PortScan",
            "support_dataset_id": adapt_ds_id,
            "support_flow_ids": by_cls["PortScan"][:6],
            "evaluation_dataset_id": adapt_ds_id,
            "evaluation_flow_ids": by_cls["BENIGN"] + by_cls["Web Attack - Brute Force"] + by_cls["PortScan"][6:],
            "reason": "Promote PortScan",
        },
    )
    assert prop.status_code == 201
    prop_uuid = prop.json()["proposal_uuid"]
    app_res = client.post(
        f"/api/v1/models/adaptations/{prop_uuid}/approve",
        headers=_BOB_HDR,
        json={"reason": "Approved", "activate": True},
    )
    assert app_res.status_code == 200
    assert app_res.json()["promoted_version_id"] == "v0002"

    det_b = client.post("/api/v1/detection/runs", json={"dataset_id": query_ds_id, "prediction_limit": 50})
    assert det_b.status_code == 200
    det_b_body = det_b.json()
    run_v2_id = int(det_b_body["run_id"])
    novel_items = [p for p in det_b_body["predictions"]["items"] if p["category"] == "NOVEL_ATTACK"]
    assert len(novel_items) >= 1
    novel_fid = int(novel_items[0]["flow_id"])

    exp_v2 = client.post(
        f"/api/v1/detection/runs/{run_v2_id}/explanations/flows/{novel_fid}",
        json={"nsamples": 64, "seed": 42},
    )
    assert exp_v2.status_code == 200
    exp_v2_body = exp_v2.json()
    assert exp_v2_body["category"] == "NOVEL_ATTACK"
    assert exp_v2_body["predicted_class"] == "PortScan"
    assert exp_v2_body["model"]["model_version_id"] == "v0002"
    assert exp_v2_body["model"]["inference_mode"] == "stage_b"

    assert (
        client.post(
            "/api/v1/models/lineages/lin_exp/rollback",
            headers=_BOB_HDR,
            json={"target_version_id": "v0001", "reason": "Rollback to v0001"},
        ).status_code
        == 200
    )
    assert client.post("/api/v1/models/load", json={"lineage_id": "lin_exp"}).status_code == 200

    post_stale = client.post(
        f"/api/v1/detection/runs/{run_v2_id}/explanations/flows/{novel_fid}",
        json={"nsamples": 64, "seed": 42},
    )
    assert post_stale.status_code == 409
    assert post_stale.json()["error"] == "EXPLANATION_MODEL_MISMATCH"

    get_hist_v2 = client.get(
        f"/api/v1/detection/runs/{run_v2_id}/explanations/flows/{novel_fid}",
        params={"nsamples": 64, "seed": 42},
    )
    assert get_hist_v2.status_code == 200
    assert get_hist_v2.json()["cache"]["cache_hit"] is True
    assert get_hist_v2.json()["model"]["model_version_id"] == "v0002"

    with session_factory() as db:
        run_row = db.query(DetectionRun).filter(DetectionRun.id == run_v2_id).first()
        assert run_row is not None and run_row.artifact_dir is not None
        summary_file = Path(test_settings.processed_data_dir) / run_row.artifact_dir / SUMMARY_FILENAME
        payload = json.loads(summary_file.read_text(encoding="utf-8"))
        payload.pop("provenance", None)
        summary_file.write_text(json.dumps(payload), encoding="utf-8")

    leg_get = client.get(
        f"/api/v1/detection/runs/{run_v2_id}/explanations/flows/{novel_fid}",
        params={"nsamples": 64, "seed": 42},
    )
    assert leg_get.status_code == 409
    assert leg_get.json()["error"] == "EXPLANATION_PROVENANCE_UNAVAILABLE"

    leg_post = client.post(
        f"/api/v1/detection/runs/{run_v2_id}/explanations/flows/{novel_fid}",
        json={"nsamples": 64, "seed": 42},
    )
    assert leg_post.status_code == 409
    assert leg_post.json()["error"] == "EXPLANATION_PROVENANCE_UNAVAILABLE"

def test_routes_concurrency_capacity_subgraph_limits_and_label_isolation(
    explain_routes_env: tuple[TestClient, Settings, sessionmaker[Session], dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, test_settings, session_factory, info = explain_routes_env
    assert client.post("/api/v1/models/load", json={"experiment_id": "exp_route_main"}).status_code == 200
    det = client.post("/api/v1/detection/runs", json={"dataset_id": info["query_ds_id"], "prediction_limit": 20})
    assert det.status_code == 200
    det_body = det.json()
    run_id = int(det_body["run_id"])
    fid_0 = int(det_body["predictions"]["items"][0]["flow_id"])
    fid_1 = int(det_body["predictions"]["items"][1]["flow_id"])

    with session_factory() as db:
        prep = (
            db.query(PreprocessingRun)
            .filter(PreprocessingRun.id == det_body["preprocessing_run_id"])
            .first()
        )
        assert prep is not None and prep.artifact_dir is not None
        lbl = Path(test_settings.processed_data_dir) / prep.artifact_dir / "labels.parquet"
        if lbl.exists():
            lbl.unlink()

    monkeypatch.setattr(test_settings, "max_explanation_subgraph_edges", 1)
    too_large = client.post(
        f"/api/v1/detection/runs/{run_id}/explanations/flows/{fid_0}",
        json={"nsamples": 64, "seed": 42},
    )
    assert too_large.status_code == 422
    assert too_large.json()["error"] == "EXPLANATION_SUBGRAPH_TOO_LARGE"
    monkeypatch.undo()

    entered = threading.Event()
    release = threading.Event()
    orig_explain = explainability_service_mod.explain_flow_prediction

    def _paused(*args: Any, **kwargs: Any) -> Any:
        entered.set()
        assert release.wait(timeout=15.0)
        return orig_explain(*args, **kwargs)

    monkeypatch.setattr(explainability_service_mod, "explain_flow_prediction", _paused)
    first_holder: dict[str, Any] = {}

    def _worker() -> None:
        first_holder["resp"] = client.post(
            f"/api/v1/detection/runs/{run_id}/explanations/flows/{fid_0}",
            json={"nsamples": 64, "seed": 42},
        )

    t = threading.Thread(target=_worker, daemon=True)
    t.start()
    assert entered.wait(timeout=15.0)

    busy_resp = client.post(
        f"/api/v1/detection/runs/{run_id}/explanations/flows/{fid_1}",
        json={"nsamples": 64, "seed": 42},
    )
    assert busy_resp.status_code == 503
    assert busy_resp.json()["error"] == "EXPLANATION_CAPACITY_EXHAUSTED"

    release.set()
    t.join(timeout=15.0)
    monkeypatch.undo()

    assert first_holder["resp"].status_code == 200
    after_release = client.post(
        f"/api/v1/detection/runs/{run_id}/explanations/flows/{fid_1}",
        json={"nsamples": 64, "seed": 42},
    )
    assert after_release.status_code == 200

def test_routes_h1_tampered_cache_payload_rejected_by_get_and_recomputed_by_post(
    explain_routes_env: tuple[TestClient, Settings, sessionmaker[Session], dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.services.explainability_service import EXPLANATIONS_SUBDIR

    client, test_settings, session_factory, info = explain_routes_env
    qds = info["query_ds_id"]

    assert client.post("/api/v1/models/load", json={"experiment_id": "exp_route_main"}).status_code == 200
    det = client.post("/api/v1/detection/runs", json={"dataset_id": qds, "prediction_limit": 50})
    assert det.status_code == 200
    det_body = det.json()
    run_id = int(det_body["run_id"])
    target_flow = int(det_body["predictions"]["items"][0]["flow_id"])

    post1 = client.post(
        f"/api/v1/detection/runs/{run_id}/explanations/flows/{target_flow}",
        json={"nsamples": 32, "seed": 42},
    )
    assert post1.status_code == 200
    body1 = post1.json()
    assert body1["cache"]["cache_hit"] is False
    assert len(body1["cache"]["payload_sha256"]) == 64

    with session_factory() as db:
        run_row = db.query(DetectionRun).filter(DetectionRun.id == run_id).first()
        assert run_row is not None and run_row.artifact_dir is not None
        cache_file = (
            Path(test_settings.processed_data_dir)
            / run_row.artifact_dir
            / EXPLANATIONS_SUBDIR
            / f"{body1['cache']['cache_key']}.json"
        )
    assert cache_file.exists()

    tampered = json.loads(cache_file.read_text(encoding="utf-8"))
    tampered["attributions"][0]["shap_value"] = float(tampered["attributions"][0]["shap_value"]) + 1.0
    tampered["category"] = "UNKNOWN" if tampered["category"] != "UNKNOWN" else "NORMAL"
    tampered_text = json.dumps(tampered)
    cache_file.write_text(tampered_text, encoding="utf-8")

    with monkeypatch.context() as mp:
        mp.setattr(
            shap_explainer_mod.shap,
            "KernelExplainer",
            lambda *a, **k: (_ for _ in ()).throw(AssertionError("GET must not invoke KernelExplainer")),
        )
        r_get = client.get(
            f"/api/v1/detection/runs/{run_id}/explanations/flows/{target_flow}",
            params={"nsamples": 32, "seed": 42},
        )
        assert r_get.status_code == 404
        assert r_get.json()["error"] == "EXPLANATION_NOT_FOUND"
    assert cache_file.read_text(encoding="utf-8") == tampered_text

    r_post2 = client.post(
        f"/api/v1/detection/runs/{run_id}/explanations/flows/{target_flow}",
        json={"nsamples": 32, "seed": 42},
    )
    assert r_post2.status_code == 200
    body2 = r_post2.json()
    assert body2["cache"]["cache_hit"] is False
    assert body2["category"] == body1["category"]
    assert body2["attributions"] == body1["attributions"]
    assert len(body2["cache"]["payload_sha256"]) == 64

    r_get_clean = client.get(
        f"/api/v1/detection/runs/{run_id}/explanations/flows/{target_flow}",
        params={"nsamples": 32, "seed": 42},
    )
    assert r_get_clean.status_code == 200
    assert r_get_clean.json()["cache"]["cache_hit"] is True
    assert r_get_clean.json()["cache"]["payload_sha256"] == body2["cache"]["payload_sha256"]

def test_routes_l2_running_detection_run_rejected_with_409(
    explain_routes_env: tuple[TestClient, Settings, sessionmaker[Session], dict[str, Any]],
) -> None:
    client, _test_settings, session_factory, info = explain_routes_env
    qds = info["query_ds_id"]

    assert client.post("/api/v1/models/load", json={"experiment_id": "exp_route_main"}).status_code == 200
    det = client.post("/api/v1/detection/runs", json={"dataset_id": qds, "prediction_limit": 50})
    assert det.status_code == 200
    det_body = det.json()
    target_flow = int(det_body["predictions"]["items"][0]["flow_id"])

    with session_factory() as db:
        running_run = DetectionRun(
            dataset_id=qds,
            graph_id=det_body["graph_id"],
            preprocessing_run_id=det_body["preprocessing_run_id"],
            run_number=998,
            experiment_id="exp_route_main",
            experiment_name="route_main",
            inference_mode="stage_a",
            zero_day_protocol="strict_unseen",
            threshold=0.5,
            status="running",
        )
        db.add(running_run)
        db.commit()
        running_run_id = int(running_run.id)

    r_post = client.post(
        f"/api/v1/detection/runs/{running_run_id}/explanations/flows/{target_flow}",
        json={},
    )
    assert r_post.status_code == 409
    assert r_post.json()["error"] == "DETECTION_RUN_NOT_COMPLETED"

    r_get = client.get(
        f"/api/v1/detection/runs/{running_run_id}/explanations/flows/{target_flow}",
    )
    assert r_get.status_code == 409
    assert r_get.json()["error"] == "DETECTION_RUN_NOT_COMPLETED"

def test_routes_l2_lifespan_startup_recovers_interrupted_explanations_and_preserves_valid_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import app.main as main_mod
    from app.services.explainability_service import EXPLANATIONS_SUBDIR

    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    experiments_dir = tmp_path / "experiments"
    checkpoints_dir = tmp_path / "checkpoints"
    versions_dir = tmp_path / "versions"
    for d in (raw_dir, processed_dir, experiments_dir, checkpoints_dir, versions_dir):
        d.mkdir(parents=True, exist_ok=True)

    train_csv = tmp_path / "train_life.csv"
    _write_canonical_csv(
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
            experiment_name="life_main",
            experiment_id="exp_life_main",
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

    db_path = tmp_path / "lifespan.db"
    engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
    session_factory = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)

    life_settings = Settings(
        environment="development",
        raw_data_dir=str(raw_dir),
        processed_data_dir=str(processed_dir),
        experiments_dir=str(experiments_dir),
        checkpoints_dir=str(checkpoints_dir),
        model_versions_dir=str(versions_dir),
        database_url=f"sqlite:///{db_path}",
        default_baseline_experiment_id=None,
    )

    query_bytes = _write_canonical_csv(
        tmp_path / "query_life.csv",
        [("BENIGN", 4, 1200), ("Web Attack - Brute Force", 4, 1320), ("PortScan", 4, 1440)],
    )
    with session_factory() as db:
        qds = _create_preprocessed_graph(
            db=db, settings=life_settings, filename="query_life.csv", raw_bytes=query_bytes
        )

    def _override_db() -> Generator[Session, None, None]:
        db = session_factory()
        try:
            yield db
        finally:
            db.close()

    monkeypatch.setattr(main_mod, "settings", life_settings)
    monkeypatch.setattr(main_mod, "SessionLocal", session_factory)
    monkeypatch.setattr(main_mod, "init_db", lambda: Base.metadata.create_all(bind=engine))
    app.dependency_overrides[get_settings] = lambda: life_settings
    app.dependency_overrides[get_db] = _override_db

    try:
        with TestClient(app) as client1:
            assert client1.post("/api/v1/models/load", json={"experiment_id": "exp_life_main"}).status_code == 200
            det = client1.post("/api/v1/detection/runs", json={"dataset_id": qds, "prediction_limit": 20})
            assert det.status_code == 200
            det_body = det.json()
            run_id = int(det_body["run_id"])
            flow_id = int(det_body["predictions"]["items"][0]["flow_id"])

            r_post = client1.post(
                f"/api/v1/detection/runs/{run_id}/explanations/flows/{flow_id}",
                json={"nsamples": 32, "seed": 42},
            )
            assert r_post.status_code == 200
            payload_sha = r_post.json()["cache"]["payload_sha256"]
            cache_key = r_post.json()["cache"]["cache_key"]

        with session_factory() as db:
            run_row = db.query(DetectionRun).filter(DetectionRun.id == run_id).first()
            assert run_row is not None and run_row.artifact_dir is not None
            exp_dir = processed_dir / run_row.artifact_dir / EXPLANATIONS_SUBDIR
        valid_cache = exp_dir / f"{cache_key}.json"
        abandoned_tmp = exp_dir / ".tmp_crashed_restart.json"
        abandoned_tmp.write_text('{"incomplete": true', encoding="utf-8")
        assert valid_cache.exists() and abandoned_tmp.exists()

        with TestClient(app) as client2:
            assert not abandoned_tmp.exists()
            assert valid_cache.exists()
            assert client2.get("/api/v1/models/status").json()["status"] == "unloaded"
            r_get = client2.get(
                f"/api/v1/detection/runs/{run_id}/explanations/flows/{flow_id}",
                params={"nsamples": 32, "seed": 42},
            )
            assert r_get.status_code == 200
            get_body = r_get.json()
            assert get_body["cache"]["cache_hit"] is True
            assert get_body["cache"]["payload_sha256"] == payload_sha
    finally:
        app.dependency_overrides.clear()
        engine.dispose()

def test_explain_route_cache_isolation_and_timeout_slot_release(
    explain_routes_env: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, test_settings, _, info = explain_routes_env
    assert client.post("/api/v1/models/load", json={"experiment_id": "exp_route_main"}).status_code == 200
    det = client.post("/api/v1/detection/runs", json={"dataset_id": info["query_ds_id"], "prediction_limit": 20})
    assert det.status_code == 200
    det_body = det.json()
    run_id = int(det_body["run_id"])
    flow_id = int(det_body["predictions"]["items"][0]["flow_id"])

    assert test_settings.max_explanation_subgraph_edges == 20000
    assert test_settings.max_explanation_subgraph_nodes == 40000
    assert test_settings.explanation_max_wall_time_sec == 105.0

    r_20k = client.post(
        f"/api/v1/detection/runs/{run_id}/explanations/flows/{flow_id}",
        json={"nsamples": 32, "seed": 42},
    )
    assert r_20k.status_code == 200
    key_20k = r_20k.json()["cache"]["cache_key"]

    monkeypatch.setattr(test_settings, "max_explanation_subgraph_edges", 2000)
    r_miss = client.get(
        f"/api/v1/detection/runs/{run_id}/explanations/flows/{flow_id}",
        params={"nsamples": 32, "seed": 42},
    )
    assert r_miss.status_code == 404

    monkeypatch.setattr(test_settings, "max_explanation_subgraph_edges", 20000)
    monkeypatch.setattr(test_settings, "explanation_eval_batch_size", 1)
    monkeypatch.setattr(test_settings, "explanation_max_wall_time_sec", 1e-6)
    r_timeout = client.post(
        f"/api/v1/detection/runs/{run_id}/explanations/flows/{flow_id}",
        json={"nsamples": 32, "seed": 42, "use_cache": False, "force_recompute": True},
    )
    assert r_timeout.status_code == 504
    assert r_timeout.json()["error"] == "EXPLANATION_TIMEOUT"

    monkeypatch.setattr(test_settings, "explanation_eval_batch_size", 64)
    monkeypatch.setattr(test_settings, "explanation_max_wall_time_sec", 105.0)
    r_after = client.post(
        f"/api/v1/detection/runs/{run_id}/explanations/flows/{flow_id}",
        json={"nsamples": 32, "seed": 42},
    )
    assert r_after.status_code == 200
    assert r_after.json()["cache"]["cache_key"] == key_20k
    assert r_after.json()["cache"]["cache_hit"] is True
