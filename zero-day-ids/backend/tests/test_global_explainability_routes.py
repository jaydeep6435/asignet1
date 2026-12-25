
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

import app.main as main_mod
from app.core.config import Settings, get_settings
from app.database.base import Base
from app.database.session import get_db
from app.main import app
from app.ml import shap_explainer as shap_explainer_mod
from app.ml.baseline_pipeline import BaselineTrainingConfig, run_baseline_training
from app.models.detection import DetectionRun
from app.models.traffic import PreprocessingRun, TrafficDataset
from app.services.explainability_service import (
    CORPUS_GLOBAL_EXPLANATIONS_SUBDIR,
    DATASET_GLOBAL_EXPLANATIONS_SUBDIR,
    EXPLANATIONS_SUBDIR,
    GLOBAL_EXPLANATIONS_SUBDIR,
)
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

def _create_graph(db: Session, settings: Settings, filename: str, raw_bytes: bytes) -> int:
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
def global_routes_env(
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

    train_csv = tmp_path / "train.csv"
    _write_csv(train_csv, [("BENIGN", 18, 0), ("Web Attack - Brute Force", 18, 120), ("PortScan", 12, 300)])
    for exp_id, exp_name, seed in (
        ("exp_gr_main", "gr_main", 42),
        ("exp_gr_other", "gr_other", 77),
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

    db_path = tmp_path / "global_routes.db"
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

    adapt_bytes = _write_csv(
        tmp_path / "adapt.csv",
        [("BENIGN", 8, 600), ("Web Attack - Brute Force", 8, 720), ("PortScan", 12, 900)],
    )
    query1_bytes = _write_csv(
        tmp_path / "q1.csv",
        [("BENIGN", 4, 1200), ("Web Attack - Brute Force", 4, 1320), ("PortScan", 4, 1440)],
    )
    query2_bytes = _write_csv(
        tmp_path / "q2.csv",
        [("BENIGN", 6, 3200), ("Web Attack - Brute Force", 6, 3320)],
    )

    with session_factory() as db:
        adapt_ds = _create_graph(db, test_settings, "adapt.csv", adapt_bytes)
        q1_ds = _create_graph(db, test_settings, "q1.csv", query1_bytes)
        q2_ds = _create_graph(db, test_settings, "q2.csv", query2_bytes)
        adapt_prep = (
            db.query(PreprocessingRun)
            .filter(PreprocessingRun.dataset_id == adapt_ds)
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

    monkeypatch.setattr(main_mod, "settings", test_settings)
    monkeypatch.setattr(main_mod, "SessionLocal", session_factory)
    monkeypatch.setattr(main_mod, "init_db", lambda: Base.metadata.create_all(bind=engine))
    app.dependency_overrides[get_settings] = lambda: test_settings
    app.dependency_overrides[get_db] = _override_db

    with TestClient(app) as client:
        yield client, test_settings, session_factory, {
            "adapt_ds": adapt_ds,
            "q1_ds": q1_ds,
            "q2_ds": q2_ds,
            "by_cls": by_cls,
        }

    app.dependency_overrides.clear()
    engine.dispose()

def test_routes_global_stage_a_run_dataset_historical_get_and_status_409(
    global_routes_env: tuple[TestClient, Settings, sessionmaker[Session], dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, test_settings, session_factory, info = global_routes_env
    q1 = info["q1_ds"]

    assert client.post("/api/v1/detection/runs/1/explanations/global", json={}).json()["error"] == "MODEL_NOT_LOADED"
    assert client.post("/api/v1/models/load", json={"experiment_id": "exp_gr_main"}).status_code == 200
    det = client.post("/api/v1/detection/runs", json={"dataset_id": q1, "prediction_limit": 50})
    assert det.status_code == 200
    det_body = det.json()
    run_id = int(det_body["run_id"])

    post_r = client.post(
        f"/api/v1/detection/runs/{run_id}/explanations/global",
        json={"max_samples": 6, "min_stratum_samples": 2, "nsamples": 32, "seed": 42},
    )
    assert post_r.status_code == 200
    body = post_r.json()
    assert body["cache"]["cache_hit"] is False
    assert len(body["features"]) == 39
    assert len(body["groups"]) == 6
    assert test_settings.processed_data_dir not in post_r.text
    assert test_settings.experiments_dir not in post_r.text

    ds_post = client.post(
        f"/api/v1/detection/datasets/{q1}/explanations/global",
        json={"max_samples": 6, "min_stratum_samples": 2, "nsamples": 32, "seed": 42},
    )
    assert ds_post.status_code == 200
    assert ds_post.json()["pooling_semantics"] == "single_run_for_dataset"
    assert ds_post.json()["run_ids"] == [run_id]

    det_dup = client.post("/api/v1/detection/runs", json={"dataset_id": q1, "prediction_limit": 50}).json()
    dup_resp = client.post(
        f"/api/v1/detection/datasets/{q1}/explanations/global",
        json={"run_ids": [run_id, int(det_dup["run_id"])]},
    )
    assert dup_resp.status_code == 409
    assert dup_resp.json()["error"] == "OVERLAPPING_RUN_POPULATIONS"

    with session_factory() as db:
        for idx, bad_status in enumerate(("running", "failed")):
            bad_run = DetectionRun(
                dataset_id=q1,
                graph_id=det_body["graph_id"],
                preprocessing_run_id=det_body["preprocessing_run_id"],
                run_number=900 + idx,
                experiment_id="exp_gr_main",
                experiment_name="gr_main",
                inference_mode="stage_a",
                zero_day_protocol="strict_unseen",
                threshold=0.5,
                status=bad_status,
            )
            db.add(bad_run)
            db.commit()
            for method_res in (
                client.post(f"/api/v1/detection/runs/{bad_run.id}/explanations/global", json={}),
                client.get(f"/api/v1/detection/runs/{bad_run.id}/explanations/global"),
            ):
                assert method_res.status_code == 409
                assert method_res.json()["error"] == "DETECTION_RUN_NOT_COMPLETED"

    assert client.post("/api/v1/models/unload").status_code == 200
    monkeypatch.setattr(
        shap_explainer_mod.shap,
        "KernelExplainer",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("Historical GET must not run KernelSHAP")),
    )
    r_get = client.get(
        f"/api/v1/detection/runs/{run_id}/explanations/global",
        params={"max_samples": 6, "min_stratum_samples": 2, "nsamples": 32, "seed": 42},
    )
    assert r_get.status_code == 200
    assert r_get.json()["cache"]["cache_hit"] is True

    ds_get = client.get(
        f"/api/v1/detection/datasets/{q1}/explanations/global",
        params={"run_id": run_id, "max_samples": 6, "min_stratum_samples": 2, "nsamples": 32, "seed": 42},
    )
    assert ds_get.status_code == 200
    assert ds_get.json()["cache"]["cache_hit"] is True

    assert client.post("/api/v1/models/load", json={"experiment_id": "exp_gr_other"}).status_code == 200
    mismatch_post = client.post(
        f"/api/v1/detection/runs/{run_id}/explanations/global",
        json={"max_samples": 6, "min_stratum_samples": 2, "nsamples": 32, "seed": 42},
    )
    assert mismatch_post.status_code == 409
    assert mismatch_post.json()["error"] == "EXPLANATION_MODEL_MISMATCH"

def test_routes_stage_b_comparison_corpus_pooling_and_lifespan_recovery(
    global_routes_env: tuple[TestClient, Settings, sessionmaker[Session], dict[str, Any]],
) -> None:
    client, test_settings, session_factory, info = global_routes_env
    adapt_ds = info["adapt_ds"]
    q1 = info["q1_ds"]
    q2 = info["q2_ds"]
    by_cls = info["by_cls"]

    assert client.post("/api/v1/models/load", json={"experiment_id": "exp_gr_main"}).status_code == 200
    det_a1 = client.post("/api/v1/detection/runs", json={"dataset_id": q1, "prediction_limit": 50}).json()
    det_a2 = client.post("/api/v1/detection/runs", json={"dataset_id": q2, "prediction_limit": 50}).json()
    run_a1 = int(det_a1["run_id"])
    run_a2 = int(det_a2["run_id"])

    cfg_params = {"max_samples": 6, "min_stratum_samples": 2, "nsamples": 32, "seed": 42}
    assert client.post(f"/api/v1/detection/runs/{run_a1}/explanations/global", json=cfg_params).status_code == 200
    assert client.post(f"/api/v1/detection/runs/{run_a2}/explanations/global", json=cfg_params).status_code == 200

    corpus_post = client.post(
        "/api/v1/detection/explanations/global/datasets",
        json={"run_ids": [run_a1, run_a2], **cfg_params},
    )
    assert corpus_post.status_code == 200
    corpus_body = corpus_post.json()
    assert corpus_body["pooling_semantics"] == "screened_non_overlapping_traffic_populations"
    corpus_key = corpus_body["cache"]["cache_key"]

    assert (
        client.post(
            "/api/v1/models/lineages",
            headers=_ALICE_HDR,
            json={"lineage_id": "lin_global", "experiment_id": "exp_gr_main"},
        ).status_code
        == 201
    )
    prop = client.post(
        "/api/v1/models/adaptations",
        headers=_ALICE_HDR,
        json={
            "lineage_id": "lin_global",
            "new_class_name": "PortScan",
            "support_dataset_id": adapt_ds,
            "support_flow_ids": by_cls["PortScan"][:6],
            "evaluation_dataset_id": adapt_ds,
            "evaluation_flow_ids": by_cls["BENIGN"][:6]
            + by_cls["Web Attack - Brute Force"][:6]
            + by_cls["PortScan"][6:12],
            "reason": "Promote PortScan for global Stage B test",
        },
    )
    assert prop.status_code == 201
    prop_uuid = prop.json()["proposal_uuid"]
    assert (
        client.post(
            f"/api/v1/models/adaptations/{prop_uuid}/approve",
            headers=_BOB_HDR,
            json={"reason": "Verified M4.3.3 Stage B", "activate": True},
        ).status_code
        == 200
    )

    det_b1 = client.post("/api/v1/detection/runs", json={"dataset_id": q1, "prediction_limit": 50}).json()
    run_b1 = int(det_b1["run_id"])
    assert client.post(f"/api/v1/detection/runs/{run_b1}/explanations/global", json=cfg_params).status_code == 200

    assert (
        client.post("/api/v1/models/load", json={"experiment_id": "exp_gr_main"}).status_code == 200
    )
    assert (
        client.post(
            f"/api/v1/detection/datasets/{q1}/explanations/global",
            json={"inference_mode": "stage_a", **cfg_params},
        ).status_code
        == 200
    )

    assert client.post("/api/v1/models/unload").status_code == 200
    cmp_resp = client.get(
        f"/api/v1/detection/runs/{run_a1}/explanations/global/compare/{run_b1}",
        params=cfg_params,
    )
    assert cmp_resp.status_code == 200
    cmp_body = cmp_resp.json()
    assert cmp_body["same_dataset"] is True
    assert cmp_body["baseline_inference_mode"] == "stage_a"
    assert cmp_body["candidate_inference_mode"] == "stage_b"
    assert len(cmp_body["feature_deltas"]) == 39
    assert len(cmp_body["group_deltas"]) == 6
    assert len(cmp_body["unknown_to_novel_transitions"]) >= 1
    assert cmp_body["unknown_to_novel_transitions"][0]["novel_class_name"] == "PortScan"
    assert cmp_body["unknown_to_novel_transitions"][0]["stage_a_unknown_objective"] == "unknown_rejection_deficit"
    assert cmp_body["unknown_to_novel_transitions"][0]["stage_b_novel_objective"] == "predicted_similarity"

    corpus_get = client.get(f"/api/v1/detection/explanations/global/datasets/{corpus_key}")
    assert corpus_get.status_code == 200
    assert corpus_get.json()["cache"]["cache_hit"] is True

    with session_factory() as db:
        row_a1 = db.query(DetectionRun).filter(DetectionRun.id == run_a1).first()
        assert row_a1 is not None and row_a1.artifact_dir is not None
        proc_root = Path(test_settings.processed_data_dir)
        tmp_files = [
            proc_root / row_a1.artifact_dir / EXPLANATIONS_SUBDIR / GLOBAL_EXPLANATIONS_SUBDIR / ".tmp_abandoned_run.json",
            proc_root / f"dataset_{q1}" / DATASET_GLOBAL_EXPLANATIONS_SUBDIR / ".tmp_abandoned_ds.json",
            proc_root / DATASET_GLOBAL_EXPLANATIONS_SUBDIR / CORPUS_GLOBAL_EXPLANATIONS_SUBDIR / ".tmp_abandoned_corpus.json",
        ]
    for tf in tmp_files:
        tf.parent.mkdir(parents=True, exist_ok=True)
        tf.write_text("{incomplete", encoding="utf-8")

    with TestClient(app) as client_restarted:
        for tf in tmp_files:
            assert not tf.exists()
        assert (
            client_restarted.get(
                f"/api/v1/detection/runs/{run_a1}/explanations/global", params=cfg_params
            ).status_code
            == 200
        )
        assert client_restarted.get(f"/api/v1/detection/explanations/global/datasets/{corpus_key}").status_code == 200

def test_global_shap_background_job_progress_dedup_concurrency_and_recovery(
    global_routes_env: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import threading
    import time

    from app.services import global_explainability_service as ges_mod

    client, _test_settings, _session_factory, info = global_routes_env
    assert client.post("/api/v1/models/load", json={"experiment_id": "exp_gr_main"}).status_code == 200
    det1 = client.post("/api/v1/detection/runs", json={"dataset_id": info["q1_ds"], "prediction_limit": 20})
    det2 = client.post("/api/v1/detection/runs", json={"dataset_id": info["q2_ds"], "prediction_limit": 20})
    assert det1.status_code == 200 and det2.status_code == 200
    run1 = int(det1.json()["run_id"])
    run2 = int(det2.json()["run_id"])

    gate_started = threading.Event()
    gate_release = threading.Event()
    orig_explain_flow = ges_mod.explain_flow_prediction

    def _gated_explain_flow(*args: Any, **kwargs: Any) -> Any:
        gate_started.set()
        assert gate_release.wait(timeout=15.0)
        return orig_explain_flow(*args, **kwargs)

    monkeypatch.setattr(ges_mod, "explain_flow_prediction", _gated_explain_flow)

    payload = {"max_samples": 4, "min_stratum_samples": 1, "nsamples": 32, "seed": 42}
    sub = client.post(f"/api/v1/detection/runs/{run1}/explanations/global/jobs", json=payload)
    assert sub.status_code == 202
    sub_body = sub.json()
    job_id = sub_body["job_id"]
    assert sub_body["status"] in {"queued", "running"}
    assert sub_body["total_flows"] > 0
    assert sub_body["deduplicated"] is False

    assert gate_started.wait(timeout=10.0)

    dup = client.post(f"/api/v1/detection/runs/{run1}/explanations/global/jobs", json=payload)
    assert dup.status_code == 202
    assert dup.json()["job_id"] == job_id
    assert dup.json()["deduplicated"] is True

    busy = client.post(f"/api/v1/detection/runs/{run2}/explanations/global/jobs", json=payload)
    assert busy.status_code == 503
    assert busy.json()["error"] == "EXPLANATION_CAPACITY_EXHAUSTED"

    latest = client.get(f"/api/v1/detection/runs/{run1}/explanations/global/jobs")
    assert latest.status_code == 200
    assert latest.json()["job_id"] == job_id
    assert latest.json()["status"] == "running"

    gate_release.set()

    final_body: dict[str, Any] | None = None
    for _ in range(120):
        poll = client.get(f"/api/v1/detection/runs/{run1}/explanations/global/jobs/{job_id}")
        assert poll.status_code == 200
        body = poll.json()
        if body["status"] == "completed":
            final_body = body
            break
        assert body["status"] in {"queued", "running"}
        time.sleep(0.1)

    assert final_body is not None
    assert final_body["completed_flows"] == final_body["total_flows"]
    assert final_body["result"] is not None
    assert final_body["result"]["coverage"]["explained_flows"] == final_body["completed_flows"]

    assert client.post("/api/v1/models/unload").status_code == 200
    rec = client.get(
        f"/api/v1/detection/runs/{run1}/explanations/global",
        params={"max_samples": 4, "min_stratum_samples": 1, "nsamples": 32, "seed": 42},
    )
    assert rec.status_code == 200
    assert rec.json()["cache"]["cache_hit"] is True

def test_global_shap_background_job_failure_releases_slot(
    global_routes_env: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import time

    from app.services import global_explainability_service as ges_mod

    client, _test_settings, _session_factory, info = global_routes_env
    assert client.post("/api/v1/models/load", json={"experiment_id": "exp_gr_main"}).status_code == 200
    det1 = client.post("/api/v1/detection/runs", json={"dataset_id": info["q1_ds"], "prediction_limit": 20})
    assert det1.status_code == 200
    run1 = int(det1.json()["run_id"])

    orig_explain_flow = ges_mod.explain_flow_prediction

    def _boom(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("synthetic worker failure")

    monkeypatch.setattr(ges_mod, "explain_flow_prediction", _boom)
    payload = {"max_samples": 4, "min_stratum_samples": 1, "nsamples": 32, "seed": 43}
    sub = client.post(f"/api/v1/detection/runs/{run1}/explanations/global/jobs", json=payload)
    assert sub.status_code == 202
    job_id = sub.json()["job_id"]

    failed_body: dict[str, Any] | None = None
    for _ in range(80):
        poll = client.get(f"/api/v1/detection/runs/{run1}/explanations/global/jobs/{job_id}")
        assert poll.status_code == 200
        if poll.json()["status"] == "failed":
            failed_body = poll.json()
            break
        time.sleep(0.05)

    assert failed_body is not None
    assert failed_body["error_code"] == "GLOBAL_EXPLANATION_JOB_FAILED"
    assert "synthetic worker failure" in (failed_body["error_message"] or "")

    monkeypatch.setattr(ges_mod, "explain_flow_prediction", orig_explain_flow)
    retry = client.post(f"/api/v1/detection/runs/{run1}/explanations/global/jobs", json=payload)
    assert retry.status_code == 202
    retry_id = retry.json()["job_id"]
    for _ in range(120):
        poll2 = client.get(f"/api/v1/detection/runs/{run1}/explanations/global/jobs/{retry_id}")
        assert poll2.status_code == 200
        if poll2.json()["status"] == "completed":
            break
        time.sleep(0.1)
    assert poll2.json()["status"] == "completed"
