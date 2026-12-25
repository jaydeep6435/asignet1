
from __future__ import annotations

import hashlib
import json
import math
import shutil
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings
from app.core.exceptions import AppException
from app.database.base import Base
from app.ml import shap_explainer as shap_explainer_mod
from app.ml.baseline_pipeline import BaselineTrainingConfig, run_baseline_training
from app.models.detection import DetectionRun
from app.models.traffic import PreprocessingRun, TrafficDataset
from app.schemas.detection import RunDetectionRequest
from app.schemas.explainability import (
    DatasetGlobalExplainRequest,
    ExplainFlowRequest,
    ExplainGlobalRequest,
    MultiDatasetGlobalExplainRequest,
)
from app.services import global_explainability_service as global_svc_mod
from app.services.detection_service import SUMMARY_FILENAME, DetectionService
from app.services.explainability_service import (
    EXPLANATIONS_SUBDIR,
    GLOBAL_EXPLANATIONS_SUBDIR,
    ExplainabilityService,
)
from app.services.global_explainability_service import (
    GlobalExplainabilityService,
    compute_global_explanation_payload_sha256,
)
from app.services.graph_builder import build_dataset_graph
from app.services.model_lifecycle_service import ModelLifecycleManager
from app.services.preprocessing_service import canonicalize_dataset_to_parquet


def _write_csv(
    path: Path,
    specs: list[tuple[str, int, int]],
    *,
    hub_dst_ip: str | None = None,
    include_timestamps: bool = True,
) -> bytes:
    header = (
        "src_ip,dst_ip,src_port,dst_port,protocol,timestamp,flow_end_ts,"
        "flow_duration_sec,fwd_packets,bwd_packets,fwd_bytes,bwd_bytes,label\n"
        if include_timestamps
        else "src_ip,dst_ip,src_port,dst_port,protocol,"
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
            if hub_dst_ip is not None:
                dst = hub_dst_ip
            if include_timestamps:
                ts_start = 1_500_000_000 + ts_offset + k
                ts_end = ts_start + dur
                rows.append(
                    f"{src},{dst},{40000 + idx},{dport},{proto},{ts_start},{ts_end:.4f},"
                    f"{dur:.4f},{fpkt},{bpkt},{fbyt},{bbyt},{label}\n"
                )
            else:
                rows.append(
                    f"{src},{dst},{40000 + idx},{dport},{proto},"
                    f"{dur:.4f},{fpkt},{bpkt},{fbyt},{bbyt},{label}\n"
                )
            idx += 1
    raw_bytes = "".join(rows).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw_bytes)
    return raw_bytes

def _ingest_and_detect(
    *,
    db: Session,
    session_factory: sessionmaker[Session],
    settings: Settings,
    lifecycle: ModelLifecycleManager,
    filename: str,
    raw_bytes: bytes,
    deduplicate: bool = False,
) -> tuple[int, Any]:
    raw_path = Path(settings.raw_data_dir) / filename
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
    canonicalize_dataset_to_parquet(ds, settings, db, deduplicate=deduplicate)
    ds.status = "preprocessed"
    db.commit()
    build_dataset_graph(dataset_id=ds.id, settings=settings, db=db)
    det_res = DetectionService(session_factory=session_factory).run_detection(
        request=RunDetectionRequest(dataset_id=int(ds.id), prediction_limit=100),
        settings=settings,
        db=db,
        lifecycle_manager=lifecycle,
    )
    return int(ds.id), det_res

def _build_env(root: Path, *, exp_id: str = "exp_g", max_concurrent_explanations: int = 1) -> dict[str, Any]:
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
            experiment_name="global_test_exp",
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
    db_path = root / "global_svc.db"
    engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
    session_factory = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)
    settings = Settings(
        environment="development",
        raw_data_dir=str(raw_dir),
        processed_data_dir=str(processed_dir),
        experiments_dir=str(experiments_dir),
        checkpoints_dir=str(checkpoints_dir),
        model_versions_dir=str(versions_dir),
        database_url=f"sqlite:///{db_path}",
        max_concurrent_explanations=max_concurrent_explanations,
    )
    lifecycle = ModelLifecycleManager()
    lifecycle.load_model(experiment_id=exp_id, lineage_id=None, settings=settings, verify_checksums=True)
    return {
        "settings": settings,
        "engine": engine,
        "session_factory": session_factory,
        "lifecycle": lifecycle,
        "processed_dir": processed_dir,
        "experiments_dir": experiments_dir,
        "checkpoints_dir": checkpoints_dir,
    }

def test_global_service_single_embedding_pass_local_cache_reuse_and_no_label_leakage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = _build_env(tmp_path / "reuse")
    settings: Settings = env["settings"]
    sf = env["session_factory"]
    lifecycle: ModelLifecycleManager = env["lifecycle"]
    local_svc = ExplainabilityService()
    global_svc = GlobalExplainabilityService()

    try:
        with sf() as db:
            ds_id, det_res = _ingest_and_detect(
                db=db,
                session_factory=sf,
                settings=settings,
                lifecycle=lifecycle,
                filename="query.csv",
                raw_bytes=_write_csv(
                    tmp_path / "q.csv",
                    [("BENIGN", 5, 1000), ("Web Attack - Brute Force", 5, 1100), ("PortScan", 4, 1200)],
                ),
            )
            prep = db.query(PreprocessingRun).filter(PreprocessingRun.dataset_id == ds_id).first()
            assert prep is not None and prep.artifact_dir is not None
            labels_path = env["processed_dir"] / prep.artifact_dir / "labels.parquet"
            if labels_path.exists():
                labels_path.unlink()

            first_fid = int(det_res.predictions.items[0].flow_id)
            local_svc.explain_flow(
                run_id=int(det_res.run_id),
                flow_id=first_fid,
                request=ExplainFlowRequest(nsamples=32, seed=42),
                settings=settings,
                db=db,
                lifecycle_manager=lifecycle,
            )

            embed_calls = 0
            orig_extract = global_svc_mod.extract_edge_embeddings

            def _counting_extract(*args: Any, **kwargs: Any) -> Any:
                nonlocal embed_calls
                embed_calls += 1
                return orig_extract(*args, **kwargs)

            monkeypatch.setattr(global_svc_mod, "extract_edge_embeddings", _counting_extract)
            res = global_svc.explain_run_global(
                run_id=int(det_res.run_id),
                request=ExplainGlobalRequest(max_samples=6, min_stratum_samples=2, nsamples=32, seed=42),
                settings=settings,
                db=db,
                lifecycle_manager=lifecycle,
            )
            monkeypatch.undo()

            assert embed_calls == 1
            assert res.cache.cache_hit is False
            assert res.coverage.explained_flows == 6
            assert res.coverage.reused_local_cache_count >= 1
            assert res.coverage.newly_computed_count == (6 - res.coverage.reused_local_cache_count)
            assert res.signed_mean_status == "omitted_mixed_objectives"
            unk = next(c for c in res.by_category if c.category == "UNKNOWN")
            assert unk.predicted_class is None
            assert unk.is_confirmed_attack is False

            monkeypatch.setattr(
                shap_explainer_mod.shap,
                "KernelExplainer",
                lambda *a, **k: (_ for _ in ()).throw(AssertionError("Cache hit must not run KernelSHAP")),
            )
            res_hit = global_svc.explain_run_global(
                run_id=int(det_res.run_id),
                request=ExplainGlobalRequest(max_samples=6, min_stratum_samples=2, nsamples=32, seed=42),
                settings=settings,
                db=db,
                lifecycle_manager=lifecycle,
            )
            assert res_hit.cache.cache_hit is True
            assert res_hit.cache.payload_sha256 == res.cache.payload_sha256
    finally:
        env["engine"].dispose()

def test_global_service_oversized_subgraph_skip_partial_and_all_oversized_rejection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = _build_env(tmp_path / "oversize")
    settings: Settings = env["settings"]
    sf = env["session_factory"]
    lifecycle: ModelLifecycleManager = env["lifecycle"]
    global_svc = GlobalExplainabilityService()

    try:
        with sf() as db:
            _, det_res = _ingest_and_detect(
                db=db,
                session_factory=sf,
                settings=settings,
                lifecycle=lifecycle,
                filename="q_over.csv",
                raw_bytes=_write_csv(
                    tmp_path / "q_over.csv",
                    [("BENIGN", 5, 1000), ("Web Attack - Brute Force", 5, 1100)],
                ),
            )
            _, det_hub = _ingest_and_detect(
                db=db,
                session_factory=sf,
                settings=settings,
                lifecycle=lifecycle,
                filename="q_hub.csv",
                raw_bytes=_write_csv(
                    tmp_path / "q_hub.csv",
                    [("BENIGN", 4, 2000), ("Web Attack - Brute Force", 4, 2100)],
                    hub_dst_ip="10.99.99.1",
                ),
            )
            tiny_caps = settings.model_copy(
                update={"max_explanation_subgraph_nodes": 2, "max_explanation_subgraph_edges": 1}
            )
            with pytest.raises(AppException) as fail_exc:
                global_svc.explain_run_global(
                    run_id=int(det_hub.run_id),
                    request=ExplainGlobalRequest(max_samples=4, min_stratum_samples=2, nsamples=32, seed=42),
                    settings=tiny_caps,
                    db=db,
                    lifecycle_manager=lifecycle,
                )
            assert fail_exc.value.status_code == 422
            assert fail_exc.value.error_code == "GLOBAL_EXPLANATION_NO_VALID_SAMPLES"

            orig_explain_fn = global_svc_mod.explain_flow_prediction
            run_row = db.query(DetectionRun).filter(DetectionRun.id == int(det_res.run_id)).first()
            assert run_row is not None and run_row.artifact_dir is not None
            pred_df = pd.read_parquet(Path(settings.processed_data_dir) / run_row.artifact_dir / "predictions.parquet")
            cat_counts = {str(k): int(v) for k, v in pred_df["category"].astype(str).value_counts().to_dict().items()}
            per_cat_seen: dict[str, int] = {}

            def _skip_most_explain(*args: Any, **kwargs: Any) -> Any:
                cat = str(kwargs["expected_category"])
                per_cat_seen[cat] = per_cat_seen.get(cat, 0) + 1
                total_in_cat = cat_counts.get(cat, 1)
                skip_limit = 0 if total_in_cat <= 1 else (total_in_cat - 1)
                if per_cat_seen[cat] <= skip_limit:
                    raise AppException(
                        message="Simulated oversized hub subgraph",
                        status_code=422,
                        error_code="EXPLANATION_SUBGRAPH_TOO_LARGE",
                    )
                return orig_explain_fn(*args, **kwargs)

            monkeypatch.setattr(global_svc_mod, "explain_flow_prediction", _skip_most_explain)
            low_res = global_svc.explain_run_global(
                run_id=int(det_res.run_id),
                request=ExplainGlobalRequest(max_samples=4, min_stratum_samples=2, nsamples=32, seed=42),
                settings=settings,
                db=db,
                lifecycle_manager=lifecycle,
            )
            monkeypatch.undo()
            assert math.isclose(low_res.coverage.represented_population_coverage, 1.0, rel_tol=1e-9)
            assert low_res.coverage.oversized_subgraph_excluded_count >= 6
            assert low_res.coverage.oversized_subgraph_excluded_rate > 0.50
            assert low_res.coverage.coverage_status == "low_coverage"
            assert any("LOW COVERAGE WARNING" in note for note in low_res.limitations)
    finally:
        env["engine"].dispose()

def test_global_service_tamper_symlinks_provenance_and_capacity_safety(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = _build_env(tmp_path / "sec")
    settings: Settings = env["settings"]
    sf = env["session_factory"]
    lifecycle: ModelLifecycleManager = env["lifecycle"]
    global_svc = GlobalExplainabilityService()

    try:
        with sf() as db:
            ds_id, det_res = _ingest_and_detect(
                db=db,
                session_factory=sf,
                settings=settings,
                lifecycle=lifecycle,
                filename="q_sec.csv",
                raw_bytes=_write_csv(
                    tmp_path / "q_sec.csv",
                    [("BENIGN", 4, 1000), ("Web Attack - Brute Force", 4, 1100), ("PortScan", 4, 1200)],
                ),
            )
            req = ExplainGlobalRequest(max_samples=6, min_stratum_samples=2, nsamples=32, seed=42)
            res = global_svc.explain_run_global(
                run_id=int(det_res.run_id), request=req, settings=settings, db=db, lifecycle_manager=lifecycle
            )
            run_row = db.query(DetectionRun).filter(DetectionRun.id == int(det_res.run_id)).first()
            assert run_row is not None and run_row.artifact_dir is not None
            global_dir = env["processed_dir"] / run_row.artifact_dir / EXPLANATIONS_SUBDIR / GLOBAL_EXPLANATIONS_SUBDIR
            cache_file = global_dir / f"{res.cache.cache_key}.json"
            assert cache_file.exists()

            tampered = json.loads(cache_file.read_text(encoding="utf-8"))
            tampered["features"][0]["covered_population_weighted_mean_abs_shap"] += 0.5
            tampered_txt = json.dumps(tampered)
            cache_file.write_text(tampered_txt, encoding="utf-8")

            with pytest.raises(AppException) as get_exc:
                global_svc.get_cached_run_global_explanation(
                    run_id=int(det_res.run_id), max_samples=6, min_stratum_samples=2, nsamples=32, seed=42, settings=settings, db=db
                )
            assert get_exc.value.status_code == 404
            assert get_exc.value.error_code == "GLOBAL_EXPLANATION_NOT_FOUND"

            with lifecycle.acquire_explanation_slot(1):
                with pytest.raises(AppException) as cap_exc:
                    global_svc.explain_run_global(
                        run_id=int(det_res.run_id), request=req, settings=settings, db=db, lifecycle_manager=lifecycle
                    )
                assert cap_exc.value.status_code == 503
                assert cap_exc.value.error_code == "EXPLANATION_CAPACITY_EXHAUSTED"
            assert cache_file.read_text(encoding="utf-8") == tampered_txt

            repaired = global_svc.explain_run_global(
                run_id=int(det_res.run_id), request=req, settings=settings, db=db, lifecycle_manager=lifecycle
            )
            assert repaired.cache.cache_hit is False
            assert repaired.cache.payload_sha256 == compute_global_explanation_payload_sha256(repaired)

            ext_dir = tmp_path / "external_global"
            ext_dir.mkdir()
            ext_copy = ext_dir / "copy.json"
            ext_copy.write_text(cache_file.read_text(encoding="utf-8"), encoding="utf-8")
            cache_file.unlink()
            try:
                cache_file.symlink_to(ext_copy)
            except OSError as exc:
                pytest.skip(f"OS symlink privilege unavailable: {exc}")

            with pytest.raises(AppException) as sym_exc:
                global_svc.get_cached_run_global_explanation(
                    run_id=int(det_res.run_id), max_samples=6, min_stratum_samples=2, nsamples=32, seed=42, settings=settings, db=db
                )
            assert sym_exc.value.status_code == 400
            assert sym_exc.value.error_code == "INVALID_ARTIFACT_PATH"
            assert ext_copy.exists()
            cache_file.unlink()
            shutil.rmtree(global_dir)
            cache_dir_link = global_dir
            cache_dir_link.symlink_to(ext_dir, target_is_directory=True)
            with pytest.raises(AppException) as dir_sym_exc:
                global_svc.explain_run_global(
                    run_id=int(det_res.run_id), request=req, settings=settings, db=db, lifecycle_manager=lifecycle
                )
            assert dir_sym_exc.value.status_code == 400
            assert dir_sym_exc.value.error_code == "INVALID_ARTIFACT_PATH"
            cache_dir_link.unlink()

            summary_path = env["processed_dir"] / run_row.artifact_dir / SUMMARY_FILENAME
            orig_sum = summary_path.read_text(encoding="utf-8")
            no_prov = json.loads(orig_sum)
            no_prov.pop("provenance", None)
            summary_path.write_text(json.dumps(no_prov), encoding="utf-8")
            with pytest.raises(AppException) as leg_exc:
                global_svc.explain_run_global(
                    run_id=int(det_res.run_id), request=req, settings=settings, db=db, lifecycle_manager=lifecycle
                )
            assert leg_exc.value.status_code == 409
            assert leg_exc.value.error_code == "EXPLANATION_PROVENANCE_UNAVAILABLE"
            summary_path.write_text(orig_sum, encoding="utf-8")

            running_run = DetectionRun(
                dataset_id=ds_id,
                graph_id=run_row.graph_id,
                preprocessing_run_id=run_row.preprocessing_run_id,
                run_number=99,
                experiment_id=run_row.experiment_id,
                experiment_name=run_row.experiment_name,
                inference_mode="stage_a",
                zero_day_protocol="strict_unseen",
                threshold=run_row.threshold,
                status="running",
            )
            db.add(running_run)
            db.commit()
            with pytest.raises(AppException) as run_exc:
                global_svc.get_cached_run_global_explanation(run_id=int(running_run.id), settings=settings, db=db)
            assert run_exc.value.status_code == 409
            assert run_exc.value.error_code == "DETECTION_RUN_NOT_COMPLETED"
    finally:
        env["engine"].dispose()

def test_global_service_multi_dataset_pooling_screening_and_fail_closed_checks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = _build_env(tmp_path / "pool", exp_id="exp_pool")
    settings: Settings = env["settings"]
    sf = env["session_factory"]
    lifecycle: ModelLifecycleManager = env["lifecycle"]
    global_svc = GlobalExplainabilityService()

    other_train = tmp_path / "pool" / "other_train.csv"
    _write_csv(other_train, [("BENIGN", 18, 0), ("Web Attack - Brute Force", 18, 120), ("PortScan", 12, 300)])
    run_baseline_training(
        BaselineTrainingConfig(
            csv_path=other_train,
            dataset_profile="canonical_csv",
            label_column="label",
            experiment_name="other_global_exp",
            experiment_id="exp_pool_other",
            normal_labels=("BENIGN",),
            withheld_classes=("PortScan",),
            zero_day_protocol="strict_unseen",
            max_window_flows=20_000,
            min_window_flows=10,
            target_min_window_flows=10,
            min_distinct_classes=2,
            required_classes=("BENIGN", "Web Attack - Brute Force"),
            seed=77,
            split_seed=77,
            episode_seeds=(77,),
            epochs=2,
            max_negatives=128,
            k_shots=(1,),
            experiments_dir=env["experiments_dir"],
            checkpoints_dir=env["checkpoints_dir"],
        )
    )

    try:
        with sf() as db:
            ds1, det1 = _ingest_and_detect(
                db=db,
                session_factory=sf,
                settings=settings,
                lifecycle=lifecycle,
                filename="cap1.csv",
                raw_bytes=_write_csv(tmp_path / "c1.csv", [("BENIGN", 4, 1000), ("Web Attack - Brute Force", 4, 1100)]),
            )
            _ds2, det2 = _ingest_and_detect(
                db=db,
                session_factory=sf,
                settings=settings,
                lifecycle=lifecycle,
                filename="cap2.csv",
                raw_bytes=_write_csv(tmp_path / "c2.csv", [("BENIGN", 8, 5000), ("Web Attack - Brute Force", 8, 5100)]),
            )
            _ds_overlap, det_overlap = _ingest_and_detect(
                db=db,
                session_factory=sf,
                settings=settings,
                lifecycle=lifecycle,
                filename="cap_overlap.csv",
                raw_bytes=_write_csv(
                    tmp_path / "c_ov.csv",
                    [("BENIGN", 4, 1000), ("Web Attack - Brute Force", 2, 9000)],
                ),
            )
            build_dataset_graph(dataset_id=ds1, settings=settings, db=db)
            det1_second_graph = DetectionService(session_factory=sf).run_detection(
                request=RunDetectionRequest(dataset_id=ds1, prediction_limit=50),
                settings=settings,
                db=db,
                lifecycle_manager=lifecycle,
            )

            monkeypatch.setattr(
                shap_explainer_mod.shap,
                "KernelExplainer",
                lambda *a, **k: (_ for _ in ()).throw(AssertionError("Dataset POST must never run KernelSHAP")),
            )
            with pytest.raises(AppException) as miss_pool:
                global_svc.pool_multi_dataset_globals(
                    request=MultiDatasetGlobalExplainRequest(run_ids=[int(det1.run_id), int(det2.run_id)], nsamples=32, max_samples=6, min_stratum_samples=2, seed=42),
                    settings=settings,
                    db=db,
                )
            assert miss_pool.value.status_code == 404
            assert miss_pool.value.error_code == "GLOBAL_EXPLANATION_NOT_FOUND"
            monkeypatch.undo()

            req_cfg = ExplainGlobalRequest(max_samples=6, min_stratum_samples=2, nsamples=32, seed=42)
            r1 = global_svc.explain_run_global(
                run_id=int(det1.run_id), request=req_cfg, settings=settings, db=db, lifecycle_manager=lifecycle
            )
            r2 = global_svc.explain_run_global(
                run_id=int(det2.run_id), request=req_cfg, settings=settings, db=db, lifecycle_manager=lifecycle
            )
            global_svc.explain_run_global(
                run_id=int(det_overlap.run_id), request=req_cfg, settings=settings, db=db, lifecycle_manager=lifecycle
            )
            global_svc.explain_run_global(
                run_id=int(det1_second_graph.run_id), request=req_cfg, settings=settings, db=db, lifecycle_manager=lifecycle
            )

            pooled = global_svc.pool_multi_dataset_globals(
                request=MultiDatasetGlobalExplainRequest(
                    run_ids=[int(det1.run_id), int(det2.run_id)],
                    max_samples=6,
                    min_stratum_samples=2,
                    nsamples=32,
                    seed=42,
                ),
                settings=settings,
                db=db,
            )
            assert pooled.pooling_semantics == "screened_non_overlapping_traffic_populations"
            assert pooled.population_screening_status == "screened_non_overlapping"
            assert pooled.quantiles_status == "run_level_only_non_additive"
            assert pooled.coverage.total_population_flows == (r1.coverage.total_population_flows + r2.coverage.total_population_flows)
            assert pooled.features[0].median_abs_shap is None

            lifecycle.unload_model()
            got_corpus = global_svc.get_cached_corpus_global_explanation(
                corpus_cache_key=pooled.cache.cache_key, settings=settings, db=db
            )
            assert got_corpus.cache.cache_hit is True
            assert got_corpus.cache.payload_sha256 == pooled.cache.payload_sha256

            with pytest.raises(AppException) as same_ds_exc:
                global_svc.pool_multi_dataset_globals(
                    request=MultiDatasetGlobalExplainRequest(
                        run_ids=[int(det1.run_id), int(det1_second_graph.run_id)],
                        max_samples=6,
                        min_stratum_samples=2,
                        nsamples=32,
                        seed=42,
                    ),
                    settings=settings,
                    db=db,
                )
            assert same_ds_exc.value.status_code == 409
            assert same_ds_exc.value.error_code == "OVERLAPPING_RUN_POPULATIONS"

            with pytest.raises(AppException) as single_multi_exc:
                global_svc.explain_dataset_global(
                    dataset_id=ds1,
                    request=DatasetGlobalExplainRequest(run_ids=[int(det1.run_id), int(det1_second_graph.run_id)]),
                    settings=settings,
                    db=db,
                )
            assert single_multi_exc.value.status_code == 409
            assert single_multi_exc.value.error_code == "OVERLAPPING_RUN_POPULATIONS"

            with pytest.raises(AppException) as ov_tuple_exc:
                global_svc.pool_multi_dataset_globals(
                    request=MultiDatasetGlobalExplainRequest(
                        run_ids=[int(det1.run_id), int(det_overlap.run_id)],
                        max_samples=6,
                        min_stratum_samples=2,
                        nsamples=32,
                        seed=42,
                    ),
                    settings=settings,
                    db=db,
                )
            assert ov_tuple_exc.value.status_code == 409
            assert ov_tuple_exc.value.error_code == "OVERLAPPING_RUN_POPULATIONS"

            lifecycle.load_model(
                experiment_id="exp_pool", lineage_id=None, settings=settings, verify_checksums=True
            )
            _ds_alt_cfg, det_alt_cfg = _ingest_and_detect(
                db=db,
                session_factory=sf,
                settings=settings,
                lifecycle=lifecycle,
                filename="cap_alt_cfg.csv",
                raw_bytes=_write_csv(tmp_path / "c_alt.csv", [("BENIGN", 4, 15000), ("Web Attack - Brute Force", 4, 15100)]),
                deduplicate=True,
            )
            global_svc.explain_run_global(
                run_id=int(det_alt_cfg.run_id), request=req_cfg, settings=settings, db=db, lifecycle_manager=lifecycle
            )
            with pytest.raises(AppException) as cfg_exc:
                global_svc.pool_multi_dataset_globals(
                    request=MultiDatasetGlobalExplainRequest(
                        run_ids=[int(det1.run_id), int(det_alt_cfg.run_id)],
                        max_samples=6,
                        min_stratum_samples=2,
                        nsamples=32,
                        seed=42,
                    ),
                    settings=settings,
                    db=db,
                )
            assert cfg_exc.value.status_code == 409
            assert cfg_exc.value.error_code == "OVERLAPPING_RUN_POPULATIONS"

            _ds_nots, det_nots = _ingest_and_detect(
                db=db,
                session_factory=sf,
                settings=settings,
                lifecycle=lifecycle,
                filename="cap_nots.csv",
                raw_bytes=_write_csv(
                    tmp_path / "c_nots.csv",
                    [("BENIGN", 4, 18000), ("Web Attack - Brute Force", 4, 18100)],
                    include_timestamps=False,
                ),
            )
            global_svc.explain_run_global(
                run_id=int(det_nots.run_id), request=req_cfg, settings=settings, db=db, lifecycle_manager=lifecycle
            )
            with pytest.raises(AppException) as ts_exc:
                global_svc.pool_multi_dataset_globals(
                    request=MultiDatasetGlobalExplainRequest(
                        run_ids=[int(det1.run_id), int(det_nots.run_id)],
                        max_samples=6,
                        min_stratum_samples=2,
                        nsamples=32,
                        seed=42,
                    ),
                    settings=settings,
                    db=db,
                )
            assert ts_exc.value.status_code == 409
            assert ts_exc.value.error_code == "OVERLAPPING_RUN_POPULATIONS"

            lifecycle.load_model(
                experiment_id="exp_pool_other", lineage_id=None, settings=settings, verify_checksums=True
            )
            _ds3, det3 = _ingest_and_detect(
                db=db,
                session_factory=sf,
                settings=settings,
                lifecycle=lifecycle,
                filename="cap3_other_model.csv",
                raw_bytes=_write_csv(tmp_path / "c3.csv", [("BENIGN", 4, 8000), ("Web Attack - Brute Force", 4, 8100)]),
            )
            global_svc.explain_run_global(
                run_id=int(det3.run_id), request=req_cfg, settings=settings, db=db, lifecycle_manager=lifecycle
            )
            with pytest.raises(AppException) as mod_exc:
                global_svc.pool_multi_dataset_globals(
                    request=MultiDatasetGlobalExplainRequest(
                        run_ids=[int(det1.run_id), int(det3.run_id)],
                        max_samples=6,
                        min_stratum_samples=2,
                        nsamples=32,
                        seed=42,
                    ),
                    settings=settings,
                    db=db,
                )
            assert mod_exc.value.status_code == 409
            assert mod_exc.value.error_code == "INCOMPATIBLE_MODEL_PROVENANCE"
    finally:
        env["engine"].dispose()
