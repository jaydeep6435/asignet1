
from __future__ import annotations

import copy
from collections.abc import Generator
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from sqlalchemy import create_engine
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings
from app.core.exceptions import AppException
from app.database.base import Base
from app.ml import graph_dataset as graph_dataset_mod
from app.ml.baseline_pipeline import BaselineTrainingConfig, run_baseline_training
from app.models.detection import DetectionRun
from app.models.traffic import PreprocessingRun, TrafficDataset, TrafficGraph
from app.schemas.detection import RunDetectionRequest
from app.services import detection_service as detection_service_mod
from app.services.detection_service import (
    PREDICTIONS_FILENAME,
    DetectionService,
    recover_interrupted_detections,
)
from app.services.graph_builder import build_dataset_graph
from app.services.model_lifecycle_service import ModelLifecycleManager
from app.services.preprocessing_service import canonicalize_dataset_to_parquet


def _write_cic_csv(path: Path, *, count_each: int = 16) -> Path:
    header = (
        " Source IP , Destination IP , Source Port , Destination Port , Protocol ,"
        " Timestamp , Flow Duration , Total Fwd Packets , Total Backward Packets ,"
        " Total Length of Fwd Packets , Total Length of Bwd Packets ,"
        " Flow IAT Mean , Fwd Header Length , Fwd Header Length , Label \n"
    )
    rows: list[str] = [header]
    specs = [
        ("BENIGN", count_each, 80, "03/07/2017 09:00:"),
        ("Web Attack \u2013 Brute Force", count_each, 443, "03/07/2017 09:02:"),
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

def _write_unlabeled_query_csv(path: Path, *, n_rows: int = 12, ood_scale: float = 1.0) -> Path:
    header = (
        "src_ip,dst_ip,src_port,dst_port,protocol,flow_duration_sec,"
        "fwd_packets,bwd_packets,fwd_bytes,bwd_bytes\n"
    )
    rows: list[str] = [header]
    for k in range(n_rows):
        rows.append(
            f"10.20.0.{(k % 4) + 1},192.168.50.{(k % 3) + 10},{40000 + k},{80 if k % 2 == 0 else 443},"
            f"TCP,{0.5 * ood_scale:.4f},{int(5 * ood_scale)},{int(2 * ood_scale)},"
            f"{int(500 * ood_scale)},{int(200 * ood_scale)}\n"
        )
    path.write_text("".join(rows), encoding="utf-8")
    return path

def _register_dataset(
    db: Session,
    *,
    raw_dir: Path,
    source_file: Path,
    file_hash_suffix: str,
    status_val: str = "uploaded",
) -> TrafficDataset:
    stored = raw_dir / source_file.name
    stored.write_bytes(source_file.read_bytes())
    dataset = TrafficDataset(
        filename=source_file.name,
        stored_path=str(stored),
        file_hash=f"{file_hash_suffix:0<64}"[:64],
        file_type="csv",
        file_size_bytes=stored.stat().st_size,
        status=status_val,
    )
    db.add(dataset)
    db.commit()
    db.refresh(dataset)
    return dataset

def _preprocess_for_test(
    dataset: TrafficDataset,
    settings: Settings,
    db: Session,
    **kwargs: Any,
) -> PreprocessingRun:
    run = canonicalize_dataset_to_parquet(dataset, settings, db, **kwargs)
    dataset.status = "preprocessed"
    db.commit()
    db.refresh(dataset)
    return run

@pytest.fixture()
def detection_env(
    tmp_path: Path,
) -> Generator[
    tuple[Settings, sessionmaker[Session], ModelLifecycleManager, DetectionService],
    None,
    None,
]:
    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    experiments_dir = tmp_path / "experiments"
    checkpoints_dir = tmp_path / "checkpoints"
    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    train_csv = _write_cic_csv(tmp_path / "train_cic.csv")
    run_baseline_training(
        BaselineTrainingConfig(
            csv_path=train_csv,
            dataset_profile="cic_ids2017_traffic_labelling",
            experiment_name="det_baseline",
            experiment_id="exp_det_v1",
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
            experiments_dir=experiments_dir,
            checkpoints_dir=checkpoints_dir,
        )
    )
    run_baseline_training(
        BaselineTrainingConfig(
            csv_path=train_csv,
            dataset_profile="cic_ids2017_traffic_labelling",
            experiment_name="det_baseline_alt",
            experiment_id="exp_det_v2",
            normal_labels=("BENIGN",),
            withheld_classes=("PortScan",),
            zero_day_protocol="strict_unseen",
            max_window_flows=20_000,
            min_window_flows=10,
            target_min_window_flows=10,
            min_distinct_classes=2,
            required_classes=("BENIGN", "Web Attack \u2013 Brute Force"),
            seed=7,
            split_seed=7,
            episode_seeds=(7,),
            epochs=2,
            max_negatives=128,
            k_shots=(1,),
            experiments_dir=experiments_dir,
            checkpoints_dir=checkpoints_dir,
        )
    )

    db_path = tmp_path / "det_service.db"
    engine = create_engine(
        f"sqlite:///{db_path}",
        connect_args={"check_same_thread": False},
    )
    session_factory = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)

    settings = Settings(
        raw_data_dir=str(raw_dir),
        processed_data_dir=str(processed_dir),
        experiments_dir=str(experiments_dir),
        checkpoints_dir=str(checkpoints_dir),
        database_url=f"sqlite:///{db_path}",
    )
    manager = ModelLifecycleManager()
    manager.load_baseline_model(experiment_id="exp_det_v1", settings=settings)
    service = DetectionService(session_factory=session_factory)

    yield settings, session_factory, manager, service

    engine.dispose()

def test_default_resource_limit_matches_m4_window() -> None:
    defaults = Settings()
    assert defaults.max_inference_edges == 20_000
    assert defaults.max_inference_nodes == 50_000
    assert defaults.max_inference_parquet_mb == 128
    assert defaults.max_concurrent_detections == 2

def test_uploaded_dataset_returns_409_and_never_runs_sync_preprocessing(
    tmp_path: Path,
    detection_env: tuple[Settings, sessionmaker[Session], ModelLifecycleManager, DetectionService],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings, session_factory, manager, service = detection_env

    def _forbidden_sync_preprocess(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("DetectionService must never synchronously preprocess uploaded datasets.")

    monkeypatch.setattr(
        "app.services.preprocessing_service.canonicalize_dataset_to_parquet",
        _forbidden_sync_preprocess,
    )

    q_csv = _write_unlabeled_query_csv(tmp_path / "uploaded_only.csv", n_rows=8)
    with session_factory() as db:
        ds = _register_dataset(
            db,
            raw_dir=Path(settings.raw_data_dir),
            source_file=q_csv,
            file_hash_suffix="a1",
            status_val="uploaded",
        )
        with pytest.raises(AppException) as exc_info:
            service.run_detection(
                request=RunDetectionRequest(dataset_id=ds.id),
                settings=settings,
                db=db,
                lifecycle_manager=manager,
            )
        assert exc_info.value.status_code == 409
        assert exc_info.value.error_code == "DATASET_NOT_PREPROCESSED"
        assert db.query(DetectionRun).count() == 0

def test_end_to_end_unlabeled_detection_label_isolation_and_frozen_state(
    tmp_path: Path,
    detection_env: tuple[Settings, sessionmaker[Session], ModelLifecycleManager, DetectionService],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings, session_factory, manager, service = detection_env
    snapshot = manager.require_active_snapshot()

    enc_before = {k: v.clone() for k, v in snapshot.baseline.encoder.state_dict().items()}
    protos_before = snapshot.active_bank.prototypes.clone()
    threshold_before = float(snapshot.baseline.threshold_calibration.threshold)
    scaler = snapshot.baseline.preprocessor.node_scaler
    node_loc_attr = "mean_" if hasattr(scaler, "mean_") else "center_"
    node_mean_before = copy.deepcopy(getattr(scaler, node_loc_attr))

    label_read_calls: list[Path] = []
    orig_load_edge_labels = graph_dataset_mod.load_edge_labels

    def _spy_load_labels(*args: Any, **kwargs: Any) -> Any:
        label_read_calls.append(Path(args[0]))
        return orig_load_edge_labels(*args, **kwargs)

    monkeypatch.setattr(graph_dataset_mod, "load_edge_labels", _spy_load_labels)

    unlabeled_csv = _write_unlabeled_query_csv(tmp_path / "unlabeled.csv", n_rows=10, ood_scale=5000.0)
    with session_factory() as db:
        ds_unlabeled = _register_dataset(
            db,
            raw_dir=Path(settings.raw_data_dir),
            source_file=unlabeled_csv,
            file_hash_suffix="b2",
        )
        run_unlabeled = _preprocess_for_test(ds_unlabeled, settings, db)
        labels_path_missing = Path(settings.processed_data_dir) / run_unlabeled.artifact_dir / "labels.parquet"
        assert not labels_path_missing.exists()

        with pytest.raises(AppException) as no_graph:
            service.run_detection(
                request=RunDetectionRequest(dataset_id=ds_unlabeled.id, auto_build_graph=False),
                settings=settings,
                db=db,
                lifecycle_manager=manager,
            )
        assert no_graph.value.status_code == 409
        assert no_graph.value.error_code == "GRAPH_NOT_BUILT"

        det_res = service.run_detection(
            request=RunDetectionRequest(dataset_id=ds_unlabeled.id, auto_build_graph=True),
            settings=settings,
            db=db,
            lifecycle_manager=manager,
        )
        assert det_res.status == "completed"
        assert det_res.summary is not None
        assert det_res.summary.total_flows == 10
        assert det_res.summary.novel_attack_count == 0
        assert det_res.model.inference_mode == "stage_a"
        assert det_res.predictions is not None
        assert len(det_res.predictions.items) == 10

        for item in det_res.predictions.items:
            if item.category == "UNKNOWN":
                assert item.predicted_class is None
            else:
                assert item.predicted_class is not None

        expected_attack_rate = det_res.summary.known_attack_count / det_res.summary.total_flows
        assert det_res.summary.attack_rate == pytest.approx(expected_attack_rate)

    cic_q = _write_cic_csv(tmp_path / "cic_query.csv", count_each=8)
    with session_factory() as db:
        ds_labeled = _register_dataset(
            db,
            raw_dir=Path(settings.raw_data_dir),
            source_file=cic_q,
            file_hash_suffix="c3",
        )
        pre_run = _preprocess_for_test(
            ds_labeled,
            settings,
            db,
            dataset_profile="cic_ids2017_traffic_labelling",
        )
        build_dataset_graph(ds_labeled.id, settings, db, run_id=pre_run.id)

        baseline_res = service.run_detection(
            request=RunDetectionRequest(dataset_id=ds_labeled.id),
            settings=settings,
            db=db,
            lifecycle_manager=manager,
        )

        labels_file = Path(settings.processed_data_dir) / pre_run.artifact_dir / "labels.parquet"
        assert labels_file.exists()
        orig_tbl = pq.read_table(labels_file).to_pandas()
        orig_tbl["Label"] = "POISONED_FAKE_ZERO_DAY"
        pq.write_table(pa.Table.from_pandas(orig_tbl, preserve_index=False), labels_file)

        poisoned_res = service.run_detection(
            request=RunDetectionRequest(dataset_id=ds_labeled.id),
            settings=settings,
            db=db,
            lifecycle_manager=manager,
        )

        assert baseline_res.summary == poisoned_res.summary
        assert [(p.flow_id, p.category, p.predicted_class, p.max_similarity) for p in baseline_res.predictions.items] == [
            (p.flow_id, p.category, p.predicted_class, p.max_similarity) for p in poisoned_res.predictions.items
        ]

    assert label_read_calls == []

    for key, orig_tensor in enc_before.items():
        assert torch.equal(snapshot.baseline.encoder.state_dict()[key], orig_tensor)
    assert torch.equal(snapshot.active_bank.prototypes, protos_before)
    assert float(snapshot.baseline.threshold_calibration.threshold) == threshold_before
    assert np.allclose(getattr(snapshot.baseline.preprocessor.node_scaler, node_loc_attr), node_mean_before)

def test_oversized_graph_node_edge_and_parquet_safeguards_never_truncate(
    tmp_path: Path,
    detection_env: tuple[Settings, sessionmaker[Session], ModelLifecycleManager, DetectionService],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings, session_factory, manager, service = detection_env
    q_csv = _write_unlabeled_query_csv(tmp_path / "size_guard.csv", n_rows=10)

    with session_factory() as db:
        ds = _register_dataset(
            db,
            raw_dir=Path(settings.raw_data_dir),
            source_file=q_csv,
            file_hash_suffix="d4",
        )
        pre_run = _preprocess_for_test(ds, settings, db)
        graph_rec = build_dataset_graph(ds.id, settings, db, run_id=pre_run.id)

        tight_edges = settings.model_copy(update={"max_inference_edges": 5})
        with pytest.raises(AppException) as edge_exc:
            service.run_detection(
                request=RunDetectionRequest(dataset_id=ds.id, graph_id=graph_rec.id),
                settings=tight_edges,
                db=db,
                lifecycle_manager=manager,
            )
        assert edge_exc.value.status_code == 413
        assert edge_exc.value.error_code == "GRAPH_TOO_LARGE"
        assert db.query(DetectionRun).count() == 0

        tight_nodes = settings.model_copy(update={"max_inference_nodes": 2})
        with pytest.raises(AppException) as node_exc:
            service.run_detection(
                request=RunDetectionRequest(dataset_id=ds.id, graph_id=graph_rec.id),
                settings=tight_nodes,
                db=db,
                lifecycle_manager=manager,
            )
        assert node_exc.value.status_code == 413
        assert node_exc.value.error_code == "GRAPH_TOO_LARGE"

        tight_mb = settings.model_copy(update={"max_inference_parquet_mb": 1})
        orig_stat = Path.stat

        def _large_edges_stat(path_self: Path, *args: Any, **kwargs: Any) -> Any:
            real_res = orig_stat(path_self, *args, **kwargs)
            if path_self.name == "edges.parquet":
                import os

                vals = list(real_res)
                vals[6] = 2 * 1024 * 1024
                return os.stat_result(vals)
            return real_res

        monkeypatch.setattr(Path, "stat", _large_edges_stat)
        with pytest.raises(AppException) as size_exc:
            service.run_detection(
                request=RunDetectionRequest(dataset_id=ds.id, graph_id=graph_rec.id),
                settings=tight_mb,
                db=db,
                lifecycle_manager=manager,
            )
        assert size_exc.value.status_code == 413
        assert size_exc.value.error_code == "GRAPH_TOO_LARGE"

def test_empty_graph_rejected_without_creating_detection_run(
    tmp_path: Path,
    detection_env: tuple[Settings, sessionmaker[Session], ModelLifecycleManager, DetectionService],
) -> None:
    settings, session_factory, manager, service = detection_env
    q_csv = _write_unlabeled_query_csv(tmp_path / "empty_ref.csv", n_rows=6)

    with session_factory() as db:
        ds = _register_dataset(
            db,
            raw_dir=Path(settings.raw_data_dir),
            source_file=q_csv,
            file_hash_suffix="e5",
        )
        pre_run = _preprocess_for_test(ds, settings, db)
        empty_graph = TrafficGraph(
            dataset_id=ds.id,
            preprocessing_run_id=pre_run.id,
            graph_number=1,
            status="completed",
            node_count=0,
            edge_count=0,
            self_loop_count=0,
            has_timestamps=False,
            artifact_dir=f"dataset_{ds.id}/graphs/graph_empty",
        )
        db.add(empty_graph)
        db.commit()
        db.refresh(empty_graph)

        empty_dir = Path(settings.processed_data_dir) / empty_graph.artifact_dir
        empty_dir.mkdir(parents=True, exist_ok=True)
        pq.write_table(
            pa.Table.from_pydict(
                {c: [] for c in ["node_id", "ip", "out_flow_count", "in_flow_count", "out_bytes_total", "in_bytes_total", "out_packets_total", "in_packets_total", "unique_dst_ports", "unique_src_ports"]},
                schema=detection_service_mod.NODES_ARROW_SCHEMA,
            ),
            empty_dir / "nodes.parquet",
        )
        pq.write_table(
            pa.Table.from_pydict(
                {name: [] for name in detection_service_mod.EDGES_ARROW_SCHEMA.names},
                schema=detection_service_mod.EDGES_ARROW_SCHEMA,
            ),
            empty_dir / "edges.parquet",
        )
        (empty_dir / "graph_metadata.json").write_text("{}", encoding="utf-8")

        with pytest.raises(AppException) as exc_info:
            service.run_detection(
                request=RunDetectionRequest(dataset_id=ds.id, graph_id=empty_graph.id),
                settings=settings,
                db=db,
                lifecycle_manager=manager,
            )
        assert exc_info.value.status_code == 400
        assert exc_info.value.error_code == "EMPTY_GRAPH_NOT_DETECTABLE"
        assert db.query(DetectionRun).count() == 0

def test_snapshot_isolation_during_concurrent_reload_and_unload(
    tmp_path: Path,
    detection_env: tuple[Settings, sessionmaker[Session], ModelLifecycleManager, DetectionService],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings, session_factory, manager, service = detection_env
    q_csv = _write_unlabeled_query_csv(tmp_path / "snapshot.csv", n_rows=6)

    orig_extract = detection_service_mod.extract_partition_embeddings

    def _swap_mid_inference(*args: Any, **kwargs: Any) -> Any:
        manager.load_baseline_model(experiment_id="exp_det_v2", settings=settings)
        return orig_extract(*args, **kwargs)

    monkeypatch.setattr(detection_service_mod, "extract_partition_embeddings", _swap_mid_inference)

    with session_factory() as db:
        ds = _register_dataset(
            db,
            raw_dir=Path(settings.raw_data_dir),
            source_file=q_csv,
            file_hash_suffix="f6",
        )
        _preprocess_for_test(ds, settings, db)

        result = service.run_detection(
            request=RunDetectionRequest(dataset_id=ds.id),
            settings=settings,
            db=db,
            lifecycle_manager=manager,
        )
        assert result.status == "completed"
        assert result.model.experiment_id == "exp_det_v1"
        assert manager.get_status().experiment_id == "exp_det_v2"

def test_ambiguous_commit_preserves_completed_predictions_and_reconciles(
    tmp_path: Path,
    detection_env: tuple[Settings, sessionmaker[Session], ModelLifecycleManager, DetectionService],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings, session_factory, manager, service = detection_env
    q_csv = _write_unlabeled_query_csv(tmp_path / "ambig_commit_ok.csv", n_rows=8)

    with session_factory() as db:
        ds = _register_dataset(
            db,
            raw_dir=Path(settings.raw_data_dir),
            source_file=q_csv,
            file_hash_suffix="07",
        )
        pre_run = _preprocess_for_test(ds, settings, db)
        build_dataset_graph(ds.id, settings, db, run_id=pre_run.id)

        real_commit = db.commit
        commit_calls = 0

        def _ambiguous_post_commit() -> None:
            nonlocal commit_calls
            commit_calls += 1
            real_commit()
            if commit_calls == 2:
                raise OperationalError("COMMIT", {}, Exception("ambiguous connection loss after commit"))

        monkeypatch.setattr(db, "commit", _ambiguous_post_commit)

        res = service.run_detection(
            request=RunDetectionRequest(dataset_id=ds.id),
            settings=settings,
            db=db,
            lifecycle_manager=manager,
        )
        assert res.status == "completed"
        assert res.summary is not None
        assert res.summary.total_flows == 8

        with session_factory() as verify_db:
            persisted = verify_db.query(DetectionRun).filter(DetectionRun.id == res.run_id).first()
            assert persisted is not None
            assert persisted.status == "completed"
            assert persisted.artifact_dir is not None
            parquet_file = Path(settings.processed_data_dir) / persisted.artifact_dir / PREDICTIONS_FILENAME
            assert parquet_file.exists()

            page = service.get_run_predictions(run_id=res.run_id, db=verify_db, settings=settings)
            assert page.total == 8

def test_failed_commit_before_persist_cleans_orphan_and_uncertain_recon_preserves(
    tmp_path: Path,
    detection_env: tuple[Settings, sessionmaker[Session], ModelLifecycleManager, DetectionService],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings, session_factory, manager, service = detection_env
    q_csv = _write_unlabeled_query_csv(tmp_path / "commit_fail_cases.csv", n_rows=7)

    with session_factory() as db:
        ds = _register_dataset(
            db,
            raw_dir=Path(settings.raw_data_dir),
            source_file=q_csv,
            file_hash_suffix="08",
        )
        pre_run = _preprocess_for_test(ds, settings, db)
        build_dataset_graph(ds.id, settings, db, run_id=pre_run.id)

        real_commit = db.commit
        commit_count = 0

        def _pre_commit_fail() -> None:
            nonlocal commit_count
            commit_count += 1
            if commit_count == 2:
                raise OperationalError("COMMIT", {}, Exception("disk busy before commit"))
            real_commit()

        monkeypatch.setattr(db, "commit", _pre_commit_fail)

        with pytest.raises(AppException) as fail_exc:
            service.run_detection(
                request=RunDetectionRequest(dataset_id=ds.id),
                settings=settings,
                db=db,
                lifecycle_manager=manager,
            )
        assert fail_exc.value.error_code == "DETECTION_FINALIZATION_FAILED"

        with session_factory() as check_db:
            failed_run = check_db.query(DetectionRun).order_by(DetectionRun.id.desc()).first()
            assert failed_run is not None
            assert failed_run.status == "failed"
            assert failed_run.artifact_dir is None
            orphan_dir = Path(settings.processed_data_dir) / f"dataset_{ds.id}" / "detections" / f"detection_{failed_run.id}"
            assert not orphan_dir.exists()

    with session_factory() as db2:
        commit_count2 = 0
        real_commit2 = db2.commit

        def _pre_commit_fail2() -> None:
            nonlocal commit_count2
            commit_count2 += 1
            if commit_count2 == 2:
                raise OperationalError("COMMIT", {}, Exception("lost db handle"))
            real_commit2()

        def _broken_recon_factory(*_args: Any, **_kwargs: Any) -> Any:
            raise OperationalError("SELECT", {}, Exception("recon db unreachable"))

        monkeypatch.setattr(db2, "commit", _pre_commit_fail2)
        broken_service = DetectionService(session_factory=_broken_recon_factory)

        with pytest.raises(AppException) as unc_exc:
            broken_service.run_detection(
                request=RunDetectionRequest(dataset_id=ds.id),
                settings=settings,
                db=db2,
                lifecycle_manager=manager,
            )
        assert unc_exc.value.error_code == "DETECTION_FINALIZATION_UNCERTAIN"

        with session_factory() as check_db2:
            uncertain_run = check_db2.query(DetectionRun).order_by(DetectionRun.id.desc()).first()
            assert uncertain_run is not None
            assert uncertain_run.status == "running"
            preserved_dir = Path(settings.processed_data_dir) / f"dataset_{ds.id}" / "detections" / f"detection_{uncertain_run.id}"
            assert (preserved_dir / PREDICTIONS_FILENAME).exists()

            stats = recover_interrupted_detections(db=check_db2, settings=settings)
            assert stats["runs_recovered"] == 1
            assert stats["orphan_dirs_removed"] == 1
            assert not preserved_dir.exists()

def test_startup_recovery_preserves_completed_and_cleans_staging_and_orphans(
    tmp_path: Path,
    detection_env: tuple[Settings, sessionmaker[Session], ModelLifecycleManager, DetectionService],
) -> None:
    settings, session_factory, manager, service = detection_env
    q_csv = _write_unlabeled_query_csv(tmp_path / "recovery.csv", n_rows=6)

    with session_factory() as db:
        ds = _register_dataset(
            db,
            raw_dir=Path(settings.raw_data_dir),
            source_file=q_csv,
            file_hash_suffix="09",
        )
        _preprocess_for_test(ds, settings, db)
        completed_res = service.run_detection(
            request=RunDetectionRequest(dataset_id=ds.id),
            settings=settings,
            db=db,
            lifecycle_manager=manager,
        )

        det_root = Path(settings.processed_data_dir) / f"dataset_{ds.id}" / "detections"
        staging_leftover = det_root / ".staging_detection_999_deadbeef"
        staging_leftover.mkdir(parents=True, exist_ok=True)
        orphan_final = det_root / "detection_999"
        orphan_final.mkdir(parents=True, exist_ok=True)

        recovery = recover_interrupted_detections(db=db, settings=settings)
        assert recovery["staging_dirs_removed"] == 1
        assert recovery["orphan_dirs_removed"] == 1
        assert not staging_leftover.exists()
        assert not orphan_final.exists()

        completed_dir = det_root / f"detection_{completed_res.run_id}"
        assert (completed_dir / PREDICTIONS_FILENAME).exists()

def test_idempotency_pagination_filtering_and_incomplete_run_guard(
    tmp_path: Path,
    detection_env: tuple[Settings, sessionmaker[Session], ModelLifecycleManager, DetectionService],
) -> None:
    settings, session_factory, manager, service = detection_env
    q_csv = _write_unlabeled_query_csv(tmp_path / "page_idem.csv", n_rows=9)

    with session_factory() as db:
        ds = _register_dataset(
            db,
            raw_dir=Path(settings.raw_data_dir),
            source_file=q_csv,
            file_hash_suffix="10",
        )
        _preprocess_for_test(ds, settings, db)

        first = service.run_detection(
            request=RunDetectionRequest(
                dataset_id=ds.id,
                idempotency_key="retry-key-1",
                prediction_limit=4,
            ),
            settings=settings,
            db=db,
            lifecycle_manager=manager,
        )
        assert first.predictions is not None
        assert len(first.predictions.items) == 4
        assert first.predictions.has_more is True

        replay = service.run_detection(
            request=RunDetectionRequest(
                dataset_id=ds.id,
                idempotency_key="retry-key-1",
                prediction_limit=5,
            ),
            settings=settings,
            db=db,
            lifecycle_manager=manager,
        )
        assert replay.run_id == first.run_id
        assert db.query(DetectionRun).count() == 1
        assert replay.predictions is not None
        assert len(replay.predictions.items) == 5

        manager.load_baseline_model(experiment_id="exp_det_v2", settings=settings)
        with pytest.raises(AppException) as conflict_exc:
            service.run_detection(
                request=RunDetectionRequest(dataset_id=ds.id, idempotency_key="retry-key-1"),
                settings=settings,
                db=db,
                lifecycle_manager=manager,
            )
        assert conflict_exc.value.status_code == 409
        assert conflict_exc.value.error_code == "IDEMPOTENCY_KEY_CONFLICT"

        page2 = service.get_run_predictions(
            run_id=first.run_id,
            db=db,
            settings=settings,
            offset=4,
            limit=4,
            sort_by="max_similarity",
            sort_order="desc",
        )
        assert len(page2.items) == 4
        assert page2.has_more is True
        sims = [p.max_similarity for p in page2.items]
        assert sims == sorted(sims, reverse=True)

        incomplete = DetectionRun(
            dataset_id=ds.id,
            graph_id=first.graph_id,
            preprocessing_run_id=first.preprocessing_run_id,
            run_number=2,
            experiment_id="exp_det_v2",
            experiment_name="det_baseline_alt",
            inference_mode="stage_a",
            zero_day_protocol="strict_unseen",
            threshold=0.5,
            status="running",
        )
        db.add(incomplete)
        db.commit()
        db.refresh(incomplete)

        with pytest.raises(AppException) as not_done:
            service.get_run_predictions(run_id=incomplete.id, db=db, settings=settings)
        assert not_done.value.status_code == 409
        assert not_done.value.error_code == "DETECTION_RUN_NOT_COMPLETED"
