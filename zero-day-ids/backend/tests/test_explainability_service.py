
from __future__ import annotations

import asyncio
import hashlib
import json
import threading
from collections.abc import Generator
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import pytest
import shap
import torch
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings
from app.core.exceptions import AppException
from app.database.base import Base
from app.ml import graph_dataset as graph_dataset_mod
from app.ml import shap_explainer as shap_explainer_mod
from app.ml.baseline_pipeline import BaselineTrainingConfig, run_baseline_training
from app.ml.prototype_classifier import PrototypeBank
from app.models.detection import DetectionRun
from app.models.traffic import PreprocessingRun, TrafficDataset
from app.schemas.detection import RunDetectionRequest
from app.schemas.explainability import ExplainFlowRequest
from app.schemas.models import (
    AdaptationApprovalRequest,
    AdaptationProposalCreateRequest,
    LineageBootstrapRequest,
)
from app.services import explainability_service as explainability_service_mod
from app.services.adaptation_service import AdaptationService
from app.services.detection_service import (
    SUMMARY_FILENAME,
    DetectionService,
)
from app.services.explainability_service import (
    EXPLANATIONS_SUBDIR,
    ExplainabilityService,
    recover_interrupted_explanations,
)
from app.services.graph_builder import build_dataset_graph
from app.services.model_lifecycle_service import (
    ActiveRuntimeBundle,
    ModelLifecycleManager,
    _canonicalize_ndarray_for_provenance,
    canonical_sha256_json,
    compute_encoder_state_sha256,
    compute_preprocessor_state_sha256,
    compute_prototype_bank_state_sha256,
    compute_runtime_bundle_provenance,
)
from app.services.preprocessing_service import canonicalize_dataset_to_parquet

_ALICE_OP_ID = "alice"
_ALICE_OP_TOKEN = "alice-service-token-1234"
_BOB_OP_ID = "bob"
_BOB_OP_TOKEN = "bob-service-token-567890"
_CREDS_JSON = json.dumps(
    {
        _ALICE_OP_ID: _ALICE_OP_TOKEN,
        _BOB_OP_ID: _BOB_OP_TOKEN,
    }
)

def _write_canonical_training_csv(
    path: Path,
    *,
    specs: list[tuple[str, int, int]],
    byte_scale: float = 1.0,
) -> Path:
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
                dur, fpkt, bpkt = 0.40 + k * 0.01, 4, 4
                fbyt, bbyt = int((400 + k * 5) * byte_scale), int((420 + k * 5) * byte_scale)
            elif label == "Web Attack - Brute Force":
                src, dst, dport = f"192.168.50.{(k % 3) + 1}", f"172.16.5.{(k % 3) + 1}", 443
                dur, fpkt, bpkt = 2.50 + k * 0.02, 14, 12
                fbyt, bbyt = int((3200 + k * 10) * byte_scale), int((2600 + k * 10) * byte_scale)
            elif label == "PortScan":
                src, dst, dport = f"10.20.0.{(k % 2) + 1}", "10.20.99.10", 22
                dur, fpkt, bpkt = 0.02, 20, 1
                fbyt, bbyt = int(1400 * byte_scale), int(60 * byte_scale)
            else:
                src, dst, dport = f"10.99.0.{(k % 2) + 1}", "10.99.88.10", 8080
                dur, fpkt, bpkt = 8.00 + k * 0.05, 80, 60
                fbyt, bbyt = int(20_000 * byte_scale), int(18_000 * byte_scale)
            rows.append(
                f"{src},{dst},{40000 + idx},{dport},TCP,{1_500_000_000 + ts_offset + k},"
                f"{dur:.4f},{fpkt},{bpkt},{fbyt},{bbyt},{label}\n"
            )
            idx += 1
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(rows), encoding="utf-8")
    return path

def _train_baseline(
    *,
    csv_path: Path,
    exp_id: str,
    exp_name: str,
    experiments_dir: Path,
    checkpoints_dir: Path,
    seed: int = 42,
    overwrite: bool = False,
) -> None:
    run_baseline_training(
        BaselineTrainingConfig(
            csv_path=csv_path,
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
            overwrite=overwrite,
        )
    )

def _create_preprocessed_graph(
    *,
    db: Session,
    settings: Settings,
    filename: str,
    raw_bytes: bytes,
) -> tuple[int, int]:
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
    graph = build_dataset_graph(dataset_id=ds.id, settings=settings, db=db)
    return int(ds.id), int(graph.id)

@pytest.fixture()
def explain_env(
    tmp_path: Path,
) -> Generator[tuple[Settings, sessionmaker[Session], ModelLifecycleManager, dict[str, Any]], None, None]:
    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    experiments_dir = tmp_path / "experiments"
    checkpoints_dir = tmp_path / "checkpoints"
    versions_dir = tmp_path / "versions"
    for d in (raw_dir, processed_dir, experiments_dir, checkpoints_dir, versions_dir):
        d.mkdir(parents=True, exist_ok=True)

    train_csv = _write_canonical_training_csv(
        tmp_path / "train.csv",
        specs=[
            ("BENIGN", 18, 0),
            ("Web Attack - Brute Force", 18, 120),
            ("PortScan", 12, 300),
        ],
    )
    _train_baseline(
        csv_path=train_csv,
        exp_id="exp_svc_base",
        exp_name="svc_base_model",
        experiments_dir=experiments_dir,
        checkpoints_dir=checkpoints_dir,
        seed=42,
    )

    db_path = tmp_path / "explain_svc.db"
    engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
    session_factory = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)

    settings = Settings(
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

    adapt_bytes = _write_canonical_training_csv(
        tmp_path / "adapt_pool.csv",
        specs=[
            ("BENIGN", 8, 600),
            ("Web Attack - Brute Force", 8, 720),
            ("PortScan", 12, 900),
        ],
    ).read_bytes()
    query_bytes = _write_canonical_training_csv(
        tmp_path / "query.csv",
        specs=[
            ("BENIGN", 5, 1200),
            ("Web Attack - Brute Force", 5, 1320),
            ("PortScan", 5, 1440),
            ("Infiltration", 2, 1560),
        ],
    ).read_bytes()

    with session_factory() as db:
        adapt_ds_id, adapt_graph_id = _create_preprocessed_graph(
            db=db,
            settings=settings,
            filename="adapt_pool.csv",
            raw_bytes=adapt_bytes,
        )
        query_ds_id, query_graph_id = _create_preprocessed_graph(
            db=db,
            settings=settings,
            filename="query.csv",
            raw_bytes=query_bytes,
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

    lifecycle = ModelLifecycleManager()
    info = {
        "train_csv": train_csv,
        "adapt_ds_id": adapt_ds_id,
        "adapt_graph_id": adapt_graph_id,
        "query_ds_id": query_ds_id,
        "query_graph_id": query_graph_id,
        "by_cls": by_cls,
    }
    yield settings, session_factory, lifecycle, info
    engine.dispose()

def _promote_stage_b(
    *,
    settings: Settings,
    db: Session,
    lifecycle: ModelLifecycleManager,
    info: dict[str, Any],
    lineage_id: str = "lin_svc",
) -> None:
    svc = AdaptationService()
    svc.initialize_lineage(
        db=db,
        request=LineageBootstrapRequest(
            lineage_id=lineage_id,
            experiment_id="exp_svc_base",
            activate=True,
        ),
        operator_id=_ALICE_OP_ID,
        operator_token=_ALICE_OP_TOKEN,
        settings=settings,
        lifecycle_manager=lifecycle,
    )
    by_cls = info["by_cls"]
    eval_fids = (
        list(by_cls["BENIGN"])
        + list(by_cls["Web Attack - Brute Force"])
        + list(by_cls["PortScan"][6:])
    )
    proposal = svc.propose_adaptation(
        db=db,
        request=AdaptationProposalCreateRequest(
            lineage_id=lineage_id,
            new_class_name="PortScan",
            support_dataset_id=info["adapt_ds_id"],
            support_flow_ids=list(by_cls["PortScan"][:6]),
            evaluation_dataset_id=info["adapt_ds_id"],
            evaluation_flow_ids=eval_fids,
            reason="Introduce PortScan novel attack",
        ),
        operator_id=_ALICE_OP_ID,
        operator_token=_ALICE_OP_TOKEN,
        settings=settings,
        lifecycle_manager=lifecycle,
    )
    svc.approve_adaptation(
        db=db,
        proposal_uuid=proposal.proposal_uuid,
        request=AdaptationApprovalRequest(
            reason="Verified PortScan adaptation",
            activate=True,
        ),
        operator_id=_BOB_OP_ID,
        operator_token=_BOB_OP_TOKEN,
        settings=settings,
        lifecycle_manager=lifecycle,
    )

def test_checkpoint_replacement_after_load_preserves_snapshot_digests(
    explain_env: tuple[Settings, sessionmaker[Session], ModelLifecycleManager, dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings, session_factory, lifecycle, info = explain_env
    lifecycle.load_baseline_model(experiment_id="exp_svc_base", settings=settings)
    snap_1 = lifecycle.require_active_snapshot()
    prov_1 = snap_1.bundle_provenance
    assert prov_1 is not None

    with session_factory() as db:
        det_res = DetectionService().run_detection(
            request=RunDetectionRequest(dataset_id=info["query_ds_id"], prediction_limit=50),
            settings=settings,
            db=db,
            lifecycle_manager=lifecycle,
        )
        first_flow_id = int(det_res.predictions.items[0].flow_id)

    ckpt_path = (
        Path(settings.checkpoints_dir)
        / "exp_svc_base"
        / prov_1.checkpoint_filename
    )
    assert ckpt_path.is_file()
    orig_ckpt_bytes = ckpt_path.read_bytes()
    _train_baseline(
        csv_path=info["train_csv"],
        exp_id="exp_svc_base",
        exp_name="svc_base_model",
        experiments_dir=Path(settings.experiments_dir),
        checkpoints_dir=Path(settings.checkpoints_dir),
        seed=99,
        overwrite=True,
    )
    assert ckpt_path.read_bytes() != orig_ckpt_bytes

    assert snap_1.bundle_provenance == prov_1
    assert snap_1.bundle_provenance.artifact_file_hashes.checkpoint_sha256 == prov_1.artifact_file_hashes.checkpoint_sha256
    assert snap_1.bundle_provenance.runtime_state_hashes.encoder_state_sha256 == prov_1.runtime_state_hashes.encoder_state_sha256

    orig_sha = explainability_service_mod.compute_file_sha256

    def _guard_file_hash(path: Path) -> tuple[str, int]:
        resolved = path.resolve()
        if resolved.is_relative_to(Path(settings.checkpoints_dir).resolve()) or resolved.is_relative_to(
            Path(settings.experiments_dir).resolve()
        ):
            raise AssertionError(f"Mutable model artifact hashed during explanation request: {resolved}")
        return orig_sha(path)

    monkeypatch.setattr(explainability_service_mod, "compute_file_sha256", _guard_file_hash)

    with session_factory() as db:
        exp_res = ExplainabilityService().explain_flow(
            run_id=det_res.run_id,
            flow_id=first_flow_id,
            request=ExplainFlowRequest(nsamples=64, seed=42),
            settings=settings,
            db=db,
            lifecycle_manager=lifecycle,
        )
        assert exp_res.model.bundle_provenance_sha256 == prov_1.bundle_provenance_sha256
        assert exp_res.cache.cache_hit is False

    lifecycle.load_baseline_model(experiment_id="exp_svc_base", settings=settings)
    snap_2 = lifecycle.require_active_snapshot()
    assert snap_2.bundle_provenance is not None
    assert snap_2.bundle_provenance.bundle_provenance_sha256 != prov_1.bundle_provenance_sha256

    with session_factory() as db:
        with pytest.raises(AppException) as mismatch_err:
            ExplainabilityService().explain_flow(
                run_id=det_res.run_id,
                flow_id=first_flow_id,
                request=ExplainFlowRequest(nsamples=64, seed=42),
                settings=settings,
                db=db,
                lifecycle_manager=lifecycle,
            )
        assert mismatch_err.value.status_code == 409
        assert mismatch_err.value.error_code == "EXPLANATION_MODEL_MISMATCH"

def test_encoder_weight_mutation_changes_runtime_state_digest(
    explain_env: tuple[Settings, sessionmaker[Session], ModelLifecycleManager, dict[str, Any]],
) -> None:
    settings, session_factory, lifecycle, info = explain_env
    lifecycle.load_baseline_model(experiment_id="exp_svc_base", settings=settings)
    snap_a = lifecycle.require_active_snapshot()
    assert snap_a.bundle_provenance is not None

    with session_factory() as db:
        det_res = DetectionService().run_detection(
            request=RunDetectionRequest(dataset_id=info["query_ds_id"], prediction_limit=50),
            settings=settings,
            db=db,
            lifecycle_manager=lifecycle,
        )
        flow_id = int(det_res.predictions.items[0].flow_id)

    lifecycle.load_baseline_model(experiment_id="exp_svc_base", settings=settings)
    snap_same = lifecycle.require_active_snapshot()
    assert snap_same.bundle_provenance == snap_a.bundle_provenance

    with torch.no_grad():
        first_param = next(iter(snap_same.baseline.encoder.parameters()))
        first_param.add_(0.05)

    mutated_enc_sha = compute_encoder_state_sha256(snap_same.baseline.encoder)
    assert mutated_enc_sha != snap_a.bundle_provenance.runtime_state_hashes.encoder_state_sha256

    proto_file = snap_same.baseline.artifacts_dir / "prototype_bank.pt"
    mutated_prov = compute_runtime_bundle_provenance(
        loaded_baseline=snap_same.baseline,
        active_bank=snap_same.active_bank,
        lineage_id=None,
        model_version_id=None,
        inference_mode="stage_a",
        active_prototype_bank_path=proto_file,
    )
    assert mutated_prov.bundle_provenance_sha256 != snap_a.bundle_provenance.bundle_provenance_sha256
    mutated_bundle = ActiveRuntimeBundle(
        experiment_id=snap_same.experiment_id,
        experiment_name=snap_same.experiment_name,
        lineage_id=None,
        active_version_id=None,
        inference_mode="stage_a",
        checksums_verified=snap_same.checksums_verified,
        baseline=snap_same.baseline,
        active_bank=snap_same.active_bank,
        normal_label_config=snap_same.normal_label_config,
        checkpoint_compatibility=snap_same.checkpoint_compatibility,
        loaded_at=snap_same.loaded_at,
        bundle_provenance=mutated_prov,
    )
    lifecycle.swap_active_bundle(mutated_bundle)

    with session_factory() as db:
        with pytest.raises(AppException) as err:
            ExplainabilityService().explain_flow(
                run_id=det_res.run_id,
                flow_id=flow_id,
                request=ExplainFlowRequest(nsamples=64, seed=42),
                settings=settings,
                db=db,
                lifecycle_manager=lifecycle,
            )
        assert err.value.status_code == 409
        assert err.value.error_code == "EXPLANATION_MODEL_MISMATCH"

    le_arr = np.array([1.25, -2.5], dtype="<f4")
    be_arr = np.array([1.25, -2.5], dtype=">f4")
    assert canonical_sha256_json(
        _canonicalize_ndarray_for_provenance(le_arr, context="test")
    ) == canonical_sha256_json(_canonicalize_ndarray_for_provenance(be_arr, context="test"))

    struct_arr = np.array([(1, 2.0)], dtype=[("a", "<i4"), ("b", "<f4")])
    with pytest.raises(AppException) as dtype_err:
        _canonicalize_ndarray_for_provenance(struct_arr, context="test")
    assert dtype_err.value.error_code == "UNSUPPORTED_PROVENANCE_DTYPE"

def test_stage_b_prototype_values_and_class_membership_change_runtime_digest(
    explain_env: tuple[Settings, sessionmaker[Session], ModelLifecycleManager, dict[str, Any]],
) -> None:
    settings, session_factory, lifecycle, info = explain_env
    lifecycle.load_baseline_model(experiment_id="exp_svc_base", settings=settings)
    stage_a_prov = lifecycle.require_active_snapshot().bundle_provenance
    assert stage_a_prov is not None

    with session_factory() as db:
        _promote_stage_b(settings=settings, db=db, lifecycle=lifecycle, info=info)
        stage_b_snap = lifecycle.require_active_snapshot()
        stage_b_prov = stage_b_snap.bundle_provenance
        assert stage_b_prov is not None

    assert stage_b_snap.inference_mode == "stage_b"
    assert stage_b_snap.active_bank.novel_classes == ("PortScan",)
    assert (
        stage_b_prov.runtime_state_hashes.prototype_bank_state_sha256
        != stage_a_prov.runtime_state_hashes.prototype_bank_state_sha256
    )
    assert stage_b_prov.bundle_provenance_sha256 != stage_a_prov.bundle_provenance_sha256

    perturbed_protos = stage_b_snap.active_bank.prototypes.clone()
    perturbed_protos[-1, 0] += 0.25
    perturbed_bank = PrototypeBank(
        class_names=stage_b_snap.active_bank.class_names,
        prototypes=perturbed_protos,
        support_counts=stage_b_snap.active_bank.support_counts,
        known_classes=stage_b_snap.active_bank.known_classes,
        novel_classes=stage_b_snap.active_bank.novel_classes,
        embedding_dim=stage_b_snap.active_bank.embedding_dim,
    )
    assert (
        compute_prototype_bank_state_sha256(perturbed_bank)
        != stage_b_prov.runtime_state_hashes.prototype_bank_state_sha256
    )

    renamed_bank = PrototypeBank(
        class_names=(*stage_b_snap.active_bank.class_names[:-1], "PortScanRenamed"),
        prototypes=stage_b_snap.active_bank.prototypes.clone(),
        support_counts={
            (k if k != "PortScan" else "PortScanRenamed"): v
            for k, v in stage_b_snap.active_bank.support_counts.items()
        },
        known_classes=stage_b_snap.active_bank.known_classes,
        novel_classes=("PortScanRenamed",),
        embedding_dim=stage_b_snap.active_bank.embedding_dim,
    )
    assert (
        compute_prototype_bank_state_sha256(renamed_bank)
        != stage_b_prov.runtime_state_hashes.prototype_bank_state_sha256
    )

def test_distinct_active_runtime_states_produce_unique_bundle_provenance(
    explain_env: tuple[Settings, sessionmaker[Session], ModelLifecycleManager, dict[str, Any]],
) -> None:
    settings, session_factory, lifecycle, info = explain_env

    alt_csv = _write_canonical_training_csv(
        Path(settings.raw_data_dir).parent / "train_alt.csv",
        specs=[
            ("BENIGN", 18, 0),
            ("Web Attack - Brute Force", 18, 120),
            ("PortScan", 12, 300),
        ],
        byte_scale=2.0,
    )
    _train_baseline(
        csv_path=alt_csv,
        exp_id="exp_svc_alt",
        exp_name="svc_alt_model",
        experiments_dir=Path(settings.experiments_dir),
        checkpoints_dir=Path(settings.checkpoints_dir),
        seed=77,
    )

    seen: dict[str, str] = {}

    lifecycle.load_baseline_model(experiment_id="exp_svc_base", settings=settings)
    base_snap = lifecycle.require_active_snapshot()
    assert base_snap.bundle_provenance is not None
    seen["stage_a_base"] = base_snap.bundle_provenance.bundle_provenance_sha256

    lifecycle.load_baseline_model(experiment_id="exp_svc_alt", settings=settings)
    alt_snap = lifecycle.require_active_snapshot()
    assert alt_snap.bundle_provenance is not None
    seen["stage_a_alt"] = alt_snap.bundle_provenance.bundle_provenance_sha256

    with session_factory() as db:
        AdaptationService().initialize_lineage(
            db=db,
            request=LineageBootstrapRequest(
                lineage_id="lin_uniq",
                experiment_id="exp_svc_base",
                activate=True,
            ),
            operator_id=_ALICE_OP_ID,
            operator_token=_ALICE_OP_TOKEN,
            settings=settings,
            lifecycle_manager=lifecycle,
        )
        v1_snap = lifecycle.require_active_snapshot()
        assert v1_snap.bundle_provenance is not None
        seen["stage_b_v0001"] = v1_snap.bundle_provenance.bundle_provenance_sha256

        _promote_stage_b(settings=settings, db=db, lifecycle=lifecycle, info=info, lineage_id="lin_uniq2")
        v2_snap = lifecycle.require_active_snapshot()
        assert v2_snap.bundle_provenance is not None
        seen["stage_b_v0002"] = v2_snap.bundle_provenance.bundle_provenance_sha256

    proto_path = base_snap.baseline.artifacts_dir / "prototype_bank.pt"

    prep_orig = compute_preprocessor_state_sha256(base_snap.baseline.preprocessor)
    base_snap.baseline.preprocessor.edge_imputer.statistics_[0] += 1.0
    prep_mut = compute_preprocessor_state_sha256(base_snap.baseline.preprocessor)
    assert prep_orig != prep_mut
    seen["preprocessor_mutated"] = compute_runtime_bundle_provenance(
        loaded_baseline=base_snap.baseline,
        active_bank=base_snap.active_bank,
        lineage_id=None,
        model_version_id=None,
        inference_mode="stage_a",
        active_prototype_bank_path=proto_path,
    ).bundle_provenance_sha256

    with torch.no_grad():
        next(iter(base_snap.baseline.encoder.parameters())).add_(0.02)
    seen["encoder_mutated"] = compute_runtime_bundle_provenance(
        loaded_baseline=base_snap.baseline,
        active_bank=base_snap.active_bank,
        lineage_id=None,
        model_version_id=None,
        inference_mode="stage_a",
        active_prototype_bank_path=proto_path,
    ).bundle_provenance_sha256

    alt_bank = PrototypeBank(
        class_names=base_snap.active_bank.class_names,
        prototypes=base_snap.active_bank.prototypes + 0.01,
        support_counts=base_snap.active_bank.support_counts,
        known_classes=base_snap.active_bank.known_classes,
        novel_classes=base_snap.active_bank.novel_classes,
        embedding_dim=base_snap.active_bank.embedding_dim,
    )
    seen["prototype_mutated"] = compute_runtime_bundle_provenance(
        loaded_baseline=base_snap.baseline,
        active_bank=alt_bank,
        lineage_id=None,
        model_version_id=None,
        inference_mode="stage_a",
        active_prototype_bank_path=proto_path,
    ).bundle_provenance_sha256

    assert len(set(seen.values())) == len(seen), f"Provenance digest collision: {seen}"

def test_inflight_post_continues_with_originally_captured_snapshot_across_promotion(
    explain_env: tuple[Settings, sessionmaker[Session], ModelLifecycleManager, dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings, session_factory, lifecycle, info = explain_env
    svc = AdaptationService()
    with session_factory() as db:
        svc.initialize_lineage(
            db=db,
            request=LineageBootstrapRequest(
                lineage_id="lin_flight",
                experiment_id="exp_svc_base",
                activate=True,
            ),
            operator_id=_ALICE_OP_ID,
            operator_token=_ALICE_OP_TOKEN,
            settings=settings,
            lifecycle_manager=lifecycle,
        )
        v1_prov = lifecycle.require_active_snapshot().bundle_provenance
        assert v1_prov is not None
        assert v1_prov.model_version_id == "v0001"

        det_v1 = DetectionService().run_detection(
            request=RunDetectionRequest(dataset_id=info["query_ds_id"], prediction_limit=50),
            settings=settings,
            db=db,
            lifecycle_manager=lifecycle,
        )
        target_fid = int(det_v1.predictions.items[0].flow_id)

    entered = threading.Event()
    release = threading.Event()
    orig_explain = explainability_service_mod.explain_flow_prediction

    def _paused_explain(*args: Any, **kwargs: Any) -> Any:
        entered.set()
        assert release.wait(timeout=15.0)
        return orig_explain(*args, **kwargs)

    monkeypatch.setattr(explainability_service_mod, "explain_flow_prediction", _paused_explain)

    out_holder: dict[str, Any] = {}

    def _worker() -> None:
        with session_factory() as worker_db:
            out_holder["resp"] = ExplainabilityService().explain_flow(
                run_id=det_v1.run_id,
                flow_id=target_fid,
                request=ExplainFlowRequest(nsamples=64, seed=42),
                settings=settings,
                db=worker_db,
                lifecycle_manager=lifecycle,
            )

    t = threading.Thread(target=_worker, daemon=True)
    t.start()
    assert entered.wait(timeout=15.0)

    with session_factory() as promo_db:
        by_cls = info["by_cls"]
        proposal = svc.propose_adaptation(
            db=promo_db,
            request=AdaptationProposalCreateRequest(
                lineage_id="lin_flight",
                new_class_name="PortScan",
                support_dataset_id=info["adapt_ds_id"],
                support_flow_ids=list(by_cls["PortScan"][:6]),
                evaluation_dataset_id=info["adapt_ds_id"],
                evaluation_flow_ids=(
                    list(by_cls["BENIGN"])
                    + list(by_cls["Web Attack - Brute Force"])
                    + list(by_cls["PortScan"][6:])
                ),
                reason="Concurrent promotion during in-flight POST",
            ),
            operator_id=_ALICE_OP_ID,
            operator_token=_ALICE_OP_TOKEN,
            settings=settings,
            lifecycle_manager=lifecycle,
        )
        svc.approve_adaptation(
            db=promo_db,
            proposal_uuid=proposal.proposal_uuid,
            request=AdaptationApprovalRequest(
                reason="Approved during flight",
                activate=True,
            ),
            operator_id=_BOB_OP_ID,
            operator_token=_BOB_OP_TOKEN,
            settings=settings,
            lifecycle_manager=lifecycle,
        )

    v2_prov = lifecycle.require_active_snapshot().bundle_provenance
    assert v2_prov is not None
    assert v2_prov.model_version_id == "v0002"
    assert v2_prov.bundle_provenance_sha256 != v1_prov.bundle_provenance_sha256

    release.set()
    t.join(timeout=15.0)
    assert "resp" in out_holder
    res = out_holder["resp"]
    assert res.model.model_version_id == "v0001"
    assert res.model.bundle_provenance_sha256 == v1_prov.bundle_provenance_sha256
    assert res.cache.cache_hit is False

    with session_factory() as db:
        with pytest.raises(AppException) as err:
            ExplainabilityService().explain_flow(
                run_id=det_v1.run_id,
                flow_id=target_fid,
                request=ExplainFlowRequest(nsamples=64, seed=42),
                settings=settings,
                db=db,
                lifecycle_manager=lifecycle,
            )
        assert err.value.error_code == "EXPLANATION_MODEL_MISMATCH"

        hist = ExplainabilityService().get_cached_explanation(
            run_id=det_v1.run_id,
            flow_id=target_fid,
            request=ExplainFlowRequest(nsamples=64, seed=42),
            settings=settings,
            db=db,
        )
        assert hist.cache.cache_hit is True
        assert hist.model.model_version_id == "v0001"
        assert hist.model.bundle_provenance_sha256 == v1_prov.bundle_provenance_sha256

def test_explainability_service_cache_corruption_recovery_paths_and_labels_isolation(
    explain_env: tuple[Settings, sessionmaker[Session], ModelLifecycleManager, dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings, session_factory, lifecycle, info = explain_env
    lifecycle.load_baseline_model(experiment_id="exp_svc_base", settings=settings)

    with session_factory() as db:
        det_res = DetectionService().run_detection(
            request=RunDetectionRequest(dataset_id=info["query_ds_id"], prediction_limit=50),
            settings=settings,
            db=db,
            lifecycle_manager=lifecycle,
        )
        run_row = db.query(DetectionRun).filter(DetectionRun.id == det_res.run_id).first()
        assert run_row is not None and run_row.artifact_dir is not None
        fid_0 = int(det_res.predictions.items[0].flow_id)
        fid_1 = int(det_res.predictions.items[1].flow_id)

        prep = (
            db.query(PreprocessingRun)
            .filter(PreprocessingRun.id == det_res.preprocessing_run_id)
            .first()
        )
        assert prep is not None and prep.artifact_dir is not None
        lbl_path = Path(settings.processed_data_dir) / prep.artifact_dir / "labels.parquet"
        assert lbl_path.exists()
        lbl_path.write_bytes(b"POISONED_CORRUPT_PARQUET")
        monkeypatch.setattr(
            graph_dataset_mod,
            "load_edge_labels",
            lambda *args, **kwargs: (_ for _ in ()).throw(
                AssertionError("labels.parquet must never be read")
            ),
        )

        svc = ExplainabilityService()
        res_post = svc.explain_flow(
            run_id=det_res.run_id,
            flow_id=fid_0,
            request=ExplainFlowRequest(nsamples=64, seed=42),
            settings=settings,
            db=db,
            lifecycle_manager=lifecycle,
        )
        assert res_post.cache.cache_hit is False
        assert res_post.cache.shap_engine_version == shap.__version__

        monkeypatch.setattr(
            shap_explainer_mod.shap,
            "KernelExplainer",
            lambda *a, **k: (_ for _ in ()).throw(AssertionError("KernelExplainer must not run on cache hit or GET")),
        )
        res_get = svc.get_cached_explanation(
            run_id=det_res.run_id,
            flow_id=fid_0,
            request=ExplainFlowRequest(nsamples=64, seed=42),
            settings=settings,
            db=db,
        )
        assert res_get.cache.cache_hit is True
        assert res_get.cache.cache_key == res_post.cache.cache_key

        res_post_hit = svc.explain_flow(
            run_id=det_res.run_id,
            flow_id=fid_0,
            request=ExplainFlowRequest(nsamples=64, seed=42),
            settings=settings,
            db=db,
            lifecycle_manager=lifecycle,
        )
        assert res_post_hit.cache.cache_hit is True

        with pytest.raises(AppException) as miss_err:
            svc.get_cached_explanation(
                run_id=det_res.run_id,
                flow_id=fid_1,
                request=ExplainFlowRequest(nsamples=64, seed=42),
                settings=settings,
                db=db,
            )
        assert miss_err.value.status_code == 404
        assert miss_err.value.error_code == "EXPLANATION_NOT_FOUND"

    monkeypatch.undo()
    exp_dir = Path(settings.processed_data_dir) / run_row.artifact_dir / EXPLANATIONS_SUBDIR
    cache_file = exp_dir / f"{res_post.cache.cache_key}.json"
    assert cache_file.is_file()
    corrupt_bytes = b"{broken-truncated-json"
    cache_file.write_bytes(corrupt_bytes)

    with session_factory() as db:
        svc = ExplainabilityService()
        with pytest.raises(AppException) as get_corrupt:
            svc.get_cached_explanation(
                run_id=det_res.run_id,
                flow_id=fid_0,
                request=ExplainFlowRequest(nsamples=64, seed=42),
                settings=settings,
                db=db,
            )
        assert get_corrupt.value.error_code == "EXPLANATION_NOT_FOUND"
        assert cache_file.read_bytes() == corrupt_bytes

        repaired = svc.explain_flow(
            run_id=det_res.run_id,
            flow_id=fid_0,
            request=ExplainFlowRequest(nsamples=64, seed=42),
            settings=settings,
            db=db,
            lifecycle_manager=lifecycle,
        )
        assert repaired.cache.cache_hit is False
        assert svc.get_cached_explanation(
            run_id=det_res.run_id,
            flow_id=fid_0,
            request=ExplainFlowRequest(nsamples=64, seed=42),
            settings=settings,
            db=db,
        ).cache.cache_hit is True

        orphan_tmp = exp_dir / ".tmp_abandoned_deadbeef.json"
        orphan_tmp.write_text("{partial", encoding="utf-8")
        assert svc.get_cached_explanation(
            run_id=det_res.run_id,
            flow_id=fid_0,
            request=ExplainFlowRequest(nsamples=64, seed=42),
            settings=settings,
            db=db,
        ).cache.cache_hit is True
        cleaned = recover_interrupted_explanations(db=db, settings=settings)
        assert cleaned["temp_files_removed"] == 1
        assert not orphan_tmp.exists()
        assert cache_file.exists()

        summary_path = Path(settings.processed_data_dir) / run_row.artifact_dir / SUMMARY_FILENAME
        orig_summary = summary_path.read_text(encoding="utf-8")
        parsed_summary = json.loads(orig_summary)
        parsed_summary.pop("provenance", None)
        summary_path.write_text(json.dumps(parsed_summary), encoding="utf-8")
        for fn in (
            lambda: svc.get_cached_explanation(
                run_id=det_res.run_id,
                flow_id=fid_0,
                request=ExplainFlowRequest(nsamples=64, seed=42),
                settings=settings,
                db=db,
            ),
            lambda: svc.explain_flow(
                run_id=det_res.run_id,
                flow_id=fid_0,
                request=ExplainFlowRequest(nsamples=64, seed=42),
                settings=settings,
                db=db,
                lifecycle_manager=lifecycle,
            ),
        ):
            with pytest.raises(AppException) as leg_err:
                fn()
            assert leg_err.value.status_code == 409
            assert leg_err.value.error_code == "EXPLANATION_PROVENANCE_UNAVAILABLE"

        summary_path.write_text(orig_summary, encoding="utf-8")
        valid_cache_payload = json.loads(cache_file.read_text(encoding="utf-8"))
        tampered_payload = dict(valid_cache_payload)
        tampered_payload["run_id"] = int(det_res.run_id) + 999
        cache_file.write_text(json.dumps(tampered_payload), encoding="utf-8")
        with pytest.raises(AppException) as tampered_get:
            svc.get_cached_explanation(
                run_id=det_res.run_id,
                flow_id=fid_0,
                request=ExplainFlowRequest(nsamples=64, seed=42),
                settings=settings,
                db=db,
            )
        assert tampered_get.value.error_code == "EXPLANATION_NOT_FOUND"
        cache_file.write_text(json.dumps(valid_cache_payload), encoding="utf-8")

        active_run_row = db.query(DetectionRun).filter(DetectionRun.id == det_res.run_id).one()
        orig_art_dir = active_run_row.artifact_dir
        active_run_row.artifact_dir = "../../etc"
        db.commit()
        with pytest.raises(AppException) as trav_err:
            svc.get_cached_explanation(
                run_id=det_res.run_id,
                flow_id=fid_0,
                request=ExplainFlowRequest(nsamples=64, seed=42),
                settings=settings,
                db=db,
            )
        assert trav_err.value.status_code == 400
        assert trav_err.value.error_code == "INVALID_ARTIFACT_PATH"
        active_run_row.artifact_dir = orig_art_dir
        db.commit()

def test_explainability_service_concurrency_and_cancellation_slot_release(
    explain_env: tuple[Settings, sessionmaker[Session], ModelLifecycleManager, dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings, session_factory, lifecycle, info = explain_env
    lifecycle.load_baseline_model(experiment_id="exp_svc_base", settings=settings)

    with session_factory() as db:
        det_res = DetectionService().run_detection(
            request=RunDetectionRequest(dataset_id=info["query_ds_id"], prediction_limit=50),
            settings=settings,
            db=db,
            lifecycle_manager=lifecycle,
        )
        fid_0 = int(det_res.predictions.items[0].flow_id)
        fid_1 = int(det_res.predictions.items[1].flow_id)

        ExplainabilityService().explain_flow(
            run_id=det_res.run_id,
            flow_id=fid_1,
            request=ExplainFlowRequest(nsamples=64, seed=42),
            settings=settings,
            db=db,
            lifecycle_manager=lifecycle,
        )

    entered = threading.Event()
    release = threading.Event()
    orig_explain = explainability_service_mod.explain_flow_prediction

    def _blocked_explain(*args: Any, **kwargs: Any) -> Any:
        entered.set()
        assert release.wait(timeout=15.0)
        return orig_explain(*args, **kwargs)

    monkeypatch.setattr(explainability_service_mod, "explain_flow_prediction", _blocked_explain)

    res_box: dict[str, Any] = {}

    def _run_first() -> None:
        with session_factory() as worker_db:
            res_box["first"] = ExplainabilityService().explain_flow(
                run_id=det_res.run_id,
                flow_id=fid_0,
                request=ExplainFlowRequest(nsamples=64, seed=42),
                settings=settings,
                db=worker_db,
                lifecycle_manager=lifecycle,
            )

    t1 = threading.Thread(target=_run_first, daemon=True)
    t1.start()
    assert entered.wait(timeout=15.0)
    assert lifecycle.active_explanations_count == 1

    with session_factory() as db:
        with pytest.raises(AppException) as cap_err:
            ExplainabilityService().explain_flow(
                run_id=det_res.run_id,
                flow_id=fid_1,
                request=ExplainFlowRequest(nsamples=64, seed=42, force_recompute=True),
                settings=settings,
                db=db,
                lifecycle_manager=lifecycle,
            )
        assert cap_err.value.status_code == 503
        assert cap_err.value.error_code == "EXPLANATION_CAPACITY_EXHAUSTED"

        cached_hit = ExplainabilityService().get_cached_explanation(
            run_id=det_res.run_id,
            flow_id=fid_1,
            request=ExplainFlowRequest(nsamples=64, seed=42),
            settings=settings,
            db=db,
        )
        assert cached_hit.cache.cache_hit is True

    release.set()
    t1.join(timeout=15.0)
    assert lifecycle.active_explanations_count == 0
    assert res_box["first"].flow_id == fid_0

    for exc_to_raise in (RuntimeError("boom"), asyncio.CancelledError("cancelled")):
        monkeypatch.setattr(
            explainability_service_mod,
            "explain_flow_prediction",
            lambda *a, _e=exc_to_raise, **k: (_ for _ in ()).throw(_e),
        )
        with session_factory() as db, pytest.raises(type(exc_to_raise)):
            ExplainabilityService().explain_flow(
                run_id=det_res.run_id,
                flow_id=fid_0,
                request=ExplainFlowRequest(nsamples=64, seed=42, force_recompute=True),
                settings=settings,
                db=db,
                lifecycle_manager=lifecycle,
            )
        assert lifecycle.active_explanations_count == 0

def _rem_write_csv(path: Path, specs: list[tuple[str, int, int]]) -> bytes:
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

def _rem_setup_env(
    root: Path,
    *,
    experiment_id: str = "exp_rem",
    experiment_name: str = "rem_exp",
    max_concurrent_explanations: int = 2,
) -> dict[str, Any]:
    import hashlib
    from pathlib import Path

    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    from app.core.config import Settings
    from app.database.base import Base
    from app.ml.baseline_pipeline import BaselineTrainingConfig, run_baseline_training
    from app.models.traffic import TrafficDataset
    from app.schemas.detection import RunDetectionRequest
    from app.services.detection_service import DetectionService
    from app.services.graph_builder import build_dataset_graph
    from app.services.model_lifecycle_service import ModelLifecycleManager
    from app.services.preprocessing_service import canonicalize_dataset_to_parquet

    raw_dir = Path(root) / "raw"
    processed_dir = Path(root) / "processed"
    experiments_dir = Path(root) / "experiments"
    checkpoints_dir = Path(root) / "checkpoints"
    versions_dir = Path(root) / "versions"
    for d in (raw_dir, processed_dir, experiments_dir, checkpoints_dir, versions_dir):
        d.mkdir(parents=True, exist_ok=True)

    train_csv = Path(root) / "train.csv"
    _rem_write_csv(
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
            experiment_name=experiment_name,
            experiment_id=experiment_id,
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

    db_path = Path(root) / "remediation.db"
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

    query_bytes = _rem_write_csv(
        raw_dir / "query.csv",
        [
            ("BENIGN", 4, 1200),
            ("Web Attack - Brute Force", 4, 1320),
            ("PortScan", 4, 1440),
        ],
    )
    lifecycle = ModelLifecycleManager()
    lifecycle.load_model(
        experiment_id=experiment_id,
        lineage_id=None,
        settings=settings,
        verify_checksums=True,
    )

    with session_factory() as db:
        ds = TrafficDataset(
            filename="query.csv",
            stored_path="query.csv",
            file_hash=hashlib.sha256(query_bytes).hexdigest(),
            file_type="csv",
            file_size_bytes=len(query_bytes),
            status="uploaded",
        )
        db.add(ds)
        db.commit()
        db.refresh(ds)
        canonicalize_dataset_to_parquet(ds, settings, db)
        ds.status = "preprocessed"
        db.commit()
        build_dataset_graph(dataset_id=ds.id, settings=settings, db=db)
        det_res = DetectionService(session_factory=session_factory).run_detection(
            request=RunDetectionRequest(dataset_id=int(ds.id), prediction_limit=50),
            settings=settings,
            db=db,
            lifecycle_manager=lifecycle,
        )

    return {
        "settings": settings,
        "engine": engine,
        "session_factory": session_factory,
        "lifecycle": lifecycle,
        "det_res": det_res,
        "processed_dir": processed_dir,
    }

def _rem_try_symlink(link_path: Path, target_path: Path, *, target_is_directory: bool = False) -> None:
    import pytest

    try:
        link_path.symlink_to(target_path, target_is_directory=target_is_directory)
    except OSError as exc:
        pytest.skip(f"OS symlink creation unavailable in this environment: {exc}")

def test_h1_cache_payload_sha256_integrity_and_tamper_rejection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json

    import pytest

    from app.core.exceptions import AppException
    from app.ml import shap_explainer as shap_explainer_mod
    from app.models.detection import DetectionRun
    from app.schemas.explainability import ExplainFlowRequest
    from app.services.explainability_service import (
        EXPLANATIONS_SUBDIR,
        ExplainabilityService,
        compute_explanation_payload_sha256,
    )

    env = _rem_setup_env(tmp_path / "h1")
    settings = env["settings"]
    session_factory = env["session_factory"]
    lifecycle = env["lifecycle"]
    det_res = env["det_res"]
    flow_id = int(det_res.predictions.items[0].flow_id)
    svc = ExplainabilityService()
    req = ExplainFlowRequest(nsamples=32, seed=42)

    try:
        with session_factory() as db:
            run_row = db.query(DetectionRun).filter(DetectionRun.id == int(det_res.run_id)).first()
            assert run_row is not None and run_row.artifact_dir is not None
            exp_dir = env["processed_dir"] / run_row.artifact_dir / EXPLANATIONS_SUBDIR

            res = svc.explain_flow(
                run_id=int(det_res.run_id),
                flow_id=flow_id,
                request=req,
                settings=settings,
                db=db,
                lifecycle_manager=lifecycle,
            )
            assert res.cache.cache_hit is False
            assert len(res.cache.payload_sha256) == 64
            assert compute_explanation_payload_sha256(res) == res.cache.payload_sha256

            cache_file = exp_dir / f"{res.cache.cache_key}.json"
            assert cache_file.exists()
            raw_obj = json.loads(cache_file.read_text(encoding="utf-8"))
            assert raw_obj["cache"]["cache_hit"] is False
            assert raw_obj["cache"]["payload_sha256"] == res.cache.payload_sha256

            cached_get = svc.get_cached_explanation(
                run_id=int(det_res.run_id),
                flow_id=flow_id,
                request=req,
                settings=settings,
                db=db,
            )
            assert cached_get.cache.cache_hit is True
            assert cached_get.cache.payload_sha256 == res.cache.payload_sha256

            def _tamper_shap(d: dict) -> None:
                d["attributions"][0]["shap_value"] = float(d["attributions"][0]["shap_value"]) + 0.5

            def _tamper_group(d: dict) -> None:
                first_k = next(iter(d["group_totals"]))
                d["group_totals"][first_k] = float(d["group_totals"][first_k]) + 0.5

            def _tamper_category(d: dict) -> None:
                d["category"] = "UNKNOWN" if d["category"] != "UNKNOWN" else "NORMAL"

            def _tamper_pred_class(d: dict) -> None:
                d["predicted_class"] = "TamperedAttackClass"

            def _tamper_parity(d: dict) -> None:
                d["parity"]["passed"] = False

            def _tamper_limitations(d: dict) -> None:
                d["limitations"][0] = "tampered explanation limitation note"

            for idx, mutator in enumerate(
                [
                    _tamper_shap,
                    _tamper_group,
                    _tamper_category,
                    _tamper_pred_class,
                    _tamper_parity,
                    _tamper_limitations,
                ]
            ):
                tampered = json.loads(json.dumps(raw_obj))
                mutator(tampered)
                tampered_text = json.dumps(tampered)
                cache_file.write_text(tampered_text, encoding="utf-8")

                with monkeypatch.context() as mp:
                    mp.setattr(
                        shap_explainer_mod.shap,
                        "KernelExplainer",
                        lambda *a, **k: (_ for _ in ()).throw(
                            AssertionError("GET must not invoke KernelExplainer")
                        ),
                    )
                    with pytest.raises(AppException) as get_exc:
                        svc.get_cached_explanation(
                            run_id=int(det_res.run_id),
                            flow_id=flow_id,
                            request=req,
                            settings=settings,
                            db=db,
                        )
                    assert get_exc.value.status_code == 404
                    assert get_exc.value.error_code == "EXPLANATION_NOT_FOUND"
                assert cache_file.read_text(encoding="utf-8") == tampered_text

                if idx in (0, 2, 3, 4):
                    recomputed = svc.explain_flow(
                        run_id=int(det_res.run_id),
                        flow_id=flow_id,
                        request=req,
                        settings=settings,
                        db=db,
                        lifecycle_manager=lifecycle,
                    )
                    assert recomputed.cache.cache_hit is False
                    assert recomputed.category == res.category
                    assert recomputed.predicted_class == res.predicted_class
                    assert recomputed.parity.passed is True
                    assert recomputed.attributions == res.attributions
                    assert recomputed.cache.payload_sha256 == compute_explanation_payload_sha256(
                        recomputed
                    )
    finally:
        env["engine"].dispose()

def test_m1_real_os_symlink_security_reads_writes_and_recovery(tmp_path: Path) -> None:
    import shutil

    import pytest

    from app.core.exceptions import AppException
    from app.models.detection import DetectionRun
    from app.schemas.explainability import ExplainFlowRequest
    from app.services.detection_service import PREDICTIONS_FILENAME, SUMMARY_FILENAME
    from app.services.explainability_service import (
        EXPLANATIONS_SUBDIR,
        ExplainabilityService,
        _quarantine_corrupt_cache_file,
        recover_interrupted_explanations,
    )

    env = _rem_setup_env(tmp_path / "m1")
    settings = env["settings"]
    session_factory = env["session_factory"]
    lifecycle = env["lifecycle"]
    det_res = env["det_res"]
    flow_id = int(det_res.predictions.items[0].flow_id)
    svc = ExplainabilityService()
    req = ExplainFlowRequest(nsamples=32, seed=42)

    external_dir = tmp_path / "external_secret"
    external_dir.mkdir(parents=True, exist_ok=True)
    ext_sentinel_tmp = external_dir / ".tmp_external_sentinel.json"
    ext_sentinel_tmp.write_text('{"keep": true}', encoding="utf-8")

    try:
        with session_factory() as db:
            run_row = db.query(DetectionRun).filter(DetectionRun.id == int(det_res.run_id)).first()
            assert run_row is not None and run_row.artifact_dir is not None
            det_dir = env["processed_dir"] / run_row.artifact_dir
            exp_dir = det_dir / EXPLANATIONS_SUBDIR

            base_res = svc.explain_flow(
                run_id=int(det_res.run_id),
                flow_id=flow_id,
                request=req,
                settings=settings,
                db=db,
                lifecycle_manager=lifecycle,
            )
            cache_key = base_res.cache.cache_key
            cache_file = exp_dir / f"{cache_key}.json"
            valid_cache_text = cache_file.read_text(encoding="utf-8")

            tmp_sym_ext = exp_dir / ".tmp_sym_external.json"
            tmp_sym_broken = exp_dir / ".tmp_sym_broken.json"
            tmp_real = exp_dir / ".tmp_real_abandoned.json"
            _rem_try_symlink(tmp_sym_ext, ext_sentinel_tmp)
            _rem_try_symlink(tmp_sym_broken, tmp_path / "does_not_exist_target.json")
            tmp_real.write_text("{incomplete", encoding="utf-8")

            rec_out = recover_interrupted_explanations(db=db, settings=settings)
            assert rec_out["temp_files_removed"] == 1
            assert not tmp_real.exists()
            assert tmp_sym_ext.is_symlink() and ext_sentinel_tmp.exists()
            assert tmp_sym_broken.is_symlink()
            tmp_sym_ext.unlink()
            tmp_sym_broken.unlink()

            ext_cache_decoy = external_dir / "decoy_cache.json"
            ext_cache_decoy.write_text(valid_cache_text, encoding="utf-8")
            cache_file.unlink()
            _rem_try_symlink(cache_file, ext_cache_decoy)

            for fn in (
                lambda: svc.get_cached_explanation(
                    run_id=int(det_res.run_id), flow_id=flow_id, request=req, settings=settings, db=db
                ),
                lambda: svc.explain_flow(
                    run_id=int(det_res.run_id),
                    flow_id=flow_id,
                    request=req,
                    settings=settings,
                    db=db,
                    lifecycle_manager=lifecycle,
                ),
                lambda: svc.explain_flow(
                    run_id=int(det_res.run_id),
                    flow_id=flow_id,
                    request=ExplainFlowRequest(nsamples=32, seed=42, force_recompute=True),
                    settings=settings,
                    db=db,
                    lifecycle_manager=lifecycle,
                ),
                lambda: _quarantine_corrupt_cache_file(
                    explanations_dir=exp_dir,
                    processed_root=env["processed_dir"].resolve(),
                    cache_key=cache_key,
                ),
            ):
                with pytest.raises(AppException) as sym_exc:
                    fn()
                assert sym_exc.value.status_code == 400
                assert sym_exc.value.error_code == "INVALID_ARTIFACT_PATH"
                assert ext_cache_decoy.exists()
            cache_file.unlink()

            _rem_try_symlink(cache_file, tmp_path / "missing_cache_target.json")
            with pytest.raises(AppException) as d_exc:
                svc.get_cached_explanation(
                    run_id=int(det_res.run_id), flow_id=flow_id, request=req, settings=settings, db=db
                )
            assert d_exc.value.status_code == 400
            assert d_exc.value.error_code == "INVALID_ARTIFACT_PATH"
            with pytest.raises(AppException) as d_post_exc:
                svc.explain_flow(
                    run_id=int(det_res.run_id),
                    flow_id=flow_id,
                    request=req,
                    settings=settings,
                    db=db,
                    lifecycle_manager=lifecycle,
                )
            assert d_post_exc.value.status_code == 400
            assert d_post_exc.value.error_code == "INVALID_ARTIFACT_PATH"
            cache_file.unlink()

            shutil.rmtree(exp_dir)
            _rem_try_symlink(exp_dir, external_dir, target_is_directory=True)
            assert recover_interrupted_explanations(db=db, settings=settings)["temp_files_removed"] == 0
            assert ext_sentinel_tmp.exists()
            for fn in (
                lambda: svc.get_cached_explanation(
                    run_id=int(det_res.run_id), flow_id=flow_id, request=req, settings=settings, db=db
                ),
                lambda: svc.explain_flow(
                    run_id=int(det_res.run_id),
                    flow_id=flow_id,
                    request=req,
                    settings=settings,
                    db=db,
                    lifecycle_manager=lifecycle,
                ),
            ):
                with pytest.raises(AppException) as exp_sym_exc:
                    fn()
                assert exp_sym_exc.value.status_code == 400
                assert exp_sym_exc.value.error_code == "INVALID_ARTIFACT_PATH"
            assert not (external_dir / f"{cache_key}.json").exists()
            exp_dir.unlink()

            _rem_try_symlink(exp_dir, tmp_path / "missing_explanations_dir", target_is_directory=True)
            with pytest.raises(AppException) as dexp_exc:
                svc.get_cached_explanation(
                    run_id=int(det_res.run_id), flow_id=flow_id, request=req, settings=settings, db=db
                )
            assert dexp_exc.value.status_code == 400
            assert dexp_exc.value.error_code == "INVALID_ARTIFACT_PATH"
            exp_dir.unlink()
            exp_dir.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(valid_cache_text, encoding="utf-8")

            summary_path = det_dir / SUMMARY_FILENAME
            orig_summary_bytes = summary_path.read_bytes()
            ext_summary = external_dir / "summary_copy.json"
            ext_summary.write_bytes(orig_summary_bytes)
            summary_path.unlink()
            _rem_try_symlink(summary_path, ext_summary)
            with pytest.raises(AppException) as sum_exc:
                svc.get_cached_explanation(
                    run_id=int(det_res.run_id), flow_id=flow_id, request=req, settings=settings, db=db
                )
            assert sum_exc.value.status_code == 400
            assert sum_exc.value.error_code == "INVALID_ARTIFACT_PATH"
            summary_path.unlink()
            _rem_try_symlink(summary_path, tmp_path / "missing_summary.json")
            with pytest.raises(AppException) as dsum_exc:
                svc.explain_flow(
                    run_id=int(det_res.run_id), flow_id=flow_id, request=req, settings=settings, db=db, lifecycle_manager=lifecycle
                )
            assert dsum_exc.value.status_code == 400
            assert dsum_exc.value.error_code == "INVALID_ARTIFACT_PATH"
            summary_path.unlink()
            summary_path.write_bytes(orig_summary_bytes)

            preds_path = det_dir / PREDICTIONS_FILENAME
            orig_preds_bytes = preds_path.read_bytes()
            ext_preds = external_dir / "preds_copy.parquet"
            ext_preds.write_bytes(orig_preds_bytes)
            preds_path.unlink()
            _rem_try_symlink(preds_path, ext_preds)
            with pytest.raises(AppException) as prd_exc:
                svc.get_cached_explanation(
                    run_id=int(det_res.run_id), flow_id=flow_id, request=req, settings=settings, db=db
                )
            assert prd_exc.value.status_code == 400
            assert prd_exc.value.error_code == "INVALID_ARTIFACT_PATH"
            preds_path.unlink()
            preds_path.write_bytes(orig_preds_bytes)
    finally:
        env["engine"].dispose()

def test_l1_concurrent_corrupt_cache_slot_ordering_and_idempotency(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import concurrent.futures
    import threading

    from app.core.exceptions import AppException
    from app.models.detection import DetectionRun
    from app.schemas.explainability import ExplainFlowRequest
    from app.services.explainability_service import (
        EXPLANATIONS_SUBDIR,
        ExplainabilityService,
        _quarantine_corrupt_cache_file,
        compute_explanation_payload_sha256,
    )

    env = _rem_setup_env(tmp_path / "l1_cap1", max_concurrent_explanations=1)
    settings = env["settings"]
    session_factory = env["session_factory"]
    lifecycle = env["lifecycle"]
    det_res = env["det_res"]
    flow_2 = int(det_res.predictions.items[1].flow_id)
    svc = ExplainabilityService()
    req = ExplainFlowRequest(nsamples=32, seed=42)

    try:
        with session_factory() as db:
            run_row = db.query(DetectionRun).filter(DetectionRun.id == int(det_res.run_id)).first()
            assert run_row is not None and run_row.artifact_dir is not None
            exp_dir = env["processed_dir"] / run_row.artifact_dir / EXPLANATIONS_SUBDIR
            res2 = svc.explain_flow(
                run_id=int(det_res.run_id),
                flow_id=flow_2,
                request=req,
                settings=settings,
                db=db,
                lifecycle_manager=lifecycle,
            )
            cache_key_2 = res2.cache.cache_key
            cache_file_2 = exp_dir / f"{cache_key_2}.json"
            cache_file_2.write_text("{corrupt_json_payload", encoding="utf-8")

            _quarantine_corrupt_cache_file(
                explanations_dir=exp_dir,
                processed_root=env["processed_dir"].resolve(),
                cache_key=cache_key_2,
            )
            assert not cache_file_2.exists()
            _quarantine_corrupt_cache_file(
                explanations_dir=exp_dir,
                processed_root=env["processed_dir"].resolve(),
                cache_key=cache_key_2,
            )

            corrupt_bytes = b"{corrupt_json_payload_keep_intact"
            cache_file_2.write_bytes(corrupt_bytes)

            def _hit_flow2() -> object:
                with session_factory() as tdb:
                    return svc.explain_flow(
                        run_id=int(det_res.run_id),
                        flow_id=flow_2,
                        request=req,
                        settings=settings,
                        db=tdb,
                        lifecycle_manager=lifecycle,
                    )

            with (
                lifecycle.acquire_explanation_slot(1),
                concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool,
            ):
                fut = pool.submit(_hit_flow2)
                try:
                    fut.result()
                    raise AssertionError("Expected 503 capacity error")
                except AppException as exc:
                    assert exc.status_code == 503
                    assert exc.error_code == "EXPLANATION_CAPACITY_EXHAUSTED"

            assert cache_file_2.exists()
            assert cache_file_2.read_bytes() == corrupt_bytes

            orig_lookup = ExplainabilityService._lookup_valid_cache
            barrier = threading.Barrier(2, timeout=10.0)
            pre_calls = 0
            lock = threading.Lock()

            def _barrier_lookup(self: ExplainabilityService, **kwargs: Any) -> tuple[object, bool]:
                nonlocal pre_calls
                with lock:
                    pre_calls += 1
                    idx = pre_calls
                res_pair = orig_lookup(self, **kwargs)
                if idx <= 2:
                    barrier.wait()
                return res_pair

            monkeypatch.setattr(ExplainabilityService, "_lookup_valid_cache", _barrier_lookup)
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                futs = [pool.submit(_hit_flow2) for _ in range(2)]
                outcomes: list[object] = []
                for f in futs:
                    try:
                        outcomes.append(("ok", f.result()))
                    except AppException as exc:
                        outcomes.append(("err", exc.status_code, exc.error_code))
            monkeypatch.undo()

            ok_list = [o for o in outcomes if o[0] == "ok"]
            err_list = [o for o in outcomes if o[0] == "err"]
            assert len(ok_list) == 1 and len(err_list) == 1
            assert err_list[0] == ("err", 503, "EXPLANATION_CAPACITY_EXHAUSTED")
            winner_resp = ok_list[0][1]
            assert winner_resp.cache.payload_sha256 == compute_explanation_payload_sha256(winner_resp)

        cache_file_2.write_text("{corrupt_again", encoding="utf-8")
        settings_cap2 = settings.model_copy(update={"max_concurrent_explanations": 2})
        barrier2 = threading.Barrier(2, timeout=10.0)
        pre_calls2 = 0
        lock2 = threading.Lock()

        def _barrier_lookup2(self: ExplainabilityService, **kwargs: Any) -> tuple[object, bool]:
            nonlocal pre_calls2
            with lock2:
                pre_calls2 += 1
                idx = pre_calls2
            res_pair = orig_lookup(self, **kwargs)
            if idx <= 2:
                barrier2.wait()
            return res_pair

        def _hit_flow2_cap2() -> object:
            with session_factory() as tdb:
                return svc.explain_flow(
                    run_id=int(det_res.run_id),
                    flow_id=flow_2,
                    request=req,
                    settings=settings_cap2,
                    db=tdb,
                    lifecycle_manager=lifecycle,
                )

        monkeypatch.setattr(ExplainabilityService, "_lookup_valid_cache", _barrier_lookup2)
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            futs2 = [pool.submit(_hit_flow2_cap2) for _ in range(2)]
            res_both = [f.result() for f in futs2]
        monkeypatch.undo()
        assert len(res_both) == 2
        for item in res_both:
            assert item.flow_id == flow_2
            assert item.attributions == res2.attributions
            assert item.cache.payload_sha256 == compute_explanation_payload_sha256(item)
        with session_factory() as db_verify:
            clean_after = svc.get_cached_explanation(
                run_id=int(det_res.run_id),
                flow_id=flow_2,
                request=req,
                settings=settings_cap2,
                db=db_verify,
            )
            assert clean_after.cache.cache_hit is True
            assert clean_after.attributions == res2.attributions
    finally:
        env["engine"].dispose()

def test_l3_detection_summary_identity_and_experiment_name_consistency(tmp_path: Path) -> None:
    import json

    import pytest

    from app.core.exceptions import AppException
    from app.models.detection import DetectionRun
    from app.schemas.explainability import ExplainFlowRequest
    from app.services.detection_service import SUMMARY_FILENAME
    from app.services.explainability_service import ExplainabilityService
    from app.services.model_lifecycle_service import compute_bundle_provenance_digest

    env_a = _rem_setup_env(tmp_path / "l3_a", experiment_id="exp_l3_same", experiment_name="exp_alpha")
    env_b = _rem_setup_env(tmp_path / "l3_b", experiment_id="exp_l3_same", experiment_name="exp_beta")

    settings_a = env_a["settings"]
    sf_a = env_a["session_factory"]
    lifecycle_a = env_a["lifecycle"]
    lifecycle_b = env_b["lifecycle"]
    det_res = env_a["det_res"]
    flow_id = int(det_res.predictions.items[0].flow_id)
    svc = ExplainabilityService()
    req = ExplainFlowRequest(nsamples=32, seed=42)

    try:
        snap_a = lifecycle_a.require_active_snapshot()
        snap_b = lifecycle_b.require_active_snapshot()
        assert snap_a.bundle_provenance is not None and snap_b.bundle_provenance is not None
        assert snap_a.bundle_provenance.experiment_id == snap_b.bundle_provenance.experiment_id
        assert snap_a.bundle_provenance.experiment_name == "exp_alpha"
        assert snap_b.bundle_provenance.experiment_name == "exp_beta"
        assert snap_a.bundle_provenance.bundle_provenance_sha256 != snap_b.bundle_provenance.bundle_provenance_sha256
        prov_a = snap_a.bundle_provenance
        assert compute_bundle_provenance_digest(
            provenance_version=prov_a.provenance_version,
            experiment_id=prov_a.experiment_id,
            experiment_name="exp_alpha",
            lineage_id=prov_a.lineage_id,
            model_version_id=prov_a.model_version_id,
            inference_mode=prov_a.inference_mode,
            zero_day_protocol=prov_a.zero_day_protocol,
            threshold=prov_a.threshold,
            checkpoint_filename=prov_a.checkpoint_filename,
            artifact_file_hashes=prov_a.artifact_file_hashes,
            runtime_state_hashes=prov_a.runtime_state_hashes,
        ) != compute_bundle_provenance_digest(
            provenance_version=prov_a.provenance_version,
            experiment_id=prov_a.experiment_id,
            experiment_name="exp_beta",
            lineage_id=prov_a.lineage_id,
            model_version_id=prov_a.model_version_id,
            inference_mode=prov_a.inference_mode,
            zero_day_protocol=prov_a.zero_day_protocol,
            threshold=prov_a.threshold,
            checkpoint_filename=prov_a.checkpoint_filename,
            artifact_file_hashes=prov_a.artifact_file_hashes,
            runtime_state_hashes=prov_a.runtime_state_hashes,
        )

        with sf_a() as db:
            svc.explain_flow(
                run_id=int(det_res.run_id),
                flow_id=flow_id,
                request=req,
                settings=settings_a,
                db=db,
                lifecycle_manager=lifecycle_a,
            )

            with pytest.raises(AppException) as mismatch_exc:
                svc.explain_flow(
                    run_id=int(det_res.run_id),
                    flow_id=flow_id,
                    request=req,
                    settings=settings_a,
                    db=db,
                    lifecycle_manager=lifecycle_b,
                )
            assert mismatch_exc.value.status_code == 409
            assert mismatch_exc.value.error_code == "EXPLANATION_MODEL_MISMATCH"

            run_row = db.query(DetectionRun).filter(DetectionRun.id == int(det_res.run_id)).first()
            assert run_row is not None and run_row.artifact_dir is not None
            summary_path = env_a["processed_dir"] / run_row.artifact_dir / SUMMARY_FILENAME
            orig_summary = summary_path.read_text(encoding="utf-8")
            orig_obj = json.loads(orig_summary)

            for key in ("run_id", "dataset_id", "graph_id", "preprocessing_run_id"):
                bad_obj = json.loads(orig_summary)
                bad_obj[key] = int(orig_obj[key]) + 999
                summary_path.write_text(json.dumps(bad_obj), encoding="utf-8")
                with pytest.raises(AppException) as id_exc:
                    svc.get_cached_explanation(
                        run_id=int(det_res.run_id), flow_id=flow_id, request=req, settings=settings_a, db=db
                    )
                assert id_exc.value.status_code == 500
                assert id_exc.value.error_code == "DETECTION_ARTIFACT_CORRUPT"
                with pytest.raises(AppException) as post_id_exc:
                    svc.explain_flow(
                        run_id=int(det_res.run_id),
                        flow_id=flow_id,
                        request=req,
                        settings=settings_a,
                        db=db,
                        lifecycle_manager=lifecycle_a,
                    )
                assert post_id_exc.value.status_code == 500
                assert post_id_exc.value.error_code == "DETECTION_ARTIFACT_CORRUPT"

            bad_model = json.loads(orig_summary)
            bad_model["model"]["experiment_name"] = "wrong_name"
            summary_path.write_text(json.dumps(bad_model), encoding="utf-8")
            with pytest.raises(AppException) as mod_exc:
                svc.get_cached_explanation(
                    run_id=int(det_res.run_id), flow_id=flow_id, request=req, settings=settings_a, db=db
                )
            assert mod_exc.value.status_code == 500
            assert mod_exc.value.error_code == "DETECTION_ARTIFACT_CORRUPT"
            summary_path.write_text(orig_summary, encoding="utf-8")
    finally:
        env_a["engine"].dispose()
        env_b["engine"].dispose()
