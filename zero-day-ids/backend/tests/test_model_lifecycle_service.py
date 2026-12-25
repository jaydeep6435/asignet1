
from __future__ import annotations

import json
import threading
from pathlib import Path

import pytest

from app.core.config import Settings
from app.core.exceptions import AppException
from app.ml.baseline_artifacts import (
    ARTIFACTS_DIRNAME,
    BASELINE_MANIFEST_FILENAME,
    GRAPH_PREPROCESSOR_FILENAME,
    PROTOTYPE_BANK_FILENAME,
    THRESHOLD_CALIBRATION_FILENAME,
)
from app.ml.baseline_pipeline import BaselineTrainingConfig, run_baseline_training
from app.services.model_lifecycle_service import ModelLifecycleManager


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

def _train_baseline(tmp_path: Path, *, experiment_id: str) -> Settings:
    csv_path = _write_cic_csv(tmp_path / f"{experiment_id}.csv")
    experiments_dir = tmp_path / "experiments"
    checkpoints_dir = tmp_path / "checkpoints"
    cfg = BaselineTrainingConfig(
        csv_path=csv_path,
        dataset_profile="cic_ids2017_traffic_labelling",
        experiment_name=f"name_{experiment_id}",
        experiment_id=experiment_id,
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
    run_baseline_training(cfg)
    return Settings(
        experiments_dir=str(experiments_dir),
        checkpoints_dir=str(checkpoints_dir),
        raw_data_dir=str(tmp_path / "raw"),
        processed_data_dir=str(tmp_path / "processed"),
        database_url=f"sqlite:///{tmp_path / 'test.db'}",
    )

def test_load_verify_status_and_unload_stage_a_baseline(tmp_path: Path) -> None:
    settings = _train_baseline(tmp_path, experiment_id="exp_alpha")
    manager = ModelLifecycleManager()

    assert manager.get_status().status == "unloaded"
    with pytest.raises(AppException) as not_loaded:
        manager.require_active_snapshot()
    assert not_loaded.value.error_code == "MODEL_NOT_LOADED"
    assert not_loaded.value.status_code == 409

    listing = manager.list_experiments(settings)
    assert listing.total == 1
    assert listing.experiments[0].experiment_id == "exp_alpha"
    assert listing.experiments[0].has_valid_manifest is True

    status_resp = manager.load_baseline_model(experiment_id="exp_alpha", settings=settings)
    assert status_resp.status == "loaded"
    assert status_resp.inference_mode == "stage_a"
    assert status_resp.experiment_id == "exp_alpha"
    assert status_resp.normal_classes == ["BENIGN"]
    assert status_resp.novel_classes == []
    assert status_resp.checksums_verified is True

    snapshot = manager.require_active_snapshot()
    assert snapshot.baseline.encoder.training is False
    assert all(not p.requires_grad for p in snapshot.baseline.encoder.parameters())

    unloaded = manager.unload_model()
    assert unloaded.status == "unloaded"
    assert manager.get_status().status == "unloaded"
    assert snapshot.experiment_id == "exp_alpha"

@pytest.mark.parametrize(
    "tamper_target,expected_code",
    [
        (PROTOTYPE_BANK_FILENAME, "ARTIFACT_CHECKSUM_MISMATCH"),
        (GRAPH_PREPROCESSOR_FILENAME, "ARTIFACT_CHECKSUM_MISMATCH"),
        (THRESHOLD_CALIBRATION_FILENAME, "ARTIFACT_CHECKSUM_MISMATCH"),
        (BASELINE_MANIFEST_FILENAME, "CORRUPT_BASELINE_MANIFEST"),
    ],
)
def test_tampered_artifacts_rejected_and_active_model_preserved(
    tmp_path: Path,
    tamper_target: str,
    expected_code: str,
) -> None:
    settings = _train_baseline(tmp_path, experiment_id="exp_good")
    _train_baseline(tmp_path, experiment_id="exp_bad")

    manager = ModelLifecycleManager()
    manager.load_baseline_model(experiment_id="exp_good", settings=settings)

    bad_file = Path(settings.experiments_dir) / "exp_bad" / ARTIFACTS_DIRNAME / tamper_target
    bad_file.write_bytes(b"corrupted-payload-bytes")

    with pytest.raises(AppException) as exc_info:
        manager.load_baseline_model(experiment_id="exp_bad", settings=settings)
    assert exc_info.value.error_code == expected_code

    current = manager.get_status()
    assert current.status == "loaded"
    assert current.experiment_id == "exp_good"

def test_tampered_checkpoint_and_incompatible_epoch_rejected(tmp_path: Path) -> None:
    settings = _train_baseline(tmp_path, experiment_id="exp_ckpt_a")
    _train_baseline(tmp_path, experiment_id="exp_ckpt_b")

    manager = ModelLifecycleManager()
    manager.load_baseline_model(experiment_id="exp_ckpt_a", settings=settings)

    ckpt_dir = Path(settings.checkpoints_dir) / "exp_ckpt_b"
    ckpt_files = list(ckpt_dir.glob("*.pt"))
    assert ckpt_files
    ckpt_files[0].write_bytes(b"tampered-checkpoint")

    with pytest.raises(AppException) as ckpt_exc:
        manager.load_baseline_model(experiment_id="exp_ckpt_b", settings=settings)
    assert ckpt_exc.value.error_code == "ARTIFACT_CHECKSUM_MISMATCH"
    assert manager.get_status().experiment_id == "exp_ckpt_a"

    manifest_a = (
        Path(settings.experiments_dir)
        / "exp_ckpt_a"
        / ARTIFACTS_DIRNAME
        / BASELINE_MANIFEST_FILENAME
    )
    payload = json.loads(manifest_a.read_text(encoding="utf-8"))
    payload["calibration_summary"]["threshold"] = -99.5
    manifest_a.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(AppException) as mismatch_exc:
        manager.load_baseline_model(
            experiment_id="exp_ckpt_a",
            settings=settings,
            verify_checksums=False,
        )
    assert mismatch_exc.value.error_code == "INCOMPATIBLE_BASELINE_ARTIFACTS"

def test_concurrent_inference_slot_cap_and_startup_default(tmp_path: Path) -> None:
    settings = _train_baseline(tmp_path, experiment_id="exp_slot")
    manager = ModelLifecycleManager()

    entered = threading.Event()
    release = threading.Event()

    def _hold_slot() -> None:
        with manager.acquire_inference_slot(1):
            entered.set()
            release.wait(timeout=5.0)

    holder = threading.Thread(target=_hold_slot)
    holder.start()
    try:
        assert entered.wait(timeout=2.0)
        with pytest.raises(AppException) as cap_exc, manager.acquire_inference_slot(1):
            pass
        assert cap_exc.value.status_code == 503
        assert cap_exc.value.error_code == "INFERENCE_CAPACITY_EXHAUSTED"
    finally:
        release.set()
        holder.join(timeout=5.0)

    with manager.acquire_inference_slot(1):
        pass

    bad_default = settings.model_copy(update={"default_baseline_experiment_id": "nonexistent_exp"})
    manager.load_default_if_configured(bad_default)
    assert manager.get_status().status == "unloaded"

    good_default = settings.model_copy(update={"default_baseline_experiment_id": "exp_slot"})
    manager.load_default_if_configured(good_default)
    assert manager.get_status().status == "loaded"
    assert manager.get_status().experiment_id == "exp_slot"

def test_startup_default_lineage_loading_fails_safely_when_missing(tmp_path: Path) -> None:
    settings = Settings(
        experiments_dir=str(tmp_path / "experiments"),
        checkpoints_dir=str(tmp_path / "checkpoints"),
        model_versions_dir=str(tmp_path / "versions"),
        default_model_lineage_id="missing_lineage_v1",
        raw_data_dir=str(tmp_path / "raw"),
        processed_data_dir=str(tmp_path / "processed"),
        database_url=f"sqlite:///{tmp_path / 'lin.db'}",
    )
    manager = ModelLifecycleManager()
    manager.load_default_if_configured(settings)
    assert manager.get_status().status == "unloaded"
