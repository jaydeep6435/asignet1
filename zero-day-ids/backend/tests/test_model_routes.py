
from __future__ import annotations

from collections.abc import Generator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings, get_settings
from app.main import app
from app.ml.baseline_artifacts import ARTIFACTS_DIRNAME, PROTOTYPE_BANK_FILENAME
from app.ml.baseline_pipeline import BaselineTrainingConfig, run_baseline_training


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
def model_route_client(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Generator[tuple[TestClient, Settings], None, None]:
    experiments_dir = tmp_path / "experiments"
    checkpoints_dir = tmp_path / "checkpoints"
    csv_path = _write_cic_csv(tmp_path / "cic.csv")

    run_baseline_training(
        BaselineTrainingConfig(
            csv_path=csv_path,
            dataset_profile="cic_ids2017_traffic_labelling",
            experiment_name="cic_route_model",
            experiment_id="exp_route_v1",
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

    test_settings = Settings(
        experiments_dir=str(experiments_dir),
        checkpoints_dir=str(checkpoints_dir),
        raw_data_dir=str(tmp_path / "raw"),
        processed_data_dir=str(tmp_path / "processed"),
        database_url=f"sqlite:///{tmp_path / 'model_routes.db'}",
        default_baseline_experiment_id=None,
    )
    monkeypatch.setattr("app.main.settings", test_settings)
    app.dependency_overrides[get_settings] = lambda: test_settings
    with TestClient(app) as client:
        yield client, test_settings
    app.dependency_overrides.clear()

def test_model_lifecycle_routes_and_path_non_leakage(
    model_route_client: tuple[TestClient, Settings],
) -> None:
    client, test_settings = model_route_client

    status_before = client.get("/api/v1/models/status")
    assert status_before.status_code == 200
    assert status_before.json()["status"] == "unloaded"

    listing = client.get("/api/v1/models/experiments")
    assert listing.status_code == 200
    list_body = listing.json()
    assert list_body["total"] == 1
    assert list_body["experiments"][0]["experiment_id"] == "exp_route_v1"
    assert list_body["experiments"][0]["has_valid_manifest"] is True
    assert test_settings.experiments_dir not in listing.text

    load_resp = client.post("/api/v1/models/load", json={"experiment_id": "exp_route_v1"})
    assert load_resp.status_code == 200
    loaded = load_resp.json()
    assert loaded["status"] == "loaded"
    assert loaded["inference_mode"] == "stage_a"
    assert loaded["experiment_id"] == "exp_route_v1"
    assert loaded["novel_classes"] == []
    assert test_settings.experiments_dir not in load_resp.text
    assert test_settings.checkpoints_dir not in load_resp.text

    info_resp = client.get("/api/v1/info")
    assert info_resp.status_code == 200
    assert info_resp.json()["ml_engine_status"] == "implemented"

    unload_resp = client.post("/api/v1/models/unload")
    assert unload_resp.status_code == 200
    assert unload_resp.json()["status"] == "unloaded"

def test_model_load_errors_and_tamper_via_http(
    model_route_client: tuple[TestClient, Settings],
) -> None:
    client, test_settings = model_route_client

    missing = client.post("/api/v1/models/load", json={"experiment_id": "does_not_exist"})
    assert missing.status_code == 404
    assert missing.json()["error"] == "MISSING_BASELINE_ARTIFACT"

    traversal = client.post("/api/v1/models/load", json={"experiment_id": "../escape"})
    assert traversal.status_code == 422

    proto_file = (
        Path(test_settings.experiments_dir)
        / "exp_route_v1"
        / ARTIFACTS_DIRNAME
        / PROTOTYPE_BANK_FILENAME
    )
    proto_file.write_bytes(b"corrupted")
    tampered = client.post("/api/v1/models/load", json={"experiment_id": "exp_route_v1"})
    assert tampered.status_code == 400
    assert tampered.json()["error"] == "ARTIFACT_CHECKSUM_MISMATCH"
