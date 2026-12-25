
from __future__ import annotations

from collections.abc import Generator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings, get_settings
from app.database.base import Base
from app.database.session import get_db
from app.main import app
from app.ml.baseline_pipeline import BaselineTrainingConfig, run_baseline_training
from app.models.traffic import TrafficDataset
from app.services.preprocessing_service import canonicalize_dataset_to_parquet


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
def detection_route_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Generator[tuple[TestClient, Settings, sessionmaker[Session]], None, None]:
    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    experiments_dir = tmp_path / "experiments"
    checkpoints_dir = tmp_path / "checkpoints"
    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    train_csv = _write_cic_csv(tmp_path / "route_train.csv")
    run_baseline_training(
        BaselineTrainingConfig(
            csv_path=train_csv,
            dataset_profile="cic_ids2017_traffic_labelling",
            experiment_name="route_det_model",
            experiment_id="exp_det_route",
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

    db_path = tmp_path / "det_routes.db"
    engine = create_engine(
        f"sqlite:///{db_path}",
        connect_args={"check_same_thread": False},
    )
    session_factory = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)

    test_settings = Settings(
        raw_data_dir=str(raw_dir),
        processed_data_dir=str(processed_dir),
        experiments_dir=str(experiments_dir),
        checkpoints_dir=str(checkpoints_dir),
        database_url=f"sqlite:///{db_path}",
        default_baseline_experiment_id=None,
    )

    def override_get_db() -> Generator[Session, None, None]:
        db = session_factory()
        try:
            yield db
        finally:
            db.close()

    monkeypatch.setattr("app.main.settings", test_settings)
    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_settings] = lambda: test_settings

    with TestClient(app) as client:
        yield client, test_settings, session_factory

    app.dependency_overrides.clear()
    engine.dispose()

def test_detection_route_upload_preprocess_detect_list_and_paginate(
    detection_route_env: tuple[TestClient, Settings, sessionmaker[Session]],
) -> None:
    client, test_settings, session_factory = detection_route_env

    csv_bytes = (
        b"src_ip,dst_ip,src_port,dst_port,protocol,flow_duration_sec,fwd_packets,bwd_packets,fwd_bytes,bwd_bytes\n"
        + b"".join(
            f"10.1.0.{k + 1},192.168.1.10,{30000 + k},80,TCP,0.4,5,2,400,150\n".encode()
            for k in range(8)
        )
    )
    upload_resp = client.post(
        "/api/v1/traffic/upload",
        files={"file": ("probe.csv", csv_bytes, "text/csv")},
    )
    assert upload_resp.status_code == 201
    dataset_id = int(upload_resp.json()["id"])

    unloaded_det = client.post("/api/v1/detection/runs", json={"dataset_id": dataset_id})
    assert unloaded_det.status_code == 409
    assert unloaded_det.json()["error"] == "MODEL_NOT_LOADED"

    load_resp = client.post("/api/v1/models/load", json={"experiment_id": "exp_det_route"})
    assert load_resp.status_code == 200

    uploaded_det = client.post("/api/v1/detection/runs", json={"dataset_id": dataset_id})
    assert uploaded_det.status_code == 409
    assert uploaded_det.json()["error"] == "DATASET_NOT_PREPROCESSED"

    with session_factory() as db:
        ds = db.query(TrafficDataset).filter(TrafficDataset.id == dataset_id).first()
        assert ds is not None
        canonicalize_dataset_to_parquet(ds, test_settings, db)
        ds.status = "preprocessed"
        db.commit()

    det_resp = client.post(
        "/api/v1/detection/runs",
        headers={"Idempotency-Key": "http-run-1"},
        json={"dataset_id": dataset_id, "prediction_limit": 5},
    )
    assert det_resp.status_code == 200
    body = det_resp.json()
    run_id = int(body["run_id"])
    assert body["status"] == "completed"
    assert body["model"]["experiment_id"] == "exp_det_route"
    assert body["model"]["inference_mode"] == "stage_a"
    assert body["summary"]["total_flows"] == 8
    assert body["summary"]["novel_attack_count"] == 0
    assert body["predictions"]["total"] == 8
    assert len(body["predictions"]["items"]) == 5
    assert body["predictions"]["has_more"] is True
    assert test_settings.processed_data_dir not in det_resp.text
    assert test_settings.experiments_dir not in det_resp.text

    replay_resp = client.post(
        "/api/v1/detection/runs",
        headers={"Idempotency-Key": "http-run-1"},
        json={"dataset_id": dataset_id, "prediction_limit": 3},
    )
    assert replay_resp.status_code == 200
    assert replay_resp.json()["run_id"] == run_id
    assert len(replay_resp.json()["predictions"]["items"]) == 3

    list_resp = client.get(f"/api/v1/detection/runs?dataset_id={dataset_id}")
    assert list_resp.status_code == 200
    assert list_resp.json()["total"] == 1
    assert list_resp.json()["runs"][0]["run_id"] == run_id

    detail_resp = client.get(f"/api/v1/detection/runs/{run_id}")
    assert detail_resp.status_code == 200
    assert detail_resp.json()["run_id"] == run_id
    assert detail_resp.json()["predictions"] is None

    page2_resp = client.get(f"/api/v1/detection/runs/{run_id}/predictions?offset=5&limit=5")
    assert page2_resp.status_code == 200
    page2 = page2_resp.json()
    assert page2["total"] == 8
    assert len(page2["items"]) == 3
    assert page2["has_more"] is False
    assert test_settings.processed_data_dir not in page2_resp.text

    first_cat = body["predictions"]["items"][0]["category"]
    filtered_resp = client.get(
        f"/api/v1/detection/runs/{run_id}/predictions?category={first_cat}"
    )
    assert filtered_resp.status_code == 200
    assert all(item["category"] == first_cat for item in filtered_resp.json()["items"])
