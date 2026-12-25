
from __future__ import annotations

from collections.abc import Generator
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings, get_settings
from app.database.base import Base
from app.database.session import get_db, get_session_factory
from app.main import app
from app.ml.baseline_pipeline import BaselineTrainingConfig, run_baseline_training
from app.ml.dataset_profiles import list_dataset_profiles


def _write_canonical_csv(path: Path, *, rows: list[tuple[str, float]]) -> Path:
    header = (
        "src_ip,dst_ip,src_port,dst_port,protocol,timestamp,flow_end_ts,"
        "flow_duration_sec,fwd_packets,bwd_packets,fwd_bytes,bwd_bytes,label\n"
    )
    lines = [header]
    for idx, (label, ts) in enumerate(rows):
        dur = 0.5
        lines.append(
            f"192.168.1.{(idx % 4) + 1},10.0.0.{(idx % 3) + 1},{40000 + idx},443,TCP,"
            f"{ts},{ts + dur},{dur},4,4,400,350,{label}\n"
        )
    path.write_text("".join(lines), encoding="utf-8")
    return path

def _write_cic_train_csv(path: Path) -> Path:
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
def m1_client_env(
    tmp_path: Path,
) -> Generator[tuple[TestClient, Settings, sessionmaker[Session]], None, None]:
    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    experiments_dir = tmp_path / "experiments"
    checkpoints_dir = tmp_path / "checkpoints"
    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)
    experiments_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir.mkdir(parents=True, exist_ok=True)

    db_path = tmp_path / "m1_workflow.db"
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
    )

    def _override_settings() -> Settings:
        return test_settings

    def _override_db() -> Generator[Session, None, None]:
        db = session_factory()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_settings] = _override_settings
    app.dependency_overrides[get_db] = _override_db
    app.dependency_overrides[get_session_factory] = lambda: session_factory
    try:
        with TestClient(app) as client:
            yield client, test_settings, session_factory
    finally:
        app.dependency_overrides.clear()
        engine.dispose()

def test_traffic_profiles_discovery(
    m1_client_env: tuple[TestClient, Settings, sessionmaker[Session]],
) -> None:
    client, _, _ = m1_client_env
    resp = client.get("/api/v1/traffic/profiles")
    assert resp.status_code == 200
    body = resp.json()
    registered = set(list_dataset_profiles())
    returned_ids = {p["profile_id"] for p in body["profiles"]}
    assert body["total"] == len(registered)
    assert returned_ids == registered

    cic = next(p for p in body["profiles"] if p["profile_id"] == "cic_ids2017_traffic_labelling")
    assert cic["supported_extensions"] == [".csv"]
    assert cic["header_format"] == "header_row"
    assert "cp1252" in cic["fallback_encodings"]
    assert cic["duration_unit"] == "us"

    unsw = next(p for p in body["profiles"] if p["profile_id"] == "unsw_nb15_raw")
    assert unsw["header_format"] == "explicit_headers"
    assert unsw["supported_extensions"] == [".csv"]

    pcap = next(p for p in body["profiles"] if p["profile_id"] == "canonical_pcap")
    assert pcap["supported_extensions"] == [".pcap", ".pcapng"]
    assert pcap["header_format"] == "packet_capture"

def _upload_and_preprocess(
    client: TestClient,
    *,
    filename: str,
    csv_path: Path,
) -> tuple[int, int]:
    up = client.post(
        "/api/v1/traffic/upload",
        files={"file": (filename, csv_path.read_bytes(), "text/csv")},
    )
    assert up.status_code == 201, up.text
    ds_id = int(up.json()["id"])

    prep = client.post(f"/api/v1/traffic/datasets/{ds_id}/preprocess", json={})
    assert prep.status_code == 202, prep.text
    run_id = int(prep.json()["run_id"])

    st = client.get(f"/api/v1/traffic/datasets/{ds_id}/status")
    assert st.status_code == 200
    assert st.json()["status"] == "preprocessed"
    return ds_id, run_id

def test_bounded_graph_construction_full_chronological_and_label_independent(
    m1_client_env: tuple[TestClient, Settings, sessionmaker[Session]],
    tmp_path: Path,
) -> None:
    client, settings, _ = m1_client_env
    rows = [("BENIGN", 1_700_000_000.0 + i * 10.0) for i in range(12)]
    csv_path = _write_canonical_csv(tmp_path / "sample.csv", rows=rows)
    ds_id, run_id = _upload_and_preprocess(client, filename="sample.csv", csv_path=csv_path)

    bad_full = client.post(
        f"/api/v1/traffic/datasets/{ds_id}/build-graph",
        json={"run_id": run_id, "window_strategy": "full", "max_flows": 5},
    )
    assert bad_full.status_code == 422

    bad_max = client.post(
        f"/api/v1/traffic/datasets/{ds_id}/build-graph",
        json={"run_id": run_id, "window_strategy": "chronological_first", "max_flows": 20_001},
    )
    assert bad_max.status_code == 422

    full_resp = client.post(
        f"/api/v1/traffic/datasets/{ds_id}/build-graph",
        json={"run_id": run_id, "window_strategy": "full"},
    )
    assert full_resp.status_code == 201
    full_body = full_resp.json()
    assert full_body["window_strategy"] == "full"
    assert full_body["source_flow_count"] == 12
    assert full_body["selected_flow_count"] == 12
    assert full_body["excluded_flow_count"] == 0
    assert full_body["edge_count"] == 12

    bnd_resp_1 = client.post(
        f"/api/v1/traffic/datasets/{ds_id}/build-graph",
        json={"run_id": run_id, "window_strategy": "chronological_first", "max_flows": 5},
    )
    assert bnd_resp_1.status_code == 201
    b1 = bnd_resp_1.json()
    assert b1["window_strategy"] == "chronological_first"
    assert b1["source_flow_count"] == 12
    assert b1["selected_flow_count"] == 5
    assert b1["excluded_flow_count"] == 7
    assert b1["edge_count"] == 5
    assert b1["window_start_ts"] == 1_700_000_000.0
    assert b1["window_end_ts"] == 1_700_000_040.0

    labels_path = Path(settings.processed_data_dir) / f"dataset_{ds_id}" / f"run_{run_id}" / "labels.parquet"
    if labels_path.exists():
        lbl_df = pd.read_parquet(labels_path)
        lbl_df["label"] = "DoS"
        lbl_df.to_parquet(labels_path, index=False)

    bnd_resp_2 = client.post(
        f"/api/v1/traffic/datasets/{ds_id}/build-graph",
        json={"run_id": run_id, "window_strategy": "chronological_first", "max_flows": 5},
    )
    assert bnd_resp_2.status_code == 201
    b2 = bnd_resp_2.json()
    assert b2["selected_flow_count"] == 5
    assert b2["window_start_ts"] == b1["window_start_ts"]
    assert b2["window_end_ts"] == b1["window_end_ts"]

    list_resp = client.get(f"/api/v1/traffic/datasets/{ds_id}/graphs")
    assert list_resp.status_code == 200
    assert list_resp.json()["total"] == 3

def test_bounded_graph_rejects_missing_and_ambiguous_timestamps(
    m1_client_env: tuple[TestClient, Settings, sessionmaker[Session]],
    tmp_path: Path,
) -> None:
    client, settings, _ = m1_client_env

    rows_ok = [("BENIGN", 1_700_000_000.0 + i) for i in range(6)]
    csv_a = _write_canonical_csv(tmp_path / "missing_ts.csv", rows=rows_ok)
    ds_a_id, run_a_id = _upload_and_preprocess(client, filename="missing_ts.csv", csv_path=csv_a)
    canon_a = Path(settings.processed_data_dir) / f"dataset_{ds_a_id}" / f"run_{run_a_id}" / "canonical_flows.parquet"
    df_a = pd.read_parquet(canon_a)
    df_a["flow_start_ts"] = None
    df_a.to_parquet(canon_a, index=False)

    resp_a = client.post(
        f"/api/v1/traffic/datasets/{ds_a_id}/build-graph",
        json={"run_id": run_a_id, "window_strategy": "chronological_first", "max_flows": 3},
    )
    assert resp_a.status_code == 422
    assert resp_a.json()["error"] == "UNRELIABLE_TIMESTAMPS"

    rows_wrap = [
        ("BENIGN", 1_700_046_000.0),
        ("BENIGN", 1_700_046_060.0),
        ("BENIGN", 1_700_003_600.0),
        ("BENIGN", 1_700_003_660.0),
    ]
    csv_b = _write_canonical_csv(tmp_path / "wrap_ts.csv", rows=rows_wrap)
    ds_b_id, run_b_id = _upload_and_preprocess(client, filename="wrap_ts.csv", csv_path=csv_b)

    resp_b = client.post(
        f"/api/v1/traffic/datasets/{ds_b_id}/build-graph",
        json={"run_id": run_b_id, "window_strategy": "chronological_first", "max_flows": 2},
    )
    assert resp_b.status_code == 422
    assert resp_b.json()["error"] == "UNRELIABLE_TIMESTAMPS"

def test_incompatible_model_graph_rejected_before_inference(
    m1_client_env: tuple[TestClient, Settings, sessionmaker[Session]],
    tmp_path: Path,
) -> None:
    client, settings, _ = m1_client_env
    train_csv = _write_cic_train_csv(tmp_path / "train.csv")
    run_baseline_training(
        BaselineTrainingConfig(
            csv_path=train_csv,
            dataset_profile="cic_ids2017_traffic_labelling",
            experiment_name="m1_compat_model",
            experiment_id="exp_m1_compat",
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
            experiments_dir=Path(settings.experiments_dir),
            checkpoints_dir=Path(settings.checkpoints_dir),
        )
    )
    load_resp = client.post("/api/v1/models/load", json={"experiment_id": "exp_m1_compat"})
    assert load_resp.status_code == 200

    infer_csv = _write_canonical_csv(
        tmp_path / "infer.csv",
        rows=[("BENIGN", 1_700_000_000.0 + i) for i in range(6)],
    )
    ds_id, run_id = _upload_and_preprocess(client, filename="infer.csv", csv_path=infer_csv)

    graph_resp = client.post(
        f"/api/v1/traffic/datasets/{ds_id}/build-graph",
        json={"run_id": run_id, "window_strategy": "full"},
    )
    assert graph_resp.status_code == 201
    graph_id = graph_resp.json()["id"]

    from dataclasses import replace

    mgr = app.state.model_lifecycle
    active_bundle = mgr._active_bundle
    assert active_bundle is not None
    bad_model_cfg = active_bundle.baseline.model_config.model_copy(update={"edge_dim": 999})
    bad_baseline = replace(active_bundle.baseline, model_config=bad_model_cfg)
    mgr._active_bundle = replace(active_bundle, baseline=bad_baseline)

    det_resp = client.post(
        "/api/v1/detection/runs",
        json={"dataset_id": ds_id, "graph_id": graph_id, "auto_build_graph": False},
    )
    assert det_resp.status_code == 422
    assert det_resp.json()["error"] == "INCOMPATIBLE_MODEL_GRAPH"

def test_sequential_first_bounded_graph_preserves_ingestion_order_and_metadata(
    m1_client_env: tuple[TestClient, Settings, sessionmaker[Session]],
    tmp_path: Path,
) -> None:
    import hashlib
    import json

    import numpy as np
    import pyarrow.parquet as pq

    client, settings, _ = m1_client_env
    rows_wrap = [
        ("BENIGN", 1_700_046_000.0),
        ("DDoS", 1_700_003_600.0),
        ("BENIGN", 1_700_001_000.0),
        ("PortScan", 1_700_050_000.0),
    ]
    csv_path = _write_canonical_csv(tmp_path / "seq_wrap.csv", rows=rows_wrap)
    ds_id, run_id = _upload_and_preprocess(client, filename="seq_wrap.csv", csv_path=csv_path)

    chrono_resp = client.post(
        f"/api/v1/traffic/datasets/{ds_id}/build-graph",
        json={"run_id": run_id, "window_strategy": "chronological_first", "max_flows": 2},
    )
    assert chrono_resp.status_code == 422
    assert chrono_resp.json()["error"] == "UNRELIABLE_TIMESTAMPS"

    seq_resp = client.post(
        f"/api/v1/traffic/datasets/{ds_id}/build-graph",
        json={"run_id": run_id, "window_strategy": "sequential_first", "max_flows": 2},
    )
    assert seq_resp.status_code == 201
    body = seq_resp.json()
    assert body["dataset_id"] == ds_id
    assert body["preprocessing_run_id"] == run_id
    assert body["window_strategy"] == "sequential_first"
    assert body["has_reliable_chronology"] is False
    assert body["selection_order"] == "canonical_ingestion_order"
    assert body["max_flows"] == 2
    assert body["source_flow_count"] == 4
    assert body["selected_flow_count"] == 2
    assert body["excluded_flow_count"] == 2
    assert body["edge_count"] == 2

    expected_sha = hashlib.sha256(np.asarray([1, 2], dtype=np.int64).tobytes()).hexdigest()
    assert body["selected_flow_ids_sha256"] == expected_sha

    graph_dir = Path(settings.processed_data_dir) / f"dataset_{ds_id}" / "graphs" / f"graph_{body['id']}"
    edges_df = pq.read_table(graph_dir / "edges.parquet").to_pandas()
    assert edges_df["flow_id"].tolist() == [1, 2]
    assert edges_df["flow_start_ts"].tolist() == [1_700_046_000.0, 1_700_003_600.0]
    assert "label" not in edges_df.columns
    assert "label_str" not in edges_df.columns

    meta = json.loads((graph_dir / "graph_metadata.json").read_text(encoding="utf-8"))
    assert meta["window_strategy"] == "sequential_first"
    assert meta["has_reliable_chronology"] is False
    assert meta["selection_order"] == "canonical_ingestion_order"
    assert meta["source_dataset_id"] == ds_id
    assert meta["preprocessing_run_id"] == run_id
    assert meta["selected_flow_ids_sha256"] == expected_sha
