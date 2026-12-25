
from __future__ import annotations

import json
from collections.abc import Generator
from pathlib import Path
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from fastapi.testclient import TestClient
from scapy.layers.inet import IP, TCP
from scapy.layers.l2 import Ether
from scapy.utils import wrpcap
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings, get_settings
from app.database.base import Base
from app.database.session import get_db, get_session_factory
from app.main import app
from app.models.traffic import TrafficDataset
from app.services.graph_builder import (
    EDGES_ARROW_SCHEMA,
    NODES_ARROW_SCHEMA,
    TrafficGraphBuilder,
)


@pytest.fixture()
def graph_env(
    tmp_path: Path,
) -> Generator[tuple[TestClient, Path, Path, sessionmaker[Session], Settings], None, None]:
    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)
    db_path = tmp_path / "test_m24.db"

    engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
    testing_session_local = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)

    test_settings = Settings(
        raw_data_dir=str(raw_dir),
        processed_data_dir=str(processed_dir),
        database_url=f"sqlite:///{db_path}",
    )

    def override_get_db() -> Generator[Session, None, None]:
        db = testing_session_local()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_settings] = lambda: test_settings
    app.dependency_overrides[get_session_factory] = lambda: testing_session_local

    with TestClient(app) as client:
        yield client, raw_dir, processed_dir, testing_session_local, test_settings

    app.dependency_overrides.clear()
    engine.dispose()

def _upload_and_preprocess_csv(client: TestClient, csv_text: str, name: str = "g.csv") -> tuple[int, int]:
    up = client.post("/api/v1/traffic/upload", files={"file": (name, csv_text.encode("utf-8"), "text/csv")})
    assert up.status_code == 201
    ds_id = up.json()["id"]
    trig = client.post(f"/api/v1/traffic/datasets/{ds_id}/preprocess")
    assert trig.status_code == 202
    return ds_id, trig.json()["run_id"]

def test_csv_canonical_to_graph_and_deterministic_nodes_and_labels_isolated(
    graph_env: tuple[TestClient, Path, Path, sessionmaker[Session], Settings],
) -> None:
    client, _, processed_dir, _, _ = graph_env
    csv_text = (
        "src_ip,dst_ip,src_port,dst_port,protocol,duration,fwd_packets,bwd_packets,fwd_bytes,bwd_bytes,Label\n"
        "10.0.0.2,10.0.0.1,5000,443,TCP,1.0,2,1,200,100,ATTACK\n"
        "10.0.0.2,10.0.0.1,5001,80,TCP,2.0,3,2,300,200,BENIGN\n"
        "10.0.0.3,10.0.0.3,123,123,UDP,0.5,1,0,64,0,BENIGN\n"
    )
    ds_id, run_id = _upload_and_preprocess_csv(client, csv_text)

    labels_path = processed_dir / f"dataset_{ds_id}" / f"run_{run_id}" / "labels.parquet"
    assert labels_path.exists()
    labels_path.unlink()

    resp = client.post(f"/api/v1/traffic/datasets/{ds_id}/build-graph")
    assert resp.status_code == 201
    g_data = resp.json()
    assert g_data["status"] == "completed"
    assert g_data["node_count"] == 3
    assert g_data["edge_count"] == 3
    assert g_data["self_loop_count"] == 1
    assert g_data["has_timestamps"] is False
    assert "artifact_dir" not in g_data

    st = client.get(f"/api/v1/traffic/datasets/{ds_id}/status").json()
    assert st["status"] == "graph_ready"

    graph_dir = processed_dir / f"dataset_{ds_id}" / "graphs" / f"graph_{g_data['id']}"
    assert graph_dir.exists()
    assert not (processed_dir / f"dataset_{ds_id}" / "graphs" / f".staging_graph_{g_data['id']}").exists()

    nodes_tbl = pq.read_table(graph_dir / "nodes.parquet")
    edges_tbl = pq.read_table(graph_dir / "edges.parquet")
    assert nodes_tbl.schema.equals(NODES_ARROW_SCHEMA, check_metadata=False)
    assert edges_tbl.schema.equals(EDGES_ARROW_SCHEMA, check_metadata=False)

    nodes_df = nodes_tbl.to_pandas()
    assert nodes_df["ip"].tolist() == ["10.0.0.1", "10.0.0.2", "10.0.0.3"]
    assert nodes_df["node_id"].tolist() == [0, 1, 2]
    assert nodes_df.loc[nodes_df["ip"] == "10.0.0.2", "out_flow_count"].iloc[0] == 2
    assert nodes_df.loc[nodes_df["ip"] == "10.0.0.2", "out_bytes_total"].iloc[0] == 500
    assert nodes_df.loc[nodes_df["ip"] == "10.0.0.2", "out_packets_total"].iloc[0] == 5
    assert nodes_df.loc[nodes_df["ip"] == "10.0.0.2", "unique_dst_ports"].iloc[0] == 2
    assert nodes_df.loc[nodes_df["ip"] == "10.0.0.1", "in_flow_count"].iloc[0] == 2
    assert nodes_df.loc[nodes_df["ip"] == "10.0.0.1", "in_bytes_total"].iloc[0] == 300
    assert nodes_df.loc[nodes_df["ip"] == "10.0.0.1", "in_packets_total"].iloc[0] == 3
    assert nodes_df.loc[nodes_df["ip"] == "10.0.0.1", "unique_src_ports"].iloc[0] == 2

    edges_df = edges_tbl.to_pandas()
    assert "Label" not in edges_df.columns
    assert "Label" not in nodes_df.columns
    assert edges_df["flow_id"].tolist() == [1, 2, 3]
    assert edges_df["flow_start_ts"].isna().all()

    meta = json.loads((graph_dir / "graph_metadata.json").read_text(encoding="utf-8"))
    assert meta["has_timestamps"] is False
    assert meta["graph_type"] == "MultiDiGraph"
    assert meta["self_loop_count"] == 1

def test_pcap_canonical_to_graph_preserves_direction_and_timestamps(
    graph_env: tuple[TestClient, Path, Path, sessionmaker[Session], Settings],
    tmp_path: Path,
) -> None:
    client, _, processed_dir, _, _ = graph_env
    pcap_path = tmp_path / "cap.pcap"
    p1 = Ether(src="00:11:22:33:44:55", dst="66:77:88:99:aa:bb") / IP(src="192.168.1.10", dst="10.0.0.5") / TCP(sport=50000, dport=443, flags="S")
    p1.time = 1000.0
    p2 = Ether(src="66:77:88:99:aa:bb", dst="00:11:22:33:44:55") / IP(src="10.0.0.5", dst="192.168.1.10") / TCP(sport=443, dport=50000, flags="SA")
    p2.time = 1001.0
    p3 = Ether(src="00:11:22:33:44:55", dst="66:77:88:99:aa:bb") / IP(src="172.16.0.1", dst="172.16.0.2") / TCP(sport=1111, dport=80, flags="S")
    p3.time = 1002.0
    wrpcap(str(pcap_path), [p1, p2, p3])

    up = client.post("/api/v1/traffic/upload", files={"file": ("cap.pcap", pcap_path.read_bytes(), "application/octet-stream")})
    ds_id = up.json()["id"]
    client.post(f"/api/v1/traffic/datasets/{ds_id}/preprocess")

    resp = client.post(f"/api/v1/traffic/datasets/{ds_id}/build-graph")
    assert resp.status_code == 201
    g_data = resp.json()
    assert g_data["node_count"] == 4
    assert g_data["edge_count"] == 2
    assert g_data["has_timestamps"] is True

    graph_dir = processed_dir / f"dataset_{ds_id}" / "graphs" / f"graph_{g_data['id']}"
    edges_df = pq.read_table(graph_dir / "edges.parquet").to_pandas()
    first_edge = edges_df.iloc[0]
    assert first_edge["src_ip"] == "192.168.1.10"
    assert first_edge["dst_ip"] == "10.0.0.5"
    assert first_edge["fwd_packets"] == 1
    assert first_edge["bwd_packets"] == 1
    assert first_edge["syn_count"] == 2

def test_missing_ip_rejected_with_400_graph_not_supported(
    graph_env: tuple[TestClient, Path, Path, sessionmaker[Session], Settings],
) -> None:
    client, _, processed_dir, _, _ = graph_env
    ds_id, _ = _upload_and_preprocess_csv(
        client,
        "protocol,duration,fwd_packets,bwd_packets,fwd_bytes,bwd_bytes\nTCP,1.0,1,1,60,60\n",
        name="no_ips.csv",
    )

    resp = client.post(f"/api/v1/traffic/datasets/{ds_id}/build-graph")
    assert resp.status_code == 400
    assert resp.json()["error"] == "GRAPH_NOT_SUPPORTED"

    st = client.get(f"/api/v1/traffic/datasets/{ds_id}/status").json()
    assert st["status"] == "preprocessed"

    graphs = client.get(f"/api/v1/traffic/datasets/{ds_id}/graphs").json()
    assert graphs["total"] == 1
    assert graphs["graphs"][0]["status"] == "failed"
    assert graphs["graphs"][0]["error_code"] == "GRAPH_NOT_SUPPORTED"
    graphs_dir = processed_dir / f"dataset_{ds_id}" / "graphs"
    assert not graphs_dir.exists() or not any(
        p.name.startswith(".staging_graph_") for p in graphs_dir.iterdir()
    )

def test_duplicate_flow_id_corrupt_parquet_and_ownership_validation(
    graph_env: tuple[TestClient, Path, Path, sessionmaker[Session], Settings],
) -> None:
    client, _, processed_dir, session_factory, _ = graph_env
    ds1, run1 = _upload_and_preprocess_csv(
        client,
        "src_ip,dst_ip,protocol,duration,fwd_packets,bwd_packets,fwd_bytes,bwd_bytes\n"
        "10.0.0.1,10.0.0.2,TCP,1.0,1,1,60,60\n",
        name="ds1.csv",
    )
    ds2, run2 = _upload_and_preprocess_csv(
        client,
        "src_ip,dst_ip,protocol,duration,fwd_packets,bwd_packets,fwd_bytes,bwd_bytes\n"
        "10.0.0.3,10.0.0.4,UDP,1.0,1,1,60,60\n",
        name="ds2.csv",
    )

    mismatch = client.post(f"/api/v1/traffic/datasets/{ds1}/build-graph", json={"run_id": run2})
    assert mismatch.status_code == 404
    assert mismatch.json()["error"] == "RUN_NOT_FOUND"

    flows_path = processed_dir / f"dataset_{ds1}" / f"run_{run1}" / "canonical_flows.parquet"
    tbl = pq.read_table(flows_path)
    dup_tbl = pa.concat_tables([tbl, tbl])
    pq.write_table(dup_tbl, flows_path)

    dup_resp = client.post(f"/api/v1/traffic/datasets/{ds1}/build-graph")
    assert dup_resp.status_code == 400
    assert dup_resp.json()["error"] == "DUPLICATE_FLOW_ID"

    corrupt_path = processed_dir / f"dataset_{ds2}" / f"run_{run2}" / "canonical_flows.parquet"
    corrupt_path.write_bytes(b"corrupt-parquet")
    corrupt_resp = client.post(f"/api/v1/traffic/datasets/{ds2}/build-graph")
    assert corrupt_resp.status_code == 400
    assert corrupt_resp.json()["error"] == "INVALID_CANONICAL_ARTIFACT"

    with session_factory() as db:
        assert db.query(TrafficDataset).filter(TrafficDataset.id == ds1).one().status == "preprocessed"
        assert db.query(TrafficDataset).filter(TrafficDataset.id == ds2).one().status == "preprocessed"

def test_multiple_graph_builds_preserve_prior_artifacts_and_cleanup_on_failure(
    graph_env: tuple[TestClient, Path, Path, sessionmaker[Session], Settings],
) -> None:
    client, _, processed_dir, _, _ = graph_env
    ds_id, run_id = _upload_and_preprocess_csv(
        client,
        "src_ip,dst_ip,protocol,duration,fwd_packets,bwd_packets,fwd_bytes,bwd_bytes\n"
        "10.0.0.1,10.0.0.2,TCP,1.0,1,1,60,60\n",
    )

    g1 = client.post(f"/api/v1/traffic/datasets/{ds_id}/build-graph").json()
    g2 = client.post(f"/api/v1/traffic/datasets/{ds_id}/build-graph", json={"run_id": run_id}).json()
    assert g1["graph_number"] == 1
    assert g2["graph_number"] == 2
    g1_dir = processed_dir / f"dataset_{ds_id}" / "graphs" / f"graph_{g1['id']}"
    g2_dir = processed_dir / f"dataset_{ds_id}" / "graphs" / f"graph_{g2['id']}"
    assert g1_dir.exists()
    assert g2_dir.exists()

    with (
        TestClient(app, raise_server_exceptions=False) as no_raise_client,
        patch(
            "app.services.graph_builder._validate_staged_graph_artifacts",
            side_effect=RuntimeError("Simulated validation failure"),
        ),
    ):
        fail_resp = no_raise_client.post(f"/api/v1/traffic/datasets/{ds_id}/build-graph")
    assert fail_resp.status_code == 500
    assert g1_dir.exists()
    assert g2_dir.exists()
    graphs_dir = processed_dir / f"dataset_{ds_id}" / "graphs"
    assert not graphs_dir.exists() or not any(
        p.name.startswith(".staging_graph_") for p in graphs_dir.iterdir()
    )

    list_resp = client.get(f"/api/v1/traffic/datasets/{ds_id}/graphs").json()
    assert list_resp["total"] == 3
    assert [g["graph_number"] for g in list_resp["graphs"]] == [3, 2, 1]
    assert list_resp["graphs"][0]["status"] == "failed"

def test_asymmetric_directional_node_aggregates_and_edge_totals() -> None:
    records = [
        {
            "flow_id": 1,
            "source_row_index": 1,
            "src_ip": "10.0.0.1",
            "dst_ip": "10.0.0.2",
            "src_port": 50000,
            "dst_port": 443,
            "protocol": "TCP",
            "flow_start_ts": 100.0,
            "flow_end_ts": 101.0,
            "flow_duration_sec": 1.0,
            "fwd_packets": 7,
            "bwd_packets": 2,
            "fwd_bytes": 1400,
            "bwd_bytes": 120,
            "total_packets": 9,
            "total_bytes": 1520,
        }
    ]
    built = TrafficGraphBuilder().build_from_records(records)
    by_ip = {n["ip"]: n for n in built.node_records}
    assert by_ip["10.0.0.1"]["out_bytes_total"] == 1400
    assert by_ip["10.0.0.1"]["out_packets_total"] == 7
    assert by_ip["10.0.0.1"]["in_bytes_total"] == 0
    assert by_ip["10.0.0.2"]["in_bytes_total"] == 120
    assert by_ip["10.0.0.2"]["in_packets_total"] == 2
    assert by_ip["10.0.0.2"]["out_bytes_total"] == 0
    assert built.edge_records[0]["total_bytes"] == 1520
    assert built.edge_records[0]["total_packets"] == 9

def test_has_timestamps_fully_present_vs_partially_missing() -> None:
    base_flow = {
        "src_ip": "10.0.0.1",
        "dst_ip": "10.0.0.2",
        "protocol": "TCP",
        "flow_duration_sec": 1.0,
        "fwd_packets": 1,
        "bwd_packets": 1,
        "fwd_bytes": 60,
        "bwd_bytes": 60,
        "total_packets": 2,
        "total_bytes": 120,
    }
    full = [
        {**base_flow, "flow_id": 1, "flow_start_ts": 100.0, "flow_end_ts": 101.0},
        {**base_flow, "flow_id": 2, "flow_start_ts": 102.0, "flow_end_ts": 103.0},
    ]
    assert TrafficGraphBuilder().build_from_records(full).has_timestamps is True

    partial_missing_end = [
        {**base_flow, "flow_id": 1, "flow_start_ts": 100.0, "flow_end_ts": 101.0},
        {**base_flow, "flow_id": 2, "flow_start_ts": 102.0, "flow_end_ts": None},
    ]
    built_partial = TrafficGraphBuilder().build_from_records(partial_missing_end)
    assert built_partial.has_timestamps is False
    assert len(built_partial.edge_records) == 2
    assert built_partial.edge_records[1]["flow_end_ts"] is None

    partial_inf = [
        {**base_flow, "flow_id": 1, "flow_start_ts": 100.0, "flow_end_ts": float("inf")},
    ]
    assert TrafficGraphBuilder().build_from_records(partial_inf).has_timestamps is False
