
from __future__ import annotations

from collections.abc import Generator
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings, get_settings
from app.database.base import Base
from app.database.session import get_db
from app.main import app
from app.models.traffic import PreprocessingRun, TrafficDataset, TrafficGraph
from app.services.graph_builder import build_graph_from_canonical_dir


@pytest.fixture()
def isolated_env(
    tmp_path: Path,
) -> Generator[tuple[TestClient, Settings, sessionmaker[Session]], None, None]:
    processed_dir = tmp_path / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)
    db_path = tmp_path / "test_explore.db"

    engine = create_engine(
        f"sqlite:///{db_path}",
        connect_args={"check_same_thread": False},
    )
    testing_session_local = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)

    test_settings = Settings(
        database_url=f"sqlite:///{db_path}",
        raw_data_dir=str(tmp_path / "raw"),
        processed_data_dir=str(processed_dir),
        upload_temp_dir=str(tmp_path / "tmp"),
    )

    def override_get_db() -> Generator[Session, None, None]:
        db = testing_session_local()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_settings] = lambda: test_settings
    try:
        with TestClient(app) as client:
            yield client, test_settings, testing_session_local
    finally:
        app.dependency_overrides.clear()

def _write_sample_canonical_dir(canonical_dir: Path) -> None:
    canonical_dir.mkdir(parents=True, exist_ok=True)
    rows = [
        {
            "flow_id": 1,
            "source_row_index": 1,
            "src_ip": "10.0.0.1",
            "dst_ip": "10.0.0.2",
            "src_port": 51001,
            "dst_port": 80,
            "protocol": "TCP",
            "flow_start_ts": 100.0,
            "flow_end_ts": 101.5,
            "flow_duration_sec": 1.5,
            "fwd_packets": 5,
            "bwd_packets": 3,
            "fwd_bytes": 400,
            "bwd_bytes": 240,
            "total_packets": 8,
            "total_bytes": 640,
            "pkt_len_min": 40.0,
            "pkt_len_max": 120.0,
            "pkt_len_mean": 80.0,
            "pkt_len_std": 15.0,
            "iat_min": 0.01,
            "iat_max": 0.4,
            "iat_mean": 0.2,
            "iat_std": 0.1,
            "syn_count": 1,
            "ack_count": 4,
            "fin_count": 1,
            "rst_count": 0,
            "psh_count": 1,
            "urg_count": 0,
        },
        {
            "flow_id": 2,
            "source_row_index": 2,
            "src_ip": "10.0.0.2",
            "dst_ip": "10.0.0.3",
            "src_port": 53000,
            "dst_port": 53,
            "protocol": "UDP",
            "flow_start_ts": 102.0,
            "flow_end_ts": 102.2,
            "flow_duration_sec": 0.2,
            "fwd_packets": 2,
            "bwd_packets": 2,
            "fwd_bytes": 120,
            "bwd_bytes": 180,
            "total_packets": 4,
            "total_bytes": 300,
            "pkt_len_min": 50.0,
            "pkt_len_max": 90.0,
            "pkt_len_mean": 75.0,
            "pkt_len_std": 10.0,
            "iat_min": 0.01,
            "iat_max": 0.1,
            "iat_mean": 0.05,
            "iat_std": 0.02,
            "syn_count": 0,
            "ack_count": 0,
            "fin_count": 0,
            "rst_count": 0,
            "psh_count": 0,
            "urg_count": 0,
        },
        {
            "flow_id": 3,
            "source_row_index": 3,
            "src_ip": "10.0.0.4",
            "dst_ip": "10.0.0.2",
            "src_port": 51003,
            "dst_port": 443,
            "protocol": "TCP",
            "flow_start_ts": 103.0,
            "flow_end_ts": 104.0,
            "flow_duration_sec": 1.0,
            "fwd_packets": 6,
            "bwd_packets": 4,
            "fwd_bytes": 600,
            "bwd_bytes": 300,
            "total_packets": 10,
            "total_bytes": 900,
            "pkt_len_min": 40.0,
            "pkt_len_max": 150.0,
            "pkt_len_mean": 90.0,
            "pkt_len_std": 20.0,
            "iat_min": 0.01,
            "iat_max": 0.3,
            "iat_mean": 0.1,
            "iat_std": 0.05,
            "syn_count": 1,
            "ack_count": 5,
            "fin_count": 1,
            "rst_count": 0,
            "psh_count": 2,
            "urg_count": 0,
        },
    ]
    pq.write_table(pa.Table.from_pylist(rows), canonical_dir / "canonical_flows.parquet")
    (canonical_dir / "metadata.json").write_text('{"dataset_profile":"canonical"}', encoding="utf-8")

def test_explore_graph_returns_stats_and_filters(
    isolated_env: tuple[TestClient, Settings, sessionmaker[Session]],
) -> None:
    client, test_settings, session_factory = isolated_env
    with session_factory() as db:
        ds = TrafficDataset(
            filename="sample.csv",
            file_type="csv",
            file_size_bytes=1024,
            stored_path="sample.csv",
            file_hash="abc123",
            status="graph_ready",
        )
        db.add(ds)
        db.commit()
        db.refresh(ds)

        run = PreprocessingRun(
            dataset_id=ds.id,
            run_number=1,
            status="completed",
            input_record_count=3,
            output_record_count=3,
            skipped_record_count=0,
            artifact_dir=f"dataset_{ds.id}/run_1",
        )
        db.add(run)
        db.commit()
        db.refresh(run)

        processed_root = Path(test_settings.processed_data_dir)
        canonical_dir = processed_root / f"dataset_{ds.id}" / "run_1"
        graph_rel = f"dataset_{ds.id}/graphs/graph_1"
        graph_dir = processed_root / graph_rel
        _write_sample_canonical_dir(canonical_dir)
        built = build_graph_from_canonical_dir(canonical_dir, graph_dir)

        g = TrafficGraph(
            dataset_id=ds.id,
            preprocessing_run_id=run.id,
            graph_number=1,
            status="completed",
            node_count=built.node_count,
            edge_count=built.edge_count,
            self_loop_count=built.self_loop_count,
            has_timestamps=built.has_timestamps,
            artifact_dir=graph_rel,
        )
        db.add(g)
        db.commit()
        db.refresh(g)
        graph_id = g.id

    resp = client.get(f"/api/v1/traffic/graphs/{graph_id}/explore")
    assert resp.status_code == 200
    body = resp.json()
    assert body["stats"]["total_nodes"] == 4
    assert body["stats"]["total_edges"] == 3
    assert body["stats"]["connected_components"] == 1
    assert body["stats"]["isolated_nodes"] == 0
    assert body["sampled"] is False
    assert body["sampling_strategy"] == "full_graph"
    assert len(body["nodes"]) == 4
    assert len(body["edges"]) == 3
    for edge in body["edges"]:
        assert "label" not in edge

    tcp_resp = client.get(f"/api/v1/traffic/graphs/{graph_id}/explore?protocol=TCP")
    assert tcp_resp.status_code == 200
    assert tcp_resp.json()["rendered_edge_count"] == 2

    hub = next(n for n in body["nodes"] if n["ip"] == "10.0.0.2")
    in_resp = client.get(
        f"/api/v1/traffic/graphs/{graph_id}/explore?focus_node_id={hub['node_id']}&direction=inbound"
    )
    assert in_resp.status_code == 200
    in_body = in_resp.json()
    assert in_body["sampling_strategy"] == "neighbourhood_bfs"
    assert in_body["rendered_edge_count"] == 2
    assert all(e["dst_node_id"] == hub["node_id"] for e in in_body["edges"])

    leaf = next(n for n in body["nodes"] if n["ip"] == "10.0.0.1")
    hop2_resp = client.get(
        f"/api/v1/traffic/graphs/{graph_id}/explore?focus_node_id={leaf['node_id']}&hops=2"
    )
    assert hop2_resp.status_code == 200
    assert hop2_resp.json()["rendered_node_count"] == 4

def test_explore_graph_missing_returns_404(
    isolated_env: tuple[TestClient, Settings, sessionmaker[Session]],
) -> None:
    client, _, _ = isolated_env
    resp = client.get("/api/v1/traffic/graphs/99999/explore")
    assert resp.status_code == 404
    assert resp.json()["error"] == "GRAPH_NOT_FOUND"

def test_representative_edge_sampling_covers_all_nodes_and_is_deterministic() -> None:
    import pandas as pd

    from app.services.graph_explorer_service import _sample_representative_edges

    rows: list[dict[str, int]] = []
    edge_id = 1
    for _ in range(500):
        rows.append({"edge_id": edge_id, "src_node_id": 0, "dst_node_id": 1})
        edge_id += 1
    for nid in range(2, 150):
        rows.append({"edge_id": edge_id, "src_node_id": nid, "dst_node_id": nid % 2})
        edge_id += 1
    for nid in range(2, 100):
        rows.append({"edge_id": edge_id, "src_node_id": nid, "dst_node_id": nid + 1})
        edge_id += 1

    df = pd.DataFrame(rows)
    sampled_a = _sample_representative_edges(df, max_edges=350)
    sampled_b = _sample_representative_edges(df.sample(frac=1.0, random_state=7), max_edges=350)

    assert len(sampled_a) <= 350
    covered = set(sampled_a["src_node_id"].tolist()) | set(sampled_a["dst_node_id"].tolist())
    assert covered == set(range(150))
    assert sampled_a["edge_id"].tolist() == sampled_b["edge_id"].tolist()
    pair_set = set(zip(sampled_a["src_node_id"].tolist(), sampled_a["dst_node_id"].tolist()))
    assert (0, 1) in pair_set
    assert (2, 0) in pair_set

def test_representative_edge_sampling_parallel_round_robin_and_small_graph() -> None:
    import pandas as pd

    from app.services.graph_explorer_service import _sample_representative_edges

    small_df = pd.DataFrame(
        [
            {"edge_id": 1, "src_node_id": 0, "dst_node_id": 1},
            {"edge_id": 2, "src_node_id": 1, "dst_node_id": 2},
        ]
    )
    assert len(_sample_representative_edges(small_df, max_edges=350)) == 2

    parallel_rows = [
        {"edge_id": i + 1, "src_node_id": 0, "dst_node_id": 1} for i in range(5)
    ] + [
        {"edge_id": i + 6, "src_node_id": 1, "dst_node_id": 2} for i in range(5)
    ]
    p_df = pd.DataFrame(parallel_rows)
    p_sampled = _sample_representative_edges(p_df, max_edges=6)
    assert len(p_sampled) == 6
    counts = p_sampled.groupby(["src_node_id", "dst_node_id"]).size().to_dict()
    assert counts[(0, 1)] == 3
    assert counts[(1, 2)] == 3

def test_explore_graph_genuinely_isolated_node_preserved(
    isolated_env: tuple[TestClient, Settings, sessionmaker[Session]],
) -> None:
    import pandas as pd

    client, settings, SessionLocal = isolated_env
    with SessionLocal() as db:
        from app.models.traffic import PreprocessingRun, TrafficDataset, TrafficGraph

        ds = TrafficDataset(
            filename="iso.csv",
            stored_path="iso.csv",
            file_hash="e" * 64,
            file_type="csv",
            file_size_bytes=10,
            status="graph_ready",
        )
        db.add(ds)
        db.flush()
        prep = PreprocessingRun(dataset_id=ds.id, run_number=1, status="completed")
        db.add(prep)
        db.flush()
        rel_dir = f"dataset_{ds.id}/graphs/g_iso"
        gdir = Path(settings.processed_data_dir) / rel_dir
        gdir.mkdir(parents=True)
        pd.DataFrame(
            [
                {"node_id": 0, "ip": "10.0.0.1", "out_flow_count": 1, "in_flow_count": 0},
                {"node_id": 1, "ip": "10.0.0.2", "out_flow_count": 0, "in_flow_count": 1},
                {"node_id": 2, "ip": "10.0.0.99", "out_flow_count": 0, "in_flow_count": 0},
            ]
        ).to_parquet(gdir / "nodes.parquet", index=False)
        pd.DataFrame(
            [
                {
                    "edge_id": 1,
                    "flow_id": 1,
                    "src_node_id": 0,
                    "dst_node_id": 1,
                    "src_ip": "10.0.0.1",
                    "dst_ip": "10.0.0.2",
                    "protocol": "TCP",
                    "total_packets": 2,
                    "total_bytes": 100,
                }
            ]
        ).to_parquet(gdir / "edges.parquet", index=False)
        graph = TrafficGraph(
            dataset_id=ds.id,
            preprocessing_run_id=prep.id,
            graph_number=1,
            status="completed",
            node_count=3,
            edge_count=1,
            self_loop_count=0,
            artifact_dir=rel_dir,
        )
        db.add(graph)
        db.commit()
        gid = graph.id

    resp = client.get(f"/api/v1/traffic/graphs/{gid}/explore")
    assert resp.status_code == 200
    body = resp.json()
    assert body["stats"]["isolated_nodes"] == 1
    assert body["rendered_node_count"] == 3
    assert body["rendered_edge_count"] == 1
