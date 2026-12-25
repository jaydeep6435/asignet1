
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.core.config import Settings
from app.core.exceptions import AppException
from app.database.base import Base
from app.ml.graph_dataset import (
    EXCLUDED_EDGE_COLUMNS,
    EXCLUDED_NODE_COLUMNS,
    NODE_FEATURE_COLUMNS,
    build_partition_graph_view,
    fit_graph_preprocessor,
    load_edge_labels,
    load_graph_artifacts,
    prepare_cross_dataset_pair,
    transform_graph_features,
)
from app.ml.splits import (
    CrossDatasetEvalContract,
    build_protocol_graph_views,
    generate_zero_day_splits,
)
from app.models.traffic import TrafficDataset
from app.services.graph_builder import build_dataset_graph
from app.services.preprocessing_service import (
    NUMERIC_FEATURE_COLUMNS,
    canonicalize_dataset_to_parquet,
)


def _create_graph_from_csv(
    tmp_path: Path,
    csv_text: str,
    name: str,
    file_hash: str,
) -> tuple[Path, Path, int]:
    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    csv_path = raw_dir / name
    csv_path.write_text(csv_text, encoding="utf-8")

    db_path = tmp_path / "m25_test.db"
    engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    session_local = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    settings = Settings(
        raw_data_dir=str(raw_dir),
        processed_data_dir=str(processed_dir),
        database_url=f"sqlite:///{db_path}",
    )

    with session_local() as db:
        ds = TrafficDataset(
            filename=name,
            stored_path=name,
            file_hash=file_hash,
            file_type="csv",
            file_size_bytes=csv_path.stat().st_size,
            status="uploaded",
        )
        db.add(ds)
        db.commit()
        db.refresh(ds)

        run = canonicalize_dataset_to_parquet(ds, settings, db)
        ds.status = "preprocessed"
        db.commit()
        graph = build_dataset_graph(ds.id, settings, db, run_id=run.id)
        graph_dir = processed_dir / graph.artifact_dir
        labels_path = processed_dir / run.artifact_dir / "labels.parquet"
        ds_id = ds.id

    engine.dispose()
    return graph_dir, labels_path, ds_id

def test_valid_graph_loading_feature_order_and_identifier_exclusion(tmp_path: Path) -> None:
    csv_text = (
        "src_ip,dst_ip,src_port,dst_port,protocol,duration,fwd_packets,bwd_packets,fwd_bytes,bwd_bytes,Label\n"
        "10.0.0.1,10.0.0.2,5000,443,TCP,1.0,2,1,200,100,BENIGN\n"
        "10.0.0.2,10.0.0.3,5001,53,UDP,2.0,4,2,400,200,ATTACK_A\n"
    )
    graph_dir, _, _ = _create_graph_from_csv(tmp_path, csv_text, "valid.csv", "a" * 64)
    artifacts = load_graph_artifacts(graph_dir)
    prep = fit_graph_preprocessor(artifacts)
    dataset = transform_graph_features(artifacts, prep)

    assert dataset.node_x.shape == (3, len(NODE_FEATURE_COLUMNS))
    assert dataset.edge_index.shape == (2, 2)
    assert dataset.edge_attr.shape == (2, 3 + len(NUMERIC_FEATURE_COLUMNS))
    assert dataset.node_feature_names == NODE_FEATURE_COLUMNS
    assert dataset.edge_feature_names == (
        "protocol_TCP",
        "protocol_UDP",
        "protocol___UNKNOWN__",
        *NUMERIC_FEATURE_COLUMNS,
    )

    for excluded in EXCLUDED_NODE_COLUMNS:
        assert excluded not in dataset.node_feature_names
    for excluded in EXCLUDED_EDGE_COLUMNS:
        assert excluded not in dataset.edge_feature_names
    assert "Label" not in dataset.edge_feature_names

def test_missing_corrupt_invalid_node_ref_and_duplicate_id_rejected(tmp_path: Path) -> None:
    csv_text = (
        "src_ip,dst_ip,protocol,duration,fwd_packets,bwd_packets,fwd_bytes,bwd_bytes\n"
        "10.0.0.1,10.0.0.2,TCP,1.0,1,1,60,60\n"
        "10.0.0.2,10.0.0.3,UDP,2.0,2,1,120,60\n"
    )
    graph_dir, _, _ = _create_graph_from_csv(tmp_path, csv_text, "base.csv", "b" * 64)

    missing_dir = tmp_path / "missing_graph"
    missing_dir.mkdir()
    with pytest.raises(AppException) as exc1:
        load_graph_artifacts(missing_dir)
    assert exc1.value.error_code == "INVALID_GRAPH_ARTIFACT"

    edges_tbl = pq.read_table(graph_dir / "edges.parquet").to_pandas()
    bad_ref = edges_tbl.copy()
    bad_ref.loc[0, "dst_node_id"] = 99
    pq.write_table(pa.Table.from_pandas(bad_ref, schema=pq.read_table(graph_dir / "edges.parquet").schema, preserve_index=False), graph_dir / "edges.parquet")
    with pytest.raises(AppException) as exc2:
        load_graph_artifacts(graph_dir)
    assert exc2.value.error_code == "INVALID_GRAPH_ARTIFACT"

    dup_flow = edges_tbl.copy()
    dup_flow.loc[1, "flow_id"] = dup_flow.loc[0, "flow_id"]
    pq.write_table(pa.Table.from_pandas(dup_flow, schema=pq.read_table(graph_dir / "edges.parquet").schema, preserve_index=False), graph_dir / "edges.parquet")
    with pytest.raises(AppException) as exc3:
        load_graph_artifacts(graph_dir)
    assert exc3.value.error_code == "INVALID_GRAPH_ARTIFACT"

    (graph_dir / "nodes.parquet").write_bytes(b"corrupt")
    with pytest.raises(AppException) as exc4:
        load_graph_artifacts(graph_dir)
    assert exc4.value.error_code == "INVALID_GRAPH_ARTIFACT"

def test_protocol_onehot_unknown_missing_values_and_train_only_fitting(tmp_path: Path) -> None:
    csv_text = (
        "src_ip,dst_ip,protocol,duration,fwd_packets,bwd_packets,fwd_bytes,bwd_bytes\n"
        "10.0.0.1,10.0.0.2,TCP,1.0,2,1,100,50\n"
        "10.0.0.2,10.0.0.3,TCP,3.0,4,2,300,150\n"
        "10.0.0.3,10.0.0.4,OTHER_132,1001.0,10,5,9000,4500\n"
    )
    graph_dir, _, _ = _create_graph_from_csv(tmp_path, csv_text, "train_only.csv", "c" * 64)
    artifacts = load_graph_artifacts(graph_dir)

    prep = fit_graph_preprocessor(artifacts, train_edge_indices=[0, 1])
    assert prep.protocol_categories == ("TCP", "__UNKNOWN__")
    assert prep.edge_scaler.mean_[0] == pytest.approx(2.0)

    prepared = transform_graph_features(artifacts, prep)
    assert np.isfinite(prepared.node_x).all()
    assert np.isfinite(prepared.edge_attr).all()
    assert prepared.edge_attr[2, 0] == 0.0
    assert prepared.edge_attr[2, 1] == 1.0
    dur_idx = prepared.edge_feature_names.index("flow_duration_sec")
    assert prepared.edge_attr[2, dur_idx] == pytest.approx(999.0)

def test_label_join_unlabeled_and_ambiguity_rejection(tmp_path: Path) -> None:
    csv_text = (
        "src_ip,dst_ip,protocol,duration,fwd_packets,bwd_packets,fwd_bytes,bwd_bytes,Label\n"
        "10.0.0.1,10.0.0.2,TCP,1.0,1,1,60,60,BENIGN\n"
        "10.0.0.2,10.0.0.3,UDP,2.0,2,1,120,60,\n"
        "10.0.0.3,10.0.0.4,TCP,3.0,3,2,180,120,ZERO_DAY_X\n"
    )
    graph_dir, labels_path, _ = _create_graph_from_csv(tmp_path, csv_text, "labels.csv", "d" * 64)
    artifacts = load_graph_artifacts(graph_dir)

    edge_labels = load_edge_labels(labels_path, artifacts.edge_traceability)
    assert edge_labels.raw_labels == ("BENIGN", None, "ZERO_DAY_X")
    assert edge_labels.labeled_mask.tolist() == [True, False, True]
    assert edge_labels.y_ids[1] == -1

    lbl_tbl = pq.read_table(labels_path).to_pandas()
    dup_lbl = lbl_tbl.copy()
    dup_lbl.loc[1, "flow_id"] = dup_lbl.loc[0, "flow_id"]
    bad_labels_path = tmp_path / "dup_labels.parquet"
    pq.write_table(pa.Table.from_pandas(dup_lbl, preserve_index=False), bad_labels_path)
    with pytest.raises(AppException) as exc_info:
        load_edge_labels(bad_labels_path, artifacts.edge_traceability)
    assert exc_info.value.error_code == "AMBIGUOUS_LABEL_JOIN"

def test_zero_day_split_protocols_support_query_and_reproducibility(tmp_path: Path) -> None:
    rows = ["src_ip,dst_ip,protocol,duration,fwd_packets,bwd_packets,fwd_bytes,bwd_bytes,Label"]
    for i in range(1, 11):
        rows.append(f"10.0.0.{i},10.0.1.{i},TCP,1.0,{i},1,100,50,BENIGN")
    for i in range(11, 21):
        rows.append(f"10.0.0.{i},10.0.1.{i},UDP,2.0,{i},2,200,100,KNOWN_DOS")
    for i in range(21, 26):
        rows.append(f"10.0.0.{i},10.0.1.{i},TCP,3.0,{i},3,300,150,NOVEL_ZERO_DAY")
    rows.append("10.0.0.26,10.0.1.26,TCP,1.0,1,1,60,60,")

    graph_dir, labels_path, _ = _create_graph_from_csv(tmp_path, "\n".join(rows) + "\n", "splits.csv", "e" * 64)
    artifacts = load_graph_artifacts(graph_dir)
    edge_labels = load_edge_labels(labels_path, artifacts.edge_traceability)

    strict_a = generate_zero_day_splits(
        edge_labels,
        withheld_classes=("NOVEL_ZERO_DAY",),
        protocol="strict_unseen",
        support_per_class=3,
        seed=123,
    )
    strict_b = generate_zero_day_splits(
        edge_labels,
        withheld_classes=("NOVEL_ZERO_DAY",),
        protocol="strict_unseen",
        support_per_class=3,
        seed=123,
    )
    np.testing.assert_array_equal(strict_a.train_indices, strict_b.train_indices)
    np.testing.assert_array_equal(strict_a.zero_day_test_indices, strict_b.zero_day_test_indices)

    zd_set = set(strict_a.zero_day_test_indices.tolist())
    assert len(zd_set) == 5
    assert not (zd_set & set(strict_a.train_indices.tolist()))
    assert not (zd_set & set(strict_a.val_indices.tolist()))
    assert not (zd_set & set(strict_a.support_indices.tolist()))
    assert not (zd_set & set(strict_a.pretrain_indices.tolist()))
    assert zd_set.issubset(set(strict_a.query_indices.tolist()))

    exposed = generate_zero_day_splits(
        edge_labels,
        withheld_classes=("NOVEL_ZERO_DAY",),
        protocol="unlabeled_exposure",
        support_per_class=3,
        seed=123,
    )
    assert zd_set.issubset(set(exposed.pretrain_indices.tolist()))
    assert not (zd_set & set(exposed.train_indices.tolist()))
    assert not (zd_set & set(exposed.support_indices.tolist()))

def test_cross_dataset_preparation_has_no_target_leakage(tmp_path: Path) -> None:
    src_dir = tmp_path / "src_proj"
    tgt_dir = tmp_path / "tgt_proj"

    src_csv = (
        "src_ip,dst_ip,protocol,duration,fwd_packets,bwd_packets,fwd_bytes,bwd_bytes\n"
        "10.0.0.1,10.0.0.2,TCP,1.0,2,1,100,50\n"
        "10.0.0.2,10.0.0.3,TCP,3.0,4,2,300,150\n"
    )
    tgt_csv = (
        "src_ip,dst_ip,protocol,duration,fwd_packets,bwd_packets,fwd_bytes,bwd_bytes\n"
        "172.16.0.1,172.16.0.2,ICMP,501.0,10,5,5000,2500\n"
    )
    src_graph_dir, _, src_ds_id = _create_graph_from_csv(src_dir, src_csv, "src.csv", "1" * 64)
    tgt_graph_dir, _, tgt_ds_id = _create_graph_from_csv(tgt_dir, tgt_csv, "tgt.csv", "2" * 64)

    src_prep, tgt_prep, preprocessor = prepare_cross_dataset_pair(src_graph_dir, tgt_graph_dir)
    assert src_prep.edge_feature_names == tgt_prep.edge_feature_names
    assert src_prep.node_feature_names == tgt_prep.node_feature_names
    assert preprocessor.protocol_categories == ("TCP", "__UNKNOWN__")
    assert tgt_prep.edge_attr[0, 0] == 0.0
    assert tgt_prep.edge_attr[0, 1] == 1.0
    dur_idx = tgt_prep.edge_feature_names.index("flow_duration_sec")
    assert tgt_prep.edge_attr[0, dur_idx] == pytest.approx(499.0)

    contract = CrossDatasetEvalContract(
        source_dataset_id=src_ds_id,
        target_dataset_id=tgt_ds_id + 1,
        source_dataset=src_prep,
        target_dataset=tgt_prep,
        source_train_indices=np.array([0, 1], dtype=np.int64),
        source_val_indices=np.array([], dtype=np.int64),
        target_eval_indices=np.array([0], dtype=np.int64),
    )
    assert contract.source_dataset_id != contract.target_dataset_id
    assert contract.source_dataset.node_x.shape == (3, 8)
    assert contract.target_dataset.node_x.shape == (2, 8)

def _shared_host_csv(*, include_withheld_edge: bool) -> str:
    rows = [
        "src_ip,dst_ip,src_port,dst_port,protocol,duration,fwd_packets,bwd_packets,fwd_bytes,bwd_bytes,Label"
    ]
    for i in range(1, 6):
        rows.append(f"10.0.0.1,10.0.0.2,{5000 + i},443,TCP,1.0,2,1,100,50,BENIGN")
    for i in range(1, 6):
        rows.append(f"10.0.0.3,10.0.0.4,{6000 + i},80,UDP,2.0,3,1,150,60,KNOWN_DOS")
    if include_withheld_edge:
        rows.append("10.0.0.1,10.0.0.99,7777,9999,TCP,50.0,5000,2500,999999,500000,ZERO_DAY_X")
    return "\n".join(rows) + "\n"

def test_shared_host_withheld_edge_eliminates_node_aggregate_leakage(tmp_path: Path) -> None:
    dir_clean = tmp_path / "clean"
    dir_with_zd = tmp_path / "with_zd"

    g_clean_dir, lbl_clean_path, _ = _create_graph_from_csv(
        dir_clean, _shared_host_csv(include_withheld_edge=False), "clean.csv", "3" * 64
    )
    g_zd_dir, lbl_zd_path, _ = _create_graph_from_csv(
        dir_with_zd, _shared_host_csv(include_withheld_edge=True), "with_zd.csv", "4" * 64
    )

    art_clean = load_graph_artifacts(g_clean_dir)
    lbl_clean = load_edge_labels(lbl_clean_path, art_clean.edge_traceability)
    split_clean = generate_zero_day_splits(lbl_clean, protocol="strict_unseen", seed=42)
    views_clean = build_protocol_graph_views(art_clean, split_clean)

    art_zd = load_graph_artifacts(g_zd_dir)
    lbl_zd = load_edge_labels(lbl_zd_path, art_zd.edge_traceability)
    split_zd = generate_zero_day_splits(
        lbl_zd, withheld_classes=("ZERO_DAY_X",), protocol="strict_unseen", seed=42
    )
    views_zd = build_protocol_graph_views(art_zd, split_zd)

    assert views_clean.train_view is not None
    assert views_zd.train_view is not None
    assert views_zd.pretrain_view is not None

    shared_row_clean = views_clean.train_view.nodes_df.loc[
        views_clean.train_view.nodes_df["ip"] == "10.0.0.1"
    ].iloc[0]
    shared_row_zd = views_zd.train_view.nodes_df.loc[
        views_zd.train_view.nodes_df["ip"] == "10.0.0.1"
    ].iloc[0]
    assert shared_row_zd["out_flow_count"] == shared_row_clean["out_flow_count"]
    assert shared_row_zd["out_bytes_total"] == shared_row_clean["out_bytes_total"]
    assert shared_row_zd["out_packets_total"] == shared_row_clean["out_packets_total"]
    assert shared_row_zd["unique_dst_ports"] == shared_row_clean["unique_dst_ports"]
    assert "10.0.0.99" not in set(views_zd.train_view.nodes_df["ip"].tolist())

    prep_clean = fit_graph_preprocessor(views_clean.train_view)
    prep_zd = fit_graph_preprocessor(views_zd.train_view)
    np.testing.assert_allclose(prep_zd.node_scaler.mean_, prep_clean.node_scaler.mean_)
    np.testing.assert_allclose(prep_zd.node_scaler.scale_, prep_clean.node_scaler.scale_)
    np.testing.assert_allclose(prep_zd.node_imputer.statistics_, prep_clean.node_imputer.statistics_)
    np.testing.assert_allclose(prep_zd.edge_scaler.mean_, prep_clean.edge_scaler.mean_)
    np.testing.assert_allclose(prep_zd.edge_scaler.scale_, prep_clean.edge_scaler.scale_)

def test_topology_isolation_and_unlabeled_exposure_views(tmp_path: Path) -> None:
    g_dir, lbl_path, _ = _create_graph_from_csv(
        tmp_path, _shared_host_csv(include_withheld_edge=True), "views.csv", "5" * 64
    )
    artifacts = load_graph_artifacts(g_dir)
    edge_labels = load_edge_labels(lbl_path, artifacts.edge_traceability)

    strict_split = generate_zero_day_splits(
        edge_labels, withheld_classes=("ZERO_DAY_X",), protocol="strict_unseen", seed=7
    )
    strict_views = build_protocol_graph_views(artifacts, strict_split)
    zd_fids = set(strict_split.zero_day_test_flow_ids.tolist())
    val_fids = set(strict_split.val_flow_ids.tolist())
    test_fids = set(strict_split.known_test_flow_ids.tolist())

    assert strict_views.pretrain_view is not None
    assert strict_views.train_view is not None
    assert strict_views.val_view is not None
    assert strict_views.known_test_view is not None
    assert strict_views.zero_day_eval_view is not None

    assert not (zd_fids & set(strict_views.pretrain_view.edge_traceability["flow_id"].tolist()))
    train_fids = set(strict_views.train_view.edge_traceability["flow_id"].tolist())
    assert not (train_fids & (val_fids | test_fids | zd_fids))
    assert set(strict_views.val_view.edge_traceability["flow_id"].tolist()) == val_fids
    assert set(strict_views.known_test_view.edge_traceability["flow_id"].tolist()) == test_fids
    assert set(strict_views.zero_day_eval_view.edge_traceability["flow_id"].tolist()) == zd_fids

    exposed_split = generate_zero_day_splits(
        edge_labels, withheld_classes=("ZERO_DAY_X",), protocol="unlabeled_exposure", seed=7
    )
    exposed_views = build_protocol_graph_views(artifacts, exposed_split)
    assert exposed_views.pretrain_view is not None
    assert exposed_views.train_view is not None
    assert exposed_views.zero_day_eval_view is not None
    assert zd_fids.issubset(set(exposed_views.pretrain_view.edge_traceability["flow_id"].tolist()))
    assert "Label" not in exposed_views.pretrain_view.edges_df.columns
    assert not (zd_fids & set(exposed_views.train_view.edge_traceability["flow_id"].tolist()))
    assert not (zd_fids & set(exposed_split.support_flow_ids.tolist()))

def test_deterministic_view_alignment_and_invalid_partition_indices(tmp_path: Path) -> None:
    g_dir, _, _ = _create_graph_from_csv(
        tmp_path, _shared_host_csv(include_withheld_edge=False), "det.csv", "6" * 64
    )
    artifacts = load_graph_artifacts(g_dir)

    view_a = build_partition_graph_view(artifacts, [3, 0, 5], view_name="v1")
    view_b = build_partition_graph_view(artifacts, [3, 0, 5], view_name="v1")
    np.testing.assert_array_equal(view_a.edge_index, view_b.edge_index)
    assert view_a.node_traceability.equals(view_b.node_traceability)
    assert view_a.edge_traceability.equals(view_b.edge_traceability)

    prep = fit_graph_preprocessor(view_a)
    ds_a = transform_graph_features(view_a, prep)
    ds_b = transform_graph_features(view_b, prep)
    np.testing.assert_array_equal(ds_a.edge_attr, ds_b.edge_attr)
    np.testing.assert_array_equal(ds_a.node_x, ds_b.node_x)

    for bad_indices, expected_code in (
        ([], "EMPTY_PARTITION_VIEW"),
        ([0, 0], "INVALID_PARTITION_INDICES"),
        ([-1], "INVALID_PARTITION_INDICES"),
        ([999], "INVALID_PARTITION_INDICES"),
        ([True], "INVALID_PARTITION_INDICES"),
        (["0"], "INVALID_PARTITION_INDICES"),
        (np.array([[0, 1]]), "INVALID_PARTITION_INDICES"),
    ):
        with pytest.raises(AppException) as exc_info:
            build_partition_graph_view(artifacts, bad_indices)
        assert exc_info.value.error_code == expected_code

def test_vectorized_partition_view_and_load_edge_labels_parity(tmp_path: Path) -> None:
    graph_dir = tmp_path / "graph_parity"
    graph_dir.mkdir(parents=True, exist_ok=True)

    large_val = (1 << 54) + 3
    nodes_df = pd.DataFrame(
        {
            "node_id": np.array([0, 1, 2], dtype=np.int64),
            "ip": ["10.0.0.1", "10.0.0.2", "10.0.0.3"],
            "out_flow_count": np.array([3, 0, 1], dtype=np.int64),
            "in_flow_count": np.array([1, 3, 0], dtype=np.int64),
            "out_bytes_total": np.array([large_val + 150, 0, 999], dtype=np.int64),
            "in_bytes_total": np.array([10, 1020, 0], dtype=np.int64),
            "out_packets_total": np.array([10, 0, 5], dtype=np.int64),
            "in_packets_total": np.array([1, 10, 0], dtype=np.int64),
            "unique_dst_ports": np.array([2, 0, 1], dtype=np.int64),
            "unique_src_ports": np.array([1, 2, 0], dtype=np.int64),
        }
    )
    edges_df = pd.DataFrame(
        {
            "edge_id": np.array([0, 1, 2, 3], dtype=np.int64),
            "flow_id": np.array([100, 101, 102, 103], dtype=np.int64),
            "source_row_index": np.array([0, 1, 2, 3], dtype=np.int64),
            "src_node_id": np.array([0, 0, 0, 2], dtype=np.int64),
            "dst_node_id": np.array([1, 1, 0, 1], dtype=np.int64),
            "src_ip": ["10.0.0.1", "10.0.0.1", "10.0.0.1", "10.0.0.3"],
            "dst_ip": ["10.0.0.2", "10.0.0.2", "10.0.0.1", "10.0.0.2"],
            "src_port": pd.array([50000, pd.NA, 80, 60000], dtype="Int64"),
            "dst_port": pd.array([443, 443, 80, 9999], dtype="Int64"),
            "protocol": ["TCP", "TCP", "TCP", "UDP"],
            "flow_start_ts": np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64),
            "flow_end_ts": np.array([2.0, 3.0, 4.0, 5.0], dtype=np.float64),
            "flow_duration_sec": np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float64),
            "fwd_packets": np.array([5, 3, 2, 5], dtype=np.int64),
            "bwd_packets": np.array([4, 1, 1, 5], dtype=np.int64),
            "fwd_bytes": np.array([large_val, 100, 50, 999], dtype=np.int64),
            "bwd_bytes": np.array([200, 20, 10, 800], dtype=np.int64),
            "total_packets": np.array([9, 4, 3, 10], dtype=np.int64),
            "total_bytes": np.array([large_val + 200, 120, 60, 1799], dtype=np.int64),
            "pkt_len_min": np.array([40.0, 40.0, 30.0, 50.0], dtype=np.float64),
            "pkt_len_max": np.array([100.0, 60.0, 40.0, 100.0], dtype=np.float64),
            "pkt_len_mean": np.array([70.0, 50.0, 35.0, 75.0], dtype=np.float64),
            "pkt_len_std": np.array([10.0, 5.0, 5.0, 12.0], dtype=np.float64),
            "iat_min": np.array([0.01, 0.01, 0.01, 0.01], dtype=np.float64),
            "iat_max": np.array([0.1, 0.1, 0.1, 0.1], dtype=np.float64),
            "iat_mean": np.array([0.05, 0.05, 0.05, 0.05], dtype=np.float64),
            "iat_std": np.array([0.02, 0.02, 0.02, 0.02], dtype=np.float64),
            "syn_count": np.array([1, 1, 1, 0], dtype=np.int64),
            "ack_count": np.array([1, 1, 1, 0], dtype=np.int64),
            "fin_count": np.array([0, 0, 0, 0], dtype=np.int64),
            "rst_count": np.array([0, 0, 0, 0], dtype=np.int64),
            "psh_count": np.array([0, 0, 0, 0], dtype=np.int64),
            "urg_count": np.array([0, 0, 0, 0], dtype=np.int64),
        }
    )

    from app.services.graph_builder import EDGES_ARROW_SCHEMA, NODES_ARROW_SCHEMA

    pq.write_table(pa.Table.from_pandas(nodes_df, schema=NODES_ARROW_SCHEMA, preserve_index=False), graph_dir / "nodes.parquet")
    pq.write_table(pa.Table.from_pandas(edges_df, schema=EDGES_ARROW_SCHEMA, preserve_index=False), graph_dir / "edges.parquet")
    (graph_dir / "graph_metadata.json").write_text(
        '{"node_count": 3, "edge_count": 4, "self_loop_count": 1}',
        encoding="utf-8",
    )

    artifacts = load_graph_artifacts(graph_dir)
    part_view = build_partition_graph_view(artifacts, [0, 1, 2], view_name="parity")

    assert part_view.nodes_df["ip"].tolist() == ["10.0.0.1", "10.0.0.2"]
    assert part_view.metadata["self_loop_count"] == 1
    assert part_view.edge_index.tolist() == [[0, 0, 0], [1, 1, 0]]

    n0 = part_view.nodes_df.loc[part_view.nodes_df["ip"] == "10.0.0.1"].iloc[0]
    n1 = part_view.nodes_df.loc[part_view.nodes_df["ip"] == "10.0.0.2"].iloc[0]
    assert int(n0["out_bytes_total"]) == large_val + 150
    assert int(n0["in_bytes_total"]) == 10
    assert int(n0["out_flow_count"]) == 3
    assert int(n0["in_flow_count"]) == 1
    assert int(n0["out_packets_total"]) == 10
    assert int(n0["in_packets_total"]) == 1
    assert int(n0["unique_dst_ports"]) == 2
    assert int(n0["unique_src_ports"]) == 1
    assert int(n1["in_bytes_total"]) == 220
    assert int(n1["unique_src_ports"]) == 1

    labels_path = graph_dir / "labels.parquet"
    label_table = pa.table(
        {
            "flow_id": [100, 101, 102, 103],
            "source_row_index": [0, 1, 2, 3],
            "Label": ["BENIGN ", None, "   ", "DoS"],
        }
    )
    pq.write_table(label_table, labels_path)

    edge_labels = load_edge_labels(labels_path, part_view.edge_traceability)
    assert edge_labels.raw_labels == ("BENIGN", None, None)
    assert edge_labels.labeled_mask.tolist() == [True, False, False]
