
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.core.exceptions import AppException
from app.ml.dataset_profiles import (
    UNSW_NB15_RAW_HEADERS,
    DatasetIngestionProfile,
    EdgeLabels,
    GraphWindowConfig,
    build_window_selection_metadata,
    get_dataset_profile,
    list_dataset_profiles,
    select_representative_graph_window,
)
from app.ml.graph_dataset import (
    LoadedGraphArtifacts,
    fit_graph_preprocessor,
    load_edge_labels,
    load_graph_artifacts,
    transform_graph_features,
)
from app.ml.splits import (
    build_two_stage_protocol_graph_views,
    generate_two_stage_zero_day_splits,
)
from app.services.graph_builder import build_graph_from_canonical_dir
from app.services.preprocessing_service import canonicalize_local_csv


def _synthetic_graph_and_labels(
    flow_rows: list[tuple[int, str, str, float | None, float | None, int, int, str | None]],
) -> tuple[LoadedGraphArtifacts, EdgeLabels]:
    unique_ips = sorted({r[1] for r in flow_rows} | {r[2] for r in flow_rows})
    ip_to_id = {ip: idx for idx, ip in enumerate(unique_ips)}
    num_nodes = len(unique_ips)

    nodes_df = pd.DataFrame(
        {
            "node_id": np.arange(num_nodes, dtype=np.int64),
            "ip": unique_ips,
            "out_flow_count": np.ones(num_nodes, dtype=np.int64),
            "in_flow_count": np.ones(num_nodes, dtype=np.int64),
            "out_bytes_total": np.full(num_nodes, 100, dtype=np.int64),
            "in_bytes_total": np.full(num_nodes, 100, dtype=np.int64),
            "out_packets_total": np.ones(num_nodes, dtype=np.int64),
            "in_packets_total": np.ones(num_nodes, dtype=np.int64),
            "unique_dst_ports": np.ones(num_nodes, dtype=np.int64),
            "unique_src_ports": np.ones(num_nodes, dtype=np.int64),
        }
    )

    edges_df = pd.DataFrame(
        {
            "edge_id": np.arange(len(flow_rows), dtype=np.int64),
            "flow_id": np.array([r[0] for r in flow_rows], dtype=np.int64),
            "source_row_index": np.arange(1, len(flow_rows) + 1, dtype=np.int64),
            "src_node_id": np.array([ip_to_id[r[1]] for r in flow_rows], dtype=np.int64),
            "dst_node_id": np.array([ip_to_id[r[2]] for r in flow_rows], dtype=np.int64),
            "src_ip": [r[1] for r in flow_rows],
            "dst_ip": [r[2] for r in flow_rows],
            "src_port": np.full(len(flow_rows), 50000, dtype=np.int64),
            "dst_port": np.full(len(flow_rows), 80, dtype=np.int64),
            "protocol": ["TCP"] * len(flow_rows),
            "flow_start_ts": np.array([np.nan if r[3] is None else float(r[3]) for r in flow_rows], dtype=np.float64),
            "flow_end_ts": np.array([np.nan if r[4] is None else float(r[4]) for r in flow_rows], dtype=np.float64),
            "flow_duration_sec": np.ones(len(flow_rows), dtype=np.float64),
            "fwd_packets": np.array([r[5] for r in flow_rows], dtype=np.int64),
            "bwd_packets": np.ones(len(flow_rows), dtype=np.int64),
            "fwd_bytes": np.array([r[6] for r in flow_rows], dtype=np.int64),
            "bwd_bytes": np.full(len(flow_rows), 50, dtype=np.int64),
            "total_packets": np.array([r[5] + 1 for r in flow_rows], dtype=np.int64),
            "total_bytes": np.array([r[6] + 50 for r in flow_rows], dtype=np.int64),
            "pkt_len_min": np.full(len(flow_rows), 50.0, dtype=np.float64),
            "pkt_len_max": np.full(len(flow_rows), 100.0, dtype=np.float64),
            "pkt_len_mean": np.full(len(flow_rows), 75.0, dtype=np.float64),
            "pkt_len_std": np.full(len(flow_rows), 10.0, dtype=np.float64),
            "iat_min": np.full(len(flow_rows), 0.01, dtype=np.float64),
            "iat_max": np.full(len(flow_rows), 0.1, dtype=np.float64),
            "iat_mean": np.full(len(flow_rows), 0.05, dtype=np.float64),
            "iat_std": np.full(len(flow_rows), 0.02, dtype=np.float64),
            "syn_count": np.ones(len(flow_rows), dtype=np.int64),
            "ack_count": np.ones(len(flow_rows), dtype=np.int64),
            "fin_count": np.zeros(len(flow_rows), dtype=np.int64),
            "rst_count": np.zeros(len(flow_rows), dtype=np.int64),
            "psh_count": np.zeros(len(flow_rows), dtype=np.int64),
            "urg_count": np.zeros(len(flow_rows), dtype=np.int64),
        }
    )

    edge_index = np.vstack(
        [edges_df["src_node_id"].to_numpy(), edges_df["dst_node_id"].to_numpy()]
    ).astype(np.int64)

    artifacts = LoadedGraphArtifacts(
        nodes_df=nodes_df,
        edges_df=edges_df,
        metadata={"node_count": num_nodes, "edge_count": len(edges_df)},
        edge_index=edge_index,
        node_traceability=nodes_df[["node_id", "ip"]].copy(),
        edge_traceability=edges_df[["edge_id", "flow_id", "source_row_index", "src_node_id", "dst_node_id"]].copy(),
    )

    raw_labels = tuple(r[7] for r in flow_rows)
    distinct = sorted({lbl for lbl in raw_labels if lbl is not None})
    lbl_to_id = {lbl: idx for idx, lbl in enumerate(distinct)}
    y_ids = np.array([lbl_to_id[lbl] if lbl is not None else -1 for lbl in raw_labels], dtype=np.int64)
    edge_labels = EdgeLabels(
        label_column="Label",
        raw_labels=raw_labels,
        y_ids=y_ids,
        labeled_mask=y_ids >= 0,
        label_to_id=lbl_to_id,
        id_to_label={v: k for k, v in lbl_to_id.items()},
        flow_ids=edges_df["flow_id"].to_numpy(dtype=np.int64),
    )
    return artifacts, edge_labels

def test_dataset_profile_registry_and_validation() -> None:
    names = list_dataset_profiles()
    assert names == (
        "canonical_csv",
        "canonical_pcap",
        "cic_ids2017_traffic_labelling",
        "unsw_nb15_raw",
    )

    cic = get_dataset_profile("cic_ids2017_traffic_labelling")
    assert cic.duration_unit == "us"
    assert cic.iat_unit == "us"
    assert cic.duration_scale == pytest.approx(1e-6)
    assert cic.allow_duplicate_extra_columns is True
    assert "cp1252" in cic.fallback_encodings

    unsw = get_dataset_profile("unsw_nb15_raw")
    assert unsw.has_header is False
    assert unsw.explicit_headers is not None and len(unsw.explicit_headers) == 49
    assert unsw.duration_scale == pytest.approx(1.0)
    assert unsw.empty_benign_attack_cat_to_normal is True

    with pytest.raises(AppException) as exc_unknown:
        get_dataset_profile("unknown_profile")
    assert exc_unknown.value.error_code == "INVALID_DATASET_PROFILE"

    with pytest.raises(ValueError):
        DatasetIngestionProfile(profile_name="canonical_csv", source_format="csv", has_header=False)

    with pytest.raises(ValueError):
        GraphWindowConfig(required_classes=("BENIGN",), withheld_classes=("BENIGN",))

def test_window_selection_chronology_coverage_determinism_and_zero_day_isolation() -> None:
    rows_a = [
        (10, "10.0.0.1", "10.0.0.2", 500.0, 501.0, 2, 200, "DoS"),
        (11, "10.0.0.3", "10.0.0.4", 100.0, 101.0, 1, 100, "BENIGN"),
        (12, "10.0.0.3", "10.0.0.4", 200.0, 201.0, 1, 100, "ZeroDayX"),
        (13, "10.0.0.3", "10.0.0.4", 300.0, 301.0, 1, 100, "BENIGN"),
        (14, "10.0.0.5", "10.0.0.6", 400.0, 401.0, 3, 300, "BENIGN"),
        (15, "10.0.0.5", "10.0.0.6", 600.0, 601.0, 4, 400, "ZeroDayX"),
        (16, "10.0.0.7", "10.0.0.8", 700.0, 701.0, 5, 500, "DoS"),
        (17, "10.0.0.9", "10.0.0.8", None, None, 9, 9999, "BENIGN"),
    ]
    rows_b = [
        (*r[:7], ("BENIGN" if r[7] == "ZeroDayX" and r[0] == 12 else r[7]))
        for r in rows_a
    ]
    art_a, lbl_a = _synthetic_graph_and_labels(rows_a)
    art_b, lbl_b = _synthetic_graph_and_labels(rows_b)

    cfg = GraphWindowConfig(
        max_flows=4,
        min_flows=2,
        target_min_flows=4,
        min_distinct_classes=2,
        min_samples_per_class=1,
        required_classes=("BENIGN", "DoS"),
        withheld_classes=("ZeroDayX",),
        strict_coverage=True,
    )
    res1 = select_representative_graph_window(art_a, config=cfg, edge_labels=lbl_a)
    res2 = select_representative_graph_window(art_a, config=cfg, edge_labels=lbl_a)

    assert np.array_equal(res1.selected_edge_indices, res2.selected_edge_indices)
    starts = res1.window_view.edges_df["flow_start_ts"].to_numpy()
    assert np.all(starts[:-1] <= starts[1:])
    assert res1.summary.selected_flows == 4
    assert res1.summary.missing_or_invalid_timestamp_count == 1
    assert res1.summary.coverage_achieved is True
    assert res1.summary.withheld_classes_ignored == ("ZeroDayX",)
    assert res1.window_view.edge_traceability["flow_id"].tolist() == res1.selected_flow_ids.tolist()

    assert "10.0.0.9" not in set(res1.window_view.nodes_df["ip"].tolist())

    meta = build_window_selection_metadata(res1)
    assert meta["selected_flows"] == 4
    assert meta["missing_or_invalid_timestamp_count"] == 1

    rows_zd_only_1 = [
        (10, "10.0.0.1", "10.0.0.2", 100.0, 101.0, 1, 100, "ZeroDayX"),
        (11, "10.0.0.1", "10.0.0.2", 200.0, 201.0, 1, 100, "ZeroDayX"),
        (12, "10.0.0.1", "10.0.0.2", 300.0, 301.0, 1, 100, "BENIGN"),
        (13, "10.0.0.1", "10.0.0.2", 400.0, 401.0, 1, 100, "BENIGN"),
    ]
    rows_zd_only_2 = [
        (10, "10.0.0.1", "10.0.0.2", 100.0, 101.0, 1, 100, "ZeroDayY"),
        (11, "10.0.0.1", "10.0.0.2", 200.0, 201.0, 1, 100, "ZeroDayY"),
        (12, "10.0.0.1", "10.0.0.2", 300.0, 301.0, 1, 100, "BENIGN"),
        (13, "10.0.0.1", "10.0.0.2", 400.0, 401.0, 1, 100, "BENIGN"),
    ]
    a1, l1 = _synthetic_graph_and_labels(rows_zd_only_1)
    a2, l2 = _synthetic_graph_and_labels(rows_zd_only_2)
    cfg_zd = GraphWindowConfig(
        max_flows=2,
        min_flows=1,
        target_min_flows=2,
        min_distinct_classes=1,
        withheld_classes=("ZeroDayX", "ZeroDayY"),
    )
    w1 = select_representative_graph_window(a1, config=cfg_zd, edge_labels=l1)
    w2 = select_representative_graph_window(a2, config=cfg_zd, edge_labels=l2)
    assert np.array_equal(w1.selected_flow_ids, w2.selected_flow_ids)
    assert art_b.edges_df.shape[0] == len(lbl_b.raw_labels)

def test_window_selection_failures_and_non_strict_warnings() -> None:
    no_ts_rows = [(1, "10.0.0.1", "10.0.0.2", None, None, 1, 100, "BENIGN")]
    art_no_ts, lbl_no_ts = _synthetic_graph_and_labels(no_ts_rows)
    with pytest.raises(AppException) as exc_ts:
        select_representative_graph_window(art_no_ts, edge_labels=lbl_no_ts)
    assert exc_ts.value.error_code == "NO_VALID_TIMESTAMPS_FOR_WINDOW"

    small_rows = [
        (1, "10.0.0.1", "10.0.0.2", 10.0, 11.0, 1, 100, "BENIGN"),
        (2, "10.0.0.1", "10.0.0.2", 20.0, 21.0, 1, 100, "BENIGN"),
    ]
    art_small, lbl_small = _synthetic_graph_and_labels(small_rows)

    with pytest.raises(AppException) as exc_min:
        select_representative_graph_window(
            art_small,
            config=GraphWindowConfig(max_flows=5, min_flows=3),
            edge_labels=lbl_small,
        )
    assert exc_min.value.error_code == "INSUFFICIENT_FLOWS_FOR_WINDOW"

    cfg_strict = GraphWindowConfig(
        max_flows=2,
        min_flows=1,
        target_min_flows=2,
        min_distinct_classes=2,
        required_classes=("BENIGN", "DoS"),
        strict_coverage=True,
    )
    with pytest.raises(AppException) as exc_cov:
        select_representative_graph_window(art_small, config=cfg_strict, edge_labels=lbl_small)
    assert exc_cov.value.error_code == "INSUFFICIENT_WINDOW_CLASS_COVERAGE"

    cfg_warn = cfg_strict.model_copy(update={"strict_coverage": False})
    res_warn = select_representative_graph_window(art_small, config=cfg_warn, edge_labels=lbl_small)
    assert res_warn.summary.coverage_achieved is False
    assert any("incomplete" in w.lower() for w in res_warn.summary.warnings)

def test_cic_ids2017_end_to_end_offline_ingest_graph_window_and_split_integration(
    tmp_path: Path,
) -> None:
    header = (
        " Source IP , Destination IP , Source Port , Destination Port , Protocol ,"
        " Timestamp , Flow Duration , Total Fwd Packets , Total Backward Packets ,"
        " Total Length of Fwd Packets , Total Length of Bwd Packets ,"
        " Flow IAT Mean , Fwd Header Length , Fwd Header Length , Label \n"
    )
    lines: list[str] = [header]
    flow_specs = [
        ("BENIGN", 12, 80, "03/07/2017 09:00:"),
        ("DoS Hulk", 10, 80, "03/07/2017 09:01:"),
        ("Web Attack \u2013 Brute Force", 10, 443, "03/07/2017 09:02:"),
        ("PortScan", 10, 22, "03/07/2017 09:03:"),
    ]
    idx = 0
    for label, count, dport, ts_prefix in flow_specs:
        for k in range(count):
            sec = f"{k % 60:02d}"
            iat = "Infinity" if k == 0 else str(5000 + k * 100)
            src_ip = f"192.168.10.{(idx % 5) + 1}"
            dst_ip = f"172.16.0.{(idx % 3) + 10}"
            lines.append(
                f"{src_ip},{dst_ip},{50000 + idx},{dport},6,"
                f"{ts_prefix}{sec},{200000 + idx * 1000},{3 + (k % 3)},{1 + (k % 2)},"
                f"{300 + k * 10},{120 + k * 5},{iat},40,40,{label}\n"
            )
            idx += 1

    raw_csv = tmp_path / "Friday-WorkingHours-Morning.pcap_ISCX.csv"
    raw_csv.write_bytes("".join(lines).encode("cp1252"))

    canon_dir = tmp_path / "canon_cic"
    graph_dir = tmp_path / "graph_cic"
    canonicalize_local_csv(
        raw_csv,
        canon_dir,
        dataset_profile="cic_ids2017_traffic_labelling",
        track_duplicates=False,
    )
    build_graph_from_canonical_dir(canon_dir, graph_dir)

    artifacts = load_graph_artifacts(graph_dir)
    labels = load_edge_labels(canon_dir / "labels.parquet", artifacts.edge_traceability)

    window_res = select_representative_graph_window(
        artifacts,
        config=GraphWindowConfig(
            max_flows=42,
            min_flows=20,
            target_min_flows=30,
            min_distinct_classes=2,
            required_classes=("BENIGN", "DoS Hulk", "Web Attack \u2013 Brute Force"),
            withheld_classes=("PortScan",),
            strict_coverage=False,
        ),
        edge_labels=labels,
    )
    win_labels = load_edge_labels(
        canon_dir / "labels.parquet",
        window_res.window_view.edge_traceability,
    )
    assert "Web Attack \u2013 Brute Force" in set(win_labels.label_to_id.keys())
    assert window_res.window_view.edges_df["flow_duration_sec"].max() < 1.0

    split_res = generate_two_stage_zero_day_splits(
        win_labels,
        withheld_classes=("PortScan",),
        protocol="strict_unseen",
        min_k_shot=2,
        seed=42,
    )
    views = build_two_stage_protocol_graph_views(window_res.window_view, split_res)
    assert views.train_view is not None
    assert views.val_view is not None
    assert views.zero_day_eval_view is not None

    prep = fit_graph_preprocessor(views.train_view)
    prepared_train = transform_graph_features(views.train_view, prep)
    prepared_zd = transform_graph_features(views.zero_day_eval_view, prep)
    assert np.isfinite(prepared_train.node_x).all()
    assert np.isfinite(prepared_train.edge_attr).all()
    assert np.isfinite(prepared_zd.node_x).all()
    assert np.isfinite(prepared_zd.edge_attr).all()

def test_unsw_nb15_end_to_end_offline_ingest_graph_window_and_split_integration(
    tmp_path: Path,
) -> None:
    rows: list[str] = []
    base_ts = 1424220000
    specs = [
        ("", "0", 12),
        (" Exploits ", "1", 10),
        ("Backdoor", "1", 8),
        ("Backdoors", "1", 8),
        ("Worms", "1", 10),
    ]
    counter = 0
    for cat, bin_lbl, n_rows in specs:
        for k in range(n_rows):
            row_map = {c: "0" for c in UNSW_NB15_RAW_HEADERS}
            row_map.update(
                {
                    "srcip": f"175.45.176.{(counter % 4)}",
                    "sport": "-" if k == 0 else str(30000 + counter),
                    "dstip": f"149.171.126.{(counter % 3) + 10}",
                    "dsport": "0x000b" if k == 0 else "80",
                    "proto": "tcp" if counter % 2 == 0 else "udp",
                    "state": "FIN",
                    "dur": f"{0.2 + k * 0.05:.4f}",
                    "sbytes": str(400 + k * 25),
                    "dbytes": str(200 + k * 15),
                    "Spkts": str(4 + (k % 3)),
                    "Dpkts": str(2 + (k % 2)),
                    "Stime": str(base_ts + counter * 2),
                    "Ltime": str(base_ts + counter * 2 + 1),
                    "Sintpkt": "0.02",
                    "attack_cat": cat,
                    "Label": bin_lbl,
                }
            )
            rows.append(",".join(row_map[c] for c in UNSW_NB15_RAW_HEADERS))
            counter += 1

    raw_csv = tmp_path / "UNSW-NB15_1.csv"
    raw_csv.write_bytes(("\ufeff" + "\n".join(rows) + "\n").encode("utf-8"))

    canon_dir = tmp_path / "canon_unsw"
    graph_dir = tmp_path / "graph_unsw"
    canonicalize_local_csv(
        raw_csv,
        canon_dir,
        dataset_profile="unsw_nb15_raw",
    )
    build_graph_from_canonical_dir(canon_dir, graph_dir)

    artifacts = load_graph_artifacts(graph_dir)
    labels = load_edge_labels(
        canon_dir / "labels.parquet",
        artifacts.edge_traceability,
        label_column="attack_cat",
    )
    assert {"Normal", "Exploits", "Backdoor", "Backdoors", "Worms"}.issubset(
        set(labels.label_to_id.keys())
    )

    window_res = select_representative_graph_window(
        artifacts,
        config=GraphWindowConfig(
            max_flows=48,
            min_flows=20,
            target_min_flows=30,
            min_distinct_classes=3,
            required_classes=("Normal", "Exploits", "Backdoor", "Backdoors"),
            withheld_classes=("Worms",),
            strict_coverage=True,
        ),
        edge_labels=labels,
    )
    win_labels = load_edge_labels(
        canon_dir / "labels.parquet",
        window_res.window_view.edge_traceability,
        label_column="attack_cat",
    )
    split_res = generate_two_stage_zero_day_splits(
        win_labels,
        withheld_classes=("Worms",),
        protocol="strict_unseen",
        min_k_shot=2,
        seed=42,
    )
    views = build_two_stage_protocol_graph_views(window_res.window_view, split_res)
    assert views.train_view is not None
    assert views.zero_day_eval_view is not None

    prep = fit_graph_preprocessor(views.train_view)
    prepared_train = transform_graph_features(views.train_view, prep)
    prepared_zd = transform_graph_features(views.zero_day_eval_view, prep)
    assert np.isfinite(prepared_train.node_x).all()
    assert np.isfinite(prepared_train.edge_attr).all()
    assert np.isfinite(prepared_zd.node_x).all()
    assert np.isfinite(prepared_zd.edge_attr).all()
