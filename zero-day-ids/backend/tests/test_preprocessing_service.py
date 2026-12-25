
from __future__ import annotations

import json
from collections.abc import Generator
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
from scapy.layers.inet import IP, TCP
from scapy.layers.l2 import ARP, Ether
from scapy.utils import wrpcap
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings
from app.core.exceptions import AppException
from app.database.base import Base
from app.models.traffic import PreprocessingRun, TrafficDataset
from app.services.artifact_store import ParquetArtifactWriter
from app.services.csv_ingestor import CsvFlowIngestor
from app.services.graph_builder import build_graph_from_canonical_dir
from app.services.preprocessing_service import (
    NUMERIC_FEATURE_COLUMNS,
    canonicalize_dataset_to_parquet,
    canonicalize_local_csv,
    fit_preprocessor,
    load_preprocessor_artifact,
    save_preprocessor_artifact,
    transform_dataset,
)


def _make_canonical_df(rows: list[dict] | None = None) -> pd.DataFrame:
    base = {
        "flow_id": 1,
        "source_row_index": 1,
        "src_ip": "192.168.1.10",
        "dst_ip": "10.0.0.5",
        "src_port": 50000,
        "dst_port": 443,
        "protocol": "TCP",
        "flow_start_ts": 1000.0,
        "flow_end_ts": 1001.0,
        "flow_duration_sec": 1.0,
        "fwd_packets": 4,
        "bwd_packets": 2,
        "fwd_bytes": 400,
        "bwd_bytes": 200,
        "total_packets": 6,
        "total_bytes": 600,
        "pkt_len_min": 40.0,
        "pkt_len_max": 120.0,
        "pkt_len_mean": 100.0,
        "pkt_len_std": 20.0,
        "iat_min": 0.1,
        "iat_max": 0.5,
        "iat_mean": 0.25,
        "iat_std": 0.1,
        "syn_count": 1,
        "ack_count": 3,
        "fin_count": 0,
        "rst_count": 0,
        "psh_count": 1,
        "urg_count": 0,
    }
    if rows is None:
        return pd.DataFrame([base])
    return pd.DataFrame([{**base, **r} for r in rows])

@pytest.fixture()
def db_and_settings(tmp_path: Path) -> Generator[tuple[Session, Settings, Path, Path], None, None]:
    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    db_path = tmp_path / "test_m223.db"
    engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    session_local = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    settings = Settings(
        raw_data_dir=str(raw_dir),
        processed_data_dir=str(processed_dir),
        database_url=f"sqlite:///{db_path}",
    )

    with session_local() as db:
        yield db, settings, raw_dir, processed_dir

    engine.dispose()

def test_numeric_preprocessing_standard_and_robust() -> None:
    train_df = _make_canonical_df(
        [
            {"flow_id": 1, "flow_duration_sec": 1.0, "fwd_bytes": 100},
            {"flow_id": 2, "flow_duration_sec": 3.0, "fwd_bytes": 300},
        ]
    )
    artifact = fit_preprocessor(train_df, scaler_type="standard")
    out = transform_dataset(train_df, artifact)
    assert out["flow_duration_sec"].tolist() == pytest.approx([-1.0, 1.0])
    assert out["fwd_bytes"].tolist() == pytest.approx([-1.0, 1.0])

    robust_artifact = fit_preprocessor(train_df, scaler_type="robust")
    robust_out = transform_dataset(train_df, robust_artifact)
    assert robust_out["flow_duration_sec"].tolist() == pytest.approx([-1.0, 1.0])

def test_categorical_encoding_known_and_unseen_protocols() -> None:
    train_df = _make_canonical_df(
        [
            {"flow_id": 1, "protocol": "TCP"},
            {"flow_id": 2, "protocol": "UDP"},
        ]
    )
    artifact = fit_preprocessor(train_df)

    test_df = _make_canonical_df(
        [
            {"flow_id": 3, "protocol": "UDP"},
            {"flow_id": 4, "protocol": "OTHER_132"},
            {"flow_id": 5, "protocol": None},
        ]
    )
    out = transform_dataset(test_df, artifact)
    assert out["protocol"].iloc[0] == artifact.encoder.transform([["UDP"]])[0][0]
    assert out["protocol"].iloc[1] == -1.0
    assert out["protocol"].iloc[2] == -1.0

def test_missing_and_non_finite_value_handling() -> None:
    train_df = _make_canonical_df(
        [
            {"flow_id": 1, "iat_mean": 0.2, "pkt_len_std": None},
            {"flow_id": 2, "iat_mean": 0.6, "pkt_len_std": None},
        ]
    )
    artifact = fit_preprocessor(train_df)

    eval_df = _make_canonical_df(
        [
            {"flow_id": 3, "iat_mean": np.inf, "pkt_len_std": -np.inf},
            {"flow_id": 4, "iat_mean": np.nan, "pkt_len_std": None},
        ]
    )
    out = transform_dataset(eval_df, artifact)
    assert np.isfinite(out.to_numpy()).all()

def test_labels_excluded_from_model_features() -> None:
    train_df = _make_canonical_df()
    with pytest.raises(AppException) as exc_info:
        fit_preprocessor(train_df, numeric_columns=("flow_duration_sec", "label"))
    assert exc_info.value.error_code == "LABEL_LEAKAGE_PREVENTED"

    artifact = fit_preprocessor(train_df)
    df_with_label = train_df.copy()
    df_with_label["Label"] = "ATTACK"
    out = transform_dataset(df_with_label, artifact)
    assert "Label" not in out.columns
    assert "src_ip" not in out.columns
    assert "flow_id" not in out.columns

def test_fit_only_on_training_and_transform_without_refitting() -> None:
    train_df = _make_canonical_df(
        [
            {"flow_id": 1, "flow_duration_sec": 1.0},
            {"flow_id": 2, "flow_duration_sec": 3.0},
        ]
    )
    artifact = fit_preprocessor(train_df)
    mean_before = artifact.scaler.mean_.copy()
    scale_before = artifact.scaler.scale_.copy()

    test_df = _make_canonical_df([{"flow_id": 3, "flow_duration_sec": 1001.0}])
    out = transform_dataset(test_df, artifact)

    np.testing.assert_array_equal(artifact.scaler.mean_, mean_before)
    np.testing.assert_array_equal(artifact.scaler.scale_, scale_before)
    assert out["flow_duration_sec"].iloc[0] == pytest.approx(999.0)

def test_stable_feature_ordering_and_incompatible_feature_rejection() -> None:
    train_df = _make_canonical_df()
    artifact = fit_preprocessor(train_df)

    shuffled_df = train_df[list(reversed(train_df.columns))]
    out = transform_dataset(shuffled_df, artifact)
    assert list(out.columns) == list(artifact.output_feature_names)

    broken_df = train_df.drop(columns=["fwd_packets"])
    with pytest.raises(AppException) as exc_info:
        transform_dataset(broken_df, artifact)
    assert exc_info.value.error_code == "INCOMPATIBLE_FEATURES"

def test_artifact_save_load_and_corrupt_artifact_rejection(tmp_path: Path) -> None:
    train_df = _make_canonical_df(
        [
            {"flow_id": 1, "flow_duration_sec": 1.0},
            {"flow_id": 2, "flow_duration_sec": 2.0},
        ]
    )
    artifact = fit_preprocessor(train_df)
    artifact_path = tmp_path / "artifacts" / "preprocessor.joblib"
    save_preprocessor_artifact(artifact, artifact_path)

    loaded = load_preprocessor_artifact(artifact_path)
    pd.testing.assert_frame_equal(
        transform_dataset(train_df, artifact),
        transform_dataset(train_df, loaded),
    )

    corrupt_path = tmp_path / "artifacts" / "corrupt.joblib"
    corrupt_path.write_bytes(b"not-a-valid-joblib-payload")
    with pytest.raises(AppException) as exc1:
        load_preprocessor_artifact(corrupt_path)
    assert exc1.value.error_code == "CORRUPT_PREPROCESSOR_ARTIFACT"

    bad_version = replace(artifact, artifact_version="99.0.0")
    with pytest.raises(AppException) as exc2:
        transform_dataset(train_df, bad_version)
    assert exc2.value.error_code == "CORRUPT_PREPROCESSOR_ARTIFACT"

def test_parquet_integrity_atomic_promotion_and_history_for_csv(
    db_and_settings: tuple[Session, Settings, Path, Path],
) -> None:
    db, settings, raw_dir, processed_dir = db_and_settings
    csv_file = raw_dir / "sample.csv"
    rows = ["src_ip,dst_ip,protocol,duration,fwd_packets,bwd_packets,fwd_bytes,bwd_bytes,extra_a,Label"]
    for i in range(1, 6):
        rows.append(f"10.0.0.{i},10.0.1.{i},TCP,{i}.0,{i},1,{i * 100},50,tag_{i},BENIGN")
    csv_file.write_text("\n".join(rows) + "\n", encoding="utf-8")

    dataset = TrafficDataset(
        filename="sample.csv",
        stored_path="sample.csv",
        file_hash="a" * 64,
        file_type="csv",
        file_size_bytes=csv_file.stat().st_size,
        status="uploaded",
    )
    db.add(dataset)
    db.commit()
    db.refresh(dataset)

    run = canonicalize_dataset_to_parquet(
        dataset=dataset,
        settings=settings,
        db=db,
        csv_chunk_size=2,
    )

    assert run.status == "completed"
    assert run.run_number == 1
    assert run.input_record_count == 5
    assert run.output_record_count == 5
    assert run.skipped_record_count == 0
    assert run.completed_at is not None

    run_dir = processed_dir / f"dataset_{dataset.id}" / f"run_{run.id}"
    staging_dir = processed_dir / f"dataset_{dataset.id}" / f".staging_run_{run.id}"
    assert run_dir.exists()
    assert not staging_dir.exists()

    flows_df = pq.read_table(run_dir / "canonical_flows.parquet").to_pandas()
    labels_df = pq.read_table(run_dir / "labels.parquet").to_pandas()
    extras_df = pq.read_table(run_dir / "extra_features.parquet").to_pandas()
    meta = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))

    assert len(flows_df) == 5
    assert "Label" not in flows_df.columns
    assert labels_df["Label"].tolist() == ["BENIGN"] * 5
    assert extras_df["extra_a"].tolist() == [f"tag_{i}" for i in range(1, 6)]
    assert meta["chunks_processed"] == 3

    run2 = canonicalize_dataset_to_parquet(
        dataset=dataset,
        settings=settings,
        db=db,
        csv_chunk_size=2,
    )
    assert run2.run_number == 2
    assert db.query(PreprocessingRun).filter(PreprocessingRun.dataset_id == dataset.id).count() == 2

def test_streaming_chunks_written_without_full_materialization(
    db_and_settings: tuple[Session, Settings, Path, Path],
) -> None:
    db, settings, raw_dir, _ = db_and_settings
    csv_file = raw_dir / "stream.csv"
    rows = ["protocol,duration,fwd_packets,bwd_packets,fwd_bytes,bwd_bytes"]
    for i in range(1, 6):
        rows.append(f"UDP,{i}.0,{i},1,{i * 50},40")
    csv_file.write_text("\n".join(rows) + "\n", encoding="utf-8")

    dataset = TrafficDataset(
        filename="stream.csv",
        stored_path="stream.csv",
        file_hash="b" * 64,
        file_type="csv",
        file_size_bytes=csv_file.stat().st_size,
        status="uploaded",
    )
    db.add(dataset)
    db.commit()
    db.refresh(dataset)

    chunk_calls = 0
    orig_write = ParquetArtifactWriter.write_chunk

    def counted_write(self, *args, **kwargs):
        nonlocal chunk_calls
        chunk_calls += 1
        return orig_write(self, *args, **kwargs)

    with (
        patch.object(CsvFlowIngestor, "ingest_csv", side_effect=AssertionError("Should not materialize")),
        patch.object(ParquetArtifactWriter, "write_chunk", counted_write),
    ):
        run = canonicalize_dataset_to_parquet(
            dataset=dataset,
            settings=settings,
            db=db,
            csv_chunk_size=2,
        )

    assert run.status == "completed"
    assert chunk_calls == 3

def test_cleanup_after_failure_and_failed_run_persisted(
    db_and_settings: tuple[Session, Settings, Path, Path],
) -> None:
    db, settings, raw_dir, processed_dir = db_and_settings
    csv_file = raw_dir / "broken.csv"
    csv_file.write_text("col_only\n123\n", encoding="utf-8")

    dataset = TrafficDataset(
        filename="broken.csv",
        stored_path="broken.csv",
        file_hash="c" * 64,
        file_type="csv",
        file_size_bytes=csv_file.stat().st_size,
        status="uploaded",
    )
    db.add(dataset)
    db.commit()
    db.refresh(dataset)

    with pytest.raises(AppException) as exc_info:
        canonicalize_dataset_to_parquet(dataset=dataset, settings=settings, db=db)

    assert exc_info.value.error_code == "MISSING_REQUIRED_COLUMNS"
    failed_run = db.query(PreprocessingRun).filter(PreprocessingRun.dataset_id == dataset.id).one()
    assert failed_run.status == "failed"
    assert failed_run.error_code == "MISSING_REQUIRED_COLUMNS"
    assert failed_run.completed_at is not None

    dataset_dir = processed_dir / f"dataset_{dataset.id}"
    assert not any(p.name.startswith(".staging_") for p in dataset_dir.iterdir())

def test_consistency_between_csv_and_pcap_canonical_records(
    db_and_settings: tuple[Session, Settings, Path, Path],
) -> None:
    db, settings, raw_dir, processed_dir = db_and_settings

    pcap_path = raw_dir / "cap.pcap"
    p1 = Ether() / IP(src="192.168.1.1", dst="10.0.0.1") / TCP(sport=1234, dport=80, flags="S")
    p1.time = 100.0
    p2 = Ether() / IP(src="10.0.0.1", dst="192.168.1.1") / TCP(sport=80, dport=1234, flags="SA")
    p2.time = 101.0
    wrpcap(str(pcap_path), [p1, p2])

    pcap_ds = TrafficDataset(
        filename="cap.pcap",
        stored_path="cap.pcap",
        file_hash="d" * 64,
        file_type="pcap",
        file_size_bytes=pcap_path.stat().st_size,
        status="uploaded",
    )
    db.add(pcap_ds)

    csv_path = raw_dir / "cap.csv"
    csv_path.write_text(
        "src_ip,dst_ip,src_port,dst_port,protocol,duration,fwd_packets,bwd_packets,fwd_bytes,bwd_bytes\n"
        "192.168.1.2,10.0.0.2,2222,443,TCP,2.0,3,2,300,200\n",
        encoding="utf-8",
    )
    csv_ds = TrafficDataset(
        filename="cap.csv",
        stored_path="cap.csv",
        file_hash="e" * 64,
        file_type="csv",
        file_size_bytes=csv_path.stat().st_size,
        status="uploaded",
    )
    db.add(csv_ds)
    db.commit()
    db.refresh(pcap_ds)
    db.refresh(csv_ds)

    pcap_run = canonicalize_dataset_to_parquet(pcap_ds, settings, db)
    csv_run = canonicalize_dataset_to_parquet(csv_ds, settings, db)

    pcap_df = pq.read_table(processed_dir / pcap_run.artifact_dir / "canonical_flows.parquet").to_pandas()
    csv_df = pq.read_table(processed_dir / csv_run.artifact_dir / "canonical_flows.parquet").to_pandas()

    assert list(pcap_df.columns) == list(csv_df.columns)

    artifact = fit_preprocessor(pcap_df)
    csv_transformed = transform_dataset(csv_df, artifact)
    assert list(csv_transformed.columns) == ["protocol", *NUMERIC_FEATURE_COLUMNS]
    assert np.isfinite(csv_transformed.to_numpy()).all()

def test_arp_only_pcap_returns_400_and_cleans_staging(
    db_and_settings: tuple[Session, Settings, Path, Path],
) -> None:
    db, settings, raw_dir, processed_dir = db_and_settings
    pcap_path = raw_dir / "arp_only.pcap"
    arp_pkt = Ether() / ARP(psrc="192.168.1.1", pdst="192.168.1.2")
    arp_pkt.time = 100.0
    wrpcap(str(pcap_path), [arp_pkt])

    dataset = TrafficDataset(
        filename="arp_only.pcap",
        stored_path="arp_only.pcap",
        file_hash="f" * 64,
        file_type="pcap",
        file_size_bytes=pcap_path.stat().st_size,
        status="uploaded",
    )
    db.add(dataset)
    db.commit()
    db.refresh(dataset)

    with pytest.raises(AppException) as exc_info:
        canonicalize_dataset_to_parquet(dataset, settings, db)

    assert exc_info.value.status_code == 400
    assert exc_info.value.error_code == "NO_FLOWS_EXTRACTED"

    failed_run = db.query(PreprocessingRun).filter(PreprocessingRun.dataset_id == dataset.id).one()
    assert failed_run.status == "failed"
    assert failed_run.error_code == "NO_FLOWS_EXTRACTED"
    assert failed_run.error_message is not None
    assert failed_run.completed_at is not None

    dataset_dir = processed_dir / f"dataset_{dataset.id}"
    assert list(dataset_dir.iterdir()) == []

def test_local_csv_and_graph_helpers_without_db_and_label_isolation(tmp_path: Path) -> None:
    csv_path = tmp_path / "local_cic.csv"
    csv_bytes = (
        "Source IP,Destination IP,Source Port,Destination Port,Protocol,"
        "Timestamp,Flow Duration,Total Fwd Packets,Total Backward Packets,"
        "Total Length of Fwd Packets,Total Length of Bwd Packets,Label\n"
        "192.168.1.10,10.0.0.5,51000,80,6,03/07/2017 08:55:58,1000000,4,2,400,200,Web Attack \u2013 XSS\n"
        "192.168.1.11,10.0.0.5,51001,443,6,03/07/2017 08:56:01,500000,2,2,100,100,BENIGN\n"
    ).encode("cp1252")
    assert b"\x96" in csv_bytes
    csv_path.write_bytes(csv_bytes)

    canonical_dir = tmp_path / "artifacts" / "canonical"
    res_canon = canonicalize_local_csv(
        csv_path,
        canonical_dir,
        dataset_profile="cic_ids2017_traffic_labelling",
        track_duplicates=False,
    )
    assert res_canon.output_record_count == 2
    assert res_canon.profile_name == "cic_ids2017_traffic_labelling"
    assert (canonical_dir / "canonical_flows.parquet").exists()
    assert (canonical_dir / "labels.parquet").exists()
    assert not any(p.name.startswith(".staging_") for p in canonical_dir.parent.iterdir())

    with pytest.raises(AppException) as exc_exists:
        canonicalize_local_csv(
            csv_path,
            canonical_dir,
            dataset_profile="cic_ids2017_traffic_labelling",
            overwrite=False,
        )
    assert exc_exists.value.error_code == "ARTIFACT_TARGET_EXISTS"

    res_overwrite = canonicalize_local_csv(
        csv_path,
        canonical_dir,
        dataset_profile="cic_ids2017_traffic_labelling",
        overwrite=True,
    )
    assert res_overwrite.output_record_count == 2

    (canonical_dir / "labels.parquet").write_bytes(b"NOT_A_PARQUET_FILE")
    graph_dir = tmp_path / "artifacts" / "graph"
    res_graph = build_graph_from_canonical_dir(canonical_dir, graph_dir)
    assert res_graph.node_count == 3
    assert res_graph.edge_count == 2
    assert res_graph.has_timestamps is False
    edges_tbl = pq.read_table(graph_dir / "edges.parquet")
    assert all(ts is not None for ts in edges_tbl.column("flow_start_ts").to_pylist())
    assert (graph_dir / "nodes.parquet").exists()
    assert (graph_dir / "edges.parquet").exists()
    assert (graph_dir / "graph_metadata.json").exists()

    with pytest.raises(AppException) as exc_graph_exists:
        build_graph_from_canonical_dir(canonical_dir, graph_dir, overwrite=False)
    assert exc_graph_exists.value.error_code == "ARTIFACT_TARGET_EXISTS"

    res_graph_overwritten = build_graph_from_canonical_dir(canonical_dir, graph_dir, overwrite=True)
    assert res_graph_overwritten.edge_count == 2
