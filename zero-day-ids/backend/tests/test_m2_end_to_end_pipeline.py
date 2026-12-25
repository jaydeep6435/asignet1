
from __future__ import annotations

import json
from collections.abc import Generator
from pathlib import Path
from unittest.mock import patch

import pyarrow.parquet as pq
import pytest
from fastapi.testclient import TestClient
from scapy.layers.inet import IP, TCP, UDP
from scapy.layers.l2 import ARP, Ether
from scapy.utils import wrpcap, wrpcapng
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings, get_settings
from app.core.exceptions import AppException
from app.database.base import Base
from app.database.session import get_db, get_session_factory
from app.main import app
from app.models.traffic import PreprocessingRun, TrafficDataset
from app.services.artifact_store import CANONICAL_ARROW_SCHEMA
from app.services.preprocessing_service import (
    canonicalize_dataset_to_parquet,
    recover_interrupted_processing,
    run_preprocessing_background,
)


def _eth() -> Ether:
    return Ether(src="00:11:22:33:44:55", dst="66:77:88:99:aa:bb")

@pytest.fixture()
def e2e_env(
    tmp_path: Path,
) -> Generator[tuple[TestClient, Path, Path, sessionmaker[Session], Settings], None, None]:
    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)
    db_path = tmp_path / "test_e2e.db"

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

def _assert_valid_parquet_bundle(
    run_dir: Path,
    *,
    expected_dataset_id: int,
    expected_run_id: int,
    expected_rows: int,
    expect_labels: bool,
    expect_extras: bool,
) -> None:
    flows_table = pq.read_table(run_dir / "canonical_flows.parquet")
    assert flows_table.schema.equals(CANONICAL_ARROW_SCHEMA, check_metadata=False)
    assert flows_table.num_rows == expected_rows

    flows_df = flows_table.to_pandas()
    assert flows_df["flow_id"].tolist() == list(range(1, expected_rows + 1))
    assert flows_df["source_row_index"].tolist() == list(range(1, expected_rows + 1))

    if expect_labels:
        labels_table = pq.read_table(run_dir / "labels.parquet")
        assert labels_table.num_rows == expected_rows
        labels_df = labels_table.to_pandas()
        assert labels_df["flow_id"].tolist() == flows_df["flow_id"].tolist()
        assert labels_df["source_row_index"].tolist() == flows_df["source_row_index"].tolist()

    if expect_extras:
        extras_table = pq.read_table(run_dir / "extra_features.parquet")
        assert extras_table.num_rows == expected_rows
        extras_df = extras_table.to_pandas()
        assert extras_df["flow_id"].tolist() == flows_df["flow_id"].tolist()
        assert extras_df["source_row_index"].tolist() == flows_df["source_row_index"].tolist()

    meta = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
    assert meta["dataset_id"] == expected_dataset_id
    assert meta["run_id"] == expected_run_id
    assert meta["output_record_count"] == expected_rows

def test_e2e_csv_upload_preprocess_and_parquet_validation(
    e2e_env: tuple[TestClient, Path, Path, sessionmaker[Session], Settings],
) -> None:
    client, _, processed_dir, _, _ = e2e_env
    csv_bytes = (
        b"src_ip,dst_ip,protocol,duration,fwd_packets,bwd_packets,fwd_bytes,bwd_bytes,sensor,Label\n"
        b"10.0.0.1,10.0.0.2,TCP,1.5,3,2,300,200,s1,BENIGN\n"
        b"10.0.0.3,10.0.0.4,UDP,0.5,1,1,64,64,s2,ATTACK\n"
    )
    up = client.post("/api/v1/traffic/upload", files={"file": ("e2e.csv", csv_bytes, "text/csv")})
    assert up.status_code == 201
    ds_id = up.json()["id"]

    trig = client.post(f"/api/v1/traffic/datasets/{ds_id}/preprocess")
    assert trig.status_code == 202
    run_id = trig.json()["run_id"]

    st = client.get(f"/api/v1/traffic/datasets/{ds_id}/status").json()
    assert st["status"] == "preprocessed"
    assert st["latest_run"]["status"] == "completed"

    run_dir = processed_dir / f"dataset_{ds_id}" / f"run_{run_id}"
    _assert_valid_parquet_bundle(
        run_dir,
        expected_dataset_id=ds_id,
        expected_run_id=run_id,
        expected_rows=2,
        expect_labels=True,
        expect_extras=True,
    )

def test_e2e_pcap_and_pcapng_upload_preprocess_and_parquet_validation(
    e2e_env: tuple[TestClient, Path, Path, sessionmaker[Session], Settings],
    tmp_path: Path,
) -> None:
    client, _, processed_dir, _, _ = e2e_env

    pcap_file = tmp_path / "e2e.pcap"
    p1 = _eth() / IP(src="192.168.1.10", dst="10.0.0.5") / TCP(sport=5000, dport=443, flags="S")
    p1.time = 100.0
    p2 = _eth() / IP(src="10.0.0.5", dst="192.168.1.10") / TCP(sport=443, dport=5000, flags="SA")
    p2.time = 100.5
    wrpcap(str(pcap_file), [p1, p2])

    up_pcap = client.post(
        "/api/v1/traffic/upload",
        files={"file": ("e2e.pcap", pcap_file.read_bytes(), "application/octet-stream")},
    )
    assert up_pcap.status_code == 201
    pcap_ds_id = up_pcap.json()["id"]
    trig_pcap = client.post(f"/api/v1/traffic/datasets/{pcap_ds_id}/preprocess")
    assert trig_pcap.status_code == 202
    pcap_run_id = trig_pcap.json()["run_id"]

    _assert_valid_parquet_bundle(
        processed_dir / f"dataset_{pcap_ds_id}" / f"run_{pcap_run_id}",
        expected_dataset_id=pcap_ds_id,
        expected_run_id=pcap_run_id,
        expected_rows=1,
        expect_labels=False,
        expect_extras=False,
    )

    pcapng_file = tmp_path / "e2e.pcapng"
    p3 = _eth() / IP(src="172.16.0.1", dst="172.16.0.2") / UDP(sport=1234, dport=53) / b"dns"
    p3.time = 200.0
    wrpcapng(str(pcapng_file), [p3])

    up_ng = client.post(
        "/api/v1/traffic/upload",
        files={"file": ("e2e.pcapng", pcapng_file.read_bytes(), "application/octet-stream")},
    )
    assert up_ng.status_code == 201
    ng_ds_id = up_ng.json()["id"]
    trig_ng = client.post(f"/api/v1/traffic/datasets/{ng_ds_id}/preprocess")
    assert trig_ng.status_code == 202
    ng_run_id = trig_ng.json()["run_id"]

    _assert_valid_parquet_bundle(
        processed_dir / f"dataset_{ng_ds_id}" / f"run_{ng_run_id}",
        expected_dataset_id=ng_ds_id,
        expected_run_id=ng_run_id,
        expected_rows=1,
        expect_labels=False,
        expect_extras=False,
    )

def test_e2e_invalid_csv_corrupt_pcap_and_arp_only_pcap(
    e2e_env: tuple[TestClient, Path, Path, sessionmaker[Session], Settings],
    tmp_path: Path,
) -> None:
    client, raw_dir, _, session_factory, _ = e2e_env

    up_bad_csv = client.post(
        "/api/v1/traffic/upload",
        files={"file": ("bad.csv", b"col1,col2\n1,2\n", "text/csv")},
    )
    assert up_bad_csv.status_code == 201
    bad_csv_id = up_bad_csv.json()["id"]
    resp_bad_csv = client.post(f"/api/v1/traffic/datasets/{bad_csv_id}/preprocess")
    assert resp_bad_csv.status_code == 400
    assert resp_bad_csv.json()["error"] == "MISSING_REQUIRED_COLUMNS"

    valid_pcap_header = b"\xd4\xc3\xb2\xa1\x02\x00\x04\x00" + (b"\x00" * 16)
    up_corrupt = client.post(
        "/api/v1/traffic/upload",
        files={"file": ("corrupt.pcap", valid_pcap_header + b"\xff\xff", "application/octet-stream")},
    )
    assert up_corrupt.status_code == 201
    corrupt_id = up_corrupt.json()["id"]
    with session_factory() as db:
        ds = db.query(TrafficDataset).filter(TrafficDataset.id == corrupt_id).one()
        (raw_dir / ds.stored_path).write_bytes(b"corrupted-not-a-pcap")

    t_corrupt = client.post(f"/api/v1/traffic/datasets/{corrupt_id}/preprocess")
    assert t_corrupt.status_code == 202
    st_corrupt = client.get(f"/api/v1/traffic/datasets/{corrupt_id}/status").json()
    assert st_corrupt["status"] == "failed"
    assert st_corrupt["latest_run"]["status"] == "failed"
    assert st_corrupt["latest_run"]["error_code"] == "UNREADABLE_CAPTURE_FILE"

    arp_file = tmp_path / "arp_only.pcap"
    arp = _eth() / ARP(psrc="192.168.1.1", pdst="192.168.1.2")
    arp.time = 300.0
    wrpcap(str(arp_file), [arp])

    up_arp = client.post(
        "/api/v1/traffic/upload",
        files={"file": ("arp_only.pcap", arp_file.read_bytes(), "application/octet-stream")},
    )
    assert up_arp.status_code == 201
    arp_id = up_arp.json()["id"]
    t_arp = client.post(f"/api/v1/traffic/datasets/{arp_id}/preprocess")
    assert t_arp.status_code == 202
    st_arp = client.get(f"/api/v1/traffic/datasets/{arp_id}/status").json()
    assert st_arp["status"] == "failed"
    assert st_arp["latest_run"]["error_code"] == "NO_FLOWS_EXTRACTED"

def test_e2e_reprocessing_and_sequential_multi_dataset_isolation(
    e2e_env: tuple[TestClient, Path, Path, sessionmaker[Session], Settings],
) -> None:
    client, _, processed_dir, _, _ = e2e_env

    csv1 = (
        b"protocol,duration,fwd_packets,bwd_packets,fwd_bytes,bwd_bytes\n"
        b"TCP,1.0,2,1,100,50\n"
    )
    csv2 = (
        b"protocol,duration,fwd_packets,bwd_packets,fwd_bytes,bwd_bytes\n"
        b"UDP,2.0,4,2,200,100\n"
    )
    ds1 = client.post("/api/v1/traffic/upload", files={"file": ("ds1.csv", csv1, "text/csv")}).json()["id"]
    ds2 = client.post("/api/v1/traffic/upload", files={"file": ("ds2.csv", csv2, "text/csv")}).json()["id"]

    r1 = client.post(f"/api/v1/traffic/datasets/{ds1}/preprocess").json()
    r2 = client.post(f"/api/v1/traffic/datasets/{ds1}/preprocess").json()
    r_ds2 = client.post(f"/api/v1/traffic/datasets/{ds2}/preprocess").json()

    assert r1["run_number"] == 1
    assert r2["run_number"] == 2
    assert r_ds2["run_number"] == 1

    assert (processed_dir / f"dataset_{ds1}" / f"run_{r1['run_id']}" / "canonical_flows.parquet").exists()
    assert (processed_dir / f"dataset_{ds1}" / f"run_{r2['run_id']}" / "canonical_flows.parquet").exists()
    assert (processed_dir / f"dataset_{ds2}" / f"run_{r_ds2['run_id']}" / "canonical_flows.parquet").exists()

    ds1_runs = client.get(f"/api/v1/traffic/datasets/{ds1}/runs").json()
    ds2_runs = client.get(f"/api/v1/traffic/datasets/{ds2}/runs").json()
    assert ds1_runs["total"] == 2
    assert ds2_runs["total"] == 1

def test_e2e_db_commit_failure_rollback_leaves_dataset_not_processing(
    e2e_env: tuple[TestClient, Path, Path, sessionmaker[Session], Settings],
) -> None:
    client, _, _, session_factory, _ = e2e_env
    csv_bytes = b"protocol,duration,fwd_packets,bwd_packets,fwd_bytes,bwd_bytes\nTCP,1.0,1,1,60,60\n"
    ds_id = client.post("/api/v1/traffic/upload", files={"file": ("rb.csv", csv_bytes, "text/csv")}).json()["id"]

    with (
        TestClient(app, raise_server_exceptions=False) as no_raise_client,
        patch.object(Session, "commit", side_effect=RuntimeError("DB commit failed")),
    ):
        resp = no_raise_client.post(f"/api/v1/traffic/datasets/{ds_id}/preprocess")
    assert resp.status_code == 500

    with session_factory() as db:
        ds = db.query(TrafficDataset).filter(TrafficDataset.id == ds_id).one()
        assert ds.status == "uploaded"
        assert db.query(PreprocessingRun).filter(PreprocessingRun.dataset_id == ds_id).count() == 0

def test_e2e_unexpected_runtime_error_and_followup_checks(
    e2e_env: tuple[TestClient, Path, Path, sessionmaker[Session], Settings],
) -> None:
    client, _, _, session_factory, test_settings = e2e_env
    csv_bytes = b"protocol,duration,fwd_packets,bwd_packets,fwd_bytes,bwd_bytes\nTCP,1.0,1,1,60,60\n"
    ds_id = client.post("/api/v1/traffic/upload", files={"file": ("err.csv", csv_bytes, "text/csv")}).json()["id"]

    with patch(
        "app.services.preprocessing_service.canonicalize_dataset_to_parquet",
        side_effect=RuntimeError("Unexpected worker crash"),
    ):
        trig = client.post(f"/api/v1/traffic/datasets/{ds_id}/preprocess")
        assert trig.status_code == 202
        run_id = trig.json()["run_id"]

    st = client.get(f"/api/v1/traffic/datasets/{ds_id}/status").json()
    assert st["status"] == "failed"
    assert "Unexpected worker crash" in st["error_message"]

    ds2_id = client.post(
        "/api/v1/traffic/upload",
        files={"file": ("other.csv", csv_bytes.replace(b"60,60", b"70,70"), "text/csv")},
    ).json()["id"]
    with session_factory() as db:
        ds2 = db.query(TrafficDataset).filter(TrafficDataset.id == ds2_id).one()
        with pytest.raises(AppException) as exc_info:
            canonicalize_dataset_to_parquet(ds2, test_settings, db, run_id=run_id)
        assert exc_info.value.error_code == "RUN_NOT_FOUND"

    with session_factory() as db:
        orphan_run = PreprocessingRun(
            dataset_id=ds_id,
            run_number=99,
            status="pending",
            config_version="1.0.0",
        )
        db.add(orphan_run)
        db.commit()
        db.refresh(orphan_run)
        orphan_run_id = orphan_run.id

    run_preprocessing_background(
        dataset_id=999999,
        run_id=orphan_run_id,
        settings=test_settings,
        session_factory=session_factory,
    )
    with session_factory() as db:
        updated_run = db.query(PreprocessingRun).filter(PreprocessingRun.id == orphan_run_id).one()
        assert updated_run.status == "failed"
        assert updated_run.error_code == "DATASET_NOT_FOUND"
        assert updated_run.completed_at is not None

def test_e2e_recovery_handles_cleanup_oserror_safely(
    e2e_env: tuple[TestClient, Path, Path, sessionmaker[Session], Settings],
) -> None:
    _, _, processed_dir, session_factory, test_settings = e2e_env

    staging = processed_dir / "dataset_1" / ".staging_run_77"
    staging.mkdir(parents=True, exist_ok=True)
    promoted = processed_dir / "dataset_1" / "run_1"
    promoted.mkdir(parents=True, exist_ok=True)

    with (
        patch("app.services.artifact_store.shutil.rmtree", side_effect=OSError("Permission denied")),
        session_factory() as db,
    ):
        summary = recover_interrupted_processing(db=db, settings=test_settings)

    assert summary["staging_dirs_removed"] == 1
    assert promoted.exists()
