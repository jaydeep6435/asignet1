
from __future__ import annotations

from collections.abc import Generator
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from scapy.layers.inet import IP, TCP
from scapy.layers.l2 import ARP, Ether
from scapy.utils import wrpcap
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings, get_settings
from app.database.base import Base
from app.database.session import get_db, get_session_factory
from app.main import app
from app.models.traffic import PreprocessingRun, TrafficDataset
from app.services.preprocessing_service import recover_interrupted_processing

VALID_CSV = (
    "src_ip,dst_ip,protocol,duration,fwd_packets,bwd_packets,fwd_bytes,bwd_bytes,Label\n"
    "192.168.1.10,10.0.0.5,TCP,1.5,4,2,400,200,BENIGN\n"
)

@pytest.fixture()
def isolated_api(
    tmp_path: Path,
) -> Generator[tuple[TestClient, Path, Path, sessionmaker[Session], Settings], None, None]:
    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)
    db_path = tmp_path / "test_m224.db"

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

def _upload_csv(client: TestClient, filename: str = "sample.csv", content: str = VALID_CSV) -> int:
    resp = client.post(
        "/api/v1/traffic/upload",
        files={"file": (filename, content.encode("utf-8"), "text/csv")},
    )
    assert resp.status_code == 201
    return resp.json()["id"]

def test_preprocess_202_and_same_run_id_completion(
    isolated_api: tuple[TestClient, Path, Path, sessionmaker[Session], Settings],
) -> None:
    client, _, processed_dir, session_factory, _ = isolated_api
    dataset_id = _upload_csv(client)

    trigger = client.post(f"/api/v1/traffic/datasets/{dataset_id}/preprocess")
    assert trigger.status_code == 202
    t_data = trigger.json()
    assert t_data["dataset_id"] == dataset_id
    assert t_data["dataset_status"] == "processing"
    assert t_data["run_status"] == "pending"
    run_id = t_data["run_id"]

    status_resp = client.get(f"/api/v1/traffic/datasets/{dataset_id}/status")
    assert status_resp.status_code == 200
    s_data = status_resp.json()
    assert s_data["status"] == "preprocessed"
    assert s_data["error_message"] is None
    assert s_data["latest_run"]["id"] == run_id
    assert s_data["latest_run"]["status"] == "completed"
    assert s_data["latest_run"]["output_record_count"] == 1

    runs_resp = client.get(f"/api/v1/traffic/datasets/{dataset_id}/runs")
    assert runs_resp.status_code == 200
    r_data = runs_resp.json()
    assert r_data["total"] == 1
    assert r_data["runs"][0]["id"] == run_id
    assert "artifact_dir" not in r_data["runs"][0]
    assert "stored_path" not in r_data["runs"][0]

    with session_factory() as db:
        assert db.query(PreprocessingRun).filter(PreprocessingRun.dataset_id == dataset_id).count() == 1

    assert (processed_dir / f"dataset_{dataset_id}" / f"run_{run_id}" / "canonical_flows.parquet").exists()

def test_missing_dataset_and_missing_raw_file_return_404(
    isolated_api: tuple[TestClient, Path, Path, sessionmaker[Session], Settings],
) -> None:
    client, raw_dir, _, session_factory, _ = isolated_api

    missing_ds = client.post("/api/v1/traffic/datasets/9999/preprocess")
    assert missing_ds.status_code == 404
    assert missing_ds.json()["error"] == "DATASET_NOT_FOUND"

    dataset_id = _upload_csv(client, filename="vanished.csv")
    with session_factory() as db:
        ds = db.query(TrafficDataset).filter(TrafficDataset.id == dataset_id).one()
        (raw_dir / ds.stored_path).unlink()

    missing_file = client.post(f"/api/v1/traffic/datasets/{dataset_id}/preprocess")
    assert missing_file.status_code == 404
    assert missing_file.json()["error"] == "RAW_FILE_MISSING"

def test_invalid_csv_mapping_rejected_before_scheduling(
    isolated_api: tuple[TestClient, Path, Path, sessionmaker[Session], Settings],
) -> None:
    client, _, _, session_factory, _ = isolated_api
    dataset_id = _upload_csv(
        client,
        filename="bad_schema.csv",
        content="col_a,col_b\n1,2\n",
    )

    resp = client.post(
        f"/api/v1/traffic/datasets/{dataset_id}/preprocess",
        json={"column_mapping": {"col_a": "src_ip"}},
    )
    assert resp.status_code == 400
    assert resp.json()["error"] == "MISSING_REQUIRED_COLUMNS"

    with session_factory() as db:
        ds = db.query(TrafficDataset).filter(TrafficDataset.id == dataset_id).one()
        assert ds.status == "uploaded"
        assert db.query(PreprocessingRun).count() == 0

def test_processing_and_graph_ready_states_return_409(
    isolated_api: tuple[TestClient, Path, Path, sessionmaker[Session], Settings],
) -> None:
    client, _, _, session_factory, _ = isolated_api
    dataset_id = _upload_csv(client)

    with session_factory() as db:
        ds = db.query(TrafficDataset).filter(TrafficDataset.id == dataset_id).one()
        ds.status = "processing"
        db.commit()

    resp_proc = client.post(f"/api/v1/traffic/datasets/{dataset_id}/preprocess")
    assert resp_proc.status_code == 409
    assert resp_proc.json()["error"] == "DATASET_ALREADY_PROCESSING"

    with session_factory() as db:
        ds = db.query(TrafficDataset).filter(TrafficDataset.id == dataset_id).one()
        ds.status = "graph_ready"
        db.commit()

    resp_graph = client.post(f"/api/v1/traffic/datasets/{dataset_id}/preprocess")
    assert resp_graph.status_code == 409
    assert resp_graph.json()["error"] == "REPROCESSING_NOT_SUPPORTED"

def test_background_failure_persists_error_and_preserves_prior_artifacts(
    isolated_api: tuple[TestClient, Path, Path, sessionmaker[Session], Settings],
    tmp_path: Path,
) -> None:
    client, raw_dir, processed_dir, session_factory, _ = isolated_api

    good_pcap = tmp_path / "good.pcap"
    p1 = Ether() / IP(src="10.0.0.1", dst="10.0.0.2") / TCP(sport=100, dport=80, flags="S")
    p1.time = 100.0
    wrpcap(str(good_pcap), [p1])
    up_resp = client.post(
        "/api/v1/traffic/upload",
        files={"file": ("good.pcap", good_pcap.read_bytes(), "application/octet-stream")},
    )
    assert up_resp.status_code == 201
    dataset_id = up_resp.json()["id"]

    t1 = client.post(f"/api/v1/traffic/datasets/{dataset_id}/preprocess")
    assert t1.status_code == 202
    run1_id = t1.json()["run_id"]
    run1_dir = processed_dir / f"dataset_{dataset_id}" / f"run_{run1_id}"
    assert run1_dir.exists()

    arp_pcap = tmp_path / "arp.pcap"
    arp_pkt = Ether() / ARP(psrc="192.168.1.1", pdst="192.168.1.2")
    arp_pkt.time = 200.0
    wrpcap(str(arp_pcap), [arp_pkt])
    with session_factory() as db:
        ds = db.query(TrafficDataset).filter(TrafficDataset.id == dataset_id).one()
        (raw_dir / ds.stored_path).write_bytes(arp_pcap.read_bytes())

    t2 = client.post(f"/api/v1/traffic/datasets/{dataset_id}/preprocess")
    assert t2.status_code == 202
    run2_id = t2.json()["run_id"]

    status_resp = client.get(f"/api/v1/traffic/datasets/{dataset_id}/status").json()
    assert status_resp["status"] == "failed"
    assert status_resp["error_message"] is not None
    assert status_resp["latest_run"]["id"] == run2_id
    assert status_resp["latest_run"]["status"] == "failed"
    assert status_resp["latest_run"]["error_code"] == "NO_FLOWS_EXTRACTED"

    assert run1_dir.exists()
    assert not (processed_dir / f"dataset_{dataset_id}" / f".staging_run_{run2_id}").exists()

def test_atomic_lock_prevents_concurrent_race(
    isolated_api: tuple[TestClient, Path, Path, sessionmaker[Session], Settings],
) -> None:
    client, _, _, session_factory, _ = isolated_api
    dataset_id = _upload_csv(client)

    with patch("app.services.preprocessing_service.CsvFlowIngestor.iter_chunks") as mock_iter:
        def flip_status_and_return(*_args, **_kwargs):
            with session_factory() as db:
                ds = db.query(TrafficDataset).filter(TrafficDataset.id == dataset_id).one()
                ds.status = "processing"
                db.commit()
            return (None, iter([]), {})

        mock_iter.side_effect = flip_status_and_return
        resp = client.post(f"/api/v1/traffic/datasets/{dataset_id}/preprocess")

    assert resp.status_code == 409
    assert resp.json()["error"] == "DATASET_ALREADY_PROCESSING"
    with session_factory() as db:
        assert db.query(PreprocessingRun).filter(PreprocessingRun.dataset_id == dataset_id).count() == 0

def test_startup_recovery_cleans_interrupted_jobs_and_staging_preserves_promoted(
    isolated_api: tuple[TestClient, Path, Path, sessionmaker[Session], Settings],
) -> None:
    client, _, processed_dir, session_factory, test_settings = isolated_api
    dataset_id = _upload_csv(client)

    t1 = client.post(f"/api/v1/traffic/datasets/{dataset_id}/preprocess")
    run1_id = t1.json()["run_id"]
    promoted_dir = processed_dir / f"dataset_{dataset_id}" / f"run_{run1_id}"
    assert promoted_dir.exists()

    orphaned_staging = processed_dir / f"dataset_{dataset_id}" / ".staging_run_999"
    orphaned_staging.mkdir(parents=True, exist_ok=True)
    (orphaned_staging / "partial.parquet").write_bytes(b"partial")

    with session_factory() as db:
        ds = db.query(TrafficDataset).filter(TrafficDataset.id == dataset_id).one()
        ds.status = "processing"
        ds.error_message = None
        interrupted_run = PreprocessingRun(
            dataset_id=dataset_id,
            run_number=2,
            status="running",
            config_version="1.0.0",
        )
        pending_run = PreprocessingRun(
            dataset_id=dataset_id,
            run_number=3,
            status="pending",
            config_version="1.0.0",
        )
        db.add_all([interrupted_run, pending_run])
        db.commit()

    with session_factory() as db:
        summary1 = recover_interrupted_processing(db=db, settings=test_settings)
        assert summary1["runs_recovered"] == 2
        assert summary1["datasets_recovered"] == 1
        assert summary1["staging_dirs_removed"] == 1

        ds = db.query(TrafficDataset).filter(TrafficDataset.id == dataset_id).one()
        assert ds.status == "failed"
        assert ds.error_message is not None

        runs = db.query(PreprocessingRun).filter(PreprocessingRun.dataset_id == dataset_id).all()
        assert all(r.status in {"completed", "failed"} for r in runs)
        failed_runs = [r for r in runs if r.run_number in {2, 3}]
        assert all(r.error_code == "INTERRUPTED_BY_RESTART" for r in failed_runs)
        assert all(r.completed_at is not None for r in failed_runs)

    assert not orphaned_staging.exists()
    assert promoted_dir.exists()

    with session_factory() as db:
        summary2 = recover_interrupted_processing(db=db, settings=test_settings)
        assert summary2 == {"runs_recovered": 0, "datasets_recovered": 0, "staging_dirs_removed": 0}
    assert promoted_dir.exists()

def test_preprocess_forwards_cic_ids2017_profile_and_rejects_unknown_profile(
    isolated_api: tuple[TestClient, Path, Path, sessionmaker[Session], Settings],
) -> None:
    client, _, processed_dir, _, _ = isolated_api
    cic_bytes = (
        "Source IP,Destination IP,Protocol,Flow Duration,Total Fwd Packets,"
        "Total Backward Packets,Total Length of Fwd Packets,Total Length of Bwd Packets,"
        "Fwd Header Length,Fwd Header Length,Label\n"
        "10.1.0.1,10.2.0.1,6,2000000,3,2,300,200,40,40,Web Attack \u2013 Brute Force\n"
    ).encode("cp1252")
    assert b"\x96" in cic_bytes

    upload_resp = client.post(
        "/api/v1/traffic/upload?dataset_profile=cic_ids2017_traffic_labelling",
        files={"file": ("cic_route.csv", cic_bytes, "text/csv")},
    )
    assert upload_resp.status_code == 201
    dataset_id = upload_resp.json()["id"]

    bad_trigger = client.post(
        f"/api/v1/traffic/datasets/{dataset_id}/preprocess",
        json={"dataset_profile": "unknown_profile"},
    )
    assert bad_trigger.status_code == 400
    assert bad_trigger.json()["error"] == "INVALID_DATASET_PROFILE"

    trigger = client.post(
        f"/api/v1/traffic/datasets/{dataset_id}/preprocess",
        json={"dataset_profile": "cic_ids2017_traffic_labelling"},
    )
    assert trigger.status_code == 202
    run_id = trigger.json()["run_id"]

    status_resp = client.get(f"/api/v1/traffic/datasets/{dataset_id}/status")
    assert status_resp.status_code == 200
    assert status_resp.json()["status"] == "preprocessed"
    assert (processed_dir / f"dataset_{dataset_id}" / f"run_{run_id}" / "canonical_flows.parquet").exists()
