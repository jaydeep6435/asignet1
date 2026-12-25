
from collections.abc import Generator
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings, get_settings
from app.database.base import Base
from app.database.session import get_db
from app.main import app
from app.ml.dataset_profiles import UNSW_NB15_RAW_HEADERS
from app.models.traffic import TrafficDataset

VALID_PCAP_BYTES = b"\xd4\xc3\xb2\xa1\x02\x00\x04\x00" + (b"\x00" * 16) + b"\x01\x02\x03\x04"
VALID_PCAPNG_BYTES = (
    b"\x0a\x0d\x0d\x0a"
    + b"\x1c\x00\x00\x00"
    + b"\x4d\x3c\x2b\x1a"
    + (b"\x00" * 16)
)
VALID_CSV_BYTES = b"src_ip,dst_ip,protocol,bytes\n192.168.1.10,10.0.0.5,TCP,512\n"

@pytest.fixture()
def isolated_env(
    tmp_path: Path,
) -> Generator[tuple[TestClient, Path, sessionmaker[Session]], None, None]:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    db_path = tmp_path / "test_traffic.db"

    engine = create_engine(
        f"sqlite:///{db_path}",
        connect_args={"check_same_thread": False},
    )
    testing_session_local = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)

    test_settings = Settings(
        raw_data_dir=str(raw_dir),
        max_upload_size_mb=1,
        upload_chunk_size_bytes=64 * 1024,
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

    with TestClient(app) as test_client:
        yield test_client, raw_dir, testing_session_local

    app.dependency_overrides.clear()
    engine.dispose()

def test_valid_pcap_upload_and_db_record(
    isolated_env: tuple[TestClient, Path, sessionmaker[Session]],
) -> None:
    client, raw_dir, session_factory = isolated_env

    response = client.post(
        "/api/v1/traffic/upload",
        files={"file": ("../../capture_01.pcap", VALID_PCAP_BYTES, "application/octet-stream")},
    )
    assert response.status_code == 201
    payload = response.json()
    assert payload["filename"] == "capture_01.pcap"
    assert payload["file_type"] == "pcap"
    assert payload["file_size_bytes"] == len(VALID_PCAP_BYTES)
    assert payload["status"] == "uploaded"
    assert "stored_path" not in payload
    assert "created_at" in payload

    stored_files = list(raw_dir.iterdir())
    assert len(stored_files) == 1
    assert stored_files[0].suffix == ".pcap"
    assert stored_files[0].name != "capture_01.pcap"

    with session_factory() as db:
        record = db.query(TrafficDataset).filter(TrafficDataset.id == payload["id"]).first()
        assert record is not None
        assert record.filename == "capture_01.pcap"
        assert record.stored_path == stored_files[0].name

def test_valid_pcapng_upload(
    isolated_env: tuple[TestClient, Path, sessionmaker[Session]],
) -> None:
    client, raw_dir, _ = isolated_env

    response = client.post(
        "/api/v1/traffic/upload",
        files={"file": ("trace.pcapng", VALID_PCAPNG_BYTES, "application/octet-stream")},
    )
    assert response.status_code == 201
    assert response.json()["file_type"] == "pcapng"
    assert len(list(raw_dir.iterdir())) == 1

def test_valid_csv_upload(
    isolated_env: tuple[TestClient, Path, sessionmaker[Session]],
) -> None:
    client, raw_dir, _ = isolated_env

    response = client.post(
        "/api/v1/traffic/upload",
        files={"file": ("flows.csv", VALID_CSV_BYTES, "text/csv")},
    )
    assert response.status_code == 201
    assert response.json()["file_type"] == "csv"
    assert len(list(raw_dir.iterdir())) == 1

def test_unsupported_extension_rejected(
    isolated_env: tuple[TestClient, Path, sessionmaker[Session]],
) -> None:
    client, raw_dir, _ = isolated_env

    response = client.post(
        "/api/v1/traffic/upload",
        files={"file": ("malware.exe", b"MZ\x90\x00", "application/octet-stream")},
    )
    assert response.status_code == 400
    assert response.json()["error"] == "UNSUPPORTED_FILE_TYPE"
    assert list(raw_dir.iterdir()) == []

def test_empty_file_rejected(
    isolated_env: tuple[TestClient, Path, sessionmaker[Session]],
) -> None:
    client, raw_dir, _ = isolated_env

    response = client.post(
        "/api/v1/traffic/upload",
        files={"file": ("empty.pcap", b"", "application/octet-stream")},
    )
    assert response.status_code == 400
    assert response.json()["error"] == "EMPTY_FILE"
    assert list(raw_dir.iterdir()) == []

def test_oversized_file_rejected_and_cleaned_up(
    isolated_env: tuple[TestClient, Path, sessionmaker[Session]],
) -> None:
    client, raw_dir, _ = isolated_env
    oversized_payload = VALID_PCAP_BYTES + (b"A" * (1024 * 1024 + 128))

    response = client.post(
        "/api/v1/traffic/upload",
        files={"file": ("huge.pcap", oversized_payload, "application/octet-stream")},
    )
    assert response.status_code == 413
    assert response.json()["error"] == "FILE_TOO_LARGE"
    assert list(raw_dir.iterdir()) == []

def test_invalid_pcap_signature_rejected(
    isolated_env: tuple[TestClient, Path, sessionmaker[Session]],
) -> None:
    client, raw_dir, _ = isolated_env

    response = client.post(
        "/api/v1/traffic/upload",
        files={"file": ("fake.pcap", b"NOT_A_PCAP_HEADER" + (b"\x00" * 32), "application/octet-stream")},
    )
    assert response.status_code == 400
    assert response.json()["error"] == "INVALID_PCAP_SIGNATURE"
    assert list(raw_dir.iterdir()) == []

def test_invalid_pcapng_signature_rejected(
    isolated_env: tuple[TestClient, Path, sessionmaker[Session]],
) -> None:
    client, raw_dir, _ = isolated_env

    response = client.post(
        "/api/v1/traffic/upload",
        files={"file": ("fake.pcapng", b"BAD_PCAPNG_MAGIC" + (b"\x00" * 32), "application/octet-stream")},
    )
    assert response.status_code == 400
    assert response.json()["error"] == "INVALID_PCAPNG_SIGNATURE"
    assert list(raw_dir.iterdir()) == []

def test_invalid_csv_content_rejected(
    isolated_env: tuple[TestClient, Path, sessionmaker[Session]],
) -> None:
    client, raw_dir, _ = isolated_env

    binary_resp = client.post(
        "/api/v1/traffic/upload",
        files={"file": ("binary.csv", b"\x89PNG\r\n\x1a\n\x00\x00\x00", "text/csv")},
    )
    assert binary_resp.status_code == 400
    assert binary_resp.json()["error"] == "INVALID_CSV_FORMAT"

    header_only_resp = client.post(
        "/api/v1/traffic/upload",
        files={"file": ("empty_rows.csv", b"col_a,col_b\n", "text/csv")},
    )
    assert header_only_resp.status_code == 400
    assert header_only_resp.json()["error"] == "INVALID_CSV_FORMAT"
    assert list(raw_dir.iterdir()) == []

def test_duplicate_upload_returns_409_without_duplicate_file_or_record(
    isolated_env: tuple[TestClient, Path, sessionmaker[Session]],
) -> None:
    client, raw_dir, session_factory = isolated_env

    first = client.post(
        "/api/v1/traffic/upload",
        files={"file": ("first.csv", VALID_CSV_BYTES, "text/csv")},
    )
    assert first.status_code == 201

    second = client.post(
        "/api/v1/traffic/upload",
        files={"file": ("renamed_copy.csv", VALID_CSV_BYTES, "text/csv")},
    )
    assert second.status_code == 409
    assert second.json()["error"] == "DUPLICATE_DATASET"
    assert len(list(raw_dir.iterdir())) == 1

    with session_factory() as db:
        assert db.query(TrafficDataset).count() == 1

def test_dataset_listing_returns_registered_records(
    isolated_env: tuple[TestClient, Path, sessionmaker[Session]],
) -> None:
    client, _, _ = isolated_env

    client.post(
        "/api/v1/traffic/upload",
        files={"file": ("one.pcap", VALID_PCAP_BYTES, "application/octet-stream")},
    )
    client.post(
        "/api/v1/traffic/upload",
        files={"file": ("two.csv", VALID_CSV_BYTES, "text/csv")},
    )

    response = client.get("/api/v1/traffic/datasets")
    assert response.status_code == 200
    payload = response.json()
    assert payload["total"] == 2
    assert len(payload["datasets"]) == 2
    filenames = {item["filename"] for item in payload["datasets"]}
    assert filenames == {"one.pcap", "two.csv"}
    assert all("stored_path" not in item for item in payload["datasets"])

def test_partial_file_cleanup_on_db_commit_failure(
    isolated_env: tuple[TestClient, Path, sessionmaker[Session]],
) -> None:
    client, raw_dir, _ = isolated_env

    with patch.object(Session, "commit", side_effect=RuntimeError("Simulated DB failure")):
        response = client.post(
            "/api/v1/traffic/upload",
            files={"file": ("cleanup.pcap", VALID_PCAP_BYTES, "application/octet-stream")},
        )

    assert response.status_code == 500
    assert list(raw_dir.iterdir()) == []

def test_cic_ids2017_cp1252_csv_upload_succeeds_with_profile_and_rejects_binary(
    isolated_env: tuple[TestClient, Path, sessionmaker[Session]],
) -> None:
    client, raw_dir, _ = isolated_env
    cic_bytes = (
        "Source IP,Destination IP,Protocol,Flow Duration,Total Fwd Packets,"
        "Total Backward Packets,Total Length of Fwd Packets,Total Length of Bwd Packets,Label\n"
        "192.168.10.5,172.16.0.1,TCP,1000,2,1,120,60,Web Attack \u2013 Brute Force\n"
    ).encode("cp1252")
    assert b"\x96" in cic_bytes

    resp_default = client.post(
        "/api/v1/traffic/upload",
        files={"file": ("cic.csv", cic_bytes, "text/csv")},
    )
    assert resp_default.status_code == 400
    assert resp_default.json()["error"] == "INVALID_CSV_FORMAT"
    assert "encoding" in resp_default.json()["message"].lower()

    resp_profile = client.post(
        "/api/v1/traffic/upload?dataset_profile=cic_ids2017_traffic_labelling",
        files={"file": ("cic.csv", cic_bytes, "text/csv")},
    )
    assert resp_profile.status_code == 201
    assert resp_profile.json()["file_type"] == "csv"

    cic_bytes_2 = cic_bytes.replace(b"172.16.0.1", b"172.16.0.2")
    resp_enc = client.post(
        "/api/v1/traffic/upload?encoding=cp1252",
        files={"file": ("cic2.csv", cic_bytes_2, "text/csv")},
    )
    assert resp_enc.status_code == 201

    resp_binary = client.post(
        "/api/v1/traffic/upload?dataset_profile=cic_ids2017_traffic_labelling",
        files={"file": ("binary.csv", b"col1,col2\n\x00\x01\xff\xfe,abc\n", "text/csv")},
    )
    assert resp_binary.status_code == 400
    assert resp_binary.json()["error"] == "INVALID_CSV_FORMAT"
    assert "binary" in resp_binary.json()["message"].lower()
    assert len(list(raw_dir.iterdir())) == 2

def test_unsw_headerless_one_row_upload_and_invalid_profile_handling(
    isolated_env: tuple[TestClient, Path, sessionmaker[Session]],
) -> None:
    client, raw_dir, _ = isolated_env
    single_unsw_row = ",".join(
        ["175.45.176.0", "13284", "149.171.126.18", "80", "tcp"]
        + ["0"] * (len(UNSW_NB15_RAW_HEADERS) - 7)
        + ["", "0"]
    )
    resp_ok = client.post(
        "/api/v1/traffic/upload?dataset_profile=unsw_nb15_raw",
        files={"file": ("UNSW-NB15_1.csv", (single_unsw_row + "\n").encode("utf-8"), "text/csv")},
    )
    assert resp_ok.status_code == 201

    resp_no_data = client.post(
        "/api/v1/traffic/upload",
        files={"file": ("header_only.csv", (single_unsw_row + "\n").encode("utf-8"), "text/csv")},
    )
    assert resp_no_data.status_code == 400
    assert resp_no_data.json()["error"] == "INVALID_CSV_FORMAT"

    resp_bad_prof = client.post(
        "/api/v1/traffic/upload?dataset_profile=nonexistent_profile",
        files={"file": ("x.csv", VALID_CSV_BYTES, "text/csv")},
    )
    assert resp_bad_prof.status_code == 400
    assert resp_bad_prof.json()["error"] == "INVALID_DATASET_PROFILE"
    assert len(list(raw_dir.iterdir())) == 1

def test_upload_max_size_defaults_to_500mb_and_remains_configurable() -> None:
    default_settings = Settings()
    assert default_settings.max_upload_size_mb == 500
    assert default_settings.max_upload_size_bytes == 500 * 1024 * 1024
    custom_settings = Settings(max_upload_size_mb=250)
    assert custom_settings.max_upload_size_bytes == 250 * 1024 * 1024
