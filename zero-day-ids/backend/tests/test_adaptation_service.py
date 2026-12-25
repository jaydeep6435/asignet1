
from __future__ import annotations

import errno
import hashlib
import json
import os
import stat
import sys
import threading
from collections.abc import Generator
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pyarrow.parquet as pq
import pytest
from pydantic import ValidationError
from sqlalchemy import create_engine
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings
from app.core.exceptions import AppException
from app.database.base import Base
from app.ml.baseline_artifacts import (
    ARTIFACTS_DIRNAME,
    BASELINE_MANIFEST_FILENAME,
)
from app.ml.baseline_pipeline import BaselineTrainingConfig, run_baseline_training
from app.ml.model_promoter import ACTIVE_MANIFEST_FILENAME
from app.ml.model_version_store import VERSION_MANIFEST_FILENAME, ModelVersionStore
from app.models.adaptation import AdaptationProposal, ModelLineageState
from app.models.traffic import PreprocessingRun, TrafficDataset
from app.schemas.models import (
    AdaptationApprovalRequest,
    AdaptationProposalCreateRequest,
    AdaptationRejectionRequest,
    DbFlowRef,
    LineageBootstrapRequest,
    LineageRecoverRequest,
    LineageRollbackRequest,
    RegressionGatesInput,
)
from app.services import adaptation_service as adapt_mod
from app.services.adaptation_service import (
    AdaptationService,
    encode_db_flow_identity,
    encode_offline_flow_identity,
    recover_interrupted_adaptations,
    verify_dataset_raw_source,
)
from app.services.graph_builder import build_dataset_graph
from app.services.model_lifecycle_service import ModelLifecycleManager
from app.services.preprocessing_service import canonicalize_dataset_to_parquet


def _write_canonical_rows_csv(
    path: Path,
    specs: list[tuple[str, int, int]],
) -> bytes:
    header = (
        "src_ip,dst_ip,src_port,dst_port,protocol,timestamp,"
        "flow_duration_sec,fwd_packets,bwd_packets,fwd_bytes,bwd_bytes,label\n"
    )
    rows: list[str] = [header]
    idx = 0
    for label, count, ts_offset in specs:
        for k in range(count):
            if label == "BENIGN":
                src, dst, dport = f"192.168.1.{(k % 3) + 1}", f"172.16.0.{(k % 3) + 1}", 80
                dur, fpkt, bpkt, fbyt, bbyt = 0.40 + k * 0.01, 4, 4, 400 + k * 5, 420 + k * 5
            elif label == "Web Attack - Brute Force":
                src, dst, dport = f"192.168.50.{(k % 3) + 1}", f"172.16.5.{(k % 3) + 1}", 443
                dur, fpkt, bpkt, fbyt, bbyt = 2.50 + k * 0.02, 14, 12, 3200 + k * 10, 2600 + k * 10
            elif label == "PortScan":
                src, dst, dport = f"10.20.0.{(k % 2) + 1}", "10.20.99.10", 22
                dur, fpkt, bpkt, fbyt, bbyt = 0.02, 20, 1, 1400, 60
            else:
                src, dst, dport = f"10.99.0.{(k % 2) + 1}", "10.99.88.10", 8080
                dur, fpkt, bpkt, fbyt, bbyt = 6.00 + k * 0.01, 60, 45, 9500, 8200
            rows.append(
                f"{src},{dst},{40000 + idx},{dport},TCP,{1_500_000_000 + ts_offset + k},"
                f"{dur:.4f},{fpkt},{bpkt},{fbyt},{bbyt},{label}\n"
            )
            idx += 1
    raw_bytes = "".join(rows).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw_bytes)
    return raw_bytes

def _register_and_preprocess_csv(
    *,
    db: Session,
    settings: Settings,
    filename: str,
    raw_bytes: bytes,
) -> TrafficDataset:
    raw_dir = Path(settings.raw_data_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    target = raw_dir / filename
    target.write_bytes(raw_bytes)
    file_hash = hashlib.sha256(raw_bytes).hexdigest()
    ds = TrafficDataset(
        filename=filename,
        stored_path=filename,
        file_hash=file_hash,
        file_type="csv",
        file_size_bytes=len(raw_bytes),
        status="uploaded",
    )
    db.add(ds)
    db.commit()
    db.refresh(ds)

    canonicalize_dataset_to_parquet(ds, settings, db)
    ds.status = "preprocessed"
    db.commit()
    build_dataset_graph(dataset_id=ds.id, settings=settings, db=db)
    db.refresh(ds)
    return ds

@dataclass
class StageBTestHarness:

    tmp_path: Path
    settings: Settings
    session_factory: sessionmaker[Session]
    lifecycle_manager: ModelLifecycleManager
    service: AdaptationService
    experiment_id: str
    train_bytes: bytes
    adapt_dataset_id: int
    adapt_bytes: bytes
    eval_benign_ids: list[int]
    eval_known_ids: list[int]
    portscan_support_ids: list[int]
    portscan_eval_ids: list[int]
    infiltration_ids: list[int]

_ALICE_TOK = "alice-secret-token-123456"
_BOB_TOK = "bob-secret-token-abcdef12"
_OP_CREDS_JSON = json.dumps({"alice": _ALICE_TOK, "bob": _BOB_TOK})

@pytest.fixture()
def stage_b_env(tmp_path: Path) -> Generator[StageBTestHarness, None, None]:
    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    experiments_dir = tmp_path / "experiments"
    checkpoints_dir = tmp_path / "checkpoints"
    versions_dir = tmp_path / "versions"
    for d in (raw_dir, processed_dir, experiments_dir, checkpoints_dir, versions_dir):
        d.mkdir(parents=True, exist_ok=True)

    train_bytes = _write_canonical_rows_csv(
        tmp_path / "baseline_train.csv",
        [
            ("BENIGN", 18, 0),
            ("Web Attack - Brute Force", 18, 120),
            ("PortScan", 12, 300),
        ],
    )
    run_baseline_training(
        BaselineTrainingConfig(
            csv_path=tmp_path / "baseline_train.csv",
            dataset_profile="canonical_csv",
            label_column="label",
            experiment_name="stage_b_base",
            experiment_id="exp_stageb_v1",
            normal_labels=("BENIGN",),
            withheld_classes=("PortScan",),
            zero_day_protocol="strict_unseen",
            max_window_flows=20_000,
            min_window_flows=10,
            target_min_window_flows=10,
            min_distinct_classes=2,
            required_classes=("BENIGN", "Web Attack - Brute Force"),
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

    db_path = tmp_path / "stage_b.db"
    engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
    session_factory = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)

    settings = Settings(
        environment="production",
        operator_credentials_json=_OP_CREDS_JSON,
        enforce_two_person_review=True,
        raw_data_dir=str(raw_dir),
        processed_data_dir=str(processed_dir),
        experiments_dir=str(experiments_dir),
        checkpoints_dir=str(checkpoints_dir),
        model_versions_dir=str(versions_dir),
        database_url=f"sqlite:///{db_path}",
    )

    adapt_bytes = _write_canonical_rows_csv(
        tmp_path / "stageb_source.csv",
        [
            ("BENIGN", 8, 600),
            ("Web Attack - Brute Force", 8, 720),
            ("PortScan", 12, 900),
            ("Infiltration", 8, 1080),
        ],
    )
    with session_factory() as db:
        adapt_ds = _register_and_preprocess_csv(
            db=db,
            settings=settings,
            filename="adapt_pool.csv",
            raw_bytes=adapt_bytes,
        )
        adapt_ds_id = int(adapt_ds.id)
        adapt_prep = (
            db.query(PreprocessingRun)
            .filter(PreprocessingRun.dataset_id == adapt_ds_id)
            .order_by(PreprocessingRun.id.desc())
            .first()
        )
        assert adapt_prep is not None and adapt_prep.artifact_dir is not None
        lbl_tbl = pq.read_table(processed_dir / adapt_prep.artifact_dir / "labels.parquet").to_pydict()
        lbl_col = next(c for c in lbl_tbl if c not in {"flow_id", "source_row_index"})
        by_cls: dict[str, list[int]] = {}
        for fid, lbl in zip(lbl_tbl["flow_id"], lbl_tbl[lbl_col], strict=True):
            by_cls.setdefault(str(lbl), []).append(int(fid))

    yield StageBTestHarness(
        tmp_path=tmp_path,
        settings=settings,
        session_factory=session_factory,
        lifecycle_manager=ModelLifecycleManager(),
        service=AdaptationService(),
        experiment_id="exp_stageb_v1",
        train_bytes=train_bytes,
        adapt_dataset_id=adapt_ds_id,
        adapt_bytes=adapt_bytes,
        eval_benign_ids=by_cls["BENIGN"],
        eval_known_ids=by_cls["Web Attack - Brute Force"],
        portscan_support_ids=by_cls["PortScan"][:6],
        portscan_eval_ids=by_cls["PortScan"][6:],
        infiltration_ids=by_cls["Infiltration"],
    )

@pytest.mark.parametrize(
    "raw_json",
    [
        "{not-json",
        '["list_not_object"]',
        '{"alice": "1234567890abcdef", "alice": "fedcba0987654321"}',
        '{"Alice": "1234567890abcdef", "alice": "fedcba0987654321"}',
        '{"alice@corp.com": "1234567890abcdef"}',
        '{"alice": "too_short"}',
        '{"alice": "has space 1234567890"}',
        '{"alice": "has\nnewline1234567890"}',
        '{"alice": ["dup-token-1234567890", "dup-token-1234567890"]}',
        '{"alice": []}',
    ],
)
def test_operator_credentials_rejects_malformed_configs(raw_json: str) -> None:
    with pytest.raises(ValidationError):
        Settings(operator_credentials_json=raw_json)

def test_operator_auth_rotation_production_fail_closed_and_two_person(
    stage_b_env: StageBTestHarness,
) -> None:
    h = stage_b_env
    single_op = h.settings.model_copy(
        update={
            "environment": "production",
            "operator_credentials_json": json.dumps({"alice": _ALICE_TOK}),
        }
    )
    with h.session_factory() as db:
        with pytest.raises(AppException) as err_503:
            h.service.initialize_lineage(
                db=db,
                request=LineageBootstrapRequest(lineage_id="lin_cfg_fail", experiment_id=h.experiment_id),
                operator_id="alice",
                operator_token=_ALICE_TOK,
                settings=single_op,
                lifecycle_manager=h.lifecycle_manager,
            )
        assert err_503.value.status_code == 503
        assert err_503.value.error_code == "OPERATOR_AUTH_NOT_CONFIGURED"

        rotated = h.settings.model_copy(
            update={
                "operator_credentials_json": json.dumps(
                    {"alice": [_ALICE_TOK, "alice-next-token-999999"], "bob": _BOB_TOK}
                )
            }
        )
        with pytest.raises(AppException) as err_401:
            h.service.initialize_lineage(
                db=db,
                request=LineageBootstrapRequest(lineage_id="lin_bad_tok", experiment_id=h.experiment_id),
                operator_id="alice",
                operator_token="wrong-secret-candidate-000",
                settings=rotated,
                lifecycle_manager=h.lifecycle_manager,
            )
        assert err_401.value.status_code == 401
        assert err_401.value.error_code == "UNAUTHORIZED_OPERATOR"
        assert _ALICE_TOK not in err_401.value.message

        h.service.initialize_lineage(
            db=db,
            request=LineageBootstrapRequest(lineage_id="lin_rot", experiment_id=h.experiment_id),
            operator_id="alice",
            operator_token="alice-next-token-999999",
            settings=rotated,
            lifecycle_manager=h.lifecycle_manager,
        )

        prop = h.service.propose_adaptation(
            db=db,
            request=AdaptationProposalCreateRequest(
                lineage_id="lin_rot",
                new_class_name="PortScan",
                support_dataset_id=h.adapt_dataset_id,
                support_flow_ids=h.portscan_support_ids,
                evaluation_dataset_id=h.adapt_dataset_id,
                evaluation_flow_ids=h.eval_benign_ids + h.eval_known_ids + h.portscan_eval_ids,
                reason="Propose PortScan via rotated token",
            ),
            operator_id="alice",
            operator_token=_ALICE_TOK,
            settings=rotated,
            lifecycle_manager=h.lifecycle_manager,
        )

        with pytest.raises(AppException) as self_app:
            h.service.approve_adaptation(
                db=db,
                proposal_uuid=prop.proposal_uuid,
                request=AdaptationApprovalRequest(reason="Self-approval must fail"),
                operator_id="alice",
                operator_token="alice-next-token-999999",
                settings=rotated,
                lifecycle_manager=h.lifecycle_manager,
            )
        assert self_app.value.status_code == 409
        assert self_app.value.error_code == "SAME_ACTOR_APPROVAL_FORBIDDEN"

def test_raw_source_verification_tamper_missing_path_escape_and_windows_locks(
    stage_b_env: StageBTestHarness,
) -> None:
    h = stage_b_env
    with h.session_factory() as db:
        ds = db.get(TrafficDataset, h.adapt_dataset_id)
        assert ds is not None

        bad_root = h.settings.model_copy(
            update={"raw_data_dir": str(Path(h.settings.raw_data_dir) / ".." / "raw")}
        )
        with pytest.raises(AppException) as trav_exc:
            verify_dataset_raw_source(dataset=ds, settings=bad_root)
        assert trav_exc.value.error_code == "INVALID_STORAGE_PATH"

        bad_child = TrafficDataset(
            id=999,
            filename="sub.csv",
            stored_path="nested/sub.csv",
            file_hash=ds.file_hash,
            file_type="csv",
            file_size_bytes=ds.file_size_bytes,
            status="uploaded",
        )
        with pytest.raises(AppException) as child_exc:
            verify_dataset_raw_source(dataset=bad_child, settings=h.settings)
        assert child_exc.value.error_code == "INVALID_STORAGE_PATH"

        orig_hash_stream = adapt_mod._hash_stream
        raw_path = Path(h.settings.raw_data_dir) / ds.stored_path

        def _hooked_hash_stream(fh: object) -> tuple[str, int]:
            if sys.platform == "win32":
                renamed_root = Path(h.settings.raw_data_dir).with_name("raw_renamed_attempt")
                with pytest.raises(PermissionError):
                    os.rename(h.settings.raw_data_dir, renamed_root)
                with pytest.raises(PermissionError):
                    open(raw_path, "r+b").close()
            return orig_hash_stream(fh)

        with patch.object(adapt_mod, "_hash_stream", side_effect=_hooked_hash_stream):
            verified = verify_dataset_raw_source(dataset=ds, settings=h.settings)
        assert verified.source_sha256 == ds.file_hash

        saved_bytes = raw_path.read_bytes()
        try:
            raw_path.write_bytes(saved_bytes[:-5] + b"XXXXX")
            with pytest.raises(AppException) as mod_exc:
                verify_dataset_raw_source(dataset=ds, settings=h.settings)
            assert mod_exc.value.error_code == "SOURCE_HASH_MISMATCH"
        finally:
            raw_path.write_bytes(saved_bytes)

        orig_hash = ds.file_hash
        try:
            ds.file_hash = "0" * 64
            with pytest.raises(AppException) as db_exc:
                verify_dataset_raw_source(dataset=ds, settings=h.settings)
            assert db_exc.value.error_code == "SOURCE_HASH_MISMATCH"
        finally:
            ds.file_hash = orig_hash

        missing_ds = TrafficDataset(
            id=888,
            filename="gone.csv",
            stored_path="gone.csv",
            file_hash="a" * 64,
            file_type="csv",
            file_size_bytes=10,
            status="uploaded",
        )
        with pytest.raises(AppException) as miss_exc:
            verify_dataset_raw_source(dataset=missing_ds, settings=h.settings)
        assert miss_exc.value.error_code == "SOURCE_PROVENANCE_UNAVAILABLE"

def test_raw_source_posix_dir_fd_fifo_ctime_and_ancestor_walk(tmp_path: Path) -> None:
    payload = b"col1,col2\n1,2\n"
    expected_sha = hashlib.sha256(payload).hexdigest()
    ds = TrafficDataset(
        id=1,
        filename="p.csv",
        stored_path="p.csv",
        file_hash=expected_sha,
        file_type="csv",
        file_size_bytes=len(payload),
        status="uploaded",
    )
    posix_settings = Settings(raw_data_dir="/var/aegis/raw")

    class _FakeStream:
        def __init__(self, data: bytes, fileno_val: int, on_read: callable | None = None) -> None:
            self._data = data
            self._pos = 0
            self._fd = fileno_val
            self._on_read = on_read

        def fileno(self) -> int:
            return self._fd

        def read(self, n: int = -1) -> bytes:
            if self._pos == 0 and self._on_read is not None:
                self._on_read()
            if self._pos >= len(self._data):
                return b""
            chunk = self._data[self._pos : self._pos + (len(self._data) if n < 0 else n)]
            self._pos += len(chunk)
            return chunk

        def close(self) -> None:
            pass

    def _run_posix_case(
        *,
        file_mode: int,
        ctime_after: int,
        second_walk_ino: int,
        walk_symlink_fail: bool = False,
    ) -> None:
        walk_calls = 0
        opened_calls: list[tuple[str, int, int | None]] = []
        ctime_state = [100]
        read_called = False

        def fake_open(path: str, flags: int, dir_fd: int | None = None) -> int:
            nonlocal walk_calls
            opened_calls.append((path, flags, dir_fd))
            if path == "/":
                walk_calls += 1
                return 100 + walk_calls * 10
            if dir_fd is not None and path == "p.csv":
                return 200
            if walk_calls == 2 and walk_symlink_fail and path == "aegis":
                raise OSError(errno.ELOOP, "Too many levels of symbolic links")
            return dir_fd + 1

        def fake_fstat(fd: int) -> SimpleNamespace:
            if fd == 200:
                return SimpleNamespace(
                    st_mode=file_mode,
                    st_dev=1,
                    st_ino=55,
                    st_size=len(payload),
                    st_mtime_ns=500,
                    st_ctime_ns=ctime_state[0],
                )
            if fd >= 120:
                return SimpleNamespace(st_mode=stat.S_IFDIR | 0o755, st_dev=1, st_ino=second_walk_ino)
            return SimpleNamespace(st_mode=stat.S_IFDIR | 0o755, st_dev=1, st_ino=999)

        def fake_stat(path: str, dir_fd: int | None = None, follow_symlinks: bool = True) -> SimpleNamespace:
            assert dir_fd == 113
            assert follow_symlinks is False
            return SimpleNamespace(st_mode=file_mode, st_dev=1, st_ino=55)

        def _on_first_read() -> None:
            nonlocal read_called
            read_called = True
            ctime_state[0] = ctime_after

        def fake_fdopen(fd: int, mode: str, closefd: bool = True) -> _FakeStream:
            assert fd == 200 and mode == "rb" and closefd is True
            return _FakeStream(payload, fd, on_read=_on_first_read)

        with (
            patch.object(adapt_mod.sys, "platform", "linux"),
            patch.object(adapt_mod.os.path, "isabs", return_value=True),
            patch.object(adapt_mod.os.path, "abspath", return_value="/var/aegis/raw"),
            patch.object(adapt_mod.os, "open", side_effect=fake_open),
            patch.object(adapt_mod.os, "fstat", side_effect=fake_fstat),
            patch.object(adapt_mod.os, "stat", side_effect=fake_stat),
            patch.object(adapt_mod.os, "fdopen", side_effect=fake_fdopen),
            patch.object(adapt_mod.os, "close"),
        ):
            verify_dataset_raw_source(dataset=ds, settings=posix_settings)
            assert any(p == "p.csv" and dfd == 113 for p, _, dfd in opened_calls)
            assert read_called

    _run_posix_case(file_mode=stat.S_IFREG | 0o644, ctime_after=100, second_walk_ino=999)

    with pytest.raises(AppException) as fifo_exc:
        _run_posix_case(file_mode=stat.S_IFIFO | 0o600, ctime_after=100, second_walk_ino=999)
    assert fifo_exc.value.error_code == "SOURCE_PROVENANCE_UNAVAILABLE"

    with pytest.raises(AppException) as ctime_exc:
        _run_posix_case(file_mode=stat.S_IFREG | 0o644, ctime_after=200, second_walk_ino=999)
    assert ctime_exc.value.error_code == "SOURCE_CONCURRENT_MODIFICATION"

    with pytest.raises(AppException) as sym_exc:
        _run_posix_case(
            file_mode=stat.S_IFREG | 0o644,
            ctime_after=100,
            second_walk_ino=999,
            walk_symlink_fail=True,
        )
    assert sym_exc.value.error_code == "SOURCE_CONCURRENT_MODIFICATION"

def test_63_bit_encoding_overflow_fails_closed() -> None:
    assert encode_db_flow_identity(1, 1, 0) != encode_db_flow_identity(2, 1, 0)
    assert encode_db_flow_identity(1, 1, 5) != encode_offline_flow_identity(5)

    for fn_call in (
        lambda: encode_db_flow_identity(0, 1, 0),
        lambda: encode_db_flow_identity(1 << 20, 1, 0),
        lambda: encode_db_flow_identity(1, 1 << 20, 0),
        lambda: encode_db_flow_identity(1, 1, 1 << 22),
        lambda: encode_offline_flow_identity(-1),
        lambda: encode_offline_flow_identity(1 << 62),
    ):
        with pytest.raises(AppException) as ov:
            fn_call()
        assert ov.value.error_code == "FLOW_IDENTITY_ENCODING_OVERFLOW"

def test_legacy_manifest_missing_support_ids_and_db_baseline_mismatch(
    stage_b_env: StageBTestHarness,
) -> None:
    h = stage_b_env
    with h.session_factory() as db:
        with pytest.raises(AppException) as uninit:
            h.service.propose_adaptation(
                db=db,
                request=AdaptationProposalCreateRequest(
                    lineage_id="lin_missing",
                    new_class_name="PortScan",
                    support_dataset_id=h.adapt_dataset_id,
                    support_flow_ids=h.portscan_support_ids,
                    evaluation_dataset_id=h.adapt_dataset_id,
                    evaluation_flow_ids=h.eval_benign_ids + h.eval_known_ids + h.portscan_eval_ids,
                    reason="Should require v0001 first",
                ),
                operator_id="alice",
                operator_token=_ALICE_TOK,
                settings=h.settings,
                lifecycle_manager=h.lifecycle_manager,
            )
        assert uninit.value.error_code == "LINEAGE_NOT_INITIALIZED"

        with pytest.raises(AppException) as base_err:
            h.service.initialize_lineage(
                db=db,
                request=LineageBootstrapRequest(
                    lineage_id="lin_bad_db_base",
                    experiment_id=h.experiment_id,
                    baseline_dataset_id=h.adapt_dataset_id,
                ),
                operator_id="alice",
                operator_token=_ALICE_TOK,
                settings=h.settings,
                lifecycle_manager=h.lifecycle_manager,
            )
        assert base_err.value.error_code == "BASELINE_SOURCE_VERIFICATION_FAILED"

        first = h.service.initialize_lineage(
            db=db,
            request=LineageBootstrapRequest(lineage_id="lin_idem", experiment_id=h.experiment_id),
            operator_id="alice",
            operator_token=_ALICE_TOK,
            settings=h.settings,
            lifecycle_manager=h.lifecycle_manager,
        )
        replay = h.service.initialize_lineage(
            db=db,
            request=LineageBootstrapRequest(lineage_id="lin_idem", experiment_id=h.experiment_id),
            operator_id="alice",
            operator_token=_ALICE_TOK,
            settings=h.settings,
            lifecycle_manager=h.lifecycle_manager,
        )
        assert first.active_version_id == "v0001"
        assert replay.active_version_id == "v0001"
        assert replay.historical_support_ledger_sha256 == first.historical_support_ledger_sha256

        manifest_path = (
            Path(h.settings.experiments_dir)
            / h.experiment_id
            / ARTIFACTS_DIRNAME
            / BASELINE_MANIFEST_FILENAME
        )
        saved_manifest = manifest_path.read_text(encoding="utf-8")
        try:
            legacy_obj = json.loads(saved_manifest)
            legacy_obj["split_provenance"].pop("support_flow_ids", None)
            manifest_path.write_text(json.dumps(legacy_obj, indent=2), encoding="utf-8")
            with pytest.raises(AppException) as leg_exc:
                h.service.initialize_lineage(
                    db=db,
                    request=LineageBootstrapRequest(lineage_id="lin_legacy", experiment_id=h.experiment_id),
                    operator_id="alice",
                    operator_token=_ALICE_TOK,
                    settings=h.settings,
                    lifecycle_manager=h.lifecycle_manager,
                )
            assert leg_exc.value.error_code == "BASELINE_SUPPORT_PROVENANCE_UNAVAILABLE"
        finally:
            manifest_path.write_text(saved_manifest, encoding="utf-8")

def test_historical_overlap_reserved_flows_and_reupload_protection(
    stage_b_env: StageBTestHarness,
) -> None:
    h = stage_b_env
    with h.session_factory() as db:
        base_ds = _register_and_preprocess_csv(
            db=db,
            settings=h.settings,
            filename="db_registered_base.csv",
            raw_bytes=h.train_bytes,
        )
        lin_offline = h.service.initialize_lineage(
            db=db,
            request=LineageBootstrapRequest(
                lineage_id="lin_offline_hist",
                experiment_id=h.experiment_id,
            ),
            operator_id="alice",
            operator_token=_ALICE_TOK,
            settings=h.settings,
            lifecycle_manager=h.lifecycle_manager,
        )
        lin_db = h.service.initialize_lineage(
            db=db,
            request=LineageBootstrapRequest(
                lineage_id="lin_db_hist",
                experiment_id=h.experiment_id,
                baseline_dataset_id=base_ds.id,
            ),
            operator_id="alice",
            operator_token=_ALICE_TOK,
            settings=h.settings,
            lifecycle_manager=h.lifecycle_manager,
        )
        manifest_path = (
            Path(h.settings.experiments_dir)
            / h.experiment_id
            / ARTIFACTS_DIRNAME
            / BASELINE_MANIFEST_FILENAME
        )
        base_support_fids = json.loads(manifest_path.read_text(encoding="utf-8"))["split_provenance"]["support_flow_ids"]

        with pytest.raises(AppException) as off_err:
            h.service.propose_adaptation(
                db=db,
                request=AdaptationProposalCreateRequest(
                    lineage_id=lin_offline.lineage_id,
                    new_class_name="PortScan",
                    support_dataset_id=base_ds.id,
                    support_flow_ids=list(base_support_fids[:5]),
                    evaluation_dataset_id=h.adapt_dataset_id,
                    evaluation_flow_ids=h.eval_benign_ids + h.eval_known_ids + h.portscan_eval_ids,
                    reason="Offline vs DB upload same CSV content-origin test",
                ),
                operator_id="alice",
                operator_token=_ALICE_TOK,
                settings=h.settings,
                lifecycle_manager=h.lifecycle_manager,
            )
        assert off_err.value.error_code == "HISTORICAL_SUPPORT_OVERLAP"

        canonicalize_dataset_to_parquet(base_ds, h.settings, db)
        base_ds.status = "preprocessed"
        db.commit()
        build_dataset_graph(dataset_id=base_ds.id, settings=h.settings, db=db)

        with pytest.raises(AppException) as reupload_err:
            h.service.propose_adaptation(
                db=db,
                request=AdaptationProposalCreateRequest(
                    lineage_id=lin_db.lineage_id,
                    new_class_name="PortScan",
                    support_dataset_id=base_ds.id,
                    support_flow_ids=list(base_support_fids[:5]),
                    evaluation_dataset_id=h.adapt_dataset_id,
                    evaluation_flow_ids=h.eval_benign_ids + h.eval_known_ids + h.portscan_eval_ids,
                    reason="New PreprocessingRun on DB baseline raw source attack test",
                ),
                operator_id="alice",
                operator_token=_ALICE_TOK,
                settings=h.settings,
                lifecycle_manager=h.lifecycle_manager,
            )
        assert reupload_err.value.error_code == "HISTORICAL_SUPPORT_OVERLAP"

        with pytest.raises(AppException) as s_e_err:
            h.service.propose_adaptation(
                db=db,
                request=AdaptationProposalCreateRequest(
                    lineage_id=lin_db.lineage_id,
                    new_class_name="PortScan",
                    support_dataset_id=h.adapt_dataset_id,
                    support_flow_ids=h.portscan_support_ids,
                    evaluation_dataset_id=h.adapt_dataset_id,
                    evaluation_flow_ids=h.portscan_support_ids[:1] + h.eval_benign_ids,
                    reason="Overlap S and E",
                ),
                operator_id="alice",
                operator_token=_ALICE_TOK,
                settings=h.settings,
                lifecycle_manager=h.lifecycle_manager,
            )
        assert s_e_err.value.error_code == "SUPPORT_EVALUATION_OVERLAP"

        with pytest.raises(AppException) as s_r_err:
            h.service.propose_adaptation(
                db=db,
                request=AdaptationProposalCreateRequest(
                    lineage_id=lin_db.lineage_id,
                    new_class_name="PortScan",
                    support_dataset_id=h.adapt_dataset_id,
                    support_flow_ids=h.portscan_support_ids,
                    evaluation_dataset_id=h.adapt_dataset_id,
                    evaluation_flow_ids=h.eval_benign_ids + h.eval_known_ids + h.portscan_eval_ids,
                    reserved_query_flows=[DbFlowRef(dataset_id=h.adapt_dataset_id, flow_id=h.portscan_support_ids[0])],
                    reason="Overlap S and R",
                ),
                operator_id="alice",
                operator_token=_ALICE_TOK,
                settings=h.settings,
                lifecycle_manager=h.lifecycle_manager,
            )
        assert s_r_err.value.error_code == "SUPPORT_RESERVED_OVERLAP"

        with pytest.raises(AppException) as e_r_err:
            h.service.propose_adaptation(
                db=db,
                request=AdaptationProposalCreateRequest(
                    lineage_id=lin_db.lineage_id,
                    new_class_name="PortScan",
                    support_dataset_id=h.adapt_dataset_id,
                    support_flow_ids=h.portscan_support_ids,
                    evaluation_dataset_id=h.adapt_dataset_id,
                    evaluation_flow_ids=h.eval_benign_ids + h.eval_known_ids + h.portscan_eval_ids,
                    reserved_query_flows=[DbFlowRef(dataset_id=h.adapt_dataset_id, flow_id=h.eval_benign_ids[0])],
                    reason="Overlap E and R",
                ),
                operator_id="alice",
                operator_token=_ALICE_TOK,
                settings=h.settings,
                lifecycle_manager=h.lifecycle_manager,
            )
        assert e_r_err.value.error_code == "EVALUATION_RESERVED_OVERLAP"

        with pytest.raises(AppException) as missing_r_err:
            h.service.propose_adaptation(
                db=db,
                request=AdaptationProposalCreateRequest(
                    lineage_id=lin_db.lineage_id,
                    new_class_name="PortScan",
                    support_dataset_id=h.adapt_dataset_id,
                    support_flow_ids=h.portscan_support_ids,
                    evaluation_dataset_id=h.adapt_dataset_id,
                    evaluation_flow_ids=h.eval_benign_ids + h.eval_known_ids + h.portscan_eval_ids,
                    reserved_query_flows=[DbFlowRef(dataset_id=h.adapt_dataset_id, flow_id=9999)],
                    reason="Missing reserved flow",
                ),
                operator_id="alice",
                operator_token=_ALICE_TOK,
                settings=h.settings,
                lifecycle_manager=h.lifecycle_manager,
            )
        assert missing_r_err.value.error_code == "RESERVED_FLOW_NOT_FOUND"

        prop = h.service.propose_adaptation(
            db=db,
            request=AdaptationProposalCreateRequest(
                lineage_id=lin_db.lineage_id,
                new_class_name="PortScan",
                support_dataset_id=h.adapt_dataset_id,
                support_flow_ids=h.portscan_support_ids,
                evaluation_dataset_id=h.adapt_dataset_id,
                evaluation_flow_ids=h.eval_benign_ids + h.eval_known_ids + h.portscan_eval_ids,
                reserved_query_flows=[DbFlowRef(dataset_id=h.adapt_dataset_id, flow_id=h.infiltration_ids[0])],
                reason="Clean PortScan adaptation",
            ),
            operator_id="alice",
            operator_token=_ALICE_TOK,
            settings=h.settings,
            lifecycle_manager=h.lifecycle_manager,
        )
        promoted = h.service.approve_adaptation(
            db=db,
            proposal_uuid=prop.proposal_uuid,
            request=AdaptationApprovalRequest(reason="Approve clean PortScan"),
            operator_id="bob",
            operator_token=_BOB_TOK,
            settings=h.settings,
            lifecycle_manager=h.lifecycle_manager,
        )
        assert promoted.promoted_version_id == "v0002"

        adapt_ds_obj = db.get(TrafficDataset, h.adapt_dataset_id)
        assert adapt_ds_obj is not None
        canonicalize_dataset_to_parquet(adapt_ds_obj, h.settings, db)
        adapt_ds_obj.status = "preprocessed"
        db.commit()
        build_dataset_graph(dataset_id=adapt_ds_obj.id, settings=h.settings, db=db)

        with pytest.raises(AppException) as sb_reupload_err:
            h.service.propose_adaptation(
                db=db,
                request=AdaptationProposalCreateRequest(
                    lineage_id=lin_db.lineage_id,
                    new_class_name="Infiltration",
                    support_dataset_id=adapt_ds_obj.id,
                    support_flow_ids=h.infiltration_ids[:5],
                    evaluation_dataset_id=adapt_ds_obj.id,
                    evaluation_flow_ids=h.eval_benign_ids + h.portscan_support_ids[:2] + h.infiltration_ids[5:],
                    reason="Reuse Stage B support across new PreprocessingRun of same CSV",
                ),
                operator_id="alice",
                operator_token=_ALICE_TOK,
                settings=h.settings,
                lifecycle_manager=h.lifecycle_manager,
            )
        assert sb_reupload_err.value.error_code == "HISTORICAL_SUPPORT_OVERLAP"

        row = db.query(ModelLineageState).filter(ModelLineageState.lineage_id == lin_db.lineage_id).first()
        assert row is not None
        orig_sha = row.historical_support_ledger_sha256
        try:
            row.historical_support_ledger_sha256 = "f" * 64
            db.commit()
            with pytest.raises(AppException) as led_err:
                h.service.propose_adaptation(
                    db=db,
                    request=AdaptationProposalCreateRequest(
                        lineage_id=lin_db.lineage_id,
                        new_class_name="Infiltration",
                        support_dataset_id=adapt_ds_obj.id,
                        support_flow_ids=h.infiltration_ids[:5],
                        evaluation_dataset_id=adapt_ds_obj.id,
                        evaluation_flow_ids=h.eval_benign_ids + h.infiltration_ids[5:],
                        reason="Tampered ledger test",
                    ),
                    operator_id="alice",
                    operator_token=_ALICE_TOK,
                    settings=h.settings,
                    lifecycle_manager=h.lifecycle_manager,
                )
            assert led_err.value.error_code == "HISTORICAL_SUPPORT_PROVENANCE_UNAVAILABLE"
        finally:
            row.historical_support_ledger_sha256 = orig_sha
            db.commit()

def test_label_isolation_fingerprint_staleness_gates_and_class_conflict(
    stage_b_env: StageBTestHarness,
) -> None:
    h = stage_b_env
    with h.session_factory() as db:
        sup_only_bytes = _write_canonical_rows_csv(
            h.tmp_path / "sup_nolabel.csv",
            [("PortScan", 6, 1200)],
        )
        sup_only_ds = _register_and_preprocess_csv(
            db=db,
            settings=h.settings,
            filename="sup_nolabel.csv",
            raw_bytes=sup_only_bytes,
        )
        sup_prep = (
            db.query(PreprocessingRun)
            .filter(PreprocessingRun.dataset_id == sup_only_ds.id)
            .order_by(PreprocessingRun.id.desc())
            .first()
        )
        assert sup_prep is not None and sup_prep.artifact_dir is not None
        sup_labels = Path(h.settings.processed_data_dir) / sup_prep.artifact_dir / "labels.parquet"
        sup_fids = pq.read_table(sup_labels).to_pydict()["flow_id"][:5]
        if sup_labels.exists():
            sup_labels.unlink()

        lin = h.service.initialize_lineage(
            db=db,
            request=LineageBootstrapRequest(lineage_id="lin_stale", experiment_id=h.experiment_id),
            operator_id="alice",
            operator_token=_ALICE_TOK,
            settings=h.settings,
            lifecycle_manager=h.lifecycle_manager,
        )

        failing_prop = h.service.propose_adaptation(
            db=db,
            request=AdaptationProposalCreateRequest(
                lineage_id=lin.lineage_id,
                new_class_name="PortScan",
                support_dataset_id=sup_only_ds.id,
                support_flow_ids=sup_fids,
                evaluation_dataset_id=h.adapt_dataset_id,
                evaluation_flow_ids=h.eval_benign_ids + h.eval_known_ids,
                reason="Missing new class eval flows fails gate",
                regression_gates=RegressionGatesInput(min_new_class_recall=0.50),
            ),
            operator_id="alice",
            operator_token=_ALICE_TOK,
            settings=h.settings,
            lifecycle_manager=h.lifecycle_manager,
        )
        assert failing_prop.regression_passed is False
        with pytest.raises(AppException) as gate_exc:
            h.service.approve_adaptation(
                db=db,
                proposal_uuid=failing_prop.proposal_uuid,
                request=AdaptationApprovalRequest(reason="Try force promoting failed gate"),
                operator_id="bob",
                operator_token=_BOB_TOK,
                settings=h.settings,
                lifecycle_manager=h.lifecycle_manager,
            )
        assert gate_exc.value.error_code == "REGRESSION_GATE_FAILED"

        prop1 = h.service.propose_adaptation(
            db=db,
            request=AdaptationProposalCreateRequest(
                lineage_id=lin.lineage_id,
                new_class_name="PortScan",
                support_dataset_id=sup_only_ds.id,
                support_flow_ids=sup_fids,
                evaluation_dataset_id=h.adapt_dataset_id,
                evaluation_flow_ids=h.eval_benign_ids + h.eval_known_ids + h.portscan_eval_ids,
                reason="First v0001 proposal",
            ),
            operator_id="alice",
            operator_token=_ALICE_TOK,
            settings=h.settings,
            lifecycle_manager=h.lifecycle_manager,
        )
        prop2 = h.service.propose_adaptation(
            db=db,
            request=AdaptationProposalCreateRequest(
                lineage_id=lin.lineage_id,
                new_class_name="Infiltration",
                support_dataset_id=h.adapt_dataset_id,
                support_flow_ids=h.infiltration_ids[:5],
                evaluation_dataset_id=h.adapt_dataset_id,
                evaluation_flow_ids=h.eval_benign_ids + h.eval_known_ids + h.infiltration_ids[5:],
                reason="Second v0001 proposal",
            ),
            operator_id="alice",
            operator_token=_ALICE_TOK,
            settings=h.settings,
            lifecycle_manager=h.lifecycle_manager,
        )
        assert len(prop1.parent_model_fingerprint_sha256) == 64
        fp_dump = prop1.parent_model_fingerprint.model_dump()
        assert len(fp_dump) == 11
        assert all(isinstance(v, str) and len(v) > 0 for v in fp_dump.values())

        approved1 = h.service.approve_adaptation(
            db=db,
            proposal_uuid=prop1.proposal_uuid,
            request=AdaptationApprovalRequest(reason="Approve v0002"),
            operator_id="bob",
            operator_token=_BOB_TOK,
            settings=h.settings,
            lifecycle_manager=h.lifecycle_manager,
        )
        assert approved1.promoted_version_id == "v0002"

        with pytest.raises(AppException) as stale_exc:
            h.service.approve_adaptation(
                db=db,
                proposal_uuid=prop2.proposal_uuid,
                request=AdaptationApprovalRequest(reason="Approve stale v0001 proposal"),
                operator_id="bob",
                operator_token=_BOB_TOK,
                settings=h.settings,
                lifecycle_manager=h.lifecycle_manager,
            )
        assert stale_exc.value.error_code == "STALE_ADAPTATION_PROPOSAL"

        with pytest.raises(AppException) as cls_conf:
            h.service.propose_adaptation(
                db=db,
                request=AdaptationProposalCreateRequest(
                    lineage_id=lin.lineage_id,
                    new_class_name=" portscan ",
                    support_dataset_id=h.adapt_dataset_id,
                    support_flow_ids=h.portscan_support_ids,
                    evaluation_dataset_id=h.adapt_dataset_id,
                    evaluation_flow_ids=h.eval_benign_ids + h.eval_known_ids + h.portscan_eval_ids,
                    reason="Duplicate normalized class name",
                ),
                operator_id="alice",
                operator_token=_ALICE_TOK,
                settings=h.settings,
                lifecycle_manager=h.lifecycle_manager,
            )
        assert cls_conf.value.error_code == "CLASS_NAME_CONFLICT"

def test_crash_recovery_all_promotion_and_rollback_boundaries_and_lock(
    stage_b_env: StageBTestHarness,
) -> None:
    h = stage_b_env
    store = ModelVersionStore(Path(h.settings.model_versions_dir).resolve())

    with h.session_factory() as db:
        lin = h.service.initialize_lineage(
            db=db,
            request=LineageBootstrapRequest(lineage_id="lin_crash", experiment_id=h.experiment_id),
            operator_id="alice",
            operator_token=_ALICE_TOK,
            settings=h.settings,
            lifecycle_manager=h.lifecycle_manager,
        )
        prop_p1 = h.service.propose_adaptation(
            db=db,
            request=AdaptationProposalCreateRequest(
                lineage_id=lin.lineage_id,
                new_class_name="PortScan",
                support_dataset_id=h.adapt_dataset_id,
                support_flow_ids=h.portscan_support_ids,
                evaluation_dataset_id=h.adapt_dataset_id,
                evaluation_flow_ids=h.eval_benign_ids + h.eval_known_ids + h.portscan_eval_ids,
                reason="Crash matrix test",
            ),
            operator_id="alice",
            operator_token=_ALICE_TOK,
            settings=h.settings,
            lifecycle_manager=h.lifecycle_manager,
        )

        entered = threading.Event()
        release = threading.Event()

        def _hold_lock() -> None:
            with h.lifecycle_manager.lineage_operation_guard("lin_crash"):
                entered.set()
                release.wait(timeout=5.0)

        t = threading.Thread(target=_hold_lock)
        t.start()
        try:
            assert entered.wait(timeout=2.0)
            with pytest.raises(AppException) as lock_exc:
                h.service.reject_adaptation(
                    db=db,
                    proposal_uuid=prop_p1.proposal_uuid,
                    request=AdaptationRejectionRequest(reason="Blocked by concurrent op"),
                    operator_id="bob",
                    operator_token=_BOB_TOK,
                    settings=h.settings,
                    lifecycle_manager=h.lifecycle_manager,
                )
            assert lock_exc.value.status_code == 409
            assert lock_exc.value.error_code == "LINEAGE_OPERATION_IN_PROGRESS"
        finally:
            release.set()
            t.join(timeout=5.0)

        lin_row = db.query(ModelLineageState).filter(ModelLineageState.lineage_id == "lin_crash").first()
        prop_row = (
            db.query(AdaptationProposal)
            .filter(AdaptationProposal.proposal_uuid == prop_p1.proposal_uuid)
            .first()
        )
        assert lin_row is not None and prop_row is not None
        lin_row.status = "promoting"
        lin_row.pending_target_version_id = "v0002"
        prop_row.status = "promoting"
        prop_row.candidate_version_id = "v0002"
        db.commit()

        assert recover_interrupted_adaptations(db=db, settings=h.settings) >= 1
        db.refresh(lin_row)
        db.refresh(prop_row)
        assert lin_row.status == "active"
        assert lin_row.active_version_id == "v0001"
        assert prop_row.status == "promotion_failed"
        assert prop_row.error_code == "INTERRUPTED_BEFORE_PROMOTION"

        prop_real = h.service.propose_adaptation(
            db=db,
            request=AdaptationProposalCreateRequest(
                lineage_id="lin_crash",
                new_class_name="PortScan",
                support_dataset_id=h.adapt_dataset_id,
                support_flow_ids=h.portscan_support_ids,
                evaluation_dataset_id=h.adapt_dataset_id,
                evaluation_flow_ids=h.eval_benign_ids + h.eval_known_ids + h.portscan_eval_ids,
                reason="Promote real v0002",
            ),
            operator_id="alice",
            operator_token=_ALICE_TOK,
            settings=h.settings,
            lifecycle_manager=h.lifecycle_manager,
        )
        promoted = h.service.approve_adaptation(
            db=db,
            proposal_uuid=prop_real.proposal_uuid,
            request=AdaptationApprovalRequest(reason="Approve v0002"),
            operator_id="bob",
            operator_token=_BOB_TOK,
            settings=h.settings,
            lifecycle_manager=h.lifecycle_manager,
        )
        assert promoted.promoted_version_id == "v0002"
        orig_ledger_sha = h.service.get_lineage(
            db=db, lineage_id="lin_crash", settings=h.settings
        ).historical_support_ledger_sha256

        db.refresh(lin_row)
        db.refresh(prop_row)
        prop_p4 = (
            db.query(AdaptationProposal)
            .filter(AdaptationProposal.proposal_uuid == prop_real.proposal_uuid)
            .first()
        )
        assert prop_p4 is not None
        lin_row.status = "promoting"
        lin_row.active_version_id = "v0001"
        lin_row.pending_target_version_id = "v0002"
        prop_p4.status = "promoting"
        prop_p4.promoted_version_id = None
        db.commit()

        assert recover_interrupted_adaptations(db=db, settings=h.settings) >= 1
        db.refresh(lin_row)
        db.refresh(prop_p4)
        assert lin_row.status == "active"
        assert lin_row.active_version_id == "v0002"
        assert prop_p4.status == "promoted"
        assert prop_p4.promoted_version_id == "v0002"

        lin_row.status = "rolling_back"
        lin_row.pending_target_version_id = "v0001"
        lin_row.pending_operation_id = "rb_incomplete"
        db.commit()
        assert recover_interrupted_adaptations(db=db, settings=h.settings) >= 1
        db.refresh(lin_row)
        assert lin_row.status == "active"
        assert lin_row.active_version_id == "v0002"

        orig_commit = Session.commit
        call_count = [0]

        def _flaky_commit(self_sess: Session) -> None:
            call_count[0] += 1
            if call_count[0] == 2:
                orig_commit(self_sess)
                raise SQLAlchemyError("Simulated ambiguous SQLite commit drop")
            orig_commit(self_sess)

        with patch.object(Session, "commit", _flaky_commit):
            rb = h.service.rollback_lineage(
                db=db,
                lineage_id="lin_crash",
                request=LineageRollbackRequest(
                    target_version_id="v0001",
                    reason="Rollback under ambiguous commit",
                    operation_id="rb_ambig_1",
                ),
                operator_id="bob",
                operator_token=_BOB_TOK,
                settings=h.settings,
                lifecycle_manager=h.lifecycle_manager,
            )
        assert rb.active_version_id == "v0001"
        assert rb.active_runtime is not None
        assert rb.active_runtime.active_version_id == "v0001"
        after_rb = h.service.get_lineage(db=db, lineage_id="lin_crash", settings=h.settings)
        assert after_rb.historical_support_ledger_sha256 == orig_ledger_sha
        rb_idem = h.service.rollback_lineage(
            db=db,
            lineage_id="lin_crash",
            request=LineageRollbackRequest(target_version_id="v0001", reason="Idempotent replay"),
            operator_id="bob",
            operator_token=_BOB_TOK,
            settings=h.settings,
            lifecycle_manager=h.lifecycle_manager,
        )
        assert rb_idem.idempotent_noop is True

        assert store.resolve_version_dir("lin_crash", "v0002").is_dir()
        lin_row.status = "promoting"
        lin_row.pending_target_version_id = "v0002"
        prop_p4.status = "promoting"
        prop_p4.candidate_version_id = "v0002"
        db.commit()

        assert recover_interrupted_adaptations(db=db, settings=h.settings) >= 1
        db.refresh(lin_row)
        assert lin_row.status == "recovery_required"
        assert lin_row.error_code == "FINALIZED_CANDIDATE_AWAITING_RECOVERY"
        assert store.resolve_version_dir("lin_crash", "v0002").is_dir()

        rec = h.service.recover_lineage(
            db=db,
            lineage_id="lin_crash",
            request=LineageRecoverRequest(target_version_id="v0002", reason="Recover finalized v0002"),
            operator_id="bob",
            operator_token=_BOB_TOK,
            settings=h.settings,
            lifecycle_manager=h.lifecycle_manager,
        )
        assert rec.status == "active"
        assert rec.active_version_id == "v0002"
        assert any(item.version_id == "v0002" for item in rec.inactive_versions)

        rb2 = h.service.rollback_lineage(
            db=db,
            lineage_id="lin_crash",
            request=LineageRollbackRequest(target_version_id="v0001", reason="Roll to v0001 before R3 test", operation_id="rb_r3"),
            operator_id="bob",
            operator_token=_BOB_TOK,
            settings=h.settings,
            lifecycle_manager=h.lifecycle_manager,
        )
        assert rb2.active_version_id == "v0001"
        lin_row.status = "rolling_back"
        lin_row.active_version_id = "v0002"
        lin_row.pending_target_version_id = "v0001"
        lin_row.pending_operation_id = "rb_r3"
        db.commit()
        assert recover_interrupted_adaptations(db=db, settings=h.settings) >= 1
        db.refresh(lin_row)
        assert lin_row.status == "active"
        assert lin_row.active_version_id == "v0001"

        cand_v3 = store.resolve_version_dir("lin_crash", "v0003")
        cand_v3.mkdir(parents=True, exist_ok=True)
        (cand_v3 / VERSION_MANIFEST_FILENAME).write_text("{corrupt", encoding="utf-8")
        lin_row.status = "promoting"
        lin_row.pending_target_version_id = "v0003"
        db.commit()
        assert recover_interrupted_adaptations(db=db, settings=h.settings) >= 1
        db.refresh(lin_row)
        assert lin_row.status == "recovery_required"
        assert lin_row.error_code == "INCOMPLETE_CANDIDATE_DIRECTORY"
        assert cand_v3.exists()

        act_path = store.resolve_lineage_dir("lin_crash") / ACTIVE_MANIFEST_FILENAME
        act_path.write_text("{corrupt-manifest", encoding="utf-8")
        lin_row.status = "active"
        db.commit()
        assert recover_interrupted_adaptations(db=db, settings=h.settings) >= 1
        db.refresh(lin_row)
        assert lin_row.status == "recovery_required"
        assert lin_row.error_code == "RECOVERY_REQUIRED"

        with (
            patch.object(
                adapt_mod,
                "build_stage_b_runtime_bundle",
                side_effect=RuntimeError("Simulated memory load failure"),
            ),
            pytest.raises(AppException) as r5_exc,
        ):
            h.service.recover_lineage(
                db=db,
                lineage_id="lin_crash",
                request=LineageRecoverRequest(
                    target_version_id="v0002",
                    reason="Trigger R5 runtime swap failure",
                    activate=True,
                ),
                operator_id="bob",
                operator_token=_BOB_TOK,
                settings=h.settings,
                lifecycle_manager=h.lifecycle_manager,
            )
        assert r5_exc.value.error_code == "LINEAGE_RUNTIME_SYNC_FAILED"
        assert h.lifecycle_manager.get_status().status == "unloaded"
