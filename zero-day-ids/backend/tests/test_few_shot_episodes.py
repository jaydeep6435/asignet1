
from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from app.core.exceptions import AppException
from app.ml.few_shot_episodes import (
    AdaptationEpisodeContract,
    NormalLabelConfig,
    generate_adaptation_episode,
    resolve_normal_labels,
    validate_episode_contract,
)
from app.ml.graph_dataset import EdgeLabels
from app.ml.splits import generate_zero_day_splits


def _make_edge_labels() -> EdgeLabels:
    raw: list[str] = (
        ["Benign"] * 10
        + ["KnownAttack"] * 10
        + ["ZeroDayA"] * 6
        + ["ZeroDayRare"] * 2
    )
    fids = np.arange(1000, 1000 + len(raw), dtype=np.int64)
    mapping = {lbl: idx for idx, lbl in enumerate(sorted(set(raw)))}
    y_ids = np.array([mapping[lbl] for lbl in raw], dtype=np.int64)
    return EdgeLabels(
        label_column="label",
        raw_labels=tuple(raw),
        y_ids=y_ids,
        labeled_mask=np.ones(len(raw), dtype=bool),
        label_to_id=mapping,
        id_to_label={v: k for k, v in mapping.items()},
        flow_ids=fids,
    )

@pytest.mark.parametrize("protocol", ["strict_unseen", "unlabeled_exposure"])
def test_generate_adaptation_episode_determinism_k_shot_and_skip_warnings(
    protocol: str,
) -> None:
    edge_labels = _make_edge_labels()
    split_result = generate_zero_day_splits(
        edge_labels,
        withheld_classes=("ZeroDayA", "ZeroDayRare"),
        protocol=protocol,
        train_ratio=0.6,
        val_ratio=0.2,
        test_ratio=0.2,
        support_per_class=3,
        seed=7,
    )

    zd_fids = set(split_result.zero_day_test_flow_ids.tolist())
    assert set(split_result.support_flow_ids.tolist()).isdisjoint(zd_fids)
    assert set(split_result.train_flow_ids.tolist()).isdisjoint(zd_fids)
    if protocol == "strict_unseen":
        assert set(split_result.pretrain_flow_ids.tolist()).isdisjoint(zd_fids)
    else:
        assert zd_fids.issubset(set(split_result.pretrain_flow_ids.tolist()))

    ep_a = generate_adaptation_episode(split_result, edge_labels, k_shot=3, seed=99)
    ep_b = generate_adaptation_episode(split_result, edge_labels, k_shot=3, seed=99)

    assert np.array_equal(ep_a.known_support_flow_ids, ep_b.known_support_flow_ids)
    assert np.array_equal(ep_a.novel_support_flow_ids, ep_b.novel_support_flow_ids)
    assert np.array_equal(ep_a.known_query_flow_ids, ep_b.known_query_flow_ids)
    assert np.array_equal(ep_a.novel_query_flow_ids, ep_b.novel_query_flow_ids)

    assert ep_a.k_shot == 3
    assert ep_a.eligible_novel_classes == ("ZeroDayA",)
    assert len(ep_a.novel_support_flow_ids) == 3
    assert len(ep_a.novel_query_flow_ids) == 3
    assert len(ep_a.skipped_novel_classes) == 1
    skipped = ep_a.skipped_novel_classes[0]
    assert skipped.class_name == "ZeroDayRare"
    assert skipped.available_count == 2
    assert skipped.required_min_count == 4
    assert skipped.reason == "INSUFFICIENT_SAMPLES"

    assert set(ep_a.known_support_flow_ids.tolist()).issubset(set(split_result.train_flow_ids.tolist()))
    assert set(ep_a.novel_support_flow_ids.tolist()).issubset(zd_fids)
    assert set(ep_a.novel_query_flow_ids.tolist()).issubset(zd_fids)
    assert set(ep_a.novel_support_flow_ids.tolist()).isdisjoint(set(ep_a.novel_query_flow_ids.tolist()))
    assert set(ep_a.known_query_flow_ids.tolist()) == set(split_result.known_test_flow_ids.tolist())

def test_validate_episode_contract_rejects_overlap() -> None:
    bad_contract = AdaptationEpisodeContract(
        episode_id="ep_overlap",
        seed=1,
        k_shot=2,
        known_support_flow_ids=np.array([1, 2], dtype=np.int64),
        novel_support_flow_ids=np.array([3, 4], dtype=np.int64),
        known_query_flow_ids=np.array([5, 6], dtype=np.int64),
        novel_query_flow_ids=np.array([4, 7], dtype=np.int64),
        eligible_novel_classes=("ZeroDayA",),
        skipped_novel_classes=(),
    )
    with pytest.raises(AppException) as exc_info:
        validate_episode_contract(bad_contract)
    assert exc_info.value.error_code == "SUPPORT_QUERY_OVERLAP"

@pytest.mark.parametrize(
    "dup_field",
    ["known_support_flow_ids", "novel_support_flow_ids", "known_query_flow_ids", "novel_query_flow_ids"],
)
def test_validate_episode_contract_rejects_internal_duplicates(dup_field: str) -> None:
    kwargs = {
        "episode_id": "ep_dup",
        "seed": 1,
        "k_shot": 2,
        "known_support_flow_ids": np.array([1, 2], dtype=np.int64),
        "novel_support_flow_ids": np.array([3, 4], dtype=np.int64),
        "known_query_flow_ids": np.array([5, 6], dtype=np.int64),
        "novel_query_flow_ids": np.array([7, 8], dtype=np.int64),
        "eligible_novel_classes": ("ZeroDayA",),
        "skipped_novel_classes": (),
    }
    kwargs[dup_field] = np.array([99, 99], dtype=np.int64)
    bad_contract = AdaptationEpisodeContract(**kwargs)

    with pytest.raises(AppException) as exc_info:
        validate_episode_contract(bad_contract)
    assert exc_info.value.error_code == "DUPLICATE_EPISODE_FLOW_IDS"

def test_normal_label_config_validation_and_resolution() -> None:
    with pytest.raises(ValidationError):
        NormalLabelConfig(normal_labels=())

    with pytest.raises(ValidationError):
        NormalLabelConfig(normal_labels=("   ",))

    cfg = NormalLabelConfig(normal_labels=(" benign ", "Normal"))
    resolved = resolve_normal_labels(cfg, ["BENIGN", "DDoS", "PortScan"])
    assert resolved == {"BENIGN"}

    with pytest.raises(AppException) as exc_unresolved:
        resolve_normal_labels(cfg, ["DDoS", "PortScan"])
    assert exc_unresolved.value.error_code == "UNRESOLVED_NORMAL_LABELS"
