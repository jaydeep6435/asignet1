
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
from fastapi import status
from pydantic import BaseModel, Field, field_validator

from app.core.exceptions import AppException
from app.ml.graph_dataset import EdgeLabels
from app.ml.splits import TwoStageZeroDaySplitResult, ZeroDaySplitResult


def normalize_label(label: str) -> str:
    return label.strip().casefold()

class NormalLabelConfig(BaseModel):

    normal_labels: tuple[str, ...] = Field(min_length=1)

    @field_validator("normal_labels")
    @classmethod
    def _validate_non_empty_labels(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        cleaned = tuple(v.strip() for v in values if v and v.strip())
        if not cleaned:
            raise ValueError("normal_labels must contain at least one non-empty label.")
        return cleaned

    @property
    def normalized_set(self) -> set[str]:
        return {normalize_label(lbl) for lbl in self.normal_labels}

def resolve_normal_labels(
    config: NormalLabelConfig,
    available_labels: Iterable[str],
) -> set[str]:
    target_norm = config.normalized_set
    if not target_norm:
        raise AppException(
            message="normal_labels configuration is empty.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_NORMAL_LABEL_CONFIG",
        )

    matched = {lbl for lbl in available_labels if lbl is not None and normalize_label(lbl) in target_norm}
    if not matched:
        raise AppException(
            message=(
                f"Configured normal_labels {list(config.normal_labels)} could not be resolved "
                "against available dataset labels."
            ),
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="UNRESOLVED_NORMAL_LABELS",
        )
    return matched

@dataclass(frozen=True)
class SkippedNovelClass:

    class_name: str
    available_count: int
    required_min_count: int
    reason: str = "INSUFFICIENT_SAMPLES"

@dataclass(frozen=True)
class AdaptationEpisodeContract:

    episode_id: str
    seed: int
    k_shot: int
    known_support_flow_ids: np.ndarray
    novel_support_flow_ids: np.ndarray
    known_query_flow_ids: np.ndarray
    novel_query_flow_ids: np.ndarray
    eligible_novel_classes: tuple[str, ...]
    skipped_novel_classes: tuple[SkippedNovelClass, ...]

def validate_episode_contract(contract: AdaptationEpisodeContract) -> None:
    if contract.k_shot < 1:
        raise AppException(
            message="k_shot must be >= 1.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_K_SHOT",
        )

    groups = {
        "known_support": contract.known_support_flow_ids.tolist(),
        "novel_support": contract.novel_support_flow_ids.tolist(),
        "known_query": contract.known_query_flow_ids.tolist(),
        "novel_query": contract.novel_query_flow_ids.tolist(),
    }

    seen_sets: dict[str, set[int]] = {}
    for name, fids in groups.items():
        fid_set = {int(x) for x in fids}
        if len(fid_set) != len(fids):
            raise AppException(
                message=f"Duplicate flow_id values found in episode group '{name}'.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="DUPLICATE_EPISODE_FLOW_IDS",
            )
        seen_sets[name] = fid_set

    group_names = list(seen_sets.keys())
    for i in range(len(group_names)):
        for j in range(i + 1, len(group_names)):
            g1, g2 = group_names[i], group_names[j]
            overlap = seen_sets[g1] & seen_sets[g2]
            if overlap:
                raise AppException(
                    message=f"Support/query overlap detected between '{g1}' and '{g2}'.",
                    status_code=status.HTTP_400_BAD_REQUEST,
                    error_code="SUPPORT_QUERY_OVERLAP",
                )

def generate_adaptation_episode(
    split_result: ZeroDaySplitResult,
    edge_labels: EdgeLabels,
    *,
    k_shot: int,
    seed: int = 42,
    episode_id: str | None = None,
    use_split_known_support: bool = True,
) -> AdaptationEpisodeContract:
    if k_shot < 1:
        raise AppException(
            message="k_shot must be >= 1.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_K_SHOT",
        )

    zero_day_fids = split_result.zero_day_test_flow_ids.astype(np.int64)
    known_train_fids = split_result.train_flow_ids.astype(np.int64)
    known_support_base = split_result.support_flow_ids.astype(np.int64)
    known_test_fids = split_result.known_test_flow_ids.astype(np.int64)

    zd_set = set(zero_day_fids.tolist())
    if (set(known_train_fids.tolist()) & zd_set) or (set(known_support_base.tolist()) & zd_set):
        raise AppException(
            message="Stage A split invariant violated: withheld zero-day flows found in known training/support.",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="SPLIT_INVARIANT_VIOLATION",
        )

    label_by_fid: dict[int, str | None] = {
        int(fid): lbl
        for fid, lbl in zip(edge_labels.flow_ids.tolist(), edge_labels.raw_labels, strict=True)
    }

    rng = np.random.default_rng(seed)

    if use_split_known_support:
        known_support_arr = np.array(sorted(known_support_base.tolist()), dtype=np.int64)
    else:
        known_by_cls: dict[str, list[int]] = {}
        for fid in known_train_fids.tolist():
            lbl = label_by_fid.get(int(fid))
            if lbl is not None:
                known_by_cls.setdefault(lbl, []).append(int(fid))
        sampled_known: list[int] = []
        for cls_name in sorted(known_by_cls.keys()):
            cls_arr = np.array(sorted(known_by_cls[cls_name]), dtype=np.int64)
            rng.shuffle(cls_arr)
            take = min(k_shot, len(cls_arr))
            sampled_known.extend(cls_arr[:take].tolist())
        known_support_arr = np.array(sorted(sampled_known), dtype=np.int64)

    novel_by_cls: dict[str, list[int]] = {}
    for fid in zero_day_fids.tolist():
        lbl = label_by_fid.get(int(fid))
        if lbl is not None:
            novel_by_cls.setdefault(lbl, []).append(int(fid))

    novel_support_list: list[int] = []
    novel_query_list: list[int] = []
    eligible_classes: list[str] = []
    skipped_classes: list[SkippedNovelClass] = []

    required_min = k_shot + 1
    for cls_name in sorted(novel_by_cls.keys()):
        cls_fids = np.array(sorted(novel_by_cls[cls_name]), dtype=np.int64)
        if len(cls_fids) < required_min:
            skipped_classes.append(
                SkippedNovelClass(
                    class_name=cls_name,
                    available_count=len(cls_fids),
                    required_min_count=required_min,
                )
            )
            continue

        rng.shuffle(cls_fids)
        novel_support_list.extend(cls_fids[:k_shot].tolist())
        novel_query_list.extend(cls_fids[k_shot:].tolist())
        eligible_classes.append(cls_name)

    contract = AdaptationEpisodeContract(
        episode_id=episode_id or f"ep_{split_result.protocol}_k{k_shot}_s{seed}",
        seed=int(seed),
        k_shot=int(k_shot),
        known_support_flow_ids=known_support_arr,
        novel_support_flow_ids=np.array(sorted(novel_support_list), dtype=np.int64),
        known_query_flow_ids=np.array(sorted(known_test_fids.tolist()), dtype=np.int64),
        novel_query_flow_ids=np.array(sorted(novel_query_list), dtype=np.int64),
        eligible_novel_classes=tuple(eligible_classes),
        skipped_novel_classes=tuple(skipped_classes),
    )
    validate_episode_contract(contract)
    return contract

def generate_adaptation_episode_from_pools(
    split_result: TwoStageZeroDaySplitResult,
    edge_labels: EdgeLabels,
    *,
    k_shot: int,
    seed: int = 42,
    episode_id: str | None = None,
    use_split_known_support: bool = True,
) -> AdaptationEpisodeContract:
    if k_shot < 1:
        raise AppException(
            message="k_shot must be >= 1.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_K_SHOT",
        )

    adapt_pool_fids = split_result.novel_adaptation_pool_flow_ids.astype(np.int64)
    novel_query_pool_fids = split_result.novel_query_flow_ids.astype(np.int64)
    known_train_fids = split_result.train_flow_ids.astype(np.int64)
    known_support_base = split_result.support_flow_ids.astype(np.int64)
    known_test_fids = split_result.known_test_flow_ids.astype(np.int64)

    all_withheld_set = (
        set(split_result.zero_day_eval_flow_ids.tolist())
        | set(adapt_pool_fids.tolist())
        | set(novel_query_pool_fids.tolist())
    )
    if (set(known_train_fids.tolist()) & all_withheld_set) or (
        set(known_support_base.tolist()) & all_withheld_set
    ):
        raise AppException(
            message="Two-stage split invariant violated: withheld flows in known training/support.",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="SPLIT_INVARIANT_VIOLATION",
        )

    label_by_fid: dict[int, str | None] = {
        int(fid): lbl
        for fid, lbl in zip(edge_labels.flow_ids.tolist(), edge_labels.raw_labels, strict=True)
    }
    rng = np.random.default_rng(seed)

    if use_split_known_support:
        known_support_arr = np.array(sorted(known_support_base.tolist()), dtype=np.int64)
    else:
        known_by_cls: dict[str, list[int]] = {}
        for fid in known_train_fids.tolist():
            lbl = label_by_fid.get(int(fid))
            if lbl is not None:
                known_by_cls.setdefault(lbl, []).append(int(fid))
        sampled_known: list[int] = []
        for cls_name in sorted(known_by_cls.keys()):
            cls_arr = np.array(sorted(known_by_cls[cls_name]), dtype=np.int64)
            rng.shuffle(cls_arr)
            take = min(k_shot, len(cls_arr))
            sampled_known.extend(cls_arr[:take].tolist())
        known_support_arr = np.array(sorted(sampled_known), dtype=np.int64)

    adapt_by_cls: dict[str, list[int]] = {}
    for fid in adapt_pool_fids.tolist():
        lbl = label_by_fid.get(int(fid))
        if lbl is not None:
            adapt_by_cls.setdefault(lbl, []).append(int(fid))

    query_by_cls: dict[str, list[int]] = {}
    for fid in novel_query_pool_fids.tolist():
        lbl = label_by_fid.get(int(fid))
        if lbl is not None:
            query_by_cls.setdefault(lbl, []).append(int(fid))

    novel_support_list: list[int] = []
    novel_query_list: list[int] = []
    eligible_classes: list[str] = []
    skipped_classes: list[SkippedNovelClass] = [
        SkippedNovelClass(
            class_name=s.class_name,
            available_count=s.available_count,
            required_min_count=s.required_min_count,
            reason=s.reason,
        )
        for s in split_result.skipped_stage_b_classes
    ]

    all_pool_classes = sorted(set(adapt_by_cls.keys()) | set(query_by_cls.keys()))
    for cls_name in all_pool_classes:
        cls_adapt = np.array(sorted(adapt_by_cls.get(cls_name, [])), dtype=np.int64)
        cls_query = np.array(sorted(query_by_cls.get(cls_name, [])), dtype=np.int64)
        if len(cls_adapt) < k_shot:
            skipped_classes.append(
                SkippedNovelClass(
                    class_name=cls_name,
                    available_count=len(cls_adapt),
                    required_min_count=k_shot,
                    reason="INSUFFICIENT_ADAPTATION_SUPPORT",
                )
            )
            continue
        if len(cls_query) < 1:
            skipped_classes.append(
                SkippedNovelClass(
                    class_name=cls_name,
                    available_count=0,
                    required_min_count=1,
                    reason="INSUFFICIENT_NOVEL_QUERIES",
                )
            )
            continue

        rng.shuffle(cls_adapt)
        novel_support_list.extend(cls_adapt[:k_shot].tolist())
        novel_query_list.extend(cls_query.tolist())
        eligible_classes.append(cls_name)

    contract = AdaptationEpisodeContract(
        episode_id=episode_id or f"ep2s_{split_result.protocol}_k{k_shot}_s{seed}",
        seed=int(seed),
        k_shot=int(k_shot),
        known_support_flow_ids=known_support_arr,
        novel_support_flow_ids=np.array(sorted(novel_support_list), dtype=np.int64),
        known_query_flow_ids=np.array(sorted(known_test_fids.tolist()), dtype=np.int64),
        novel_query_flow_ids=np.array(sorted(novel_query_list), dtype=np.int64),
        eligible_novel_classes=tuple(eligible_classes),
        skipped_novel_classes=tuple(skipped_classes),
    )
    validate_episode_contract(contract)
    return contract
