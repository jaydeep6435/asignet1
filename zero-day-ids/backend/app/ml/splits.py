
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from fastapi import status

from app.core.exceptions import AppException
from app.ml.graph_dataset import (
    EdgeLabels,
    LoadedGraphArtifacts,
    PreparedGraphDataset,
    build_partition_graph_view,
)

ZeroDayProtocol = Literal["strict_unseen", "unlabeled_exposure"]

@dataclass(frozen=True)
class ZeroDaySplitResult:

    protocol: ZeroDayProtocol
    seed: int
    withheld_classes: tuple[str, ...]
    pretrain_indices: np.ndarray
    train_indices: np.ndarray
    val_indices: np.ndarray
    known_test_indices: np.ndarray
    zero_day_test_indices: np.ndarray
    unlabeled_indices: np.ndarray
    support_indices: np.ndarray
    query_indices: np.ndarray
    pretrain_flow_ids: np.ndarray
    train_flow_ids: np.ndarray
    val_flow_ids: np.ndarray
    known_test_flow_ids: np.ndarray
    zero_day_test_flow_ids: np.ndarray
    support_flow_ids: np.ndarray
    query_flow_ids: np.ndarray

@dataclass(frozen=True)
class CrossDatasetEvalContract:

    source_dataset_id: int
    target_dataset_id: int
    source_dataset: PreparedGraphDataset
    target_dataset: PreparedGraphDataset
    source_train_indices: np.ndarray
    source_val_indices: np.ndarray
    target_eval_indices: np.ndarray
    target_labels: EdgeLabels | None = None

def generate_zero_day_splits(
    edge_labels: EdgeLabels,
    *,
    withheld_classes: tuple[str, ...] = (),
    protocol: ZeroDayProtocol = "strict_unseen",
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
    test_ratio: float = 0.2,
    support_per_class: int = 5,
    seed: int = 42,
) -> ZeroDaySplitResult:
    if protocol not in {"strict_unseen", "unlabeled_exposure"}:
        raise AppException(
            message=f"Unsupported zero-day split protocol '{protocol}'.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_SPLIT_PROTOCOL",
        )
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise AppException(
            message="train_ratio + val_ratio + test_ratio must equal 1.0.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_SPLIT_RATIOS",
        )

    rng = np.random.default_rng(seed)
    withheld_set = set(withheld_classes)
    num_edges = len(edge_labels.flow_ids)

    unlabeled_list: list[int] = []
    zero_day_list: list[int] = []
    known_by_class: dict[str, list[int]] = {}

    for idx in range(num_edges):
        raw_lbl = edge_labels.raw_labels[idx]
        if raw_lbl is None:
            unlabeled_list.append(idx)
        elif raw_lbl in withheld_set:
            zero_day_list.append(idx)
        else:
            known_by_class.setdefault(raw_lbl, []).append(idx)

    train_list: list[int] = []
    val_list: list[int] = []
    known_test_list: list[int] = []
    support_list: list[int] = []

    for cls_name in sorted(known_by_class.keys()):
        cls_indices = np.array(known_by_class[cls_name], dtype=np.int64)
        rng.shuffle(cls_indices)
        n_cls = len(cls_indices)

        n_train = round(n_cls * train_ratio)
        n_val = round(n_cls * val_ratio)
        if n_cls >= 3:
            n_train = max(1, min(n_train, n_cls - 2))
            n_val = max(1, min(n_val, n_cls - n_train - 1))
        else:
            n_train = max(1, n_train) if n_cls > 0 else 0
            n_val = min(n_val, n_cls - n_train)

        cls_train = cls_indices[:n_train]
        cls_val = cls_indices[n_train : n_train + n_val]
        cls_test = cls_indices[n_train + n_val :]

        train_list.extend(cls_train.tolist())
        val_list.extend(cls_val.tolist())
        known_test_list.extend(cls_test.tolist())

        if len(cls_train) > 0 and support_per_class > 0:
            k = min(support_per_class, len(cls_train))
            support_list.extend(cls_train[:k].tolist())

    train_arr = np.array(sorted(train_list), dtype=np.int64)
    val_arr = np.array(sorted(val_list), dtype=np.int64)
    known_test_arr = np.array(sorted(known_test_list), dtype=np.int64)
    zero_day_arr = np.array(sorted(zero_day_list), dtype=np.int64)
    unlabeled_arr = np.array(sorted(unlabeled_list), dtype=np.int64)
    support_arr = np.array(sorted(support_list), dtype=np.int64)
    query_arr = np.array(sorted(known_test_list + zero_day_list), dtype=np.int64)

    if protocol == "strict_unseen":
        pretrain_arr = np.array(sorted(train_list + unlabeled_list), dtype=np.int64)
    else:
        pretrain_arr = np.array(
            sorted(train_list + unlabeled_list + zero_day_list),
            dtype=np.int64,
        )

    train_set = set(train_arr.tolist())
    val_set = set(val_arr.tolist())
    known_test_set = set(known_test_arr.tolist())
    zero_day_set = set(zero_day_arr.tolist())
    support_set = set(support_arr.tolist())
    pretrain_set = set(pretrain_arr.tolist())

    if (
        (train_set & val_set)
        or (train_set & known_test_set)
        or (val_set & known_test_set)
        or (train_set & zero_day_set)
        or (val_set & zero_day_set)
        or (known_test_set & zero_day_set)
    ):
        raise AppException(
            message="Split invariant violated: overlapping edge indices across partitions.",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="SPLIT_INVARIANT_VIOLATION",
        )

    if support_set & zero_day_set:
        raise AppException(
            message="Split invariant violated: withheld zero-day class in support set.",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="SPLIT_INVARIANT_VIOLATION",
        )

    if protocol == "strict_unseen" and (pretrain_set & zero_day_set):
        raise AppException(
            message="Split invariant violated: withheld class leaked into strict_unseen pretrain.",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="SPLIT_INVARIANT_VIOLATION",
        )

    fids = edge_labels.flow_ids
    return ZeroDaySplitResult(
        protocol=protocol,
        seed=seed,
        withheld_classes=tuple(withheld_classes),
        pretrain_indices=pretrain_arr,
        train_indices=train_arr,
        val_indices=val_arr,
        known_test_indices=known_test_arr,
        zero_day_test_indices=zero_day_arr,
        unlabeled_indices=unlabeled_arr,
        support_indices=support_arr,
        query_indices=query_arr,
        pretrain_flow_ids=fids[pretrain_arr],
        train_flow_ids=fids[train_arr],
        val_flow_ids=fids[val_arr],
        known_test_flow_ids=fids[known_test_arr],
        zero_day_test_flow_ids=fids[zero_day_arr],
        support_flow_ids=fids[support_arr],
        query_flow_ids=fids[query_arr],
    )

@dataclass(frozen=True)
class ProtocolGraphViews:

    protocol: ZeroDayProtocol
    pretrain_view: LoadedGraphArtifacts | None
    train_view: LoadedGraphArtifacts | None
    val_view: LoadedGraphArtifacts | None
    known_test_view: LoadedGraphArtifacts | None
    zero_day_eval_view: LoadedGraphArtifacts | None

def build_protocol_graph_views(
    artifacts: LoadedGraphArtifacts,
    split_result: ZeroDaySplitResult,
) -> ProtocolGraphViews:
    pretrain_view = (
        build_partition_graph_view(
            artifacts,
            split_result.pretrain_indices,
            view_name=f"{split_result.protocol}_pretrain",
        )
        if len(split_result.pretrain_indices) > 0
        else None
    )
    train_view = (
        build_partition_graph_view(
            artifacts,
            split_result.train_indices,
            view_name="train",
        )
        if len(split_result.train_indices) > 0
        else None
    )
    val_view = (
        build_partition_graph_view(
            artifacts,
            split_result.val_indices,
            view_name="val",
        )
        if len(split_result.val_indices) > 0
        else None
    )
    known_test_view = (
        build_partition_graph_view(
            artifacts,
            split_result.known_test_indices,
            view_name="known_test",
        )
        if len(split_result.known_test_indices) > 0
        else None
    )
    zero_day_eval_view = (
        build_partition_graph_view(
            artifacts,
            split_result.zero_day_test_indices,
            view_name="zero_day_eval",
        )
        if len(split_result.zero_day_test_indices) > 0
        else None
    )

    return ProtocolGraphViews(
        protocol=split_result.protocol,
        pretrain_view=pretrain_view,
        train_view=train_view,
        val_view=val_view,
        known_test_view=known_test_view,
        zero_day_eval_view=zero_day_eval_view,
    )

@dataclass(frozen=True)
class TwoStageSkippedClass:

    class_name: str
    available_count: int
    required_min_count: int
    reason: str = "INSUFFICIENT_SAMPLES_FOR_TWO_STAGE_SPLIT"

@dataclass(frozen=True)
class TwoStageZeroDaySplitResult:

    protocol: ZeroDayProtocol
    seed: int
    withheld_classes: tuple[str, ...]
    min_k_shot: int
    pretrain_indices: np.ndarray
    train_indices: np.ndarray
    val_indices: np.ndarray
    known_test_indices: np.ndarray
    zero_day_eval_indices: np.ndarray
    novel_adaptation_pool_indices: np.ndarray
    novel_query_indices: np.ndarray
    unlabeled_indices: np.ndarray
    support_indices: np.ndarray
    pretrain_flow_ids: np.ndarray
    train_flow_ids: np.ndarray
    val_flow_ids: np.ndarray
    known_test_flow_ids: np.ndarray
    zero_day_eval_flow_ids: np.ndarray
    novel_adaptation_pool_flow_ids: np.ndarray
    novel_query_flow_ids: np.ndarray
    support_flow_ids: np.ndarray
    skipped_stage_b_classes: tuple[TwoStageSkippedClass, ...]

@dataclass(frozen=True)
class TwoStageProtocolGraphViews:

    protocol: ZeroDayProtocol
    pretrain_view: LoadedGraphArtifacts | None
    train_view: LoadedGraphArtifacts | None
    val_view: LoadedGraphArtifacts | None
    known_test_view: LoadedGraphArtifacts | None
    zero_day_eval_view: LoadedGraphArtifacts | None
    novel_adaptation_pool_view: LoadedGraphArtifacts | None
    novel_query_view: LoadedGraphArtifacts | None

def generate_two_stage_zero_day_splits(
    edge_labels: EdgeLabels,
    *,
    withheld_classes: tuple[str, ...] = (),
    protocol: ZeroDayProtocol = "strict_unseen",
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
    test_ratio: float = 0.2,
    stage_a_eval_ratio: float = 0.4,
    adaptation_pool_ratio: float = 0.3,
    stage_b_query_ratio: float = 0.3,
    min_k_shot: int = 1,
    support_per_class: int = 5,
    seed: int = 42,
) -> TwoStageZeroDaySplitResult:
    if protocol not in {"strict_unseen", "unlabeled_exposure"}:
        raise AppException(
            message=f"Unsupported zero-day split protocol '{protocol}'.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_SPLIT_PROTOCOL",
        )
    if min_k_shot < 1:
        raise AppException(
            message="min_k_shot must be >= 1.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_K_SHOT",
        )
    known_ratios = (train_ratio, val_ratio, test_ratio)
    withheld_ratios = (stage_a_eval_ratio, adaptation_pool_ratio, stage_b_query_ratio)
    if any(r < 0.0 for r in (*known_ratios, *withheld_ratios)):
        raise AppException(
            message="Split allocation ratios must be non-negative.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_SPLIT_RATIOS",
        )
    if abs(sum(known_ratios) - 1.0) > 1e-6 or abs(sum(withheld_ratios) - 1.0) > 1e-6:
        raise AppException(
            message="Known ratios and withheld two-stage ratios must each sum to 1.0.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_SPLIT_RATIOS",
        )

    rng = np.random.default_rng(seed)
    withheld_set = set(withheld_classes)
    num_edges = len(edge_labels.flow_ids)
    fids = edge_labels.flow_ids

    unlabeled_list: list[int] = []
    known_by_class: dict[str, list[int]] = {}
    withheld_by_class: dict[str, list[int]] = {}

    for idx in range(num_edges):
        raw_lbl = edge_labels.raw_labels[idx]
        if raw_lbl is None:
            unlabeled_list.append(idx)
        elif raw_lbl in withheld_set:
            withheld_by_class.setdefault(raw_lbl, []).append(idx)
        else:
            known_by_class.setdefault(raw_lbl, []).append(idx)

    train_list: list[int] = []
    val_list: list[int] = []
    known_test_list: list[int] = []
    support_list: list[int] = []

    for cls_name in sorted(known_by_class.keys()):
        cls_indices = np.array(
            sorted(known_by_class[cls_name], key=lambda i: int(fids[i])),
            dtype=np.int64,
        )
        rng.shuffle(cls_indices)
        n_cls = len(cls_indices)

        n_train = round(n_cls * train_ratio)
        n_val = round(n_cls * val_ratio)
        if n_cls >= 3:
            n_train = max(1, min(n_train, n_cls - 2))
            n_val = max(1, min(n_val, n_cls - n_train - 1))
        else:
            n_train = max(1, n_train) if n_cls > 0 else 0
            n_val = min(n_val, n_cls - n_train)

        cls_train = cls_indices[:n_train]
        cls_val = cls_indices[n_train : n_train + n_val]
        cls_test = cls_indices[n_train + n_val :]

        train_list.extend(cls_train.tolist())
        val_list.extend(cls_val.tolist())
        known_test_list.extend(cls_test.tolist())

        if len(cls_train) > 0 and support_per_class > 0:
            k = min(support_per_class, len(cls_train))
            support_list.extend(cls_train[:k].tolist())

    zd_eval_list: list[int] = []
    adapt_pool_list: list[int] = []
    novel_query_list: list[int] = []
    skipped_stage_b: list[TwoStageSkippedClass] = []
    required_min = min_k_shot + 2

    for cls_name in sorted(withheld_by_class.keys()):
        cls_indices = np.array(
            sorted(withheld_by_class[cls_name], key=lambda i: int(fids[i])),
            dtype=np.int64,
        )
        rng.shuffle(cls_indices)
        n_cls = len(cls_indices)

        if n_cls < required_min:
            zd_eval_list.extend(cls_indices.tolist())
            skipped_stage_b.append(
                TwoStageSkippedClass(
                    class_name=cls_name,
                    available_count=n_cls,
                    required_min_count=required_min,
                )
            )
            continue

        n_a = max(1, round(n_cls * stage_a_eval_ratio))
        n_adapt = max(min_k_shot, round(n_cls * adaptation_pool_ratio))
        if n_a + n_adapt > n_cls - 1:
            excess = (n_a + n_adapt) - (n_cls - 1)
            reduce_a = min(excess, max(0, n_a - 1))
            n_a -= reduce_a
            excess -= reduce_a
            if excess > 0:
                n_adapt = max(min_k_shot, n_adapt - excess)

        zd_eval_list.extend(cls_indices[:n_a].tolist())
        adapt_pool_list.extend(cls_indices[n_a : n_a + n_adapt].tolist())
        novel_query_list.extend(cls_indices[n_a + n_adapt :].tolist())

    train_arr = np.array(sorted(train_list), dtype=np.int64)
    val_arr = np.array(sorted(val_list), dtype=np.int64)
    known_test_arr = np.array(sorted(known_test_list), dtype=np.int64)
    zd_eval_arr = np.array(sorted(zd_eval_list), dtype=np.int64)
    adapt_pool_arr = np.array(sorted(adapt_pool_list), dtype=np.int64)
    novel_query_arr = np.array(sorted(novel_query_list), dtype=np.int64)
    unlabeled_arr = np.array(sorted(unlabeled_list), dtype=np.int64)
    support_arr = np.array(sorted(support_list), dtype=np.int64)

    all_withheld = sorted(zd_eval_list + adapt_pool_list + novel_query_list)
    if protocol == "strict_unseen":
        pretrain_arr = np.array(sorted(train_list + unlabeled_list), dtype=np.int64)
    else:
        pretrain_arr = np.array(sorted(train_list + unlabeled_list + all_withheld), dtype=np.int64)

    labeled_sets = [
        set(train_arr.tolist()),
        set(val_arr.tolist()),
        set(known_test_arr.tolist()),
        set(zd_eval_arr.tolist()),
        set(adapt_pool_arr.tolist()),
        set(novel_query_arr.tolist()),
    ]
    for i in range(len(labeled_sets)):
        for j in range(i + 1, len(labeled_sets)):
            if labeled_sets[i] & labeled_sets[j]:
                raise AppException(
                    message="Two-stage split invariant violated: overlapping indices across partitions.",
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    error_code="SPLIT_INVARIANT_VIOLATION",
                )

    withheld_all_set = set(all_withheld)
    if set(support_arr.tolist()) & withheld_all_set:
        raise AppException(
            message="Two-stage split invariant violated: withheld class in known support.",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="SPLIT_INVARIANT_VIOLATION",
        )
    if protocol == "strict_unseen" and (set(pretrain_arr.tolist()) & withheld_all_set):
        raise AppException(
            message="Two-stage split invariant violated: withheld class in strict_unseen pretrain.",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="SPLIT_INVARIANT_VIOLATION",
        )

    return TwoStageZeroDaySplitResult(
        protocol=protocol,
        seed=seed,
        withheld_classes=tuple(withheld_classes),
        min_k_shot=min_k_shot,
        pretrain_indices=pretrain_arr,
        train_indices=train_arr,
        val_indices=val_arr,
        known_test_indices=known_test_arr,
        zero_day_eval_indices=zd_eval_arr,
        novel_adaptation_pool_indices=adapt_pool_arr,
        novel_query_indices=novel_query_arr,
        unlabeled_indices=unlabeled_arr,
        support_indices=support_arr,
        pretrain_flow_ids=fids[pretrain_arr],
        train_flow_ids=fids[train_arr],
        val_flow_ids=fids[val_arr],
        known_test_flow_ids=fids[known_test_arr],
        zero_day_eval_flow_ids=fids[zd_eval_arr],
        novel_adaptation_pool_flow_ids=fids[adapt_pool_arr],
        novel_query_flow_ids=fids[novel_query_arr],
        support_flow_ids=fids[support_arr],
        skipped_stage_b_classes=tuple(skipped_stage_b),
    )

def build_two_stage_protocol_graph_views(
    artifacts: LoadedGraphArtifacts,
    split_result: TwoStageZeroDaySplitResult,
) -> TwoStageProtocolGraphViews:
    return TwoStageProtocolGraphViews(
        protocol=split_result.protocol,
        pretrain_view=(
            build_partition_graph_view(
                artifacts,
                split_result.pretrain_indices,
                view_name=f"{split_result.protocol}_pretrain",
            )
            if len(split_result.pretrain_indices) > 0
            else None
        ),
        train_view=(
            build_partition_graph_view(artifacts, split_result.train_indices, view_name="train")
            if len(split_result.train_indices) > 0
            else None
        ),
        val_view=(
            build_partition_graph_view(artifacts, split_result.val_indices, view_name="val")
            if len(split_result.val_indices) > 0
            else None
        ),
        known_test_view=(
            build_partition_graph_view(artifacts, split_result.known_test_indices, view_name="known_test")
            if len(split_result.known_test_indices) > 0
            else None
        ),
        zero_day_eval_view=(
            build_partition_graph_view(artifacts, split_result.zero_day_eval_indices, view_name="zero_day_eval")
            if len(split_result.zero_day_eval_indices) > 0
            else None
        ),
        novel_adaptation_pool_view=(
            build_partition_graph_view(
                artifacts,
                split_result.novel_adaptation_pool_indices,
                view_name="novel_adaptation_pool",
            )
            if len(split_result.novel_adaptation_pool_indices) > 0
            else None
        ),
        novel_query_view=(
            build_partition_graph_view(artifacts, split_result.novel_query_indices, view_name="novel_query")
            if len(split_result.novel_query_indices) > 0
            else None
        ),
    )
