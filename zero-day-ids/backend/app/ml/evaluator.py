
from __future__ import annotations

import json
import math
import os
import uuid
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from fastapi import status
from pydantic import BaseModel, Field
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)

from app.core.exceptions import AppException
from app.ml.embedding_extractor import ExtractedEmbeddings
from app.ml.experiment_registry import ExperimentRegistry
from app.ml.few_shot_episodes import (
    AdaptationEpisodeContract,
    NormalLabelConfig,
    SkippedNovelClass,
    generate_adaptation_episode_from_pools,
    normalize_label,
    resolve_normal_labels,
    validate_episode_contract,
)
from app.ml.graph_dataset import EdgeLabels
from app.ml.prototype_classifier import (
    PrototypeBank,
    build_known_prototype_bank,
    build_stage_b_prototype_bank,
)
from app.ml.splits import TwoStageZeroDaySplitResult, ZeroDayProtocol
from app.ml.zero_day_detector import (
    DetectorPredictionBatch,
    ThresholdCalibrationResult,
    calibrate_rejection_threshold,
    predict_stage_a,
    predict_stage_b,
)


class EvaluationConfig(BaseModel):

    normal_labels: NormalLabelConfig
    target_false_rejection_rate: float = Field(default=0.05, ge=0.0, lt=1.0)
    k_shots: tuple[int, ...] = Field(default=(1, 5, 10))
    seeds: tuple[int, ...] = Field(default=(42, 43, 44))

@dataclass(frozen=True)
class ClassificationMetrics:

    accuracy: float | None
    balanced_accuracy: float | None
    macro_f1: float | None
    weighted_f1: float | None
    labels: tuple[str, ...]
    per_class: dict[str, dict[str, float | int | None]]
    confusion_matrix: list[list[int]]
    num_samples: int
    undefined_reasons: dict[str, str]

@dataclass(frozen=True)
class UnknownDetectionMetrics:

    auroc: float | None
    auprc: float | None
    zero_day_recall: float | None
    zero_day_precision: float | None
    unknown_f1: float | None
    known_traffic_fpr: float | None
    benign_flagged_as_unknown_rate: float | None
    num_known_queries: int
    num_unknown_queries: int
    num_benign_queries: int
    num_predicted_unknown: int
    undefined_reasons: dict[str, str]

@dataclass(frozen=True)
class StageAEvaluationResult:

    protocol: ZeroDayProtocol
    calibration: ThresholdCalibrationResult
    known_classification: ClassificationMetrics
    unknown_detection: UnknownDetectionMetrics
    predictions: DetectorPredictionBatch
    stage: Literal["stage_a_discovery"] = "stage_a_discovery"

@dataclass(frozen=True)
class StageBEvaluationResult:

    protocol: ZeroDayProtocol
    episode_id: str
    k_shot: int
    seed: int
    skipped: bool
    skip_reason: str | None
    eligible_novel_classes: tuple[str, ...]
    skipped_novel_classes: tuple[SkippedNovelClass, ...]
    threshold: float
    overall_classification: ClassificationMetrics | None
    known_classification: ClassificationMetrics | None
    novel_classification: ClassificationMetrics | None
    unknown_rejection_rate: float | None
    stage: Literal["stage_b_adaptation"] = "stage_b_adaptation"

@dataclass(frozen=True)
class RepeatedEpisodeSummary:

    protocol: ZeroDayProtocol
    status: Literal["COMPLETED", "NO_SUCCESSFUL_EPISODES"]
    total_episodes_attempted: int
    num_episodes_succeeded: int
    num_episodes_skipped: int
    k_shots: tuple[int, ...]
    seeds: tuple[int, ...]
    aggregated_metrics: dict[str, dict[str, float | int | None]]
    episode_results: tuple[StageBEvaluationResult, ...]
    skipped_novel_classes: tuple[SkippedNovelClass, ...]

@dataclass(frozen=True)
class CrossDatasetEvaluationResult:

    mode: Literal["cross_dataset_zero_shot", "cross_dataset_few_shot"]
    source_dataset_id: int
    target_dataset_id: int
    k_shot: int | None
    seed: int | None
    threshold: float
    target_query_flow_ids: tuple[int, ...]
    target_support_flow_ids: tuple[int, ...]
    overall_classification: ClassificationMetrics
    target_known_classification: ClassificationMetrics | None
    target_novel_classification: ClassificationMetrics | None
    unknown_detection: UnknownDetectionMetrics
    skipped_novel_classes: tuple[SkippedNovelClass, ...]

@dataclass(frozen=True)
class CrossDatasetPairedComparisonResult:

    source_dataset_id: int
    target_dataset_id: int
    target_query_flow_ids: tuple[int, ...]
    zero_shot: CrossDatasetEvaluationResult
    few_shot: CrossDatasetEvaluationResult

def _clean_float(value: float | np.floating[Any]) -> float | None:
    fval = float(value)
    return None if not math.isfinite(fval) else fval

def _slice_extracted_embeddings(
    extracted: ExtractedEmbeddings,
    allowed_flow_ids: np.ndarray | Sequence[int],
) -> ExtractedEmbeddings:
    allowed_list = [int(x) for x in allowed_flow_ids]
    row_by_fid = {int(fid): idx for idx, fid in enumerate(extracted.flow_ids.tolist())}

    selected_rows: list[int] = []
    missing: list[int] = []
    for fid in allowed_list:
        row_idx = row_by_fid.get(fid)
        if row_idx is None:
            missing.append(fid)
        else:
            selected_rows.append(row_idx)

    if missing:
        raise AppException(
            message=f"Requested flow_ids missing from extracted embeddings: {missing[:5]}",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="MISSING_FLOW_IDS",
        )

    if len(selected_rows) == 0:
        dim = int(extracted.embeddings.shape[1]) if extracted.embeddings.ndim == 2 else 64
        return ExtractedEmbeddings(
            embeddings=torch.empty((0, dim), dtype=torch.float32),
            flow_ids=np.empty((0,), dtype=np.int64),
            edge_traceability=extracted.edge_traceability.iloc[0:0].copy(deep=True),
            metadata={**extracted.metadata, "num_edges": 0},
        )

    return ExtractedEmbeddings(
        embeddings=extracted.embeddings[selected_rows].clone(),
        flow_ids=extracted.flow_ids[selected_rows].copy(),
        edge_traceability=extracted.edge_traceability.iloc[selected_rows].reset_index(drop=True).copy(deep=True),
        metadata={**extracted.metadata, "num_edges": len(selected_rows)},
    )

def _concat_extracted_embeddings(
    first: ExtractedEmbeddings,
    second: ExtractedEmbeddings,
) -> ExtractedEmbeddings:
    overlap = set(first.flow_ids.tolist()) & set(second.flow_ids.tolist())
    if overlap:
        raise AppException(
            message="Cannot concatenate overlapping ExtractedEmbeddings flow_ids.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="OVERLAPPING_EMBEDDINGS",
        )
    import pandas as pd

    combined_trace = pd.concat(
        [first.edge_traceability, second.edge_traceability],
        ignore_index=True,
    )
    return ExtractedEmbeddings(
        embeddings=torch.cat([first.embeddings, second.embeddings], dim=0),
        flow_ids=np.concatenate([first.flow_ids, second.flow_ids]).astype(np.int64),
        edge_traceability=combined_trace,
        metadata={**first.metadata, "num_edges": int(len(first.flow_ids) + len(second.flow_ids))},
    )

def _lookup_labels_for_flow_ids(
    edge_labels: EdgeLabels,
    flow_ids: np.ndarray | Sequence[int],
) -> list[str]:
    label_by_fid = {
        int(fid): lbl
        for fid, lbl in zip(edge_labels.flow_ids.tolist(), edge_labels.raw_labels, strict=True)
    }
    resolved: list[str] = []
    for fid in flow_ids:
        lbl = label_by_fid.get(int(fid))
        if lbl is None or not str(lbl).strip():
            raise AppException(
                message=f"Missing ground-truth label for evaluation flow_id {int(fid)}.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="MISSING_EVALUATION_LABELS",
            )
        resolved.append(str(lbl))
    return resolved

def compute_classification_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    *,
    labels: Sequence[str] | None = None,
) -> ClassificationMetrics:
    n = len(y_true)
    if n == 0 or n != len(y_pred):
        raise AppException(
            message="y_true and y_pred must be non-empty and have equal length.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="EMPTY_EVALUATION_QUERIES",
        )

    ordered_labels = tuple(labels) if labels is not None else tuple(sorted(set(y_true) | set(y_pred)))
    undefined: dict[str, str] = {}

    acc = _clean_float(accuracy_score(y_true, y_pred))
    bal_acc = _clean_float(balanced_accuracy_score(y_true, y_pred))

    prec_arr, rec_arr, f1_arr, sup_arr = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=list(ordered_labels),
        zero_division=np.nan,
    )

    per_class: dict[str, dict[str, float | int | None]] = {}
    valid_f1s: list[float] = []
    weighted_f1_num = 0.0
    weighted_support = 0

    for idx, lbl in enumerate(ordered_labels):
        p_val = _clean_float(prec_arr[idx])
        r_val = _clean_float(rec_arr[idx])
        f_val = _clean_float(f1_arr[idx])
        sup = int(sup_arr[idx])
        if p_val is None:
            undefined[f"per_class.{lbl}.precision"] = "No predicted samples for class"
        if r_val is None:
            undefined[f"per_class.{lbl}.recall"] = "No ground-truth samples for class"
        if f_val is None:
            undefined[f"per_class.{lbl}.f1"] = "Precision and recall undefined or both zero"
        else:
            if sup > 0:
                valid_f1s.append(f_val)
                weighted_f1_num += f_val * sup
                weighted_support += sup

        per_class[lbl] = {
            "precision": p_val,
            "recall": r_val,
            "f1": f_val,
            "support": sup,
        }

    supported_f1s = [
        per_class[lbl]["f1"]
        for lbl in ordered_labels
        if int(per_class[lbl]["support"] or 0) > 0 and per_class[lbl]["f1"] is not None
    ]
    if len(supported_f1s) > 0 and all(
        per_class[lbl]["f1"] is not None
        for lbl in ordered_labels
        if int(per_class[lbl]["support"] or 0) > 0
    ):
        macro_f1: float | None = float(np.mean([float(x) for x in supported_f1s if x is not None]))
    else:
        macro_f1 = None
        undefined["macro_f1"] = "One or more supported classes have undefined F1"

    weighted_f1: float | None = (
        float(weighted_f1_num / weighted_support) if weighted_support > 0 and macro_f1 is not None else None
    )
    if weighted_f1 is None and "weighted_f1" not in undefined:
        undefined["weighted_f1"] = "Insufficient supported classes with defined F1"

    cm = confusion_matrix(y_true, y_pred, labels=list(ordered_labels)).tolist()

    return ClassificationMetrics(
        accuracy=acc,
        balanced_accuracy=bal_acc,
        macro_f1=macro_f1,
        weighted_f1=weighted_f1,
        labels=ordered_labels,
        per_class=per_class,
        confusion_matrix=[[int(c) for c in row] for row in cm],
        num_samples=n,
        undefined_reasons=undefined,
    )

def compute_unknown_detection_metrics(
    y_is_unknown: Sequence[bool] | np.ndarray,
    pred_is_unknown: Sequence[bool] | np.ndarray,
    unknown_scores: Sequence[float] | np.ndarray,
    *,
    y_is_benign: Sequence[bool] | np.ndarray | None = None,
) -> UnknownDetectionMetrics:
    y_unk = np.asarray(y_is_unknown, dtype=bool)
    p_unk = np.asarray(pred_is_unknown, dtype=bool)
    scores = np.asarray(unknown_scores, dtype=np.float64)

    if len(y_unk) == 0 or len(y_unk) != len(p_unk) or len(y_unk) != len(scores):
        raise AppException(
            message="Unknown detection inputs must be non-empty and have matching length.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="EMPTY_EVALUATION_QUERIES",
        )

    undefined: dict[str, str] = {}
    num_unknown = int(y_unk.sum())
    num_known = int((~y_unk).sum())
    num_pred_unknown = int(p_unk.sum())

    tp = int(np.sum(y_unk & p_unk))
    fp = int(np.sum((~y_unk) & p_unk))

    if num_unknown > 0:
        zd_recall: float | None = float(tp / num_unknown)
    else:
        zd_recall = None
        undefined["zero_day_recall"] = "Zero ground-truth unknown/zero-day queries"

    if num_pred_unknown > 0:
        zd_precision: float | None = float(tp / num_pred_unknown)
    else:
        zd_precision = None
        undefined["zero_day_precision"] = "Zero UNKNOWN predictions emitted"

    if zd_recall is not None and zd_precision is not None and (zd_recall + zd_precision) > 0.0:
        unk_f1: float | None = float(2.0 * zd_precision * zd_recall / (zd_precision + zd_recall))
    else:
        unk_f1 = None
        undefined["unknown_f1"] = "Requires positive zero-day recall and precision"

    if num_known > 0:
        known_fpr: float | None = float(fp / num_known)
    else:
        known_fpr = None
        undefined["known_traffic_fpr"] = "Zero ground-truth known queries"

    if y_is_benign is not None:
        benign_mask = np.asarray(y_is_benign, dtype=bool)
        num_benign = int(benign_mask.sum())
        if num_benign > 0:
            benign_unk_rate: float | None = float(np.sum(benign_mask & p_unk) / num_benign)
        else:
            benign_unk_rate = None
            undefined["benign_flagged_as_unknown_rate"] = "Zero ground-truth benign queries"
    else:
        num_benign = 0
        benign_unk_rate = None
        undefined["benign_flagged_as_unknown_rate"] = "Benign mask not provided"

    if num_unknown > 0 and num_known > 0 and np.isfinite(scores).all():
        auroc: float | None = _clean_float(roc_auc_score(y_unk.astype(int), scores))
        auprc: float | None = _clean_float(average_precision_score(y_unk.astype(int), scores))
    else:
        auroc = None
        auprc = None
        undefined["auroc"] = "Requires both ground-truth known and unknown queries"
        undefined["auprc"] = "Requires both ground-truth known and unknown queries"

    return UnknownDetectionMetrics(
        auroc=auroc,
        auprc=auprc,
        zero_day_recall=zd_recall,
        zero_day_precision=zd_precision,
        unknown_f1=unk_f1,
        known_traffic_fpr=known_fpr,
        benign_flagged_as_unknown_rate=benign_unk_rate,
        num_known_queries=num_known,
        num_unknown_queries=num_unknown,
        num_benign_queries=num_benign,
        num_predicted_unknown=num_pred_unknown,
        undefined_reasons=undefined,
    )

def evaluate_stage_a_discovery(
    *,
    protocol: ZeroDayProtocol,
    known_support_embeddings: ExtractedEmbeddings,
    val_embeddings: ExtractedEmbeddings,
    known_test_embeddings: ExtractedEmbeddings,
    zero_day_eval_embeddings: ExtractedEmbeddings,
    edge_labels: EdgeLabels,
    config: EvaluationConfig,
    withheld_classes: Iterable[str] = (),
) -> StageAEvaluationResult:
    sets = [
        set(known_support_embeddings.flow_ids.tolist()),
        set(val_embeddings.flow_ids.tolist()),
        set(known_test_embeddings.flow_ids.tolist()),
        set(zero_day_eval_embeddings.flow_ids.tolist()),
    ]
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            if sets[i] & sets[j]:
                raise AppException(
                    message="Stage A evaluation datasets must have pairwise disjoint flow_ids.",
                    status_code=status.HTTP_400_BAD_REQUEST,
                    error_code="STAGE_A_DATA_OVERLAP",
                )

    support_labels = _lookup_labels_for_flow_ids(edge_labels, known_support_embeddings.flow_ids)
    val_labels = _lookup_labels_for_flow_ids(edge_labels, val_embeddings.flow_ids)

    known_bank = build_known_prototype_bank(
        known_support_embeddings,
        support_labels,
        withheld_classes=withheld_classes,
    )
    calibration = calibrate_rejection_threshold(
        known_bank,
        val_embeddings,
        val_labels=val_labels,
        target_false_rejection_rate=config.target_false_rejection_rate,
        withheld_classes=withheld_classes,
    )

    combined_queries = _concat_extracted_embeddings(known_test_embeddings, zero_day_eval_embeddings)
    pred_batch = predict_stage_a(
        known_bank,
        combined_queries,
        threshold=calibration.threshold,
        normal_label_config=config.normal_labels,
    )

    known_count = len(known_test_embeddings.flow_ids)
    total_count = len(pred_batch.predictions)
    query_labels = _lookup_labels_for_flow_ids(edge_labels, combined_queries.flow_ids)
    resolved_normal = set(pred_batch.normal_classes_resolved)

    known_true = query_labels[:known_count]
    known_pred = [
        p.predicted_class if p.predicted_class is not None else "UNKNOWN"
        for p in pred_batch.predictions[:known_count]
    ]
    known_cls_metrics = compute_classification_metrics(
        known_true,
        known_pred,
        labels=sorted(set(known_true) | set(known_pred)),
    )

    y_is_unknown = [i >= known_count for i in range(total_count)]
    pred_is_unknown = [p.category == "UNKNOWN" for p in pred_batch.predictions]
    unknown_scores = [-float(p.max_similarity) for p in pred_batch.predictions]
    y_is_benign = [lbl in resolved_normal for lbl in query_labels]

    unknown_metrics = compute_unknown_detection_metrics(
        y_is_unknown,
        pred_is_unknown,
        unknown_scores,
        y_is_benign=y_is_benign,
    )

    return StageAEvaluationResult(
        protocol=protocol,
        calibration=calibration,
        known_classification=known_cls_metrics,
        unknown_detection=unknown_metrics,
        predictions=pred_batch,
    )

def evaluate_stage_b_adaptation(
    *,
    protocol: ZeroDayProtocol,
    known_bank: PrototypeBank,
    threshold: float,
    novel_adaptation_embeddings: ExtractedEmbeddings,
    known_query_embeddings: ExtractedEmbeddings,
    novel_query_embeddings: ExtractedEmbeddings,
    episode: AdaptationEpisodeContract,
    edge_labels: EdgeLabels,
    normal_label_config: NormalLabelConfig,
) -> StageBEvaluationResult:
    validate_episode_contract(episode)

    if len(episode.eligible_novel_classes) == 0 or len(episode.novel_support_flow_ids) == 0:
        return StageBEvaluationResult(
            protocol=protocol,
            episode_id=episode.episode_id,
            k_shot=episode.k_shot,
            seed=episode.seed,
            skipped=True,
            skip_reason="NO_ELIGIBLE_NOVEL_CLASSES",
            eligible_novel_classes=episode.eligible_novel_classes,
            skipped_novel_classes=episode.skipped_novel_classes,
            threshold=threshold,
            overall_classification=None,
            known_classification=None,
            novel_classification=None,
            unknown_rejection_rate=None,
        )

    adapt_slice = _slice_extracted_embeddings(novel_adaptation_embeddings, episode.novel_support_flow_ids)
    known_q_slice = _slice_extracted_embeddings(known_query_embeddings, episode.known_query_flow_ids)
    novel_q_slice = _slice_extracted_embeddings(novel_query_embeddings, episode.novel_query_flow_ids)

    adapt_set = set(adapt_slice.flow_ids.tolist())
    known_q_set = set(known_q_slice.flow_ids.tolist())
    novel_q_set = set(novel_q_slice.flow_ids.tolist())
    if (adapt_set & known_q_set) or (adapt_set & novel_q_set) or (known_q_set & novel_q_set):
        raise AppException(
            message="Stage B adaptation and query embeddings must be strictly disjoint by flow_id.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="STAGE_B_DATA_OVERLAP",
        )

    stage_b_bank = build_stage_b_prototype_bank(known_bank, adapt_slice, edge_labels, episode)
    combined_queries = _concat_extracted_embeddings(known_q_slice, novel_q_slice)
    pred_batch = predict_stage_b(
        stage_b_bank,
        combined_queries,
        threshold=threshold,
        normal_label_config=normal_label_config,
    )

    known_count = len(known_q_slice.flow_ids)
    y_true = _lookup_labels_for_flow_ids(edge_labels, combined_queries.flow_ids)
    y_pred = [
        p.predicted_class if p.predicted_class is not None else "UNKNOWN"
        for p in pred_batch.predictions
    ]

    overall_metrics = compute_classification_metrics(
        y_true,
        y_pred,
        labels=sorted(set(y_true) | set(y_pred)),
    )
    known_metrics = (
        compute_classification_metrics(
            y_true[:known_count],
            y_pred[:known_count],
            labels=sorted(set(y_true[:known_count]) | set(y_pred[:known_count])),
        )
        if known_count > 0
        else None
    )
    novel_metrics = (
        compute_classification_metrics(
            y_true[known_count:],
            y_pred[known_count:],
            labels=sorted(set(y_true[known_count:]) | set(y_pred[known_count:])),
        )
        if len(y_true) > known_count
        else None
    )
    unk_rej_rate = float(np.mean([p.category == "UNKNOWN" for p in pred_batch.predictions]))

    return StageBEvaluationResult(
        protocol=protocol,
        episode_id=episode.episode_id,
        k_shot=episode.k_shot,
        seed=episode.seed,
        skipped=False,
        skip_reason=None,
        eligible_novel_classes=episode.eligible_novel_classes,
        skipped_novel_classes=episode.skipped_novel_classes,
        threshold=threshold,
        overall_classification=overall_metrics,
        known_classification=known_metrics,
        novel_classification=novel_metrics,
        unknown_rejection_rate=unk_rej_rate,
    )

def run_repeated_stage_b_episodes(
    *,
    split_result: TwoStageZeroDaySplitResult,
    known_bank: PrototypeBank,
    threshold: float,
    novel_adaptation_embeddings: ExtractedEmbeddings,
    known_query_embeddings: ExtractedEmbeddings,
    novel_query_embeddings: ExtractedEmbeddings,
    edge_labels: EdgeLabels,
    config: EvaluationConfig,
) -> RepeatedEpisodeSummary:
    results: list[StageBEvaluationResult] = []
    all_skipped: list[SkippedNovelClass] = []

    for k_shot in config.k_shots:
        for seed in config.seeds:
            episode = generate_adaptation_episode_from_pools(
                split_result,
                edge_labels,
                k_shot=k_shot,
                seed=seed,
            )
            all_skipped.extend(episode.skipped_novel_classes)
            res = evaluate_stage_b_adaptation(
                protocol=split_result.protocol,
                known_bank=known_bank,
                threshold=threshold,
                novel_adaptation_embeddings=novel_adaptation_embeddings,
                known_query_embeddings=known_query_embeddings,
                novel_query_embeddings=novel_query_embeddings,
                episode=episode,
                edge_labels=edge_labels,
                normal_label_config=config.normal_labels,
            )
            results.append(res)

    succeeded = [r for r in results if not r.skipped]
    num_attempted = len(results)
    num_succeeded = len(succeeded)
    num_skipped = num_attempted - num_succeeded

    metric_extractors = {
        "overall_accuracy": lambda r: r.overall_classification.accuracy if r.overall_classification else None,
        "overall_balanced_accuracy": lambda r: (
            r.overall_classification.balanced_accuracy if r.overall_classification else None
        ),
        "overall_macro_f1": lambda r: r.overall_classification.macro_f1 if r.overall_classification else None,
        "novel_accuracy": lambda r: r.novel_classification.accuracy if r.novel_classification else None,
        "novel_macro_f1": lambda r: r.novel_classification.macro_f1 if r.novel_classification else None,
        "unknown_rejection_rate": lambda r: r.unknown_rejection_rate,
    }

    aggregated: dict[str, dict[str, float | int | None]] = {}
    if num_succeeded > 0:
        for name, getter in metric_extractors.items():
            vals = [v for r in succeeded if (v := getter(r)) is not None]
            if vals:
                arr = np.asarray(vals, dtype=np.float64)
                aggregated[name] = {
                    "mean": float(np.mean(arr)),
                    "std": float(np.std(arr, ddof=0)),
                    "valid_count": len(vals),
                }
            else:
                aggregated[name] = {"mean": None, "std": None, "valid_count": 0}

    return RepeatedEpisodeSummary(
        protocol=split_result.protocol,
        status="COMPLETED" if num_succeeded > 0 else "NO_SUCCESSFUL_EPISODES",
        total_episodes_attempted=num_attempted,
        num_episodes_succeeded=num_succeeded,
        num_episodes_skipped=num_skipped,
        k_shots=tuple(config.k_shots),
        seeds=tuple(config.seeds),
        aggregated_metrics=aggregated,
        episode_results=tuple(results),
        skipped_novel_classes=tuple(all_skipped),
    )

def evaluate_cross_dataset_comparison(
    *,
    source_dataset_id: int,
    target_dataset_id: int,
    source_known_bank: PrototypeBank,
    source_threshold: float,
    target_embeddings: ExtractedEmbeddings,
    target_labels: EdgeLabels,
    normal_label_config: NormalLabelConfig,
    k_shot: int = 5,
    seed: int = 42,
    target_support_ratio: float = 0.3,
) -> CrossDatasetPairedComparisonResult:
    if k_shot < 1:
        raise AppException(
            message="k_shot must be >= 1.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_K_SHOT",
        )

    rng = np.random.default_rng(seed)
    all_target_labels = _lookup_labels_for_flow_ids(target_labels, target_embeddings.flow_ids)
    known_norm_map = {normalize_label(c): c for c in source_known_bank.known_classes}

    by_class: dict[str, list[int]] = {}
    for fid, lbl in zip(target_embeddings.flow_ids.tolist(), all_target_labels, strict=True):
        by_class.setdefault(lbl, []).append(int(fid))

    support_pool_fids: list[int] = []
    reserved_query_fids: list[int] = []

    for cls_name in sorted(by_class.keys()):
        fids = np.array(sorted(by_class[cls_name]), dtype=np.int64)
        rng.shuffle(fids)
        if len(fids) < 2:
            reserved_query_fids.extend(fids.tolist())
            continue
        n_sup = max(1, min(round(len(fids) * target_support_ratio), len(fids) - 1))
        support_pool_fids.extend(fids[:n_sup].tolist())
        reserved_query_fids.extend(fids[n_sup:].tolist())

    if not reserved_query_fids:
        raise AppException(
            message="Target dataset has no reserved query flows for cross-dataset evaluation.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="EMPTY_EVALUATION_QUERIES",
        )

    reserved_query_arr = np.array(sorted(reserved_query_fids), dtype=np.int64)
    target_query_slice = _slice_extracted_embeddings(target_embeddings, reserved_query_arr)
    target_query_labels = _lookup_labels_for_flow_ids(target_labels, target_query_slice.flow_ids)

    query_is_novel = [normalize_label(lbl) not in known_norm_map for lbl in target_query_labels]
    try:
        resolved_normal = resolve_normal_labels(normal_label_config, target_query_labels)
    except AppException:
        resolved_normal = set()
    query_is_benign = [lbl in resolved_normal for lbl in target_query_labels]

    zs_batch = predict_stage_a(
        source_known_bank,
        target_query_slice,
        threshold=source_threshold,
        normal_label_config=normal_label_config,
    )
    zs_pred = [p.predicted_class if p.predicted_class is not None else "UNKNOWN" for p in zs_batch.predictions]
    zs_overall = compute_classification_metrics(
        target_query_labels,
        zs_pred,
        labels=sorted(set(target_query_labels) | set(zs_pred)),
    )
    zs_unknown = compute_unknown_detection_metrics(
        query_is_novel,
        [p.category == "UNKNOWN" for p in zs_batch.predictions],
        [-float(p.max_similarity) for p in zs_batch.predictions],
        y_is_benign=query_is_benign,
    )
    zero_shot_res = CrossDatasetEvaluationResult(
        mode="cross_dataset_zero_shot",
        source_dataset_id=source_dataset_id,
        target_dataset_id=target_dataset_id,
        k_shot=None,
        seed=seed,
        threshold=source_threshold,
        target_query_flow_ids=tuple(int(x) for x in target_query_slice.flow_ids.tolist()),
        target_support_flow_ids=(),
        overall_classification=zs_overall,
        target_known_classification=None,
        target_novel_classification=None,
        unknown_detection=zs_unknown,
        skipped_novel_classes=(),
    )

    support_pool_labels = _lookup_labels_for_flow_ids(target_labels, support_pool_fids)
    novel_pool_by_cls: dict[str, list[int]] = {}
    for fid, lbl in zip(support_pool_fids, support_pool_labels, strict=True):
        if normalize_label(lbl) not in known_norm_map:
            novel_pool_by_cls.setdefault(lbl, []).append(int(fid))

    selected_novel_support: list[int] = []
    eligible_novel: list[str] = []
    skipped_novel: list[SkippedNovelClass] = []
    for cls_name in sorted(novel_pool_by_cls.keys()):
        cls_fids = np.array(sorted(novel_pool_by_cls[cls_name]), dtype=np.int64)
        if len(cls_fids) < k_shot:
            skipped_novel.append(
                SkippedNovelClass(
                    class_name=cls_name,
                    available_count=len(cls_fids),
                    required_min_count=k_shot,
                    reason="INSUFFICIENT_TARGET_SUPPORT",
                )
            )
            continue
        rng.shuffle(cls_fids)
        selected_novel_support.extend(cls_fids[:k_shot].tolist())
        eligible_novel.append(cls_name)

    if selected_novel_support:
        novel_sup_slice = _slice_extracted_embeddings(target_embeddings, selected_novel_support)
        ep = AdaptationEpisodeContract(
            episode_id=f"cross_ds_{source_dataset_id}_to_{target_dataset_id}_k{k_shot}_s{seed}",
            seed=seed,
            k_shot=k_shot,
            known_support_flow_ids=np.empty((0,), dtype=np.int64),
            novel_support_flow_ids=novel_sup_slice.flow_ids.copy(),
            known_query_flow_ids=np.empty((0,), dtype=np.int64),
            novel_query_flow_ids=target_query_slice.flow_ids.copy(),
            eligible_novel_classes=tuple(eligible_novel),
            skipped_novel_classes=tuple(skipped_novel),
        )
        validate_episode_contract(ep)
        fs_bank = build_stage_b_prototype_bank(source_known_bank, novel_sup_slice, target_labels, ep)
        fs_batch = predict_stage_b(
            fs_bank,
            target_query_slice,
            threshold=source_threshold,
            normal_label_config=normal_label_config,
        )
    else:
        fs_batch = zs_batch

    fs_pred = [p.predicted_class if p.predicted_class is not None else "UNKNOWN" for p in fs_batch.predictions]
    fs_overall = compute_classification_metrics(
        target_query_labels,
        fs_pred,
        labels=sorted(set(target_query_labels) | set(fs_pred)),
    )

    known_indices = [i for i, is_nov in enumerate(query_is_novel) if not is_nov]
    novel_indices = [i for i, is_nov in enumerate(query_is_novel) if is_nov]

    target_known_cls = (
        compute_classification_metrics(
            [target_query_labels[i] for i in known_indices],
            [fs_pred[i] for i in known_indices],
        )
        if known_indices
        else None
    )
    target_novel_cls = (
        compute_classification_metrics(
            [target_query_labels[i] for i in novel_indices],
            [fs_pred[i] for i in novel_indices],
        )
        if novel_indices
        else None
    )
    fs_unknown = compute_unknown_detection_metrics(
        query_is_novel,
        [p.category == "UNKNOWN" for p in fs_batch.predictions],
        [-float(p.max_similarity) for p in fs_batch.predictions],
        y_is_benign=query_is_benign,
    )

    few_shot_res = CrossDatasetEvaluationResult(
        mode="cross_dataset_few_shot",
        source_dataset_id=source_dataset_id,
        target_dataset_id=target_dataset_id,
        k_shot=k_shot,
        seed=seed,
        threshold=source_threshold,
        target_query_flow_ids=tuple(int(x) for x in target_query_slice.flow_ids.tolist()),
        target_support_flow_ids=tuple(sorted(selected_novel_support)),
        overall_classification=fs_overall,
        target_known_classification=target_known_cls,
        target_novel_classification=target_novel_cls,
        unknown_detection=fs_unknown,
        skipped_novel_classes=tuple(skipped_novel),
    )

    return CrossDatasetPairedComparisonResult(
        source_dataset_id=source_dataset_id,
        target_dataset_id=target_dataset_id,
        target_query_flow_ids=zero_shot_res.target_query_flow_ids,
        zero_shot=zero_shot_res,
        few_shot=few_shot_res,
    )

def _to_json_safe(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return _clean_float(obj)
    if hasattr(obj, "__dataclass_fields__"):
        return _to_json_safe(asdict(obj))
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
    return obj

def record_evaluation_to_registry(
    registry: ExperimentRegistry,
    experiment_id: str,
    report: Any,
    *,
    stage_name: str,
    scalar_metrics: dict[str, float | int | str] | None = None,
    step: int = 0,
) -> Path:
    run_dir = registry.get_run_dir(experiment_id)
    safe_stage = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in stage_name)
    report_path = run_dir / f"evaluation_report_{safe_stage}.json"

    payload = _to_json_safe(report)
    tmp_path = report_path.with_name(f".{report_path.name}.{uuid.uuid4().hex}.tmp")
    try:
        tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(tmp_path, report_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)

    if scalar_metrics:
        registry.log_metrics(experiment_id, step=step, metrics=scalar_metrics)

    summary = registry.load_summary(experiment_id)
    existing_evals = dict((summary.get("metadata") or {}).get("evaluation_reports") or {})
    existing_evals[safe_stage] = report_path.name
    registry.update_status(
        experiment_id,
        summary.get("status", "completed"),
        metadata={"evaluation_reports": existing_evals},
    )
    return report_path
