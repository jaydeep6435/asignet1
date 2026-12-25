
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
from fastapi import status

from app.core.exceptions import AppException
from app.ml.continual_contracts import (
    IncrementalUpdateResult,
    RegisteredClassEntry,
    RegressionGateConfig,
)
from app.ml.embedding_extractor import ExtractedEmbeddings
from app.ml.evaluator import ClassificationMetrics, compute_classification_metrics
from app.ml.few_shot_episodes import NormalLabelConfig, resolve_normal_labels
from app.ml.graph_dataset import EdgeLabels
from app.ml.prototype_classifier import PrototypeBank
from app.ml.zero_day_detector import (
    DetectorPredictionBatch,
    predict_stage_a,
    predict_stage_b,
)

_FLOAT_TOL = 1e-12

@dataclass(frozen=True)
class GateCheckResult:

    gate_name: str
    status: Literal["PASS", "FAIL", "INCONCLUSIVE"]
    passed: bool
    observed_value: float | None
    threshold_value: float
    comparator: str
    reason: str

@dataclass(frozen=True)
class PerClassComparison:

    class_name: str
    is_normal_class: bool
    baseline_precision: float | None
    candidate_precision: float | None
    precision_delta: float | None
    baseline_recall: float | None
    candidate_recall: float | None
    recall_delta: float | None
    baseline_f1: float | None
    candidate_f1: float | None
    f1_delta: float | None
    support: int

@dataclass(frozen=True)
class ForgettingAnalysis:

    per_class: tuple[PerClassComparison, ...]
    recall_decreased_classes: tuple[str, ...]
    f1_decreased_classes: tuple[str, ...]
    improved_classes: tuple[str, ...]
    normal_traffic_regressed: bool

@dataclass(frozen=True)
class BankEvaluationSnapshot:

    bank_classes: tuple[str, ...]
    old_class_metrics: ClassificationMetrics | None
    overall_metrics: ClassificationMetrics
    benign_attack_rate: float | None
    benign_unknown_rate: float | None
    known_false_rejection_rate: float | None
    new_class_recall: float | None
    new_class_precision: float | None
    new_class_f1: float | None
    unknown_rate: float
    unknown_on_unadapted_rate: float | None
    num_old_queries: int
    num_new_class_queries: int
    num_normal_queries: int
    num_unadapted_unknown_queries: int
    undefined_reasons: dict[str, str]

@dataclass(frozen=True)
class VersionRegressionReport:

    decision: Literal["APPROVE", "REJECT", "INCONCLUSIVE"]
    passed: bool
    new_class_name: str
    threshold: float
    gate_results: tuple[GateCheckResult, ...]
    baseline_metrics: BankEvaluationSnapshot
    candidate_metrics: BankEvaluationSnapshot
    metric_deltas: dict[str, float | None]
    forgetting_analysis: ForgettingAnalysis
    failure_reasons: tuple[str, ...]
    undefined_reasons: dict[str, str]
    evaluation_flow_ids: tuple[int, ...]

def _validate_bank_compatibility(
    baseline_bank: PrototypeBank,
    candidate_bank: PrototypeBank,
    new_class_name: str,
) -> None:
    if baseline_bank.embedding_dim != candidate_bank.embedding_dim:
        raise AppException(
            message=(
                f"Embedding dimension mismatch between baseline ({baseline_bank.embedding_dim}) "
                f"and candidate ({candidate_bank.embedding_dim})."
            ),
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INCOMPATIBLE_PROTOTYPE_BANKS",
        )

    base_len = len(baseline_bank.class_names)
    if base_len == 0 or len(candidate_bank.class_names) <= base_len:
        raise AppException(
            message="Candidate PrototypeBank must preserve all baseline classes and add at least one class.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INCOMPATIBLE_PROTOTYPE_BANKS",
        )
    if candidate_bank.class_names[:base_len] != baseline_bank.class_names:
        raise AppException(
            message="Candidate PrototypeBank altered baseline class order or class names.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INCOMPATIBLE_PROTOTYPE_BANKS",
        )
    if not torch.allclose(candidate_bank.prototypes[:base_len], baseline_bank.prototypes, atol=1e-6):
        raise AppException(
            message="Candidate PrototypeBank mutated existing baseline prototypes.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INCOMPATIBLE_PROTOTYPE_BANKS",
        )
    if new_class_name in baseline_bank.class_names:
        raise AppException(
            message=f"new_class_name '{new_class_name}' already exists in baseline_bank.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_CANDIDATE_CLASS_MAPPING",
        )
    if new_class_name not in candidate_bank.class_names[base_len:]:
        raise AppException(
            message=f"new_class_name '{new_class_name}' was not found in candidate_bank.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_CANDIDATE_CLASS_MAPPING",
        )

def _resolve_evaluation_labels(
    evaluation_embeddings: ExtractedEmbeddings,
    edge_labels: EdgeLabels,
    support_flow_ids: set[int],
    *,
    baseline_classes: set[str],
    new_class_name: str,
    allow_unadapted_unknown: bool,
) -> list[str]:
    fids = evaluation_embeddings.flow_ids
    if len(fids) == 0:
        raise AppException(
            message="Evaluation dataset cannot be empty.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="EMPTY_EVALUATION_QUERIES",
        )
    if len(fids) != int(evaluation_embeddings.embeddings.shape[0]):
        raise AppException(
            message="evaluation_embeddings flow_ids length does not match embedding count.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="FLOW_ID_MISMATCH",
        )
    if np.unique(fids).size != len(fids):
        raise AppException(
            message="evaluation_embeddings contains duplicate flow_id entries.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="AMBIGUOUS_FLOW_TRACEABILITY",
        )
    if not torch.isfinite(evaluation_embeddings.embeddings).all():
        raise AppException(
            message="evaluation_embeddings contain NaN or Inf values.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="NON_FINITE_EMBEDDINGS",
        )

    overlap = {int(x) for x in fids.tolist()} & support_flow_ids
    if overlap:
        raise AppException(
            message=f"Evaluation flow_ids overlap with adaptation support flow_ids: {sorted(overlap)[:5]}.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="SUPPORT_QUERY_OVERLAP",
        )

    label_by_fid = {
        int(fid): lbl
        for fid, lbl in zip(edge_labels.flow_ids.tolist(), edge_labels.raw_labels, strict=True)
    }

    resolved: list[str] = []
    allowed_known = baseline_classes | {new_class_name}
    unexpected: list[str] = []

    for fid in fids.tolist():
        lbl = label_by_fid.get(int(fid))
        if lbl is None or not str(lbl).strip():
            raise AppException(
                message=f"Missing ground-truth label for evaluation flow_id {int(fid)}.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="MISSING_EVALUATION_LABELS",
            )
        lbl_str = str(lbl)
        if lbl_str not in allowed_known and not allow_unadapted_unknown:
            unexpected.append(lbl_str)
        resolved.append(lbl_str)

    if unexpected:
        raise AppException(
            message=f"Incompatible class labels in evaluation dataset: {sorted(set(unexpected))}.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INCOMPATIBLE_CLASS_MAPPING",
        )

    return resolved

def _score_bank_snapshot(
    *,
    bank: PrototypeBank,
    pred_batch: DetectorPredictionBatch,
    y_true: Sequence[str],
    baseline_classes: set[str],
    new_class_name: str,
    normal_classes: set[str],
) -> BankEvaluationSnapshot:
    undefined: dict[str, str] = {}
    preds = pred_batch.predictions

    old_indices = [i for i, lbl in enumerate(y_true) if lbl in baseline_classes]
    new_indices = [i for i, lbl in enumerate(y_true) if lbl == new_class_name]
    normal_indices = [i for i, lbl in enumerate(y_true) if lbl in normal_classes]
    unadapted_indices = [
        i for i, lbl in enumerate(y_true) if lbl not in baseline_classes and lbl != new_class_name
    ]

    overall_y_pred = [p.predicted_class if p.predicted_class is not None else "UNKNOWN" for p in preds]
    overall_metrics = compute_classification_metrics(
        y_true,
        overall_y_pred,
        labels=sorted(set(y_true) | set(overall_y_pred)),
    )
    for k, v in overall_metrics.undefined_reasons.items():
        undefined[f"overall.{k}"] = v

    if old_indices:
        old_true = [y_true[i] for i in old_indices]
        old_pred = [overall_y_pred[i] for i in old_indices]
        old_labels = tuple(sorted(baseline_classes))
        old_metrics: ClassificationMetrics | None = compute_classification_metrics(
            old_true,
            old_pred,
            labels=old_labels,
        )
        for k, v in old_metrics.undefined_reasons.items():
            undefined[f"old.{k}"] = v
        old_rej = float(np.mean([preds[i].category == "UNKNOWN" for i in old_indices]))
    else:
        old_metrics = None
        old_rej = None
        undefined["old_class_metrics"] = "Zero old-class queries in evaluation set"
        undefined["known_false_rejection_rate"] = "Zero old-class queries in evaluation set"

    if normal_indices:
        benign_attack_rate: float | None = float(
            np.mean([preds[i].category in {"KNOWN_ATTACK", "NOVEL_ATTACK"} for i in normal_indices])
        )
        benign_unknown_rate: float | None = float(
            np.mean([preds[i].category == "UNKNOWN" for i in normal_indices])
        )
    else:
        benign_attack_rate = None
        benign_unknown_rate = None
        undefined["benign_attack_rate"] = "Zero ground-truth normal queries in evaluation set"
        undefined["benign_unknown_rate"] = "Zero ground-truth normal queries in evaluation set"

    if new_indices:
        new_tp = sum(
            1
            for i in new_indices
            if preds[i].predicted_class == new_class_name and preds[i].category == "NOVEL_ATTACK"
        )
        new_recall: float | None = float(new_tp / len(new_indices))
    else:
        new_tp = 0
        new_recall = None
        undefined["new_class_recall"] = f"Zero ground-truth queries for new class '{new_class_name}'"

    pred_new_count = sum(1 for p in preds if p.predicted_class == new_class_name)
    if pred_new_count > 0:
        new_precision: float | None = float(new_tp / pred_new_count)
    else:
        new_precision = None
        undefined["new_class_precision"] = f"Zero predictions emitted for new class '{new_class_name}'"

    if new_recall is not None and new_precision is not None and (new_recall + new_precision) > 0.0:
        new_f1: float | None = float(2.0 * new_precision * new_recall / (new_precision + new_recall))
    else:
        new_f1 = None
        undefined["new_class_f1"] = "Requires positive new-class precision and recall"

    unknown_rate = float(np.mean([p.category == "UNKNOWN" for p in preds]))
    if unadapted_indices:
        unk_unadapted_rate: float | None = float(
            np.mean([preds[i].category == "UNKNOWN" for i in unadapted_indices])
        )
    else:
        unk_unadapted_rate = None

    return BankEvaluationSnapshot(
        bank_classes=bank.class_names,
        old_class_metrics=old_metrics,
        overall_metrics=overall_metrics,
        benign_attack_rate=benign_attack_rate,
        benign_unknown_rate=benign_unknown_rate,
        known_false_rejection_rate=old_rej,
        new_class_recall=new_recall,
        new_class_precision=new_precision,
        new_class_f1=new_f1,
        unknown_rate=unknown_rate,
        unknown_on_unadapted_rate=unk_unadapted_rate,
        num_old_queries=len(old_indices),
        num_new_class_queries=len(new_indices),
        num_normal_queries=len(normal_indices),
        num_unadapted_unknown_queries=len(unadapted_indices),
        undefined_reasons=undefined,
    )

def _diff_opt(a: float | None, b: float | None) -> float | None:
    if a is None or b is None:
        return None
    return float(a - b)

def _build_forgetting_analysis(
    baseline: BankEvaluationSnapshot,
    candidate: BankEvaluationSnapshot,
    *,
    baseline_classes: tuple[str, ...],
    normal_classes: set[str],
) -> ForgettingAnalysis:
    comparisons: list[PerClassComparison] = []
    recall_decreased: list[str] = []
    f1_decreased: list[str] = []
    improved: list[str] = []
    normal_regressed = False

    base_pc = baseline.old_class_metrics.per_class if baseline.old_class_metrics else {}
    cand_pc = candidate.old_class_metrics.per_class if candidate.old_class_metrics else {}

    for cls_name in baseline_classes:
        b_info = base_pc.get(cls_name) or {}
        c_info = cand_pc.get(cls_name) or {}

        bp = b_info.get("precision")
        cp = c_info.get("precision")
        br = b_info.get("recall")
        cr = c_info.get("recall")
        bf = b_info.get("f1")
        cf = c_info.get("f1")
        sup = int(b_info.get("support") or 0)

        p_delta = _diff_opt(float(cp) if cp is not None else None, float(bp) if bp is not None else None)
        r_delta = _diff_opt(float(cr) if cr is not None else None, float(br) if br is not None else None)
        f_delta = _diff_opt(float(cf) if cf is not None else None, float(bf) if bf is not None else None)

        is_norm = cls_name in normal_classes
        if r_delta is not None and r_delta < -_FLOAT_TOL:
            recall_decreased.append(cls_name)
            if is_norm:
                normal_regressed = True
        if f_delta is not None and f_delta < -_FLOAT_TOL:
            f1_decreased.append(cls_name)
            if is_norm:
                normal_regressed = True
        if (f_delta is not None and f_delta > _FLOAT_TOL) or (
            r_delta is not None and r_delta > _FLOAT_TOL
        ):
            improved.append(cls_name)

        comparisons.append(
            PerClassComparison(
                class_name=cls_name,
                is_normal_class=is_norm,
                baseline_precision=float(bp) if bp is not None else None,
                candidate_precision=float(cp) if cp is not None else None,
                precision_delta=p_delta,
                baseline_recall=float(br) if br is not None else None,
                candidate_recall=float(cr) if cr is not None else None,
                recall_delta=r_delta,
                baseline_f1=float(bf) if bf is not None else None,
                candidate_f1=float(cf) if cf is not None else None,
                f1_delta=f_delta,
                support=sup,
            )
        )

    benign_atk_delta = _diff_opt(candidate.benign_attack_rate, baseline.benign_attack_rate)
    benign_unk_delta = _diff_opt(candidate.benign_unknown_rate, baseline.benign_unknown_rate)
    if (benign_atk_delta is not None and benign_atk_delta > _FLOAT_TOL) or (
        benign_unk_delta is not None and benign_unk_delta > _FLOAT_TOL
    ):
        normal_regressed = True

    return ForgettingAnalysis(
        per_class=tuple(comparisons),
        recall_decreased_classes=tuple(recall_decreased),
        f1_decreased_classes=tuple(f1_decreased),
        improved_classes=tuple(improved),
        normal_traffic_regressed=normal_regressed,
    )

def _validate_provenance_and_extract_support_ids(
    *,
    candidate_bank: PrototypeBank,
    new_class_name: str,
    update_result: IncrementalUpdateResult | None,
    class_registry: tuple[RegisteredClassEntry, ...] | None,
) -> set[int]:
    if update_result is None and class_registry is None:
        raise AppException(
            message=(
                "Verifiable support provenance is required: provide update_result or "
                "a validated class_registry with support_flow_ids."
            ),
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="MISSING_PROVENANCE",
        )

    authoritative_fids: set[int] = set()

    if update_result is not None:
        if not update_result.success:
            raise AppException(
                message="Cannot evaluate a failed IncrementalUpdateResult.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="PROVENANCE_MISMATCH",
            )
        if update_result.added_class_name != new_class_name:
            raise AppException(
                message=(
                    f"update_result.added_class_name '{update_result.added_class_name}' "
                    f"does not match new_class_name '{new_class_name}'."
                ),
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="PROVENANCE_MISMATCH",
            )

        up_bank = update_result.updated_bank
        if (
            up_bank.class_names != candidate_bank.class_names
            or up_bank.known_classes != candidate_bank.known_classes
            or up_bank.novel_classes != candidate_bank.novel_classes
            or up_bank.embedding_dim != candidate_bank.embedding_dim
            or up_bank.support_counts != candidate_bank.support_counts
        ):
            raise AppException(
                message="update_result.updated_bank metadata does not match candidate_bank.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="PROVENANCE_MISMATCH",
            )
        if (
            up_bank.prototypes.shape != candidate_bank.prototypes.shape
            or up_bank.prototypes.dtype != candidate_bank.prototypes.dtype
            or not torch.allclose(up_bank.prototypes, candidate_bank.prototypes, atol=1e-6)
        ):
            raise AppException(
                message="update_result.updated_bank prototype tensors do not match candidate_bank.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="PROVENANCE_MISMATCH",
            )

        if (
            len(update_result.support_flow_ids) == 0
            or len(set(update_result.support_flow_ids)) != len(update_result.support_flow_ids)
            or update_result.support_count != len(update_result.support_flow_ids)
        ):
            raise AppException(
                message="update_result contains missing or inconsistent support_flow_ids.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="PROVENANCE_MISMATCH",
            )
        authoritative_fids.update(int(x) for x in update_result.support_flow_ids)
        for entry in update_result.updated_registry:
            authoritative_fids.update(int(x) for x in entry.support_flow_ids)

    if class_registry is not None:
        if update_result is not None and update_result.updated_registry != class_registry:
            raise AppException(
                message="Supplied class_registry does not match update_result.updated_registry.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="PROVENANCE_MISMATCH",
            )
        if len(class_registry) != len(candidate_bank.class_names):
            raise AppException(
                message="class_registry length does not match candidate_bank classes.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="PROVENANCE_MISMATCH",
            )
        new_entry_found = False
        seen_names: set[str] = set()
        seen_ids: set[int] = set()
        for entry in class_registry:
            if entry.class_name in seen_names or entry.class_id in seen_ids:
                raise AppException(
                    message="Duplicate class entry in class_registry.",
                    status_code=status.HTTP_400_BAD_REQUEST,
                    error_code="PROVENANCE_MISMATCH",
                )
            seen_names.add(entry.class_name)
            seen_ids.add(entry.class_id)
            if (
                entry.prototype_index < 0
                or entry.prototype_index >= len(candidate_bank.class_names)
                or candidate_bank.class_names[entry.prototype_index] != entry.class_name
            ):
                raise AppException(
                    message="class_registry entry does not align with candidate_bank class_names.",
                    status_code=status.HTTP_400_BAD_REQUEST,
                    error_code="PROVENANCE_MISMATCH",
                )
            if entry.class_name == new_class_name:
                new_entry_found = True
                if (
                    len(entry.support_flow_ids) == 0
                    or len(set(entry.support_flow_ids)) != len(entry.support_flow_ids)
                    or len(entry.support_flow_ids) != entry.support_count
                    or entry.support_count != int(candidate_bank.support_counts.get(new_class_name, -1))
                ):
                    raise AppException(
                        message=f"Missing or inconsistent support_flow_ids in registry for '{new_class_name}'.",
                        status_code=status.HTTP_400_BAD_REQUEST,
                        error_code="PROVENANCE_MISMATCH",
                    )
            authoritative_fids.update(int(x) for x in entry.support_flow_ids)

        if not new_entry_found:
            raise AppException(
                message=f"class_registry is missing entry for '{new_class_name}'.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="PROVENANCE_MISMATCH",
            )

    return authoritative_fids

def evaluate_forgetting_and_regression(
    *,
    baseline_bank: PrototypeBank,
    candidate_bank: PrototypeBank,
    new_class_name: str,
    evaluation_embeddings: ExtractedEmbeddings,
    edge_labels: EdgeLabels,
    threshold: float,
    normal_label_config: NormalLabelConfig,
    gate_config: RegressionGateConfig | None = None,
    support_flow_ids: Sequence[int] = (),
    update_result: IncrementalUpdateResult | None = None,
    class_registry: tuple[RegisteredClassEntry, ...] | None = None,
) -> VersionRegressionReport:
    if not math.isfinite(threshold):
        raise AppException(
            message="Threshold must be finite.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_THRESHOLD",
        )

    cfg = gate_config or RegressionGateConfig()
    _validate_bank_compatibility(baseline_bank, candidate_bank, new_class_name)

    resolved_normal = resolve_normal_labels(normal_label_config, baseline_bank.class_names)
    combined_support_fids = _validate_provenance_and_extract_support_ids(
        candidate_bank=candidate_bank,
        new_class_name=new_class_name,
        update_result=update_result,
        class_registry=class_registry,
    )
    combined_support_fids.update(int(x) for x in support_flow_ids)

    baseline_class_set = set(baseline_bank.class_names)
    y_true = _resolve_evaluation_labels(
        evaluation_embeddings,
        edge_labels,
        combined_support_fids,
        baseline_classes=baseline_class_set,
        new_class_name=new_class_name,
        allow_unadapted_unknown=cfg.allow_unadapted_unknown_queries,
    )

    if len(baseline_bank.novel_classes) == 0:
        baseline_preds = predict_stage_a(
            baseline_bank,
            evaluation_embeddings,
            threshold=threshold,
            normal_label_config=normal_label_config,
        )
    else:
        baseline_preds = predict_stage_b(
            baseline_bank,
            evaluation_embeddings,
            threshold=threshold,
            normal_label_config=normal_label_config,
        )

    candidate_preds = predict_stage_b(
        candidate_bank,
        evaluation_embeddings,
        threshold=threshold,
        normal_label_config=normal_label_config,
    )

    baseline_snap = _score_bank_snapshot(
        bank=baseline_bank,
        pred_batch=baseline_preds,
        y_true=y_true,
        baseline_classes=baseline_class_set,
        new_class_name=new_class_name,
        normal_classes=resolved_normal,
    )
    candidate_snap = _score_bank_snapshot(
        bank=candidate_bank,
        pred_batch=candidate_preds,
        y_true=y_true,
        baseline_classes=baseline_class_set,
        new_class_name=new_class_name,
        normal_classes=resolved_normal,
    )

    base_old_f1 = baseline_snap.old_class_metrics.macro_f1 if baseline_snap.old_class_metrics else None
    cand_old_f1 = candidate_snap.old_class_metrics.macro_f1 if candidate_snap.old_class_metrics else None
    old_f1_drop = _diff_opt(base_old_f1, cand_old_f1)

    base_old_bal = baseline_snap.old_class_metrics.balanced_accuracy if baseline_snap.old_class_metrics else None
    cand_old_bal = candidate_snap.old_class_metrics.balanced_accuracy if candidate_snap.old_class_metrics else None
    old_bal_drop = _diff_opt(base_old_bal, cand_old_bal)

    benign_atk_inc = _diff_opt(candidate_snap.benign_attack_rate, baseline_snap.benign_attack_rate)
    known_frr_inc = _diff_opt(
        candidate_snap.known_false_rejection_rate,
        baseline_snap.known_false_rejection_rate,
    )

    gate_results: list[GateCheckResult] = []
    failure_reasons: list[str] = []
    report_undefined: dict[str, str] = {}
    for k, v in baseline_snap.undefined_reasons.items():
        report_undefined[f"baseline.{k}"] = v
    for k, v in candidate_snap.undefined_reasons.items():
        report_undefined[f"candidate.{k}"] = v

    if old_f1_drop is None:
        reason = "Old-class Macro-F1 is undefined; cannot verify old-class retention gate."
        gate_results.append(
            GateCheckResult(
                gate_name="old_macro_f1_retention",
                status="INCONCLUSIVE",
                passed=False,
                observed_value=None,
                threshold_value=cfg.max_old_macro_f1_drop,
                comparator="<=",
                reason=reason,
            )
        )
        failure_reasons.append(reason)
    elif old_f1_drop <= cfg.max_old_macro_f1_drop + _FLOAT_TOL:
        gate_results.append(
            GateCheckResult(
                gate_name="old_macro_f1_retention",
                status="PASS",
                passed=True,
                observed_value=old_f1_drop,
                threshold_value=cfg.max_old_macro_f1_drop,
                comparator="<=",
                reason=f"Old-class Macro-F1 drop {old_f1_drop:.4f} <= {cfg.max_old_macro_f1_drop:.4f}.",
            )
        )
    else:
        reason = (
            f"Old-class Macro-F1 drop {old_f1_drop:.4f} exceeds max allowed "
            f"{cfg.max_old_macro_f1_drop:.4f}."
        )
        gate_results.append(
            GateCheckResult(
                gate_name="old_macro_f1_retention",
                status="FAIL",
                passed=False,
                observed_value=old_f1_drop,
                threshold_value=cfg.max_old_macro_f1_drop,
                comparator="<=",
                reason=reason,
            )
        )
        failure_reasons.append(reason)

    if benign_atk_inc is None:
        reason = "Benign-as-attack rate is undefined; cannot verify false-alarm gate."
        gate_results.append(
            GateCheckResult(
                gate_name="benign_as_attack_control",
                status="INCONCLUSIVE",
                passed=False,
                observed_value=None,
                threshold_value=cfg.max_benign_attack_increase,
                comparator="<=",
                reason=reason,
            )
        )
        failure_reasons.append(reason)
    elif benign_atk_inc <= cfg.max_benign_attack_increase + _FLOAT_TOL:
        gate_results.append(
            GateCheckResult(
                gate_name="benign_as_attack_control",
                status="PASS",
                passed=True,
                observed_value=benign_atk_inc,
                threshold_value=cfg.max_benign_attack_increase,
                comparator="<=",
                reason=(
                    f"Benign-as-attack increase {benign_atk_inc:.4f} <= "
                    f"{cfg.max_benign_attack_increase:.4f}."
                ),
            )
        )
    else:
        reason = (
            f"Benign-as-attack increase {benign_atk_inc:.4f} exceeds max allowed "
            f"{cfg.max_benign_attack_increase:.4f}."
        )
        gate_results.append(
            GateCheckResult(
                gate_name="benign_as_attack_control",
                status="FAIL",
                passed=False,
                observed_value=benign_atk_inc,
                threshold_value=cfg.max_benign_attack_increase,
                comparator="<=",
                reason=reason,
            )
        )
        failure_reasons.append(reason)

    if candidate_snap.new_class_recall is None:
        reason = f"New-class recall for '{new_class_name}' is undefined; zero evaluation queries."
        gate_results.append(
            GateCheckResult(
                gate_name="new_class_recognition",
                status="INCONCLUSIVE",
                passed=False,
                observed_value=None,
                threshold_value=cfg.min_new_class_recall,
                comparator=">=",
                reason=reason,
            )
        )
        failure_reasons.append(reason)
    elif candidate_snap.new_class_recall + _FLOAT_TOL >= cfg.min_new_class_recall:
        gate_results.append(
            GateCheckResult(
                gate_name="new_class_recognition",
                status="PASS",
                passed=True,
                observed_value=candidate_snap.new_class_recall,
                threshold_value=cfg.min_new_class_recall,
                comparator=">=",
                reason=(
                    f"New-class recall {candidate_snap.new_class_recall:.4f} >= "
                    f"{cfg.min_new_class_recall:.4f}."
                ),
            )
        )
    else:
        reason = (
            f"New-class recall {candidate_snap.new_class_recall:.4f} is below min required "
            f"{cfg.min_new_class_recall:.4f}."
        )
        gate_results.append(
            GateCheckResult(
                gate_name="new_class_recognition",
                status="FAIL",
                passed=False,
                observed_value=candidate_snap.new_class_recall,
                threshold_value=cfg.min_new_class_recall,
                comparator=">=",
                reason=reason,
            )
        )
        failure_reasons.append(reason)

    all_passed = all(g.passed for g in gate_results)
    has_fail = any(g.status == "FAIL" for g in gate_results)
    if all_passed:
        decision: Literal["APPROVE", "REJECT", "INCONCLUSIVE"] = "APPROVE"
    elif has_fail:
        decision = "REJECT"
    else:
        decision = "INCONCLUSIVE"

    forgetting = _build_forgetting_analysis(
        baseline_snap,
        candidate_snap,
        baseline_classes=baseline_bank.class_names,
        normal_classes=resolved_normal,
    )

    metric_deltas = {
        "old_macro_f1_drop": old_f1_drop,
        "old_balanced_accuracy_drop": old_bal_drop,
        "benign_attack_increase": benign_atk_inc,
        "known_false_rejection_increase": known_frr_inc,
        "new_class_recall": candidate_snap.new_class_recall,
    }

    return VersionRegressionReport(
        decision=decision,
        passed=all_passed,
        new_class_name=new_class_name,
        threshold=float(threshold),
        gate_results=tuple(gate_results),
        baseline_metrics=baseline_snap,
        candidate_metrics=candidate_snap,
        metric_deltas=metric_deltas,
        forgetting_analysis=forgetting,
        failure_reasons=tuple(failure_reasons),
        undefined_reasons=report_undefined,
        evaluation_flow_ids=tuple(int(x) for x in evaluation_embeddings.flow_ids.tolist()),
    )
