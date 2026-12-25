
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from app.ml.experimental.m463_multimodal_prototypes import (
    MultiModalPrototypeBank,
    score_multimodal_prototypes,
)

CalibrationMode = Literal["global", "class_aware", "similarity_margin"]

@dataclass(frozen=True)
class M463CalibrationResult:

    mode: CalibrationMode
    global_threshold: float
    class_thresholds: dict[str, float]
    margin_threshold: float
    target_false_rejection_rate: float
    actual_val_false_rejection_rate: float
    num_validation_samples: int

@dataclass(frozen=True)
class M463PredictionResult:

    predicted_classes: tuple[str, ...]
    predicted_categories: tuple[str, ...]
    max_similarities: np.ndarray
    second_similarities: np.ndarray
    margins: np.ndarray
    similarity_matrix: np.ndarray
    class_names: tuple[str, ...]

def calibrate_m463_rejection(
    *,
    bank: MultiModalPrototypeBank,
    val_embeddings: torch.Tensor,
    val_labels: Sequence[str],
    mode: CalibrationMode = "global",
    target_false_rejection_rate: float = 0.05,
    margin_quantile: float = 0.05,
) -> M463CalibrationResult:
    if not (0.0 < target_false_rejection_rate < 1.0):
        raise ValueError("target_false_rejection_rate must be in (0, 1).")

    sims = score_multimodal_prototypes(bank, val_embeddings)
    val_lbl_arr = np.asarray([str(x) for x in val_labels])
    if len(val_lbl_arr) != sims.shape[0] or sims.shape[0] == 0:
        raise ValueError("Validation embeddings and labels must be non-empty and aligned.")

    sorted_sims = np.sort(sims, axis=1)
    max_sims = sorted_sims[:, -1]
    second_sims = sorted_sims[:, -2] if sims.shape[1] >= 2 else np.zeros_like(max_sims)
    margins = max_sims - second_sims
    argmax_idx = sims.argmax(axis=1)

    global_thresh = float(np.quantile(max_sims, target_false_rejection_rate))
    class_thresholds: dict[str, float] = {}
    margin_thresh = 0.0

    if mode == "global":
        class_thresholds = {cls: global_thresh for cls in bank.class_names}
    elif mode == "class_aware":
        for c_idx, cls in enumerate(bank.class_names):
            cls_mask = val_lbl_arr == cls
            if np.any(cls_mask):
                cls_scores = sims[cls_mask, c_idx]
                class_thresholds[cls] = float(np.quantile(cls_scores, target_false_rejection_rate))
            else:
                class_thresholds[cls] = global_thresh
    elif mode == "similarity_margin":
        class_thresholds = {cls: global_thresh for cls in bank.class_names}
        correct_mask = np.array(
            [bank.class_names[int(argmax_idx[i])] == val_lbl_arr[i] for i in range(len(val_lbl_arr))],
            dtype=bool,
        )
        margin_pool = margins[correct_mask] if np.any(correct_mask) else margins
        margin_thresh = float(np.quantile(margin_pool, margin_quantile))
    else:
        raise ValueError(f"Unsupported calibration mode: {mode}")

    cal = M463CalibrationResult(
        mode=mode,
        global_threshold=global_thresh,
        class_thresholds=class_thresholds,
        margin_threshold=margin_thresh,
        target_false_rejection_rate=target_false_rejection_rate,
        actual_val_false_rejection_rate=0.0,
        num_validation_samples=int(sims.shape[0]),
    )
    val_pred = predict_m463(bank=bank, query_embeddings=val_embeddings, calibration=cal)
    actual_frr = float(np.mean([cat == "UNKNOWN" for cat in val_pred.predicted_categories]))

    return M463CalibrationResult(
        mode=mode,
        global_threshold=global_thresh,
        class_thresholds=class_thresholds,
        margin_threshold=margin_thresh,
        target_false_rejection_rate=target_false_rejection_rate,
        actual_val_false_rejection_rate=actual_frr,
        num_validation_samples=int(sims.shape[0]),
    )

def predict_m463(
    *,
    bank: MultiModalPrototypeBank,
    query_embeddings: torch.Tensor,
    calibration: M463CalibrationResult,
) -> M463PredictionResult:
    sims = score_multimodal_prototypes(bank, query_embeddings)
    sorted_sims = np.sort(sims, axis=1)
    max_sims = sorted_sims[:, -1]
    second_sims = sorted_sims[:, -2] if sims.shape[1] >= 2 else np.zeros_like(max_sims)
    margins = max_sims - second_sims
    argmax_idx = sims.argmax(axis=1)

    pred_classes: list[str] = []
    pred_cats: list[str] = []
    for i in range(sims.shape[0]):
        top_cls = bank.class_names[int(argmax_idx[i])]
        top_sim = float(max_sims[i])
        margin = float(margins[i])

        if calibration.mode == "global":
            rejected = top_sim < calibration.global_threshold
        elif calibration.mode == "class_aware":
            cls_thresh = calibration.class_thresholds.get(top_cls, calibration.global_threshold)
            rejected = top_sim < cls_thresh
        elif calibration.mode == "similarity_margin":
            rejected = (top_sim < calibration.global_threshold) or (
                margin < calibration.margin_threshold
            )
        else:
            raise ValueError(f"Unsupported calibration mode: {calibration.mode}")

        if rejected:
            pred_classes.append("UNKNOWN")
            pred_cats.append("UNKNOWN")
        elif top_cls == bank.normal_class:
            pred_classes.append(top_cls)
            pred_cats.append("NORMAL")
        else:
            pred_classes.append(top_cls)
            pred_cats.append("KNOWN_ATTACK")

    return M463PredictionResult(
        predicted_classes=tuple(pred_classes),
        predicted_categories=tuple(pred_cats),
        max_similarities=max_sims,
        second_similarities=second_sims,
        margins=margins,
        similarity_matrix=sims,
        class_names=bank.class_names,
    )

def compute_m463_evaluation_metrics(
    *,
    prediction: M463PredictionResult,
    true_labels: Sequence[str],
    class_names: tuple[str, ...],
    normal_class: str = "BENIGN",
    edges_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    y_true = np.asarray([str(x) for x in true_labels])
    y_pred = np.asarray(prediction.predicted_classes)
    n_total = len(y_true)

    pred_cols = [*class_names, "UNKNOWN"]
    confusion: dict[str, dict[str, int]] = {}
    for t_cls in class_names:
        t_mask = y_true == t_cls
        if not np.any(t_mask):
            continue
        confusion[t_cls] = {p_cls: int(np.sum(t_mask & (y_pred == p_cls))) for p_cls in pred_cols}

    per_class: dict[str, dict[str, Any]] = {}
    f1_values: list[float] = []
    for cls in class_names:
        support = int(np.sum(y_true == cls))
        tp = int(np.sum((y_true == cls) & (y_pred == cls)))
        fp = int(np.sum((y_true != cls) & (y_pred == cls)))
        fn = int(np.sum((y_true == cls) & (y_pred != cls)))
        precision = float(tp / (tp + fp)) if (tp + fp) > 0 else None
        recall = float(tp / (tp + fn)) if (tp + fn) > 0 else None
        if precision is not None and recall is not None and (precision + recall) > 0:
            f1 = float(2 * precision * recall / (precision + recall))
        elif support > 0 and (tp + fp + fn) > 0:
            f1 = 0.0
        else:
            f1 = None
        if support > 0 and f1 is not None:
            f1_values.append(f1)
        per_class[cls] = {
            "support": support,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }

    present_classes = [c for c in class_names if np.any(y_true == c)]
    if len(present_classes) >= 2 and len(f1_values) == len(present_classes):
        macro_f1: float | None = float(np.mean(f1_values))
        macro_f1_reason = None
    else:
        macro_f1 = None
        macro_f1_reason = "Fewer than 2 true classes present in evaluation cohort."

    benign_mask = y_true == normal_class
    benign_total = int(np.sum(benign_mask))
    if benign_total > 0:
        benign_non_benign = int(np.sum(benign_mask & (y_pred != normal_class)))
        benign_known_attack_fp = int(
            np.sum(benign_mask & (y_pred != normal_class) & (y_pred != "UNKNOWN"))
        )
        benign_unknown_rej = int(np.sum(benign_mask & (y_pred == "UNKNOWN")))
        benign_fpr: float | None = float(benign_non_benign / benign_total)
        benign_attack_fpr: float | None = float(benign_known_attack_fp / benign_total)
        benign_unknown_rate: float | None = float(benign_unknown_rej / benign_total)
    else:
        benign_fpr = None
        benign_attack_fpr = None
        benign_unknown_rate = None

    unknown_rate = float(np.mean(y_pred == "UNKNOWN")) if n_total > 0 else 0.0

    if benign_total > 0 and benign_total < n_total:
        y_bin = (y_true != normal_class).astype(np.int64)
        benign_idx = class_names.index(normal_class)
        atk_indices = [i for i in range(len(class_names)) if i != benign_idx]
        atk_score = prediction.similarity_matrix[:, atk_indices].max(axis=1) - prediction.similarity_matrix[:, benign_idx]
        auroc: float | None = float(roc_auc_score(y_bin, atk_score))
        auroc_reason = None
    else:
        auroc = None
        auroc_reason = "Only one binary class (BENIGN-only or Attack-only) present in evaluation cohort."

    protocol_breakdown: dict[str, dict[str, int]] = {}
    port_breakdown: dict[str, dict[str, int]] = {}
    if edges_df is not None:
        if "protocol" in edges_df.columns:
            protos = edges_df["protocol"].astype(str).values
            for proto in sorted(set(protos.tolist())):
                pm = protos == proto
                protocol_breakdown[proto] = {
                    p_cls: int(np.sum(pm & (y_pred == p_cls))) for p_cls in pred_cols
                }
        if "dst_port" in edges_df.columns:
            top_ports = edges_df["dst_port"].value_counts().head(6).index.tolist()
            ports = edges_df["dst_port"].values
            for port in top_ports:
                pm = ports == port
                port_breakdown[str(int(port))] = {
                    p_cls: int(np.sum(pm & (y_pred == p_cls))) for p_cls in pred_cols
                }

    return {
        "num_samples": n_total,
        "confusion_matrix": confusion,
        "per_class": per_class,
        "macro_f1": macro_f1,
        "macro_f1_reason": macro_f1_reason,
        "benign_non_benign_rate": benign_fpr,
        "benign_known_attack_fpr": benign_attack_fpr,
        "benign_unknown_rate": benign_unknown_rate,
        "unknown_rate": unknown_rate,
        "auroc": auroc,
        "auroc_reason": auroc_reason,
        "protocol_breakdown": protocol_breakdown,
        "top_dst_port_breakdown": port_breakdown,
    }
