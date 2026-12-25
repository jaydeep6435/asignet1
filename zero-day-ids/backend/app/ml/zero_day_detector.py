
from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
from fastapi import status
from pydantic import BaseModel, Field

from app.core.exceptions import AppException
from app.ml.embedding_extractor import ExtractedEmbeddings
from app.ml.few_shot_episodes import NormalLabelConfig, resolve_normal_labels
from app.ml.prototype_classifier import PrototypeBank, classify_with_prototypes

PredictionCategory = Literal["NORMAL", "KNOWN_ATTACK", "UNKNOWN", "NOVEL_ATTACK"]

class ZeroDayDetectorConfig(BaseModel):

    target_false_rejection_rate: float = Field(default=0.05, ge=0.0, lt=1.0)
    normal_labels: NormalLabelConfig

@dataclass(frozen=True)
class ThresholdCalibrationResult:

    threshold: float
    target_false_rejection_rate: float
    actual_val_false_rejection_rate: float
    num_calibration_samples: int
    calibration_classes: tuple[str, ...]
    inequality: str = "max_similarity < threshold"

@dataclass(frozen=True)
class DetectorPrediction:

    flow_id: int | None
    category: PredictionCategory
    predicted_class: str | None
    max_similarity: float
    threshold: float

@dataclass(frozen=True)
class DetectorPredictionBatch:

    mode: Literal["stage_a", "stage_b"]
    threshold: float
    predictions: tuple[DetectorPrediction, ...]
    normal_classes_resolved: tuple[str, ...]

def calibrate_rejection_threshold(
    known_bank: PrototypeBank,
    val_embeddings: ExtractedEmbeddings | torch.Tensor,
    *,
    val_labels: Sequence[str] | None = None,
    target_false_rejection_rate: float = 0.05,
    withheld_classes: Iterable[str] = (),
) -> ThresholdCalibrationResult:
    if len(known_bank.novel_classes) > 0:
        raise AppException(
            message="Threshold calibration must use a Stage A known-only prototype bank.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="NOVEL_CLASSES_IN_CALIBRATION_BANK",
        )
    if not math.isfinite(target_false_rejection_rate) or not (0.0 <= target_false_rejection_rate < 1.0):
        raise AppException(
            message="target_false_rejection_rate must be finite and in [0.0, 1.0).",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_CALIBRATION_RATE",
        )

    val_preds = classify_with_prototypes(known_bank, val_embeddings)
    num_samples = len(val_preds.max_similarities)
    if num_samples == 0:
        raise AppException(
            message="Cannot calibrate rejection threshold on empty validation data.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="EMPTY_CALIBRATION_DATA",
        )

    if val_labels is not None:
        if len(val_labels) != num_samples:
            raise AppException(
                message="val_labels length must match validation embedding count.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="CALIBRATION_LABEL_MISMATCH",
            )
        withheld_set = {str(c) for c in withheld_classes}
        if withheld_set and any(str(lbl) in withheld_set for lbl in val_labels):
            raise AppException(
                message="Withheld zero-day class detected in validation calibration labels.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="WITHHELD_CLASS_IN_CALIBRATION",
            )
        calibration_classes = tuple(sorted({str(lbl) for lbl in val_labels}))
    else:
        calibration_classes = known_bank.known_classes

    sorted_sims = np.sort(val_preds.max_similarities.astype(np.float64))
    reject_idx = min(math.floor(target_false_rejection_rate * num_samples), num_samples - 1)
    threshold = float(sorted_sims[reject_idx])
    actual_frr = float(np.mean(val_preds.max_similarities < threshold))

    return ThresholdCalibrationResult(
        threshold=threshold,
        target_false_rejection_rate=float(target_false_rejection_rate),
        actual_val_false_rejection_rate=actual_frr,
        num_calibration_samples=num_samples,
        calibration_classes=calibration_classes,
    )

def predict_stage_a(
    known_bank: PrototypeBank,
    query_embeddings: ExtractedEmbeddings | torch.Tensor,
    *,
    threshold: float,
    normal_label_config: NormalLabelConfig,
) -> DetectorPredictionBatch:
    if len(known_bank.novel_classes) > 0:
        raise AppException(
            message="Stage A discovery cannot use a prototype bank containing novel classes.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="STAGE_A_CONTAINS_NOVEL_CLASSES",
        )
    if not math.isfinite(threshold):
        raise AppException(
            message="Rejection threshold must be finite.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_THRESHOLD",
        )

    resolved_normal = resolve_normal_labels(normal_label_config, known_bank.known_classes)
    proto_res = classify_with_prototypes(known_bank, query_embeddings)

    predictions: list[DetectorPrediction] = []
    fids = proto_res.flow_ids
    for idx, (nearest_cls, sim) in enumerate(
        zip(proto_res.predicted_classes, proto_res.max_similarities.tolist(), strict=True)
    ):
        fid = int(fids[idx]) if fids is not None else None
        sim_f = float(sim)
        if sim_f < threshold:
            predictions.append(
                DetectorPrediction(
                    flow_id=fid,
                    category="UNKNOWN",
                    predicted_class=None,
                    max_similarity=sim_f,
                    threshold=float(threshold),
                )
            )
        elif nearest_cls in resolved_normal:
            predictions.append(
                DetectorPrediction(
                    flow_id=fid,
                    category="NORMAL",
                    predicted_class=nearest_cls,
                    max_similarity=sim_f,
                    threshold=float(threshold),
                )
            )
        else:
            predictions.append(
                DetectorPrediction(
                    flow_id=fid,
                    category="KNOWN_ATTACK",
                    predicted_class=nearest_cls,
                    max_similarity=sim_f,
                    threshold=float(threshold),
                )
            )

    return DetectorPredictionBatch(
        mode="stage_a",
        threshold=float(threshold),
        predictions=tuple(predictions),
        normal_classes_resolved=tuple(sorted(resolved_normal)),
    )

def predict_stage_b(
    stage_b_bank: PrototypeBank,
    query_embeddings: ExtractedEmbeddings | torch.Tensor,
    *,
    threshold: float,
    normal_label_config: NormalLabelConfig,
) -> DetectorPredictionBatch:
    if not math.isfinite(threshold):
        raise AppException(
            message="Rejection threshold must be finite.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_THRESHOLD",
        )

    resolved_normal = resolve_normal_labels(normal_label_config, stage_b_bank.known_classes)
    novel_set = set(stage_b_bank.novel_classes)
    proto_res = classify_with_prototypes(stage_b_bank, query_embeddings)

    predictions: list[DetectorPrediction] = []
    fids = proto_res.flow_ids
    for idx, (nearest_cls, sim) in enumerate(
        zip(proto_res.predicted_classes, proto_res.max_similarities.tolist(), strict=True)
    ):
        fid = int(fids[idx]) if fids is not None else None
        sim_f = float(sim)
        if sim_f < threshold:
            predictions.append(
                DetectorPrediction(
                    flow_id=fid,
                    category="UNKNOWN",
                    predicted_class=None,
                    max_similarity=sim_f,
                    threshold=float(threshold),
                )
            )
        elif nearest_cls in resolved_normal:
            predictions.append(
                DetectorPrediction(
                    flow_id=fid,
                    category="NORMAL",
                    predicted_class=nearest_cls,
                    max_similarity=sim_f,
                    threshold=float(threshold),
                )
            )
        elif nearest_cls in novel_set:
            predictions.append(
                DetectorPrediction(
                    flow_id=fid,
                    category="NOVEL_ATTACK",
                    predicted_class=nearest_cls,
                    max_similarity=sim_f,
                    threshold=float(threshold),
                )
            )
        else:
            predictions.append(
                DetectorPrediction(
                    flow_id=fid,
                    category="KNOWN_ATTACK",
                    predicted_class=nearest_cls,
                    max_similarity=sim_f,
                    threshold=float(threshold),
                )
            )

    return DetectorPredictionBatch(
        mode="stage_b",
        threshold=float(threshold),
        predictions=tuple(predictions),
        normal_classes_resolved=tuple(sorted(resolved_normal)),
    )
