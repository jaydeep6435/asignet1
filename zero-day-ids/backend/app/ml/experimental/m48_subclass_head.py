
from __future__ import annotations

import copy
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support
from torch import Tensor, nn

from app.ml.experimental.m47_supcon_trainer import supervised_contrastive_loss
from app.ml.experimental.m463_calibration import (
    M463CalibrationResult,
    M463PredictionResult,
    predict_m463,
)
from app.ml.experimental.m463_multimodal_prototypes import MultiModalPrototypeBank
from app.ml.prototype_classifier import l2_normalize_embeddings

BF_CLASS = "Web Attack \u2013 Brute Force"
XSS_CLASS = "Web Attack \u2013 XSS"

class SubclassProjectionHead(nn.Module):

    def __init__(
        self,
        in_dim: int = 64,
        hidden_dim: int = 64,
        out_dim: int = 32,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: Tensor) -> Tensor:
        return l2_normalize_embeddings(self.net(x))

@dataclass(frozen=True)
class M48SubclassConfig:

    in_dim: int = 64
    hidden_dim: int = 64
    out_dim: int = 32
    dropout: float = 0.15
    temperature: float = 0.10
    proto_margin_weight: float = 0.5
    proto_cosine_ceiling: float = 0.30
    learning_rate: float = 1e-3
    weight_decay: float = 1e-2
    max_epochs: int = 60
    early_stopping_patience: int = 12
    batch_size_per_class: int = 64
    grad_clip_norm: float = 2.0
    seed: int = 42

@dataclass(frozen=True)
class M48EpochRecord:

    epoch: int
    total_loss: float
    supcon_loss: float
    proto_margin_loss: float
    cos_bf_xss: float
    val_attack_macro_f1: float
    val_bf_f1: float
    val_xss_f1: float

@dataclass(frozen=True)
class M48TrainingResult:

    best_epoch: int
    best_val_attack_macro_f1: float
    best_state_dict: dict[str, Tensor]
    history: list[M48EpochRecord]

@dataclass(frozen=True)
class M48HierarchicalResult:

    predicted_classes: tuple[str, ...]
    predicted_categories: tuple[str, ...]
    stage1_classes: tuple[str, ...]
    stage1_categories: tuple[str, ...]
    subclass_margins: np.ndarray
    subclass_cos_bf: np.ndarray
    subclass_cos_xss: np.ndarray
    ambiguous_mask: np.ndarray

def run_bf_xss_linear_probe(
    *,
    train_embeddings: Tensor,
    train_labels: Sequence[str],
    val_embeddings: Tensor,
    val_labels: Sequence[str],
    seed: int = 42,
) -> dict[str, Any]:
    tr_idx = [i for i, lbl in enumerate(train_labels) if lbl in (BF_CLASS, XSS_CLASS)]
    va_idx = [i for i, lbl in enumerate(val_labels) if lbl in (BF_CLASS, XSS_CLASS)]
    if not tr_idx or not va_idx:
        raise ValueError("Both train and val splits must contain BF and XSS samples.")

    x_tr = train_embeddings[tr_idx].detach().cpu().numpy()
    y_tr = np.asarray([0 if train_labels[i] == BF_CLASS else 1 for i in tr_idx], dtype=np.int64)
    x_va = val_embeddings[va_idx].detach().cpu().numpy()
    y_va = np.asarray([0 if val_labels[i] == BF_CLASS else 1 for i in va_idx], dtype=np.int64)

    clf = LogisticRegression(max_iter=1000, random_state=seed, C=1.0)
    clf.fit(x_tr, y_tr)

    def _metrics(x: np.ndarray, y_true: np.ndarray) -> dict[str, Any]:
        y_pred = clf.predict(x)
        probs = clf.predict_proba(x)
        margins = np.abs(probs[:, 0] - probs[:, 1])
        p, r, f1, sup = precision_recall_fscore_support(
            y_true, y_pred, labels=[0, 1], zero_division=0
        )
        cm = {
            BF_CLASS: {
                BF_CLASS: int(np.sum((y_true == 0) & (y_pred == 0))),
                XSS_CLASS: int(np.sum((y_true == 0) & (y_pred == 1))),
            },
            XSS_CLASS: {
                BF_CLASS: int(np.sum((y_true == 1) & (y_pred == 0))),
                XSS_CLASS: int(np.sum((y_true == 1) & (y_pred == 1))),
            },
        }
        return {
            "num_samples": len(y_true),
            "accuracy": float(np.mean(y_true == y_pred)),
            "macro_f1": float(np.mean(f1)),
            "bf": {"precision": float(p[0]), "recall": float(r[0]), "f1": float(f1[0]), "support": int(sup[0])},
            "xss": {"precision": float(p[1]), "recall": float(r[1]), "f1": float(f1[1]), "support": int(sup[1])},
            "confusion_matrix": cm,
            "mean_prob_margin": float(np.mean(margins)),
            "frac_low_confidence_lt_0_2": float(np.mean(margins < 0.2)),
        }

    return {
        "train_class_counts": {BF_CLASS: int(np.sum(y_tr == 0)), XSS_CLASS: int(np.sum(y_tr == 1))},
        "val_class_counts": {BF_CLASS: int(np.sum(y_va == 0)), XSS_CLASS: int(np.sum(y_va == 1))},
        "train": _metrics(x_tr, y_tr),
        "val_select": _metrics(x_va, y_va),
    }

def compute_subclass_prototypes(
    head: SubclassProjectionHead,
    train_embeddings: Tensor,
    train_labels: Sequence[str],
) -> tuple[Tensor, Tensor]:
    bf_idx = [i for i, lbl in enumerate(train_labels) if lbl == BF_CLASS]
    xss_idx = [i for i, lbl in enumerate(train_labels) if lbl == XSS_CLASS]
    if not bf_idx or not xss_idx:
        raise ValueError("Train embeddings must contain both BF and XSS samples.")

    was_training = head.training
    head.eval()
    with torch.no_grad():
        z_bf = head(train_embeddings[bf_idx])
        z_xss = head(train_embeddings[xss_idx])
        mu_bf = l2_normalize_embeddings(z_bf.mean(dim=0, keepdim=True)).squeeze(0)
        mu_xss = l2_normalize_embeddings(z_xss.mean(dim=0, keepdim=True)).squeeze(0)
    if was_training:
        head.train()
    return mu_bf, mu_xss

def _eval_attack_subclass_f1(
    z_val: Tensor,
    val_atk_labels: np.ndarray,
    mu_bf: Tensor,
    mu_xss: Tensor,
) -> tuple[float, float, float]:
    sim_bf = (z_val @ mu_bf).cpu().numpy()
    sim_xss = (z_val @ mu_xss).cpu().numpy()
    y_pred = np.where(sim_bf >= sim_xss, 0, 1)
    _, _, f1, _ = precision_recall_fscore_support(
        val_atk_labels, y_pred, labels=[0, 1], zero_division=0
    )
    return float(np.mean(f1)), float(f1[0]), float(f1[1])

def train_subclass_head(
    *,
    train_embeddings: Tensor,
    train_labels: Sequence[str],
    val_select_embeddings: Tensor,
    val_select_labels: Sequence[str],
    config: M48SubclassConfig,
) -> M48TrainingResult:
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    rng = np.random.default_rng(config.seed)

    tr_bf = np.asarray([i for i, lbl in enumerate(train_labels) if lbl == BF_CLASS], dtype=np.int64)
    tr_xss = np.asarray([i for i, lbl in enumerate(train_labels) if lbl == XSS_CLASS], dtype=np.int64)
    va_idx = np.asarray(
        [i for i, lbl in enumerate(val_select_labels) if lbl in (BF_CLASS, XSS_CLASS)],
        dtype=np.int64,
    )
    va_y = np.asarray(
        [0 if val_select_labels[i] == BF_CLASS else 1 for i in va_idx], dtype=np.int64
    )

    tr_all_idx = np.concatenate([tr_bf, tr_xss])
    tr_all_y = np.concatenate([np.zeros(len(tr_bf), dtype=np.int64), np.ones(len(tr_xss), dtype=np.int64)])

    head = SubclassProjectionHead(
        in_dim=config.in_dim,
        hidden_dim=config.hidden_dim,
        out_dim=config.out_dim,
        dropout=config.dropout,
    )
    optimizer = torch.optim.AdamW(
        head.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )

    best_f1 = -1.0
    best_cos = 2.0
    best_epoch = 0
    best_state = copy.deepcopy(head.state_dict())
    patience_left = config.early_stopping_patience
    history: list[M48EpochRecord] = []

    tr_emb_det = train_embeddings.detach()
    va_emb_det = val_select_embeddings[va_idx].detach()

    for epoch in range(1, config.max_epochs + 1):
        head.train()
        optimizer.zero_grad()

        b_bf = rng.choice(tr_bf, size=min(config.batch_size_per_class, len(tr_bf)), replace=False)
        b_xss = rng.choice(tr_xss, size=min(config.batch_size_per_class, len(tr_xss)), replace=False)
        b_idx = np.concatenate([b_bf, b_xss])
        b_y = torch.tensor(
            np.concatenate([np.zeros(len(b_bf), dtype=np.int64), np.ones(len(b_xss), dtype=np.int64)]),
            dtype=torch.long,
        )

        z_batch = head(tr_emb_det[b_idx])
        sc_loss, _ = supervised_contrastive_loss(z_batch, b_y, temperature=config.temperature)

        z_bf_b = z_batch[b_y == 0]
        z_xss_b = z_batch[b_y == 1]
        mu_bf_b = F.normalize(z_bf_b.mean(dim=0, keepdim=True), p=2, dim=-1).squeeze(0)
        mu_xss_b = F.normalize(z_xss_b.mean(dim=0, keepdim=True), p=2, dim=-1).squeeze(0)
        proto_cos = torch.dot(mu_bf_b, mu_xss_b)
        margin_loss = torch.clamp(proto_cos - config.proto_cosine_ceiling, min=0.0)

        total_loss = sc_loss + config.proto_margin_weight * margin_loss
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), config.grad_clip_norm)
        optimizer.step()

        head.eval()
        with torch.no_grad():
            z_tr_all = head(tr_emb_det[tr_all_idx])
            mu_bf = l2_normalize_embeddings(z_tr_all[tr_all_y == 0].mean(dim=0, keepdim=True)).squeeze(0)
            mu_xss = l2_normalize_embeddings(z_tr_all[tr_all_y == 1].mean(dim=0, keepdim=True)).squeeze(0)
            cos_val = float(torch.dot(mu_bf, mu_xss).item())
            z_va = head(va_emb_det)
            va_macro, va_bf_f1, va_xss_f1 = _eval_attack_subclass_f1(z_va, va_y, mu_bf, mu_xss)

        history.append(
            M48EpochRecord(
                epoch=epoch,
                total_loss=float(total_loss.item()),
                supcon_loss=float(sc_loss.item()),
                proto_margin_loss=float(margin_loss.item()),
                cos_bf_xss=cos_val,
                val_attack_macro_f1=va_macro,
                val_bf_f1=va_bf_f1,
                val_xss_f1=va_xss_f1,
            )
        )

        improved = (va_macro > best_f1 + 1e-6) or (
            abs(va_macro - best_f1) <= 1e-6 and cos_val < best_cos - 1e-4
        )
        if improved:
            best_f1 = va_macro
            best_cos = cos_val
            best_epoch = epoch
            best_state = copy.deepcopy(head.state_dict())
            patience_left = config.early_stopping_patience
        else:
            patience_left -= 1
            if patience_left <= 0:
                break

    return M48TrainingResult(
        best_epoch=best_epoch,
        best_val_attack_macro_f1=best_f1,
        best_state_dict=best_state,
        history=history,
    )

def calibrate_subclass_margin(
    *,
    head: SubclassProjectionHead,
    mu_bf: Tensor,
    mu_xss: Tensor,
    val_calibrate_embeddings: Tensor,
    val_calibrate_labels: Sequence[str],
    quantile: float = 0.20,
) -> tuple[float, dict[str, Any]]:
    atk_idx = [i for i, lbl in enumerate(val_calibrate_labels) if lbl in (BF_CLASS, XSS_CLASS)]
    if not atk_idx:
        raise ValueError("val_calibrate must contain BF/XSS flows for margin calibration.")

    head.eval()
    with torch.no_grad():
        z = head(val_calibrate_embeddings[atk_idx])
        sim_bf = (z @ mu_bf).cpu().numpy()
        sim_xss = (z @ mu_xss).cpu().numpy()
    margins = np.abs(sim_bf - sim_xss)
    delta_sub = float(np.quantile(margins, quantile))
    stats = {
        "num_attack_samples": len(atk_idx),
        "quantile": float(quantile),
        "delta_sub": delta_sub,
        "margin_min": float(np.min(margins)),
        "margin_p25": float(np.quantile(margins, 0.25)),
        "margin_median": float(np.median(margins)),
        "margin_p75": float(np.quantile(margins, 0.75)),
        "margin_max": float(np.max(margins)),
        "margin_mean": float(np.mean(margins)),
    }
    return delta_sub, stats

def predict_m48_hierarchical(
    *,
    bank_m463: MultiModalPrototypeBank,
    calibration_m463: M463CalibrationResult,
    frozen_embeddings: Tensor,
    head: SubclassProjectionHead,
    mu_bf: Tensor,
    mu_xss: Tensor,
    delta_sub: float,
) -> M48HierarchicalResult:
    s1: M463PredictionResult = predict_m463(
        bank=bank_m463, query_embeddings=frozen_embeddings, calibration=calibration_m463
    )

    head.eval()
    with torch.no_grad():
        z = head(frozen_embeddings)
        cos_bf = (z @ mu_bf).cpu().numpy()
        cos_xss = (z @ mu_xss).cpu().numpy()
    margins = np.abs(cos_bf - cos_xss)

    final_classes: list[str] = []
    ambiguous_mask = np.zeros(len(s1.predicted_classes), dtype=bool)
    for i, (cls1, cat1) in enumerate(zip(s1.predicted_classes, s1.predicted_categories)):
        if cat1 != "KNOWN_ATTACK":
            final_classes.append(cls1)
            continue
        if margins[i] < delta_sub:
            final_classes.append("AMBIGUOUS_SUBCLASS")
            ambiguous_mask[i] = True
        else:
            final_classes.append(BF_CLASS if cos_bf[i] >= cos_xss[i] else XSS_CLASS)

    return M48HierarchicalResult(
        predicted_classes=tuple(final_classes),
        predicted_categories=s1.predicted_categories,
        stage1_classes=s1.predicted_classes,
        stage1_categories=s1.predicted_categories,
        subclass_margins=margins,
        subclass_cos_bf=cos_bf,
        subclass_cos_xss=cos_xss,
        ambiguous_mask=ambiguous_mask,
    )
