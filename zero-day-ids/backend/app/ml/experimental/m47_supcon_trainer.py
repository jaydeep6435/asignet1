
from __future__ import annotations

import copy
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.cluster import KMeans
from sklearn.model_selection import StratifiedShuffleSplit
from torch_geometric.data import Data

from app.ml.experiment_registry import set_global_seed
from app.ml.experimental.m463_calibration import (
    calibrate_m463_rejection,
    compute_m463_evaluation_metrics,
    predict_m463,
)
from app.ml.experimental.m463_multimodal_prototypes import (
    MultiModalPrototypeBank,
    build_m463_multimodal_prototype_bank,
)
from app.ml.graph_transformer import GraphTransformerEncoder
from app.ml.prototype_classifier import l2_normalize_embeddings


@dataclass(frozen=True)
class M47SupConConfig:

    supcon_mode: Literal["12_cluster", "3_class"] = "12_cluster"
    temperature: float = 0.12
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    l2_anchor_weight: float = 1e-3
    max_epochs: int = 30
    early_stopping_patience: int = 6
    benign_batch_size: int = 256
    attack_batch_size_per_class: int = 127
    num_benign_clusters: int = 10
    grad_clip_norm: float = 1.0
    seed: int = 42

@dataclass(frozen=True)
class M47ValidationSplit:

    select_indices: np.ndarray
    calibrate_indices: np.ndarray
    select_flow_ids: np.ndarray
    calibrate_flow_ids: np.ndarray

@dataclass
class M47EpochRecord:

    epoch: int
    total_loss: float
    supcon_loss: float
    anchor_loss: float
    valid_anchors: int
    grad_norm: float
    val_select_macro_f1: float
    val_select_benign_specificity: float
    cos_bf_xss: float

@dataclass
class M47TrainingResult:

    best_epoch: int
    best_val_select_macro_f1: float
    best_state_dict: dict[str, torch.Tensor]
    history: list[M47EpochRecord]
    fixed_cluster_counts: dict[int, int]

def verify_m47_split_disjointness(
    *,
    train_flow_ids: np.ndarray,
    val_select_flow_ids: np.ndarray,
    val_calibrate_flow_ids: np.ndarray,
    support_flow_ids: np.ndarray,
    forbidden_eval_flow_ids: np.ndarray | None = None,
) -> None:
    tr = set(np.asarray(train_flow_ids, dtype=np.int64).tolist())
    vs = set(np.asarray(val_select_flow_ids, dtype=np.int64).tolist())
    vc = set(np.asarray(val_calibrate_flow_ids, dtype=np.int64).tolist())
    sup = set(np.asarray(support_flow_ids, dtype=np.int64).tolist())

    if tr & vs:
        raise ValueError(f"Train and val_select share {len(tr & vs)} flow_ids.")
    if tr & vc:
        raise ValueError(f"Train and val_calibrate share {len(tr & vc)} flow_ids.")
    if vs & vc:
        raise ValueError(f"val_select and val_calibrate share {len(vs & vc)} flow_ids.")
    if not sup.issubset(tr):
        raise ValueError("support_flow_ids must be a strict subset of train_flow_ids.")
    if forbidden_eval_flow_ids is not None:
        forb = set(np.asarray(forbidden_eval_flow_ids, dtype=np.int64).tolist())
        overlap = (tr | vs | vc | sup) & forb
        if overlap:
            raise ValueError(f"Forbidden evaluation flow_ids leaked into training/val: {len(overlap)}")

def split_validation_for_m47(
    val_flow_ids: np.ndarray,
    val_labels: Sequence[str],
    *,
    selection_ratio: float = 0.5,
    seed: int = 42,
) -> M47ValidationSplit:
    fids = np.asarray(val_flow_ids, dtype=np.int64)
    lbls = np.asarray([str(x) for x in val_labels])
    if len(fids) != len(lbls) or len(fids) < 2:
        raise ValueError("Validation flow_ids and labels must align and contain >= 2 samples.")

    splitter = StratifiedShuffleSplit(
        n_splits=1,
        train_size=selection_ratio,
        random_state=seed,
    )
    sel_idx, cal_idx = next(splitter.split(np.zeros(len(fids)), lbls))
    sel_idx = np.sort(sel_idx)
    cal_idx = np.sort(cal_idx)
    return M47ValidationSplit(
        select_indices=sel_idx,
        calibrate_indices=cal_idx,
        select_flow_ids=fids[sel_idx],
        calibrate_flow_ids=fids[cal_idx],
    )

def build_fixed_12_cluster_labels(
    *,
    frozen_train_embeddings: torch.Tensor,
    train_flow_ids: np.ndarray,
    train_labels: Sequence[str],
    normal_class: str = "BENIGN",
    attack_classes: tuple[str, ...] = ("Web Attack \u2013 Brute Force", "Web Attack \u2013 XSS"),
    num_benign_clusters: int = 10,
    seed: int = 42,
) -> tuple[np.ndarray, dict[int, int]]:
    emb = l2_normalize_embeddings(frozen_train_embeddings).detach().cpu().numpy()
    fids = np.asarray(train_flow_ids, dtype=np.int64)
    lbls = np.asarray([str(x) for x in train_labels])
    if emb.shape[0] != len(fids) or len(fids) != len(lbls):
        raise ValueError("frozen_train_embeddings, train_flow_ids, and train_labels must align.")

    out_labels = np.full(len(fids), -1, dtype=np.int64)
    benign_mask = lbls == normal_class
    benign_indices = np.where(benign_mask)[0]
    if len(benign_indices) < num_benign_clusters:
        raise ValueError("Insufficient BENIGN samples for requested num_benign_clusters.")

    b_order = np.argsort(fids[benign_indices], kind="mergesort")
    ordered_b_idx = benign_indices[b_order]
    km = KMeans(n_clusters=num_benign_clusters, random_state=seed, n_init=10)
    raw_assign = km.fit_predict(emb[ordered_b_idx])

    counts = [(int((raw_assign == c).sum()), c) for c in range(num_benign_clusters)]
    counts.sort(key=lambda x: (-x[0], x[1]))
    remap = {old_c: new_c for new_c, (_, old_c) in enumerate(counts)}
    for pos, orig_idx in enumerate(ordered_b_idx):
        out_labels[orig_idx] = remap[int(raw_assign[pos])]

    for offset, cls_name in enumerate(attack_classes):
        cls_mask = lbls == cls_name
        if not np.any(cls_mask):
            raise ValueError(f"Training split missing required attack class '{cls_name}'.")
        out_labels[cls_mask] = num_benign_clusters + offset

    if np.any(out_labels < 0):
        raise ValueError("Unassigned labels encountered during 12-cluster construction.")

    cluster_counts = {int(c): int((out_labels == c).sum()) for c in sorted(set(out_labels.tolist()))}
    return out_labels, cluster_counts

def supervised_contrastive_loss(
    embeddings: torch.Tensor,
    labels: torch.Tensor,
    *,
    temperature: float = 0.12,
) -> tuple[torch.Tensor, int]:
    if temperature <= 0.0:
        raise ValueError("temperature must be > 0.")
    if embeddings.ndim != 2 or embeddings.shape[0] != labels.shape[0]:
        raise ValueError("embeddings (B, D) and labels (B,) must align.")

    bsz = int(embeddings.shape[0])
    if bsz < 2:
        return (embeddings * 0.0).sum(), 0

    z = F.normalize(embeddings.to(dtype=torch.float32), p=2, dim=-1, eps=1e-12)
    lbl = labels.view(-1, 1)
    pos_mask = (lbl == lbl.T).to(dtype=torch.float32)
    self_mask = torch.eye(bsz, device=z.device, dtype=torch.bool)
    pos_mask = pos_mask.masked_fill(self_mask, 0.0)

    pos_per_anchor = pos_mask.sum(dim=1)
    valid_mask = pos_per_anchor > 0
    valid_count = int(valid_mask.sum().item())
    if valid_count == 0:
        return (embeddings * 0.0).sum(), 0

    logits = (z @ z.T) / float(temperature)
    logits = logits.masked_fill(self_mask, -1e9)
    logits_max, _ = logits.max(dim=1, keepdim=True)
    logits_stable = logits - logits_max.detach()

    exp_logits = torch.exp(logits_stable).masked_fill(self_mask, 0.0)
    log_denom = torch.log(exp_logits.sum(dim=1, keepdim=True).clamp(min=1e-12))
    log_prob = logits_stable - log_denom

    mean_log_prob_pos = (pos_mask * log_prob).sum(dim=1) / pos_per_anchor.clamp(min=1.0)
    loss = -mean_log_prob_pos[valid_mask].mean()
    return loss, valid_count

def compute_l2_anchor_penalty(
    encoder: GraphTransformerEncoder,
    reference_params: dict[str, torch.Tensor],
) -> torch.Tensor:
    penalty = torch.zeros((), dtype=torch.float32, device=next(encoder.parameters()).device)
    for name, param in encoder.named_parameters():
        if param.requires_grad and name in reference_params:
            ref = reference_params[name].to(device=param.device, dtype=param.dtype)
            penalty = penalty + torch.sum((param - ref) ** 2)
    return penalty

class M47SupConTrainer:

    def __init__(
        self,
        *,
        encoder: GraphTransformerEncoder,
        config: M47SupConConfig | None = None,
    ) -> None:
        self.config = config or M47SupConConfig()
        set_global_seed(self.config.seed)
        self.encoder = encoder
        self.reference_params: dict[str, torch.Tensor] = {
            name: param.detach().clone()
            for name, param in self.encoder.named_parameters()
            if param.requires_grad
        }
        self.optimizer = torch.optim.AdamW(
            [p for p in self.encoder.parameters() if p.requires_grad],
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )

    def _sample_balanced_indices(
        self,
        supcon_labels: np.ndarray,
        rng: np.random.Generator,
    ) -> np.ndarray:
        chosen: list[np.ndarray] = []
        n_benign_cls = self.config.num_benign_clusters if self.config.supcon_mode == "12_cluster" else 1
        per_b = max(1, self.config.benign_batch_size // n_benign_cls)
        for c in range(n_benign_cls):
            pool = np.where(supcon_labels == c)[0]
            if len(pool) > 0:
                k = min(per_b, len(pool))
                chosen.append(rng.choice(pool, size=k, replace=False))
        for c in range(n_benign_cls, int(supcon_labels.max()) + 1):
            pool = np.where(supcon_labels == c)[0]
            if len(pool) > 0:
                k = min(self.config.attack_batch_size_per_class, len(pool))
                chosen.append(rng.choice(pool, size=k, replace=False))
        if not chosen:
            return np.arange(len(supcon_labels), dtype=np.int64)
        idx = np.concatenate(chosen)
        rng.shuffle(idx)
        return idx.astype(np.int64)

    def fit(
        self,
        *,
        train_data: Data,
        train_flow_ids: np.ndarray,
        train_labels: Sequence[str],
        support_flow_ids: np.ndarray,
        val_select_data: Data,
        val_select_flow_ids: np.ndarray,
        val_select_labels: Sequence[str],
        val_calibrate_flow_ids: np.ndarray | None = None,
        forbidden_eval_flow_ids: np.ndarray | None = None,
        frozen_train_embeddings: torch.Tensor | None = None,
    ) -> M47TrainingResult:
        verify_m47_split_disjointness(
            train_flow_ids=train_flow_ids,
            val_select_flow_ids=val_select_flow_ids,
            val_calibrate_flow_ids=(
                val_calibrate_flow_ids if val_calibrate_flow_ids is not None else np.array([], dtype=np.int64)
            ),
            support_flow_ids=support_flow_ids,
            forbidden_eval_flow_ids=forbidden_eval_flow_ids,
        )
        set_global_seed(self.config.seed)
        rng = np.random.default_rng(self.config.seed)

        if self.config.supcon_mode == "12_cluster":
            if frozen_train_embeddings is None:
                self.encoder.eval()
                with torch.no_grad():
                    frozen_train_embeddings = self.encoder(train_data, return_projection=False).edge_embeddings.detach()
            supcon_lbls, cluster_counts = build_fixed_12_cluster_labels(
                frozen_train_embeddings=frozen_train_embeddings,
                train_flow_ids=train_flow_ids,
                train_labels=train_labels,
                num_benign_clusters=self.config.num_benign_clusters,
                seed=self.config.seed,
            )
        else:
            lbl_arr = np.asarray([str(x) for x in train_labels])
            cls_map = {"BENIGN": 0, "Web Attack \u2013 Brute Force": 1, "Web Attack \u2013 XSS": 2}
            supcon_lbls = np.asarray([cls_map[c] for c in lbl_arr], dtype=np.int64)
            cluster_counts = {k: int((supcon_lbls == k).sum()) for k in sorted(cls_map.values())}

        sup_set = set(np.asarray(support_flow_ids, dtype=np.int64).tolist())
        train_fids = np.asarray(train_flow_ids, dtype=np.int64)
        sup_mask = np.asarray([int(f) in sup_set for f in train_fids], dtype=bool)
        train_lbl_arr = np.asarray([str(x) for x in train_labels])
        atk_sup_mask = sup_mask & (train_lbl_arr != "BENIGN")

        history: list[M47EpochRecord] = []
        best_f1 = -1.0
        best_epoch = 0
        best_state = copy.deepcopy(self.encoder.state_dict())
        patience_left = self.config.early_stopping_patience

        for epoch in range(1, self.config.max_epochs + 1):
            self.encoder.train()
            self.optimizer.zero_grad()
            out = self.encoder(train_data, return_projection=False)
            batch_idx = self._sample_balanced_indices(supcon_lbls, rng)
            batch_emb = F.normalize(out.edge_embeddings[batch_idx], p=2, dim=-1)
            batch_lbl = torch.from_numpy(supcon_lbls[batch_idx]).to(device=batch_emb.device, dtype=torch.long)

            sc_loss, valid_anchors = supervised_contrastive_loss(
                batch_emb, batch_lbl, temperature=self.config.temperature
            )
            anc_loss = compute_l2_anchor_penalty(self.encoder, self.reference_params)
            total_loss = sc_loss + self.config.l2_anchor_weight * anc_loss
            total_loss.backward()
            grad_norm = float(
                torch.nn.utils.clip_grad_norm_(self.encoder.parameters(), self.config.grad_clip_norm).item()
            )
            self.optimizer.step()

            self.encoder.eval()
            with torch.no_grad():
                tr_eval = self.encoder(train_data, return_projection=False).edge_embeddings
                va_eval = self.encoder(val_select_data, return_projection=False).edge_embeddings

            bank: MultiModalPrototypeBank = build_m463_multimodal_prototype_bank(
                train_embeddings=tr_eval,
                train_flow_ids=train_fids,
                train_labels=train_labels,
                attack_support_embeddings=tr_eval[atk_sup_mask],
                attack_support_flow_ids=train_fids[atk_sup_mask],
                attack_support_labels=train_lbl_arr[atk_sup_mask].tolist(),
                benign_cluster_count=self.config.num_benign_clusters,
                seed=self.config.seed,
            )
            cos_bf_xss = float(torch.dot(bank.prototypes[-2], bank.prototypes[-1]).item())
            cal = calibrate_m463_rejection(
                bank=bank,
                val_embeddings=va_eval,
                val_labels=val_select_labels,
                mode="global",
                target_false_rejection_rate=0.05,
            )
            va_pred = predict_m463(bank=bank, query_embeddings=va_eval, calibration=cal)
            va_metrics = compute_m463_evaluation_metrics(
                prediction=va_pred,
                true_labels=val_select_labels,
                class_names=bank.class_names,
            )
            val_f1 = float(va_metrics["macro_f1"] or 0.0)
            val_spec = float(1.0 - (va_metrics["benign_non_benign_rate"] or 0.0))

            history.append(
                M47EpochRecord(
                    epoch=epoch,
                    total_loss=float(total_loss.item()),
                    supcon_loss=float(sc_loss.item()),
                    anchor_loss=float(anc_loss.item()),
                    valid_anchors=valid_anchors,
                    grad_norm=grad_norm,
                    val_select_macro_f1=val_f1,
                    val_select_benign_specificity=val_spec,
                    cos_bf_xss=cos_bf_xss,
                )
            )
            if val_f1 > best_f1 + 1e-6:
                best_f1 = val_f1
                best_epoch = epoch
                best_state = copy.deepcopy(self.encoder.state_dict())
                patience_left = self.config.early_stopping_patience
            else:
                patience_left -= 1
                if patience_left <= 0:
                    break

        return M47TrainingResult(
            best_epoch=best_epoch,
            best_val_select_macro_f1=best_f1,
            best_state_dict=best_state,
            history=history,
            fixed_cluster_counts=cluster_counts,
        )
