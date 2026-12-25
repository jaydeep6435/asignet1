
from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
from sklearn.cluster import KMeans

from app.ml.prototype_classifier import l2_normalize_embeddings


def _hash_flow_ids(flow_ids: Sequence[int] | np.ndarray) -> str:
    arr = np.asarray(flow_ids, dtype=np.int64)
    return hashlib.sha256(arr.tobytes()).hexdigest()

@dataclass(frozen=True)
class MultiModalPrototypeBank:

    class_names: tuple[str, ...]
    normal_class: str
    prototypes: torch.Tensor
    prototype_class_indices: tuple[int, ...]
    support_counts: dict[str, int]
    benign_subcluster_counts: tuple[int, ...]
    benign_cluster_count: int
    benign_support_flow_ids: tuple[int, ...]
    benign_support_flow_ids_sha256: str
    attack_support_flow_ids: dict[str, tuple[int, ...]]
    embedding_dim: int

def build_m463_multimodal_prototype_bank(
    *,
    train_embeddings: torch.Tensor,
    train_flow_ids: np.ndarray,
    train_labels: Sequence[str],
    attack_support_embeddings: torch.Tensor,
    attack_support_flow_ids: np.ndarray,
    attack_support_labels: Sequence[str],
    normal_class: str = "BENIGN",
    attack_classes: tuple[str, ...] = ("Web Attack \u2013 Brute Force", "Web Attack \u2013 XSS"),
    benign_cluster_count: int = 5,
    seed: int = 42,
) -> MultiModalPrototypeBank:
    if benign_cluster_count < 1:
        raise ValueError("benign_cluster_count must be >= 1.")

    train_emb_norm = l2_normalize_embeddings(train_embeddings)
    train_fids = np.asarray(train_flow_ids, dtype=np.int64)
    train_lbl_arr = np.asarray([str(x) for x in train_labels])

    if train_emb_norm.ndim != 2 or len(train_fids) != train_emb_norm.shape[0] or len(train_lbl_arr) != train_emb_norm.shape[0]:
        raise ValueError("train_embeddings, train_flow_ids, and train_labels must align on axis 0.")

    benign_mask = train_lbl_arr == normal_class
    benign_emb = train_emb_norm[benign_mask]
    benign_fids = train_fids[benign_mask]
    if benign_emb.shape[0] < benign_cluster_count:
        raise ValueError(
            f"Insufficient training {normal_class} samples ({benign_emb.shape[0]}) "
            f"for benign_cluster_count={benign_cluster_count}."
        )

    order = np.argsort(benign_fids, kind="mergesort")
    benign_fids_sorted = benign_fids[order]
    benign_emb_sorted = benign_emb[order]

    if benign_cluster_count == 1:
        benign_centroids = l2_normalize_embeddings(benign_emb_sorted.mean(dim=0, keepdim=True))
        subcluster_counts = (int(benign_emb_sorted.shape[0]),)
    else:
        km = KMeans(
            n_clusters=benign_cluster_count,
            random_state=seed,
            n_init=10,
        )
        assignments = km.fit_predict(benign_emb_sorted.detach().cpu().numpy())
        counts = [(int((assignments == c).sum()), c) for c in range(benign_cluster_count)]
        counts.sort(key=lambda item: (-item[0], item[1]))
        centroid_rows = []
        ordered_counts = []
        for cnt, c_idx in counts:
            if cnt == 0:
                raise ValueError(f"Empty K-means cluster encountered for cluster {c_idx}.")
            raw_c = torch.from_numpy(km.cluster_centers_[c_idx]).to(dtype=torch.float32)
            centroid_rows.append(raw_c)
            ordered_counts.append(cnt)
        benign_centroids = l2_normalize_embeddings(torch.stack(centroid_rows, dim=0))
        subcluster_counts = tuple(ordered_counts)

    atk_emb_norm = l2_normalize_embeddings(attack_support_embeddings)
    atk_fids = np.asarray(attack_support_flow_ids, dtype=np.int64)
    atk_lbl_arr = np.asarray([str(x) for x in attack_support_labels])

    class_names = (normal_class, *attack_classes)
    proto_rows: list[torch.Tensor] = [benign_centroids[i] for i in range(benign_centroids.shape[0])]
    proto_class_indices: list[int] = [0] * int(benign_centroids.shape[0])
    support_counts: dict[str, int] = {normal_class: int(benign_emb_sorted.shape[0])}
    atk_support_map: dict[str, tuple[int, ...]] = {}

    for cls_idx, cls_name in enumerate(attack_classes, start=1):
        cls_mask = atk_lbl_arr == cls_name
        if not np.any(cls_mask):
            raise ValueError(f"No attack support embeddings found for class '{cls_name}'.")
        cls_fids = np.sort(atk_fids[cls_mask])
        cls_centroid = l2_normalize_embeddings(atk_emb_norm[cls_mask].mean(dim=0, keepdim=True)).squeeze(0)
        proto_rows.append(cls_centroid)
        proto_class_indices.append(cls_idx)
        support_counts[cls_name] = int(cls_mask.sum())
        atk_support_map[cls_name] = tuple(int(v) for v in cls_fids.tolist())

    prototypes = torch.stack(proto_rows, dim=0)
    benign_fid_tuple = tuple(int(v) for v in benign_fids_sorted.tolist())

    return MultiModalPrototypeBank(
        class_names=class_names,
        normal_class=normal_class,
        prototypes=prototypes,
        prototype_class_indices=tuple(proto_class_indices),
        support_counts=support_counts,
        benign_subcluster_counts=subcluster_counts,
        benign_cluster_count=benign_cluster_count,
        benign_support_flow_ids=benign_fid_tuple,
        benign_support_flow_ids_sha256=_hash_flow_ids(benign_fids_sorted),
        attack_support_flow_ids=atk_support_map,
        embedding_dim=int(prototypes.shape[1]),
    )

def score_multimodal_prototypes(
    bank: MultiModalPrototypeBank,
    query_embeddings: torch.Tensor,
) -> np.ndarray:
    q_norm = l2_normalize_embeddings(query_embeddings)
    if q_norm.shape[1] != bank.embedding_dim:
        raise ValueError(
            f"Query embedding dim {q_norm.shape[1]} != bank dim {bank.embedding_dim}."
        )
    raw_sims = (q_norm @ bank.prototypes.to(dtype=torch.float32).T).detach().cpu().numpy()
    num_classes = len(bank.class_names)
    class_sims = np.empty((raw_sims.shape[0], num_classes), dtype=np.float32)
    idx_arr = np.asarray(bank.prototype_class_indices, dtype=np.int64)
    for c_idx in range(num_classes):
        cols = np.where(idx_arr == c_idx)[0]
        class_sims[:, c_idx] = raw_sims[:, cols].max(axis=1)
    return class_sims
