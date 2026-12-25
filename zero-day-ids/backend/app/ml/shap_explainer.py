
from __future__ import annotations

import threading
import time
import warnings
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd
import shap
import torch
from fastapi import status
from pydantic import BaseModel, ConfigDict, Field
from torch_geometric.data import Data

from app.core.exceptions import AppException
from app.ml.embedding_extractor import extract_edge_embeddings
from app.ml.few_shot_episodes import NormalLabelConfig, resolve_normal_labels
from app.ml.graph_dataset import (
    NODE_FEATURE_COLUMNS,
    UNKNOWN_PROTOCOL_TOKEN,
    GraphFeaturePreprocessor,
    LoadedGraphArtifacts,
    PreparedGraphDataset,
    transform_graph_features,
)
from app.ml.graph_transformer import GraphTransformerEncoder
from app.ml.prototype_classifier import (
    PrototypeBank,
    classify_with_prototypes,
    l2_normalize_embeddings,
)
from app.ml.pyg_adapter import prepare_pyg_bundle
from app.ml.zero_day_detector import (
    PredictionCategory,
    predict_stage_a,
    predict_stage_b,
)
from app.services.preprocessing_service import NUMERIC_FEATURE_COLUMNS

ExplainTargetMode = Literal[
    "auto",
    "predicted_similarity",
    "attack_vs_normal_margin",
    "unknown_rejection_deficit",
]
ResolvedExplainTarget = Literal[
    "predicted_similarity",
    "attack_vs_normal_margin",
    "unknown_rejection_deficit",
]
BackgroundMode = Literal[
    "train_preprocessor_baseline",
    "detection_run_reference",
    "reference_dataset",
]

EXPLANATION_SCHEMA_VERSION = "1.0.0"
EXPLANATION_IMPL_VERSION = "option_e_v1"

_FIXED_TOPOLOGY_LIMITATION = (
    "Graph topology (edge_index) is held fixed during KernelSHAP perturbations; attributions "
    "reflect target flow features, endpoint host aggregate features, and neighborhood feature "
    "values, not structural edge additions or removals."
)
_INTERVENTIONAL_COUPLING_LIMITATION = (
    "Grouped KernelSHAP uses interventional feature replacement across the 39 groups; "
    "correlated packet/byte statistics and node-level host aggregates are perturbed without "
    "dynamically recomputing incident host counters in nodes.parquet."
)
_COSINE_SCORE_LIMITATION = (
    "Attributions sum to (explained_score - base_value) in cosine-similarity or "
    "threshold-rejection-deficit units rather than calibrated class probabilities."
)
_SYNTHETIC_BASELINE_NOTE = (
    "Synthetic standardized reference baseline centered at training preprocessor statistics; "
    "this is a mathematical origin reference, not an actual benign traffic capture."
)
_KERNEL_RNG_LOCK = threading.Lock()

_TIMING_AND_FLAG_COLUMNS = frozenset(
    {
        "flow_duration_sec",
        "iat_min",
        "iat_max",
        "iat_mean",
        "iat_std",
        "syn_count",
        "ack_count",
        "fin_count",
        "rst_count",
        "psh_count",
        "urg_count",
    }
)

@dataclass(frozen=True)
class FeatureGroupDescriptor:

    index: int
    name: str
    display_name: str
    group: str
    source_column: str | None

def _build_feature_descriptors() -> tuple[FeatureGroupDescriptor, ...]:
    items: list[FeatureGroupDescriptor] = [
        FeatureGroupDescriptor(
            index=0,
            name="protocol",
            display_name="Protocol",
            group="protocol",
            source_column="protocol",
        )
    ]
    next_idx = 1
    for col in NUMERIC_FEATURE_COLUMNS:
        grp = "timing_and_flags" if col in _TIMING_AND_FLAG_COLUMNS else "packet_byte_stats"
        items.append(
            FeatureGroupDescriptor(
                index=next_idx,
                name=col,
                display_name=col.replace("_", " ").title(),
                group=grp,
                source_column=col,
            )
        )
        next_idx += 1

    for col in NODE_FEATURE_COLUMNS:
        items.append(
            FeatureGroupDescriptor(
                index=next_idx,
                name=f"src_host.{col}",
                display_name=f"Src Host: {col.replace('_', ' ').title()}",
                group="src_host_graph",
                source_column=col,
            )
        )
        next_idx += 1

    for col in NODE_FEATURE_COLUMNS:
        items.append(
            FeatureGroupDescriptor(
                index=next_idx,
                name=f"dst_host.{col}",
                display_name=f"Dst Host: {col.replace('_', ' ').title()}",
                group="dst_host_graph",
                source_column=col,
            )
        )
        next_idx += 1

    items.append(
        FeatureGroupDescriptor(
            index=next_idx,
            name="graph_neighborhood_context",
            display_name="Graph Neighborhood Context (TransformerConv)",
            group="neighborhood_context",
            source_column=None,
        )
    )
    return tuple(items)

FEATURE_DESCRIPTORS: tuple[FeatureGroupDescriptor, ...] = _build_feature_descriptors()
NUM_EXPLAINED_GROUPS = len(FEATURE_DESCRIPTORS)

class LocalShapConfig(BaseModel):

    model_config = ConfigDict(extra="forbid")

    target_mode: ExplainTargetMode = "auto"
    background_mode: BackgroundMode = "train_preprocessor_baseline"
    nsamples: int = Field(default=128, ge=32, le=2048)
    seed: int = Field(default=42, ge=0, le=2**31 - 1)
    max_subgraph_edges: int = Field(default=20000, ge=1)
    max_subgraph_nodes: int = Field(default=40000, ge=2)
    max_background_samples: int = Field(default=16, ge=1, le=64)
    embedding_atol: float = Field(default=1e-4, gt=0.0, le=1.0)
    similarity_atol: float = Field(default=1e-4, gt=0.0, le=1.0)
    eval_batch_size: int = Field(default=64, ge=1, le=256)
    batch_edge_budget: int = Field(default=65536, ge=1024, le=1_000_000)
    max_wall_time_sec: float | None = Field(default=105.0, gt=0.0, le=600.0)
    use_layerwise_pruning: bool = True
    l1_reg: str | float | bool = False

@dataclass(frozen=True)
class ExtractedSubgraph:

    target_edge_idx_full: int
    target_edge_idx_local: int
    target_flow_id: int
    src_node_full: int
    dst_node_full: int
    src_node_local: int
    dst_node_local: int
    is_self_loop: bool
    node_indices_full: np.ndarray
    edge_indices_full: np.ndarray
    edge_index_local: np.ndarray
    node_x_sub: np.ndarray
    edge_attr_sub: np.ndarray
    num_layers: int
    num_nodes: int
    num_edges: int
    hop1_edge_indices_local: np.ndarray | None = None

@dataclass(frozen=True)
class SubgraphParityReport:

    embedding_max_abs_diff: float
    similarity_max_abs_diff: float
    full_category: PredictionCategory
    sub_category: PredictionCategory
    full_predicted_class: str | None
    sub_predicted_class: str | None
    full_max_similarity: float
    sub_max_similarity: float
    full_class_similarities: dict[str, float]
    sub_class_similarities: dict[str, float]
    threshold: float
    rejected_as_unknown: bool
    passed: bool

@dataclass(frozen=True)
class PreparedShapBackground:

    background_mode: BackgroundMode
    is_synthetic_baseline: bool
    description: str
    coalition_bg: np.ndarray
    nbr_node_ref: np.ndarray
    nbr_edge_ref: np.ndarray
    source_sample_count: int
    excluded_target_flow_id: int | None

@dataclass(frozen=True)
class FeatureAttribution:

    feature_index: int
    feature_name: str
    display_name: str
    group: str
    raw_value: float | str | None
    scaled_value: float
    baseline_scaled_value: float
    shap_value: float
    abs_shap_value: float

@dataclass(frozen=True)
class LocalFlowShapResult:

    flow_id: int
    edge_id: int
    src_ip: str
    dst_ip: str
    src_port: int
    dst_port: int
    protocol: str
    category: PredictionCategory
    predicted_class: str | None
    nearest_prototype_class: str
    nearest_rejected_prototype: str | None
    max_similarity: float
    threshold: float
    decision_margin: float
    class_similarities: dict[str, float]
    explained_target: ResolvedExplainTarget
    target_class: str | None
    base_value: float
    explained_score: float
    reconstruction_error: float
    background_mode: BackgroundMode
    is_synthetic_baseline: bool
    background_description: str
    background_sample_count: int
    nsamples: int
    seed: int
    l1_reg_used: str
    subgraph_nodes: int
    subgraph_edges: int
    subgraph_hops: int
    is_self_loop: bool
    parity_report: SubgraphParityReport
    attributions: tuple[FeatureAttribution, ...]
    group_totals: dict[str, float]
    limitations: tuple[str, ...]
    duration_ms: float

def _find_target_edge_index(artifacts: LoadedGraphArtifacts, target_flow_id: int) -> int:
    if "flow_id" not in artifacts.edge_traceability.columns:
        raise AppException(
            message="Graph edge_traceability is missing required 'flow_id' column.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="MISSING_FLOW_TRACEABILITY",
        )
    flow_col = artifacts.edge_traceability["flow_id"]
    if flow_col.isna().any() or flow_col.nunique() != len(flow_col):
        raise AppException(
            message="Graph edge_traceability contains null or duplicate flow_id entries.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="AMBIGUOUS_FLOW_TRACEABILITY",
        )
    flow_arr = flow_col.astype(np.int64).to_numpy()
    matches = np.flatnonzero(flow_arr == int(target_flow_id))
    if len(matches) == 0:
        raise AppException(
            message=f"Target flow_id {target_flow_id} was not found in graph.",
            status_code=status.HTTP_404_NOT_FOUND,
            error_code="FLOW_NOT_FOUND",
        )
    return int(matches[0])

def extract_complete_l_hop_subgraph(
    *,
    full_prepared: PreparedGraphDataset,
    target_edge_idx: int,
    target_flow_id: int,
    num_layers: int,
    max_subgraph_edges: int = 2000,
    max_subgraph_nodes: int = 2000,
) -> ExtractedSubgraph:
    total_edges = int(full_prepared.edge_index.shape[1])
    if target_edge_idx < 0 or target_edge_idx >= total_edges:
        raise AppException(
            message=f"Target edge index {target_edge_idx} out of bounds [0, {total_edges}).",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_EDGE_INDEX",
        )
    if num_layers < 1:
        raise AppException(
            message=f"Encoder num_layers must be >= 1, got {num_layers}.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_MODEL_CONFIG",
        )

    src_all = full_prepared.edge_index[0]
    dst_all = full_prepared.edge_index[1]
    u_full = int(src_all[target_edge_idx])
    v_full = int(dst_all[target_edge_idx])

    active_nodes: set[int] = {u_full, v_full}
    edges_per_hop: list[set[int]] = []

    for _hop in range(num_layers):
        active_arr = np.fromiter(sorted(active_nodes), dtype=np.int64, count=len(active_nodes))
        hop_edge_indices = np.flatnonzero(np.isin(dst_all, active_arr))
        hop_set = {int(idx) for idx in hop_edge_indices.tolist()}
        edges_per_hop.append(hop_set)
        if len(hop_edge_indices) > 0:
            active_nodes.update(int(x) for x in src_all[hop_edge_indices].tolist())

    union_edges: set[int] = set()
    for hop_set in edges_per_hop:
        union_edges.update(hop_set)
    union_edges.add(int(target_edge_idx))

    edge_indices_full = np.asarray(sorted(union_edges), dtype=np.int64)
    node_set: set[int] = {u_full, v_full}
    node_set.update(int(x) for x in src_all[edge_indices_full].tolist())
    node_set.update(int(x) for x in dst_all[edge_indices_full].tolist())
    node_indices_full = np.asarray(sorted(node_set), dtype=np.int64)

    if len(edge_indices_full) > max_subgraph_edges or len(node_indices_full) > max_subgraph_nodes:
        raise AppException(
            message=(
                f"Complete {num_layers}-hop computational subgraph for flow_id={target_flow_id} "
                f"(nodes={len(node_indices_full)}/{max_subgraph_nodes}, "
                f"edges={len(edge_indices_full)}/{max_subgraph_edges}) exceeds faithful explanation "
                "limits. Truncated approximations are disabled because they can diverge from the "
                "full-graph prediction."
            ),
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            error_code="EXPLANATION_SUBGRAPH_TOO_LARGE",
            details={
                "flow_id": int(target_flow_id),
                "subgraph_nodes": len(node_indices_full),
                "max_subgraph_nodes": int(max_subgraph_nodes),
                "subgraph_edges": len(edge_indices_full),
                "max_subgraph_edges": int(max_subgraph_edges),
                "num_layers": int(num_layers),
            },
        )

    local_src = np.searchsorted(node_indices_full, src_all[edge_indices_full])
    local_dst = np.searchsorted(node_indices_full, dst_all[edge_indices_full])
    edge_index_local = np.vstack([local_src, local_dst]).astype(np.int64)

    target_edge_idx_local = int(np.searchsorted(edge_indices_full, target_edge_idx))
    src_node_local = int(np.searchsorted(node_indices_full, u_full))
    dst_node_local = int(np.searchsorted(node_indices_full, v_full))
    hop1_mask = (local_dst == src_node_local) | (local_dst == dst_node_local)
    hop1_edge_indices_local = np.flatnonzero(hop1_mask).astype(np.int64)

    node_x_sub = np.ascontiguousarray(full_prepared.node_x[node_indices_full], dtype=np.float32)
    edge_attr_sub = np.ascontiguousarray(full_prepared.edge_attr[edge_indices_full], dtype=np.float32)

    return ExtractedSubgraph(
        target_edge_idx_full=int(target_edge_idx),
        target_edge_idx_local=target_edge_idx_local,
        target_flow_id=int(target_flow_id),
        src_node_full=u_full,
        dst_node_full=v_full,
        src_node_local=src_node_local,
        dst_node_local=dst_node_local,
        is_self_loop=(src_node_local == dst_node_local),
        node_indices_full=node_indices_full,
        edge_indices_full=edge_indices_full,
        edge_index_local=edge_index_local,
        hop1_edge_indices_local=hop1_edge_indices_local,
        node_x_sub=node_x_sub,
        edge_attr_sub=edge_attr_sub,
        num_layers=int(num_layers),
        num_nodes=len(node_indices_full),
        num_edges=len(edge_indices_full),
    )

def _classify_single_embedding(
    *,
    edge_embedding: torch.Tensor,
    flow_id: int,
    bank: PrototypeBank,
    threshold: float,
    normal_label_config: NormalLabelConfig,
) -> tuple[PredictionCategory, str | None, float, dict[str, float], str]:
    single_tensor = edge_embedding.detach().cpu().reshape(1, -1).to(dtype=torch.float32)
    proto_res = classify_with_prototypes(bank, single_tensor)
    sims_dict = {
        cls_name: float(proto_res.similarity_matrix[0, idx])
        for idx, cls_name in enumerate(bank.class_names)
    }
    nearest_cls = proto_res.predicted_classes[0]
    max_sim = float(proto_res.max_similarities[0])

    if bank.novel_classes:
        batch = predict_stage_b(
            bank,
            single_tensor,
            threshold=float(threshold),
            normal_label_config=normal_label_config,
        )
    else:
        batch = predict_stage_a(
            bank,
            single_tensor,
            threshold=float(threshold),
            normal_label_config=normal_label_config,
        )
    pred = batch.predictions[0]
    _ = flow_id
    return pred.category, pred.predicted_class, max_sim, sims_dict, nearest_cls

def validate_subgraph_parity(
    *,
    full_target_embedding: torch.Tensor,
    subgraph: ExtractedSubgraph,
    encoder: GraphTransformerEncoder,
    prototype_bank: PrototypeBank,
    threshold: float,
    normal_label_config: NormalLabelConfig,
    embedding_atol: float = 1e-4,
    similarity_atol: float = 1e-4,
    expected_category: PredictionCategory | None = None,
    expected_predicted_class: str | None = None,
) -> SubgraphParityReport:
    was_training = encoder.training
    encoder.eval()
    sub_data = Data(
        x=torch.from_numpy(subgraph.node_x_sub),
        edge_index=torch.from_numpy(subgraph.edge_index_local),
        edge_attr=torch.from_numpy(subgraph.edge_attr_sub),
        num_nodes=subgraph.num_nodes,
    )
    try:
        with torch.no_grad():
            sub_out = encoder(sub_data, return_projection=False)
            sub_emb = sub_out.edge_embeddings[subgraph.target_edge_idx_local].detach().cpu()
    finally:
        if was_training:
            encoder.eval()

    full_emb_1d = full_target_embedding.detach().cpu().reshape(-1).to(dtype=torch.float32)
    sub_emb_1d = sub_emb.reshape(-1).to(dtype=torch.float32)

    if not (torch.isfinite(full_emb_1d).all() and torch.isfinite(sub_emb_1d).all()):
        raise AppException(
            message="Non-finite embeddings encountered during subgraph parity check.",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="EXPLANATION_SUBGRAPH_FIDELITY_MISMATCH",
        )

    emb_diff = float(torch.max(torch.abs(sub_emb_1d - full_emb_1d)).item())

    full_cat, full_cls, full_max_sim, full_sims, _ = _classify_single_embedding(
        edge_embedding=full_emb_1d,
        flow_id=subgraph.target_flow_id,
        bank=prototype_bank,
        threshold=float(threshold),
        normal_label_config=normal_label_config,
    )
    sub_cat, sub_cls, sub_max_sim, sub_sims, _ = _classify_single_embedding(
        edge_embedding=sub_emb_1d,
        flow_id=subgraph.target_flow_id,
        bank=prototype_bank,
        threshold=float(threshold),
        normal_label_config=normal_label_config,
    )

    sim_diffs = [
        abs(full_sims[cls_name] - sub_sims[cls_name])
        for cls_name in prototype_bank.class_names
    ]
    sim_diff = float(max(sim_diffs)) if sim_diffs else 0.0

    full_rejected = full_max_sim < float(threshold)
    sub_rejected = sub_max_sim < float(threshold)

    mismatch_reasons: list[str] = []
    if emb_diff > embedding_atol:
        mismatch_reasons.append(f"embedding max_abs_diff={emb_diff:.6g} > {embedding_atol}")
    if sim_diff > similarity_atol:
        mismatch_reasons.append(f"prototype similarity max_abs_diff={sim_diff:.6g} > {similarity_atol}")
    if full_cat != sub_cat:
        mismatch_reasons.append(f"category mismatch (full={full_cat}, sub={sub_cat})")
    if full_cls != sub_cls:
        mismatch_reasons.append(f"predicted_class mismatch (full={full_cls}, sub={sub_cls})")
    if full_rejected != sub_rejected:
        mismatch_reasons.append(f"rejection decision mismatch (full={full_rejected}, sub={sub_rejected})")
    if expected_category is not None and full_cat != expected_category:
        mismatch_reasons.append(
            f"persisted category mismatch (persisted={expected_category}, live={full_cat})"
        )
    if expected_category is not None and full_cls != expected_predicted_class:
        mismatch_reasons.append(
            f"persisted predicted_class mismatch (persisted={expected_predicted_class}, live={full_cls})"
        )

    report = SubgraphParityReport(
        embedding_max_abs_diff=emb_diff,
        similarity_max_abs_diff=sim_diff,
        full_category=full_cat,
        sub_category=sub_cat,
        full_predicted_class=full_cls,
        sub_predicted_class=sub_cls,
        full_max_similarity=full_max_sim,
        sub_max_similarity=sub_max_sim,
        full_class_similarities=full_sims,
        sub_class_similarities=sub_sims,
        threshold=float(threshold),
        rejected_as_unknown=full_rejected,
        passed=(len(mismatch_reasons) == 0),
    )

    if mismatch_reasons:
        raise AppException(
            message=(
                f"Subgraph parity validation failed for flow_id={subgraph.target_flow_id}: "
                f"{'; '.join(mismatch_reasons)}."
            ),
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="EXPLANATION_SUBGRAPH_FIDELITY_MISMATCH",
            details={
                "flow_id": int(subgraph.target_flow_id),
                "embedding_max_abs_diff": emb_diff,
                "similarity_max_abs_diff": sim_diff,
                "reasons": mismatch_reasons,
            },
        )
    return report

def build_shap_background(
    *,
    background_mode: BackgroundMode,
    preprocessor: GraphFeaturePreprocessor,
    target_flow_id: int,
    is_self_loop: bool,
    max_background_samples: int,
    seed: int,
    run_prepared: PreparedGraphDataset | None = None,
    reference_prepared: PreparedGraphDataset | None = None,
    exclude_flow_id_in_reference: int | None = None,
) -> PreparedShapBackground:
    num_protos = len(preprocessor.protocol_categories)
    num_edge_cont = len(NUMERIC_FEATURE_COLUMNS)
    num_node_feats = len(NODE_FEATURE_COLUMNS)

    if background_mode == "train_preprocessor_baseline":
        known_proto_indices = [
            idx
            for idx, cat in enumerate(preprocessor.protocol_categories)
            if cat != UNKNOWN_PROTOCOL_TOKEN
        ]
        if not known_proto_indices:
            known_proto_indices = [0]

        bg_rows: list[np.ndarray] = []
        for proto_idx in known_proto_indices:
            row = np.zeros(NUM_EXPLAINED_GROUPS, dtype=np.float64)
            row[0] = float(proto_idx)
            bg_rows.append(row)

        nbr_edge_ref = np.zeros(num_protos + num_edge_cont, dtype=np.float32)
        nbr_edge_ref[known_proto_indices] = float(1.0 / len(known_proto_indices))

        return PreparedShapBackground(
            background_mode=background_mode,
            is_synthetic_baseline=True,
            description=_SYNTHETIC_BASELINE_NOTE,
            coalition_bg=np.vstack(bg_rows),
            nbr_node_ref=np.zeros(num_node_feats, dtype=np.float32),
            nbr_edge_ref=nbr_edge_ref,
            source_sample_count=len(bg_rows),
            excluded_target_flow_id=None,
        )

    source_ds = run_prepared if background_mode == "detection_run_reference" else reference_prepared
    excluded_fid = (
        target_flow_id
        if background_mode == "detection_run_reference"
        else exclude_flow_id_in_reference
    )
    if source_ds is None:
        raise AppException(
            message=f"Reference graph data is required for background_mode='{background_mode}'.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="MISSING_BACKGROUND_REFERENCE",
        )

    if "flow_id" not in source_ds.edge_traceability.columns:
        raise AppException(
            message="Reference graph is missing 'flow_id' traceability.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="MISSING_FLOW_TRACEABILITY",
        )

    ref_fids = source_ds.edge_traceability["flow_id"].astype(np.int64).to_numpy()
    if excluded_fid is not None:
        eligible_indices = np.flatnonzero(ref_fids != int(excluded_fid))
    else:
        eligible_indices = np.arange(len(ref_fids), dtype=np.int64)

    if len(eligible_indices) == 0:
        raise AppException(
            message=(
                f"No non-target flows are available to construct empirical background for "
                f"background_mode='{background_mode}'."
            ),
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            error_code="INSUFFICIENT_BACKGROUND_SAMPLES",
        )

    order = np.argsort(ref_fids[eligible_indices], kind="mergesort")
    sorted_indices = eligible_indices[order]
    sample_k = min(int(max_background_samples), len(sorted_indices))
    if len(sorted_indices) > sample_k:
        rng = np.random.default_rng(seed)
        chosen_pos = np.sort(rng.choice(len(sorted_indices), size=sample_k, replace=False))
        selected_indices = sorted_indices[chosen_pos]
    else:
        selected_indices = sorted_indices

    rows: list[np.ndarray] = []
    ref_node_vecs: list[np.ndarray] = []
    ref_edge_vecs: list[np.ndarray] = []

    for edge_idx in selected_indices.tolist():
        edge_vec = source_ds.edge_attr[edge_idx].astype(np.float32, copy=False)
        proto_idx = int(np.argmax(edge_vec[:num_protos]))
        u_ref = int(source_ds.edge_index[0, edge_idx])
        v_ref = int(source_ds.edge_index[1, edge_idx])
        u_vec = source_ds.node_x[u_ref].astype(np.float32, copy=False)
        v_vec = source_ds.node_x[v_ref].astype(np.float32, copy=False)

        row = np.zeros(NUM_EXPLAINED_GROUPS, dtype=np.float64)
        row[0] = float(proto_idx)
        row[1 : 1 + num_edge_cont] = edge_vec[num_protos:]
        if is_self_loop:
            host_avg = 0.5 * (u_vec + v_vec)
            row[22:30] = host_avg
            row[30:38] = host_avg
        else:
            row[22:30] = u_vec
            row[30:38] = v_vec
        row[38] = 0.0
        rows.append(row)

        ref_edge_vecs.append(edge_vec)
        ref_node_vecs.append(u_vec)
        ref_node_vecs.append(v_vec)

    nbr_edge_ref = np.mean(np.stack(ref_edge_vecs, axis=0), axis=0).astype(np.float32)
    nbr_node_ref = np.mean(np.stack(ref_node_vecs, axis=0), axis=0).astype(np.float32)

    desc = (
        f"Empirical unlabeled reference sample of {len(rows)} non-target flow(s) drawn "
        f"deterministically (seed={seed}) from '{background_mode}' without reading labels."
    )
    return PreparedShapBackground(
        background_mode=background_mode,
        is_synthetic_baseline=False,
        description=desc,
        coalition_bg=np.vstack(rows),
        nbr_node_ref=nbr_node_ref,
        nbr_edge_ref=nbr_edge_ref,
        source_sample_count=len(rows),
        excluded_target_flow_id=int(excluded_fid) if excluded_fid is not None else None,
    )

def _encode_target_coalition_vector(
    *,
    subgraph: ExtractedSubgraph,
    num_protos: int,
) -> np.ndarray:
    num_edge_cont = len(NUMERIC_FEATURE_COLUMNS)
    vec = np.zeros((1, NUM_EXPLAINED_GROUPS), dtype=np.float64)
    target_edge_vec = subgraph.edge_attr_sub[subgraph.target_edge_idx_local]
    vec[0, 0] = float(int(np.argmax(target_edge_vec[:num_protos])))
    vec[0, 1 : 1 + num_edge_cont] = target_edge_vec[num_protos:]
    vec[0, 22:30] = subgraph.node_x_sub[subgraph.src_node_local]
    vec[0, 30:38] = subgraph.node_x_sub[subgraph.dst_node_local]
    vec[0, 38] = 1.0
    return vec

def _resolve_target_scoring_objective(
    *,
    requested_mode: ExplainTargetMode,
    category: PredictionCategory,
    predicted_class: str | None,
    prototype_bank: PrototypeBank,
    normal_label_config: NormalLabelConfig,
) -> tuple[ResolvedExplainTarget, str | None, int | None, tuple[int, ...]]:
    if requested_mode == "auto":
        resolved: ResolvedExplainTarget = (
            "unknown_rejection_deficit" if category == "UNKNOWN" else "predicted_similarity"
        )
    else:
        resolved = requested_mode

    normal_classes = resolve_normal_labels(normal_label_config, prototype_bank.known_classes)
    normal_indices = tuple(
        idx for idx, name in enumerate(prototype_bank.class_names) if name in normal_classes
    )

    if resolved == "unknown_rejection_deficit":
        return resolved, None, None, normal_indices

    if category == "UNKNOWN" or predicted_class is None:
        raise AppException(
            message=(
                f"target_mode='{requested_mode}' requires a predicted class, but flow was rejected "
                "as UNKNOWN. Use 'auto' or 'unknown_rejection_deficit'."
            ),
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_EXPLANATION_TARGET",
        )

    if resolved == "attack_vs_normal_margin" and category not in {"KNOWN_ATTACK", "NOVEL_ATTACK"}:
        raise AppException(
            message="target_mode='attack_vs_normal_margin' applies only to attack predictions.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_EXPLANATION_TARGET",
        )

    target_idx = prototype_bank.class_names.index(predicted_class)
    return resolved, predicted_class, target_idx, normal_indices

def _make_batched_subgraph_predictor(
    *,
    subgraph: ExtractedSubgraph,
    background: PreparedShapBackground,
    num_protos: int,
    encoder: GraphTransformerEncoder,
    prototype_bank: PrototypeBank,
    threshold: float,
    resolved_target: ResolvedExplainTarget,
    target_cls_idx: int | None,
    normal_indices: tuple[int, ...],
    eval_batch_size: int,
    batch_edge_budget: int = 65536,
    use_layerwise_pruning: bool = True,
    max_wall_time_sec: float | None = None,
    deadline_start_perf: float | None = None,
):
    base_x = torch.from_numpy(subgraph.node_x_sub).to(dtype=torch.float32)
    base_edge_attr = torch.from_numpy(subgraph.edge_attr_sub).to(dtype=torch.float32)
    base_edge_index = torch.from_numpy(subgraph.edge_index_local).to(dtype=torch.long)
    if subgraph.hop1_edge_indices_local is not None:
        hop1_np = subgraph.hop1_edge_indices_local
    else:
        dst_local = subgraph.edge_index_local[1]
        hop1_np = np.flatnonzero(
            (dst_local == subgraph.src_node_local) | (dst_local == subgraph.dst_node_local)
        ).astype(np.int64)
    hop1_idx_t = torch.from_numpy(hop1_np).to(dtype=torch.long)
    hop1_edge_index = base_edge_index[:, hop1_idx_t]

    nbr_node_ref = torch.from_numpy(background.nbr_node_ref).to(dtype=torch.float32)
    nbr_edge_ref = torch.from_numpy(background.nbr_edge_ref).to(dtype=torch.float32)
    prototypes_t = prototype_bank.prototypes.detach().cpu().to(dtype=torch.float32)

    n_sub = subgraph.num_nodes
    e_sub = subgraph.num_edges
    e_hop1 = int(hop1_idx_t.numel())
    u_loc = subgraph.src_node_local
    v_loc = subgraph.dst_node_local
    e_loc = subgraph.target_edge_idx_local
    effective_batch_size = max(1, min(int(eval_batch_size), int(batch_edge_budget) // max(1, e_sub)))
    can_prune_layerwise = bool(use_layerwise_pruning and int(encoder.config.num_layers) == 2)
    other_nodes = torch.tensor(
        [n for n in range(n_sub) if n not in {u_loc, v_loc}],
        dtype=torch.long,
    )
    other_edges = torch.tensor(
        [e for e in range(e_sub) if e != e_loc],
        dtype=torch.long,
    )

    def _predict_batch(x_eval: np.ndarray) -> np.ndarray:
        arr = np.asarray(x_eval, dtype=np.float64)
        total_rows = int(arr.shape[0])
        if total_rows == 0:
            return np.empty((0,), dtype=np.float64)

        scores: list[np.ndarray] = []
        t_start = time.perf_counter() if deadline_start_perf is None else float(deadline_start_perf)
        encoder.eval()
        assert not encoder.training, "GraphTransformerEncoder must be in eval() mode during SHAP."
        with torch.inference_mode():
            for start in range(0, total_rows, effective_batch_size):
                if max_wall_time_sec is not None and (time.perf_counter() - t_start) > float(
                    max_wall_time_sec
                ):
                    raise AppException(
                        message=(
                            f"Local SHAP explanation exceeded the {float(max_wall_time_sec):.1f}s "
                            f"CPU execution time budget (subgraph_nodes={n_sub}, subgraph_edges={e_sub})."
                        ),
                        status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                        error_code="EXPLANATION_TIMEOUT",
                        details={
                            "subgraph_nodes": n_sub,
                            "subgraph_edges": e_sub,
                            "max_wall_time_sec": float(max_wall_time_sec),
                        },
                    )
                chunk = arr[start : start + effective_batch_size]
                bsz = int(chunk.shape[0])

                x_batch = base_x.unsqueeze(0).repeat(bsz, 1, 1)
                ea_batch = base_edge_attr.unsqueeze(0).repeat(bsz, 1, 1)

                chunk_t = torch.from_numpy(chunk).to(dtype=torch.float32)
                proto_ids = np.clip(np.rint(chunk[:, 0]).astype(np.int64), 0, num_protos - 1)
                proto_one_hot = torch.zeros((bsz, num_protos), dtype=torch.float32)
                proto_one_hot[torch.arange(bsz, dtype=torch.long), torch.from_numpy(proto_ids)] = 1.0

                ea_batch[:, e_loc, :num_protos] = proto_one_hot
                ea_batch[:, e_loc, num_protos:] = chunk_t[:, 1:22]

                if subgraph.is_self_loop:
                    x_batch[:, u_loc, :] = 0.5 * (chunk_t[:, 22:30] + chunk_t[:, 30:38])
                else:
                    x_batch[:, u_loc, :] = chunk_t[:, 22:30]
                    x_batch[:, v_loc, :] = chunk_t[:, 30:38]

                nbr_alpha = chunk_t[:, 38].view(bsz, 1, 1)
                if len(other_nodes) > 0:
                    x_batch[:, other_nodes, :] = (
                        nbr_alpha * x_batch[:, other_nodes, :]
                        + (1.0 - nbr_alpha) * nbr_node_ref.view(1, 1, -1)
                    )
                if len(other_edges) > 0:
                    ea_batch[:, other_edges, :] = (
                        nbr_alpha * ea_batch[:, other_edges, :]
                        + (1.0 - nbr_alpha) * nbr_edge_ref.view(1, 1, -1)
                    )

                offsets = (torch.arange(bsz, dtype=torch.long) * n_sub).view(bsz, 1, 1)
                edge_index_l1_batch = (base_edge_index.unsqueeze(0) + offsets).permute(1, 0, 2).reshape(
                    2, bsz * e_sub
                )
                x_flat = x_batch.reshape(bsz * n_sub, -1)
                ea_flat = ea_batch.reshape(bsz * e_sub, -1)

                if can_prune_layerwise:
                    edge_index_l2_batch = (
                        (hop1_edge_index.unsqueeze(0) + offsets)
                        .permute(1, 0, 2)
                        .reshape(2, bsz * e_hop1)
                    )
                    ea_idx_l1 = torch.arange(bsz * e_sub, dtype=torch.long)
                    edge_offsets = (torch.arange(bsz, dtype=torch.long) * e_sub).view(bsz, 1)
                    ea_idx_l2 = (hop1_idx_t.unsqueeze(0) + edge_offsets).reshape(-1)
                    batch_idx = torch.arange(bsz, dtype=torch.long)
                    target_src = batch_idx * n_sub + u_loc
                    target_dst = batch_idx * n_sub + v_loc
                    target_e = batch_idx * e_sub + e_loc
                    z_target = encoder.forward_target_edges_layerwise(
                        x=x_flat,
                        edge_attr=ea_flat,
                        layer_edge_indices=(edge_index_l1_batch, edge_index_l2_batch),
                        layer_edge_attr_indices=(ea_idx_l1, ea_idx_l2),
                        target_src_nodes=target_src,
                        target_dst_nodes=target_dst,
                        target_edge_indices=target_e,
                    )
                else:
                    batched_data = Data(
                        x=x_flat,
                        edge_index=edge_index_l1_batch,
                        edge_attr=ea_flat,
                        num_nodes=bsz * n_sub,
                    )
                    out = encoder(batched_data, return_projection=False)
                    target_rows = torch.arange(bsz, dtype=torch.long) * e_sub + e_loc
                    z_target = out.edge_embeddings[target_rows]
                z_norm = l2_normalize_embeddings(z_target)
                sims = torch.clamp(z_norm @ prototypes_t.T, min=-1.0, max=1.0)

                if resolved_target == "unknown_rejection_deficit":
                    max_sims = torch.max(sims, dim=-1).values
                    chunk_scores = float(threshold) - max_sims
                elif resolved_target == "attack_vs_normal_margin":
                    assert target_cls_idx is not None
                    normal_max = torch.max(sims[:, list(normal_indices)], dim=-1).values
                    chunk_scores = sims[:, target_cls_idx] - normal_max
                else:
                    assert target_cls_idx is not None
                    chunk_scores = sims[:, target_cls_idx]

                scores.append(chunk_scores.detach().cpu().numpy().astype(np.float64))

        return np.concatenate(scores, axis=0)

    return _predict_batch

def _extract_raw_feature_values(
    *,
    artifacts: LoadedGraphArtifacts,
    subgraph: ExtractedSubgraph,
) -> tuple[list[float | str | None], dict[str, Any]]:
    edge_row = artifacts.edges_df.iloc[subgraph.target_edge_idx_full]
    src_row = artifacts.nodes_df.iloc[subgraph.src_node_full]
    dst_row = artifacts.nodes_df.iloc[subgraph.dst_node_full]

    def _clean_val(val: Any) -> float | str | None:
        if val is None or pd.isna(val):
            return None
        if isinstance(val, (int, np.integer)):
            return float(int(val))
        if isinstance(val, (float, np.floating)):
            fval = float(val)
            return fval if np.isfinite(fval) else None
        return str(val)

    raw_vals: list[float | str | None] = [str(edge_row["protocol"])]
    for col in NUMERIC_FEATURE_COLUMNS:
        raw_vals.append(_clean_val(edge_row[col]))
    for col in NODE_FEATURE_COLUMNS:
        raw_vals.append(_clean_val(src_row[col]))
    for col in NODE_FEATURE_COLUMNS:
        raw_vals.append(_clean_val(dst_row[col]))
    raw_vals.append(f"{subgraph.num_nodes} nodes, {subgraph.num_edges} edges ({subgraph.num_layers}-hop)")

    trace = {
        "flow_id": int(edge_row["flow_id"]),
        "edge_id": int(edge_row["edge_id"]),
        "src_ip": str(edge_row["src_ip"]),
        "dst_ip": str(edge_row["dst_ip"]),
        "src_port": int(edge_row["src_port"]),
        "dst_port": int(edge_row["dst_port"]),
        "protocol": str(edge_row["protocol"]),
    }
    return raw_vals, trace

def explain_flow_prediction(
    *,
    artifacts: LoadedGraphArtifacts,
    target_flow_id: int,
    preprocessor: GraphFeaturePreprocessor,
    encoder: GraphTransformerEncoder,
    prototype_bank: PrototypeBank,
    threshold: float,
    normal_label_config: NormalLabelConfig,
    config: LocalShapConfig | None = None,
    reference_artifacts: LoadedGraphArtifacts | None = None,
    reference_same_dataset: bool = False,
    expected_category: PredictionCategory | None = None,
    expected_predicted_class: str | None = None,
    full_prepared: PreparedGraphDataset | None = None,
    full_target_embedding: torch.Tensor | None = None,
) -> LocalFlowShapResult:
    cfg = config or LocalShapConfig()
    start_perf = time.perf_counter()

    target_edge_idx = _find_target_edge_index(artifacts, target_flow_id)
    prepared_full = (
        full_prepared
        if full_prepared is not None
        else transform_graph_features(artifacts, preprocessor)
    )

    was_training = encoder.training
    encoder.eval()
    try:
        if full_target_embedding is None:
            bundle_full = prepare_pyg_bundle(prepared_full)
            extracted_full = extract_edge_embeddings(encoder, bundle_full, device="cpu")
            target_emb_full = extracted_full.embeddings[target_edge_idx].detach().cpu()
        else:
            target_emb_full = full_target_embedding.detach().cpu()
    finally:
        if was_training:
            encoder.eval()

    subgraph = extract_complete_l_hop_subgraph(
        full_prepared=prepared_full,
        target_edge_idx=target_edge_idx,
        target_flow_id=target_flow_id,
        num_layers=int(encoder.config.num_layers),
        max_subgraph_edges=cfg.max_subgraph_edges,
        max_subgraph_nodes=cfg.max_subgraph_nodes,
    )

    parity = validate_subgraph_parity(
        full_target_embedding=target_emb_full,
        subgraph=subgraph,
        encoder=encoder,
        prototype_bank=prototype_bank,
        threshold=float(threshold),
        normal_label_config=normal_label_config,
        embedding_atol=cfg.embedding_atol,
        similarity_atol=cfg.similarity_atol,
        expected_category=expected_category,
        expected_predicted_class=expected_predicted_class,
    )

    _, _, _, _, nearest_proto = _classify_single_embedding(
        edge_embedding=target_emb_full,
        flow_id=target_flow_id,
        bank=prototype_bank,
        threshold=float(threshold),
        normal_label_config=normal_label_config,
    )

    resolved_target, target_class, target_cls_idx, normal_indices = _resolve_target_scoring_objective(
        requested_mode=cfg.target_mode,
        category=parity.full_category,
        predicted_class=parity.full_predicted_class,
        prototype_bank=prototype_bank,
        normal_label_config=normal_label_config,
    )

    reference_prepared: PreparedGraphDataset | None = None
    if cfg.background_mode == "reference_dataset":
        if reference_artifacts is None:
            raise AppException(
                message="reference_artifacts must be supplied when background_mode='reference_dataset'.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="MISSING_BACKGROUND_REFERENCE",
            )
        reference_prepared = transform_graph_features(reference_artifacts, preprocessor)

    background = build_shap_background(
        background_mode=cfg.background_mode,
        preprocessor=preprocessor,
        target_flow_id=target_flow_id,
        is_self_loop=subgraph.is_self_loop,
        max_background_samples=cfg.max_background_samples,
        seed=cfg.seed,
        run_prepared=prepared_full if cfg.background_mode == "detection_run_reference" else None,
        reference_prepared=reference_prepared,
        exclude_flow_id_in_reference=target_flow_id if reference_same_dataset else None,
    )

    num_protos = len(preprocessor.protocol_categories)
    x_target = _encode_target_coalition_vector(subgraph=subgraph, num_protos=num_protos)
    predict_fn = _make_batched_subgraph_predictor(
        subgraph=subgraph,
        background=background,
        num_protos=num_protos,
        encoder=encoder,
        prototype_bank=prototype_bank,
        threshold=float(threshold),
        resolved_target=resolved_target,
        target_cls_idx=target_cls_idx,
        normal_indices=normal_indices,
        eval_batch_size=cfg.eval_batch_size,
        batch_edge_budget=cfg.batch_edge_budget,
        use_layerwise_pruning=cfg.use_layerwise_pruning,
        max_wall_time_sec=cfg.max_wall_time_sec,
        deadline_start_perf=start_perf,
    )

    explained_score = float(predict_fn(x_target)[0])

    with _KERNEL_RNG_LOCK:
        prev_state = np.random.get_state()
        np.random.seed(cfg.seed)
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message="Linear regression equation is singular",
                    category=UserWarning,
                )
                explainer = shap.KernelExplainer(
                    predict_fn,
                    background.coalition_bg,
                    feature_names=[d.name for d in FEATURE_DESCRIPTORS],
                    link="identity",
                )
                raw_shap = explainer.shap_values(
                    x_target,
                    nsamples=cfg.nsamples,
                    l1_reg=cfg.l1_reg,
                    silent=True,
                )
        finally:
            np.random.set_state(prev_state)

    base_value = float(np.asarray(explainer.expected_value, dtype=np.float64).reshape(-1)[0])
    shap_vec = np.asarray(raw_shap, dtype=np.float64).reshape(NUM_EXPLAINED_GROUPS)

    if not (np.isfinite(base_value) and np.isfinite(shap_vec).all() and np.isfinite(explained_score)):
        raise AppException(
            message="KernelSHAP produced non-finite attribution values.",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="EXPLANATION_COMPUTATION_FAILED",
        )

    if subgraph.is_self_loop:
        num_node_cols = len(NODE_FEATURE_COLUMNS)
        for offset in range(num_node_cols):
            sym_val = 0.5 * (shap_vec[22 + offset] + shap_vec[30 + offset])
            shap_vec[22 + offset] = sym_val
            shap_vec[30 + offset] = sym_val

    reconstruction_error = float(abs((base_value + float(np.sum(shap_vec))) - explained_score))
    raw_vals, trace = _extract_raw_feature_values(artifacts=artifacts, subgraph=subgraph)
    bg_means = np.mean(background.coalition_bg, axis=0)

    attributions_list: list[FeatureAttribution] = []
    group_totals: dict[str, float] = {}
    for idx, desc in enumerate(FEATURE_DESCRIPTORS):
        phi_val = float(shap_vec[idx])
        attributions_list.append(
            FeatureAttribution(
                feature_index=desc.index,
                feature_name=desc.name,
                display_name=desc.display_name,
                group=desc.group,
                raw_value=raw_vals[idx],
                scaled_value=float(x_target[0, idx]),
                baseline_scaled_value=float(bg_means[idx]),
                shap_value=phi_val,
                abs_shap_value=abs(phi_val),
            )
        )
        group_totals[desc.group] = float(group_totals.get(desc.group, 0.0) + phi_val)

    attributions_sorted = tuple(
        sorted(attributions_list, key=lambda item: (-item.abs_shap_value, item.feature_index))
    )

    limitations: list[str] = [
        _FIXED_TOPOLOGY_LIMITATION,
        _INTERVENTIONAL_COUPLING_LIMITATION,
        _COSINE_SCORE_LIMITATION,
    ]
    if background.is_synthetic_baseline:
        limitations.append(_SYNTHETIC_BASELINE_NOTE)

    duration_ms = round((time.perf_counter() - start_perf) * 1000.0, 3)

    return LocalFlowShapResult(
        flow_id=trace["flow_id"],
        edge_id=trace["edge_id"],
        src_ip=trace["src_ip"],
        dst_ip=trace["dst_ip"],
        src_port=trace["src_port"],
        dst_port=trace["dst_port"],
        protocol=trace["protocol"],
        category=parity.full_category,
        predicted_class=parity.full_predicted_class,
        nearest_prototype_class=nearest_proto,
        nearest_rejected_prototype=nearest_proto if parity.full_category == "UNKNOWN" else None,
        max_similarity=parity.full_max_similarity,
        threshold=float(threshold),
        decision_margin=float(parity.full_max_similarity - float(threshold)),
        class_similarities=dict(parity.full_class_similarities),
        explained_target=resolved_target,
        target_class=target_class,
        base_value=base_value,
        explained_score=explained_score,
        reconstruction_error=reconstruction_error,
        background_mode=background.background_mode,
        is_synthetic_baseline=background.is_synthetic_baseline,
        background_description=background.description,
        background_sample_count=background.source_sample_count,
        nsamples=cfg.nsamples,
        seed=cfg.seed,
        l1_reg_used=str(cfg.l1_reg),
        subgraph_nodes=subgraph.num_nodes,
        subgraph_edges=subgraph.num_edges,
        subgraph_hops=subgraph.num_layers,
        is_self_loop=subgraph.is_self_loop,
        parity_report=parity,
        attributions=attributions_sorted,
        group_totals=group_totals,
        limitations=tuple(limitations),
        duration_ms=duration_ms,
    )
