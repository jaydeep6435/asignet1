
from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from fastapi import status

from app.core.exceptions import AppException
from app.ml.shap_explainer import (
    FEATURE_DESCRIPTORS,
    NUM_EXPLAINED_GROUPS,
    LocalFlowShapResult,
    ResolvedExplainTarget,
)
from app.ml.zero_day_detector import PredictionCategory

GLOBAL_EXPLANATION_SCHEMA_VERSION = "1.0.0"

SamplingStrategy = Literal["class_balanced", "proportional", "uniform_per_stratum"]
CoverageStatusType = Literal[
    "complete",
    "partial_budget_truncated",
    "partial_subgraph_exclusions",
    "low_coverage",
]
ExclusionReasonType = Literal[
    "budget_below_active_strata",
    "all_candidates_exceeded_subgraph_limits",
    "candidate_attempt_budget_exhausted",
]
SignedMeanStatusType = Literal["computed", "omitted_mixed_objectives"]
QuantilesStatusType = Literal["computed", "run_level_only_non_additive"]
PoolingSemanticsType = Literal[
    "single_run_for_dataset",
    "screened_non_overlapping_traffic_populations",
]
PopulationScreeningStatusType = Literal["single_run", "screened_non_overlapping"]

CANONICAL_GROUP_ORDER: tuple[str, ...] = (
    "protocol",
    "packet_byte_stats",
    "timing_and_flags",
    "src_host_graph",
    "dst_host_graph",
    "neighborhood_context",
)
GROUP_FEATURE_INDICES: dict[str, tuple[int, ...]] = {
    grp: tuple(d.index for d in FEATURE_DESCRIPTORS if d.group == grp)
    for grp in CANONICAL_GROUP_ORDER
}
_CATEGORY_PRIORITY: dict[PredictionCategory, int] = {
    "UNKNOWN": 0,
    "NOVEL_ATTACK": 1,
    "KNOWN_ATTACK": 2,
    "NORMAL": 3,
}
_VALID_CATEGORIES: frozenset[str] = frozenset(_CATEGORY_PRIORITY.keys())

_NON_UNBIASED_CAVEAT = (
    "covered_population_weighted_mean_abs_shap scales weights over covered strata only; "
    "missing strata or skipped oversized-subgraph hub flows are not recovered and may bias "
    "results relative to the entire unexamined run."
)
_GROUP_CANCELLATION_NOTE = (
    "mean_absolute_net_group_attribution allows opposite-sign feature attributions within a "
    "group to cancel per flow, whereas sum_of_mean_absolute_feature_attributions accumulates "
    "unsigned feature magnitudes; neither runs a separate 6-group coalition KernelSHAP game."
)
_UNKNOWN_SEMANTIC_NOTE = (
    "UNKNOWN attributions explain threshold-rejection deficit (threshold - max_prototype_similarity) "
    "relative to known/novel prototypes; UNKNOWN flows are not confirmed attacks."
)
_STAGE_AB_OBJECTIVE_NOTE = (
    "Stage A UNKNOWN flows explain unknown_rejection_deficit while Stage B NOVEL_ATTACK flows "
    "explain predicted_similarity; normalized magnitude shares and ranks are compared rather "
    "than raw signed values across distinct scoring objectives."
)
_SCREENED_POOLING_NOTE = (
    "screened_non_overlapping_traffic_populations reflects captures passing AEGISNET source-hash, "
    "extraction-configuration compatibility, timestamp, and canonical flow-tuple screening, NOT a "
    "mathematical guarantee against undetectable upstream partial overlap (e.g., IP anonymization, "
    "shifted timestamps, or distinct flow aggregation windows)."
)

@dataclass(frozen=True)
class StratumCandidatePlan:

    category: PredictionCategory
    predicted_class: str | None
    population_count: int
    target_quota: int
    candidate_flow_ids: tuple[int, ...]

@dataclass(frozen=True)
class ExcludedStratumRecord:

    category: PredictionCategory
    predicted_class: str | None
    population_count: int
    raw_population_weight: float
    exclusion_reason: ExclusionReasonType

@dataclass(frozen=True)
class SamplingPlanResult:

    total_population_flows: int
    effective_budget: int
    strata_plans: tuple[StratumCandidatePlan, ...]
    budget_excluded_strata: tuple[ExcludedStratumRecord, ...]
    population_counts: dict[tuple[PredictionCategory, str | None], int]

@dataclass(frozen=True)
class GlobalFeatureImportance:

    feature_index: int
    feature_name: str
    display_name: str
    group: str
    rank: int
    covered_population_weighted_mean_abs_shap: float
    sample_mean_abs_shap: float
    sample_std_abs_shap: float
    median_abs_shap: float | None
    p95_abs_shap: float | None
    max_abs_shap: float
    importance_share: float
    sample_importance_share: float
    top5_frequency: float
    covered_population_weighted_signed_mean_shap: float | None
    sample_signed_mean_shap: float | None
    signed_std_shap: float | None
    positive_fraction: float | None
    negative_fraction: float | None
    direction_consistency: float | None

@dataclass(frozen=True)
class GlobalGroupImportance:

    group: str
    feature_count: int
    rank: int
    covered_population_weighted_mean_absolute_net_group_attribution: float
    mean_absolute_net_group_attribution: float
    covered_population_weighted_sum_of_mean_absolute_feature_attributions: float
    sum_of_mean_absolute_feature_attributions: float
    net_group_importance_share: float
    feature_magnitude_sum_share: float
    covered_population_weighted_signed_mean_net_group_attribution: float | None
    signed_mean_net_group_attribution: float | None

@dataclass(frozen=True)
class StratumSufficientStats:

    category: PredictionCategory
    predicted_class: str | None
    explained_target: ResolvedExplainTarget
    population_count: int
    target_quota: int
    attempted_count: int
    explained_count: int
    oversized_subgraph_excluded_count: int
    sum_abs_shap: tuple[float, ...]
    sum_sq_abs_shap: tuple[float, ...]
    sum_signed_shap: tuple[float, ...]
    sum_sq_signed_shap: tuple[float, ...]
    positive_count: tuple[int, ...]
    negative_count: tuple[int, ...]
    top5_hit_count: tuple[int, ...]
    max_abs_shap: tuple[float, ...]
    group_sum_abs_net: dict[str, float]
    group_sum_sq_abs_net: dict[str, float]
    group_sum_signed: dict[str, float]

@dataclass(frozen=True)
class StratumCoverageRecord:

    category: PredictionCategory
    predicted_class: str | None
    explained_target: ResolvedExplainTarget | None
    population_count: int
    target_quota: int
    attempted_count: int
    explained_count: int
    oversized_subgraph_excluded_count: int
    stratum_sampled_fraction: float
    stratum_oversized_excluded_rate: float
    raw_population_weight: float
    covered_population_weight: float

@dataclass(frozen=True)
class GlobalCoverageMetrics:

    total_population_flows: int
    explained_flows: int
    covered_population_flows: int
    attempted_candidates: int
    reused_local_cache_count: int
    newly_computed_count: int
    oversized_subgraph_excluded_count: int
    represented_population_coverage: float
    sampled_flow_fraction: float
    attempted_flow_fraction: float
    oversized_subgraph_excluded_rate: float
    coverage_status: CoverageStatusType
    is_partial_coverage: bool
    excluded_strata: tuple[ExcludedStratumRecord, ...]
    strata_coverage: tuple[StratumCoverageRecord, ...]

@dataclass(frozen=True)
class GlobalObjectiveSummary:

    explained_target: ResolvedExplainTarget
    flow_count: int
    population_flows: int
    features: tuple[GlobalFeatureImportance, ...]
    groups: tuple[GlobalGroupImportance, ...]

@dataclass(frozen=True)
class GlobalCategorySummary:

    category: PredictionCategory
    predicted_class: str | None
    is_confirmed_attack: bool
    interpretation_note: str
    explained_target: ResolvedExplainTarget
    population_count: int
    explained_count: int
    raw_population_weight: float
    covered_population_weight: float
    features: tuple[GlobalFeatureImportance, ...]
    groups: tuple[GlobalGroupImportance, ...]

@dataclass(frozen=True)
class DistinctiveFeature:

    feature_index: int
    feature_name: str
    display_name: str
    group: str
    class_importance_share: float
    mean_other_class_share: float
    contrast_delta: float

@dataclass(frozen=True)
class GlobalClassProfile:

    class_name: str
    category: Literal["NORMAL", "KNOWN_ATTACK", "NOVEL_ATTACK"]
    is_confirmed_attack: bool
    explained_target: ResolvedExplainTarget
    population_count: int
    explained_count: int
    raw_population_weight: float
    covered_population_weight: float
    features: tuple[GlobalFeatureImportance, ...]
    groups: tuple[GlobalGroupImportance, ...]
    distinctive_features: tuple[DistinctiveFeature, ...]

@dataclass(frozen=True)
class PairwiseClassSimilarity:

    class_a: str
    class_b: str
    cosine_similarity: float

@dataclass(frozen=True)
class GlobalAggregationResult:

    signed_mean_status: SignedMeanStatusType
    quantiles_status: QuantilesStatusType
    coverage: GlobalCoverageMetrics
    features: tuple[GlobalFeatureImportance, ...]
    groups: tuple[GlobalGroupImportance, ...]
    by_objective: tuple[GlobalObjectiveSummary, ...]
    by_category: tuple[GlobalCategorySummary, ...]
    class_profiles: tuple[GlobalClassProfile, ...]
    pairwise_class_similarities: tuple[PairwiseClassSimilarity, ...]
    stratum_sufficient_statistics: tuple[StratumSufficientStats, ...]
    limitations: tuple[str, ...]

@dataclass(frozen=True)
class CategoryDistributionDelta:

    category: PredictionCategory
    baseline_population_count: int
    candidate_population_count: int
    baseline_rate: float
    candidate_rate: float
    rate_delta: float

@dataclass(frozen=True)
class FeatureImportanceDelta:

    feature_index: int
    feature_name: str
    display_name: str
    group: str
    baseline_share: float
    candidate_share: float
    share_delta: float
    baseline_rank: int
    candidate_rank: int
    rank_shift: int

@dataclass(frozen=True)
class GroupImportanceDelta:

    group: str
    baseline_net_share: float
    candidate_net_share: float
    net_share_delta: float
    baseline_sum_share: float
    candidate_sum_share: float
    sum_share_delta: float

@dataclass(frozen=True)
class UnknownToNovelTransitionSummary:

    novel_class_name: str
    stage_a_unknown_objective: ResolvedExplainTarget
    stage_b_novel_objective: ResolvedExplainTarget
    stage_a_unknown_count: int
    stage_b_novel_count: int
    stage_b_remaining_unknown_count: int
    profile_cosine_similarity: float
    top_feature_shifts: tuple[FeatureImportanceDelta, ...]
    objective_shift_note: str

@dataclass(frozen=True)
class GlobalComparisonResult:

    category_distribution_deltas: tuple[CategoryDistributionDelta, ...]
    profile_cosine_similarity: float
    profile_spearman_correlation: float
    top5_jaccard_overlap: float
    top10_jaccard_overlap: float
    feature_deltas: tuple[FeatureImportanceDelta, ...]
    group_deltas: tuple[GroupImportanceDelta, ...]
    unknown_to_novel_transitions: tuple[UnknownToNovelTransitionSummary, ...]
    limitations: tuple[str, ...]

def _parse_stratum_key(raw_category: object, raw_class: object) -> tuple[PredictionCategory, str | None]:
    cat_str = str(raw_category)
    if cat_str not in _VALID_CATEGORIES:
        raise AppException(
            message=f"Invalid prediction category '{cat_str}' in predictions artifact.",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="DETECTION_ARTIFACT_CORRUPT",
        )
    cat: PredictionCategory = cat_str
    if raw_class is None or pd.isna(raw_class):
        cls_val = None
    else:
        cls_val = str(raw_class)
    if cat == "UNKNOWN" and cls_val is not None:
        raise AppException(
            message="Corrupt predictions artifact: UNKNOWN flow must not have predicted_class.",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="DETECTION_ARTIFACT_CORRUPT",
        )
    if cat != "UNKNOWN" and not cls_val:
        raise AppException(
            message=f"Corrupt predictions artifact: {cat} flow is missing predicted_class.",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="DETECTION_ARTIFACT_CORRUPT",
        )
    return cat, cls_val

def _largest_remainder_allocate(
    *,
    keys: Sequence[tuple[PredictionCategory, str | None]],
    weights: Sequence[float],
    capacities: Sequence[int],
    total_extra: int,
    pop_counts: Sequence[int],
) -> dict[tuple[PredictionCategory, str | None], int]:
    assigned = {k: 0 for k in keys}
    if total_extra <= 0 or not keys:
        return assigned

    eligible_indices = [idx for idx, cap in enumerate(capacities) if cap > 0]
    remaining = int(total_extra)
    while remaining > 0 and eligible_indices:
        weight_sum = sum(max(0.0, float(weights[idx])) for idx in eligible_indices)
        if weight_sum <= 0.0:
            raw_shares = {
                idx: remaining / float(len(eligible_indices)) for idx in eligible_indices
            }
        else:
            raw_shares = {
                idx: remaining * (max(0.0, float(weights[idx])) / weight_sum)
                for idx in eligible_indices
            }

        step_alloc: dict[int, int] = {}
        remainders: list[tuple[float, int, int, str, str, int]] = []
        allocated_this_round = 0
        for idx in eligible_indices:
            base = min(capacities[idx] - assigned[keys[idx]], math.floor(raw_shares[idx]))
            step_alloc[idx] = base
            allocated_this_round += base
            cat, cls_name = keys[idx]
            rem = raw_shares[idx] - math.floor(raw_shares[idx])
            remainders.append(
                (
                    -rem,
                    _CATEGORY_PRIORITY[cat],
                    -int(pop_counts[idx]),
                    cls_name or "",
                    cat,
                    idx,
                )
            )

        leftover = min(
            remaining - allocated_this_round,
            sum(
                (capacities[idx] - assigned[keys[idx]] - step_alloc[idx])
                for idx in eligible_indices
            ),
        )
        for _rem, _prio, _neg_pop, _cls, _cat, idx in sorted(remainders):
            if leftover <= 0:
                break
            headroom = capacities[idx] - assigned[keys[idx]] - step_alloc[idx]
            if headroom > 0:
                step_alloc[idx] += 1
                leftover -= 1

        moved = 0
        for idx, add_qty in step_alloc.items():
            if add_qty > 0:
                assigned[keys[idx]] += add_qty
                moved += add_qty
        if moved == 0:
            break
        remaining -= moved
        eligible_indices = [idx for idx in eligible_indices if capacities[idx] - assigned[keys[idx]] > 0]
    return assigned

def _derive_stratum_seed(base_seed: int, category: PredictionCategory, predicted_class: str | None) -> int:
    token = f"{int(base_seed)}:{category}:{predicted_class if predicted_class is not None else '__NONE__'}"
    digest = hashlib.sha256(token.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little")

def select_stratified_flow_candidates(
    *,
    predictions_df: pd.DataFrame,
    max_samples: int,
    min_stratum_samples: int,
    sampling_strategy: SamplingStrategy,
    seed: int,
) -> SamplingPlanResult:
    if predictions_df is None or len(predictions_df) == 0:
        raise AppException(
            message="Detection run has zero predictions and cannot produce global explanations.",
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            error_code="EMPTY_RUN_NOT_EXPLAINABLE",
        )

    if max_samples < 1:
        raise AppException(
            message=f"max_samples must be >= 1, got {max_samples}.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_EXPLANATION_REQUEST",
        )

    required_cols = {"flow_id", "category", "predicted_class"}
    if not required_cols.issubset(set(predictions_df.columns)):
        raise AppException(
            message="Predictions artifact is missing required columns for global sampling.",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="DETECTION_ARTIFACT_CORRUPT",
        )

    grouped_fids: dict[tuple[PredictionCategory, str | None], list[int]] = {}
    for fid_raw, cat_raw, cls_raw in zip(
        predictions_df["flow_id"].tolist(),
        predictions_df["category"].tolist(),
        predictions_df["predicted_class"].tolist(),
        strict=True,
    ):
        cat, cls_name = _parse_stratum_key(cat_raw, cls_raw)
        grouped_fids.setdefault((cat, cls_name), []).append(int(fid_raw))

    total_n = sum(len(v) for v in grouped_fids.values())
    if total_n == 0:
        raise AppException(
            message="Detection run has zero predictions and cannot produce global explanations.",
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            error_code="EMPTY_RUN_NOT_EXPLAINABLE",
        )

    for key, value in grouped_fids.items():
        grouped_fids[key] = sorted(value)

    sorted_keys = sorted(
        grouped_fids.keys(),
        key=lambda k: (_CATEGORY_PRIORITY[k[0]], -len(grouped_fids[k]), k[1] or "", k[0]),
    )
    pop_counts = {k: len(grouped_fids[k]) for k in sorted_keys}
    effective_budget = min(total_n, int(max_samples))
    num_strata = len(sorted_keys)

    quotas: dict[tuple[PredictionCategory, str | None], int] = {k: 0 for k in sorted_keys}
    budget_excluded: list[ExcludedStratumRecord] = []

    if total_n <= effective_budget:
        for k in sorted_keys:
            quotas[k] = pop_counts[k]
    elif effective_budget < num_strata:
        for k in sorted_keys[:effective_budget]:
            quotas[k] = 1
        for k in sorted_keys[effective_budget:]:
            budget_excluded.append(
                ExcludedStratumRecord(
                    category=k[0],
                    predicted_class=k[1],
                    population_count=pop_counts[k],
                    raw_population_weight=float(pop_counts[k] / total_n),
                    exclusion_reason="budget_below_active_strata",
                )
            )
    else:
        if sampling_strategy == "uniform_per_stratum":
            remaining = effective_budget
            while remaining > 0:
                progressed = False
                for k in sorted_keys:
                    if quotas[k] < pop_counts[k] and remaining > 0:
                        quotas[k] += 1
                        remaining -= 1
                        progressed = True
                if not progressed:
                    break
        else:
            if sampling_strategy == "class_balanced":
                floor_cap = max(1, min(int(min_stratum_samples), effective_budget // num_strata))
            else:
                floor_cap = 1
            for k in sorted_keys:
                quotas[k] = min(pop_counts[k], floor_cap)
            remaining = effective_budget - sum(quotas.values())
            if remaining > 0:
                capacities = [pop_counts[k] - quotas[k] for k in sorted_keys]
                counts_seq = [pop_counts[k] for k in sorted_keys]
                if sampling_strategy == "class_balanced":
                    weights = [math.sqrt(float(pop_counts[k])) for k in sorted_keys]
                else:
                    weights = [float(pop_counts[k]) for k in sorted_keys]
                extra = _largest_remainder_allocate(
                    keys=sorted_keys,
                    weights=weights,
                    capacities=capacities,
                    total_extra=remaining,
                    pop_counts=counts_seq,
                )
                for k, add_qty in extra.items():
                    quotas[k] += add_qty

    plans: list[StratumCandidatePlan] = []
    for k in sorted_keys:
        if quotas[k] <= 0:
            continue
        fids = grouped_fids[k]
        s_seed = _derive_stratum_seed(seed, k[0], k[1])
        rng = np.random.default_rng(s_seed)
        perm = rng.permutation(len(fids))
        shuffled = tuple(int(fids[idx]) for idx in perm.tolist())
        plans.append(
            StratumCandidatePlan(
                category=k[0],
                predicted_class=k[1],
                population_count=pop_counts[k],
                target_quota=quotas[k],
                candidate_flow_ids=shuffled,
            )
        )

    return SamplingPlanResult(
        total_population_flows=total_n,
        effective_budget=effective_budget,
        strata_plans=tuple(plans),
        budget_excluded_strata=tuple(budget_excluded),
        population_counts=pop_counts,
    )

def _compute_feature_vector_from_result(res: LocalFlowShapResult) -> np.ndarray:
    by_idx = {int(attr.feature_index): float(attr.shap_value) for attr in res.attributions}
    if len(by_idx) != NUM_EXPLAINED_GROUPS:
        raise AppException(
            message="Local SHAP attribution payload does not match the expected 39 features.",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="EXPLANATION_COMPUTATION_FAILED",
        )
    vec = np.array([by_idx[idx] for idx in range(NUM_EXPLAINED_GROUPS)], dtype=np.float64)
    if not np.isfinite(vec).all():
        raise AppException(
            message="Non-finite local SHAP attributions encountered during global aggregation.",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="EXPLANATION_COMPUTATION_FAILED",
        )
    return vec

def _top5_hit_mask(shap_vec: np.ndarray) -> np.ndarray:
    ranked_indices = sorted(
        range(NUM_EXPLAINED_GROUPS),
        key=lambda idx: (-abs(float(shap_vec[idx])), idx),
    )
    mask = np.zeros(NUM_EXPLAINED_GROUPS, dtype=np.int64)
    for idx in ranked_indices[:5]:
        mask[idx] = 1
    return mask

def _build_sufficient_stats_from_matrix(
    *,
    category: PredictionCategory,
    predicted_class: str | None,
    explained_target: ResolvedExplainTarget,
    population_count: int,
    target_quota: int,
    attempted_count: int,
    oversized_subgraph_excluded_count: int,
    shap_matrix: np.ndarray,
) -> StratumSufficientStats:
    n_rows = int(shap_matrix.shape[0])
    if n_rows == 0:
        zeros_f = tuple(0.0 for _ in range(NUM_EXPLAINED_GROUPS))
        zeros_i = tuple(0 for _ in range(NUM_EXPLAINED_GROUPS))
        zero_grp = {grp: 0.0 for grp in CANONICAL_GROUP_ORDER}
        return StratumSufficientStats(
            category=category,
            predicted_class=predicted_class,
            explained_target=explained_target,
            population_count=int(population_count),
            target_quota=int(target_quota),
            attempted_count=int(attempted_count),
            explained_count=0,
            oversized_subgraph_excluded_count=int(oversized_subgraph_excluded_count),
            sum_abs_shap=zeros_f,
            sum_sq_abs_shap=zeros_f,
            sum_signed_shap=zeros_f,
            sum_sq_signed_shap=zeros_f,
            positive_count=zeros_i,
            negative_count=zeros_i,
            top5_hit_count=zeros_i,
            max_abs_shap=zeros_f,
            group_sum_abs_net=dict(zero_grp),
            group_sum_sq_abs_net=dict(zero_grp),
            group_sum_signed=dict(zero_grp),
        )

    abs_mat = np.abs(shap_matrix)
    sum_abs = np.sum(abs_mat, axis=0)
    sum_sq_abs = np.sum(abs_mat * abs_mat, axis=0)
    sum_signed = np.sum(shap_matrix, axis=0)
    sum_sq_signed = np.sum(shap_matrix * shap_matrix, axis=0)
    pos_cnt = np.sum(shap_matrix > 0.0, axis=0)
    neg_cnt = np.sum(shap_matrix < 0.0, axis=0)
    max_abs = np.max(abs_mat, axis=0)

    top5_counts = np.zeros(NUM_EXPLAINED_GROUPS, dtype=np.int64)
    for row_idx in range(n_rows):
        top5_counts += _top5_hit_mask(shap_matrix[row_idx])

    grp_sum_abs_net: dict[str, float] = {}
    grp_sum_sq_abs_net: dict[str, float] = {}
    grp_sum_signed: dict[str, float] = {}
    for grp in CANONICAL_GROUP_ORDER:
        idxs = GROUP_FEATURE_INDICES[grp]
        net_vec = np.sum(shap_matrix[:, idxs], axis=1)
        abs_net = np.abs(net_vec)
        grp_sum_abs_net[grp] = float(np.sum(abs_net))
        grp_sum_sq_abs_net[grp] = float(np.sum(abs_net * abs_net))
        grp_sum_signed[grp] = float(np.sum(net_vec))

    return StratumSufficientStats(
        category=category,
        predicted_class=predicted_class,
        explained_target=explained_target,
        population_count=int(population_count),
        target_quota=int(target_quota),
        attempted_count=int(attempted_count),
        explained_count=n_rows,
        oversized_subgraph_excluded_count=int(oversized_subgraph_excluded_count),
        sum_abs_shap=tuple(float(x) for x in sum_abs.tolist()),
        sum_sq_abs_shap=tuple(float(x) for x in sum_sq_abs.tolist()),
        sum_signed_shap=tuple(float(x) for x in sum_signed.tolist()),
        sum_sq_signed_shap=tuple(float(x) for x in sum_sq_signed.tolist()),
        positive_count=tuple(int(x) for x in pos_cnt.tolist()),
        negative_count=tuple(int(x) for x in neg_cnt.tolist()),
        top5_hit_count=tuple(int(x) for x in top5_counts.tolist()),
        max_abs_shap=tuple(float(x) for x in max_abs.tolist()),
        group_sum_abs_net=grp_sum_abs_net,
        group_sum_sq_abs_net=grp_sum_sq_abs_net,
        group_sum_signed=grp_sum_signed,
    )

def _compute_feature_and_group_tables_from_cells(
    *,
    cells: Sequence[StratumSufficientStats],
    raw_matrices: Sequence[np.ndarray] | None,
    include_quantiles: bool,
) -> tuple[
    tuple[GlobalFeatureImportance, ...],
    tuple[GlobalGroupImportance, ...],
    SignedMeanStatusType,
]:
    covered_cells = [c for c in cells if c.explained_count > 0]
    if not covered_cells:
        raise AppException(
            message="No valid local explanations exist in the target slice.",
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            error_code="GLOBAL_EXPLANATION_NO_VALID_SAMPLES",
        )

    objectives = {c.explained_target for c in covered_cells}
    homogeneous = len(objectives) == 1
    signed_status: SignedMeanStatusType = "computed" if homogeneous else "omitted_mixed_objectives"

    total_cov_pop = sum(c.population_count for c in covered_cells)
    use_pop_weights = total_cov_pop > 0
    cell_weights = [
        (c.population_count / float(total_cov_pop)) if use_pop_weights else (1.0 / len(covered_cells))
        for c in covered_cells
    ]
    total_samples = sum(c.explained_count for c in covered_cells)

    w_abs = np.zeros(NUM_EXPLAINED_GROUPS, dtype=np.float64)
    w_signed = np.zeros(NUM_EXPLAINED_GROUPS, dtype=np.float64)
    w_sq_signed = np.zeros(NUM_EXPLAINED_GROUPS, dtype=np.float64)
    w_pos = np.zeros(NUM_EXPLAINED_GROUPS, dtype=np.float64)
    w_neg = np.zeros(NUM_EXPLAINED_GROUPS, dtype=np.float64)
    w_top5 = np.zeros(NUM_EXPLAINED_GROUPS, dtype=np.float64)

    s_abs_sum = np.zeros(NUM_EXPLAINED_GROUPS, dtype=np.float64)
    s_sq_abs_sum = np.zeros(NUM_EXPLAINED_GROUPS, dtype=np.float64)
    s_signed_sum = np.zeros(NUM_EXPLAINED_GROUPS, dtype=np.float64)
    s_max_abs = np.zeros(NUM_EXPLAINED_GROUPS, dtype=np.float64)

    for c, wt in zip(covered_cells, cell_weights, strict=True):
        n_c = float(c.explained_count)
        cell_abs = np.asarray(c.sum_abs_shap, dtype=np.float64) / n_c
        cell_signed = np.asarray(c.sum_signed_shap, dtype=np.float64) / n_c
        cell_sq_signed = np.asarray(c.sum_sq_signed_shap, dtype=np.float64) / n_c
        cell_pos = np.asarray(c.positive_count, dtype=np.float64) / n_c
        cell_neg = np.asarray(c.negative_count, dtype=np.float64) / n_c
        cell_top5 = np.asarray(c.top5_hit_count, dtype=np.float64) / n_c

        w_abs += wt * cell_abs
        w_signed += wt * cell_signed
        w_sq_signed += wt * cell_sq_signed
        w_pos += wt * cell_pos
        w_neg += wt * cell_neg
        w_top5 += wt * cell_top5

        s_abs_sum += np.asarray(c.sum_abs_shap, dtype=np.float64)
        s_sq_abs_sum += np.asarray(c.sum_sq_abs_shap, dtype=np.float64)
        s_signed_sum += np.asarray(c.sum_signed_shap, dtype=np.float64)
        s_max_abs = np.maximum(s_max_abs, np.asarray(c.max_abs_shap, dtype=np.float64))

    s_abs_mean = s_abs_sum / float(total_samples)
    s_abs_var = np.maximum(0.0, (s_sq_abs_sum / float(total_samples)) - (s_abs_mean * s_abs_mean))
    s_abs_std = np.sqrt(s_abs_var)
    s_signed_mean = s_signed_sum / float(total_samples)

    w_abs_sum = float(np.sum(w_abs))
    s_abs_mean_sum = float(np.sum(s_abs_mean))

    medians: np.ndarray | None = None
    p95s: np.ndarray | None = None
    if include_quantiles and raw_matrices:
        stacked = np.abs(np.vstack(list(raw_matrices)))
        medians = np.median(stacked, axis=0)
        p95s = np.percentile(stacked, 95, axis=0)

    raw_features: list[GlobalFeatureImportance] = []
    for desc in FEATURE_DESCRIPTORS:
        j = desc.index
        w_mean_abs_j = float(w_abs[j])
        s_mean_abs_j = float(s_abs_mean[j])
        share_j = (w_mean_abs_j / w_abs_sum) if w_abs_sum > 0.0 else 0.0
        s_share_j = (s_mean_abs_j / s_abs_mean_sum) if s_abs_mean_sum > 0.0 else 0.0

        if homogeneous:
            w_signed_j: float | None = float(w_signed[j])
            s_signed_j: float | None = float(s_signed_mean[j])
            signed_var_j = max(0.0, float(w_sq_signed[j]) - (w_signed_j * w_signed_j))
            signed_std_j: float | None = float(math.sqrt(signed_var_j))
            pos_frac_j: float | None = float(w_pos[j])
            neg_frac_j: float | None = float(w_neg[j])
            consistency_j: float | None = (
                min(1.0, abs(w_signed_j) / w_mean_abs_j) if w_mean_abs_j > 0.0 else 0.0
            )
        else:
            w_signed_j = None
            s_signed_j = None
            signed_std_j = None
            pos_frac_j = None
            neg_frac_j = None
            consistency_j = None

        raw_features.append(
            GlobalFeatureImportance(
                feature_index=j,
                feature_name=desc.name,
                display_name=desc.display_name,
                group=desc.group,
                rank=0,
                covered_population_weighted_mean_abs_shap=w_mean_abs_j,
                sample_mean_abs_shap=s_mean_abs_j,
                sample_std_abs_shap=float(s_abs_std[j]),
                median_abs_shap=float(medians[j]) if medians is not None else None,
                p95_abs_shap=float(p95s[j]) if p95s is not None else None,
                max_abs_shap=float(s_max_abs[j]),
                importance_share=share_j,
                sample_importance_share=s_share_j,
                top5_frequency=float(w_top5[j]),
                covered_population_weighted_signed_mean_shap=w_signed_j,
                sample_signed_mean_shap=s_signed_j,
                signed_std_shap=signed_std_j,
                positive_fraction=pos_frac_j,
                negative_fraction=neg_frac_j,
                direction_consistency=consistency_j,
            )
        )

    ranked_features_list = sorted(
        raw_features,
        key=lambda f: (-f.covered_population_weighted_mean_abs_shap, f.feature_index),
    )
    ranked_features = tuple(
        GlobalFeatureImportance(
            feature_index=f.feature_index,
            feature_name=f.feature_name,
            display_name=f.display_name,
            group=f.group,
            rank=idx + 1,
            covered_population_weighted_mean_abs_shap=f.covered_population_weighted_mean_abs_shap,
            sample_mean_abs_shap=f.sample_mean_abs_shap,
            sample_std_abs_shap=f.sample_std_abs_shap,
            median_abs_shap=f.median_abs_shap,
            p95_abs_shap=f.p95_abs_shap,
            max_abs_shap=f.max_abs_shap,
            importance_share=f.importance_share,
            sample_importance_share=f.sample_importance_share,
            top5_frequency=f.top5_frequency,
            covered_population_weighted_signed_mean_shap=f.covered_population_weighted_signed_mean_shap,
            sample_signed_mean_shap=f.sample_signed_mean_shap,
            signed_std_shap=f.signed_std_shap,
            positive_fraction=f.positive_fraction,
            negative_fraction=f.negative_fraction,
            direction_consistency=f.direction_consistency,
        )
        for idx, f in enumerate(ranked_features_list)
    )

    by_idx_feature = {f.feature_index: f for f in ranked_features}
    grp_w_net: dict[str, float] = {}
    grp_s_net: dict[str, float] = {}
    grp_w_sum: dict[str, float] = {}
    grp_s_sum: dict[str, float] = {}
    grp_w_signed: dict[str, float | None] = {}
    grp_s_signed: dict[str, float | None] = {}

    for grp in CANONICAL_GROUP_ORDER:
        idxs = GROUP_FEATURE_INDICES[grp]
        w_net_val = 0.0
        s_net_tot = 0.0
        w_sig_val = 0.0
        s_sig_tot = 0.0
        for c, wt in zip(covered_cells, cell_weights, strict=True):
            n_c = float(c.explained_count)
            w_net_val += wt * (c.group_sum_abs_net[grp] / n_c)
            s_net_tot += c.group_sum_abs_net[grp]
            w_sig_val += wt * (c.group_sum_signed[grp] / n_c)
            s_sig_tot += c.group_sum_signed[grp]
        grp_w_net[grp] = float(w_net_val)
        grp_s_net[grp] = float(s_net_tot / float(total_samples))
        grp_w_sum[grp] = float(
            sum(by_idx_feature[i].covered_population_weighted_mean_abs_shap for i in idxs)
        )
        grp_s_sum[grp] = float(sum(by_idx_feature[i].sample_mean_abs_shap for i in idxs))
        grp_w_signed[grp] = float(w_sig_val) if homogeneous else None
        grp_s_signed[grp] = float(s_sig_tot / float(total_samples)) if homogeneous else None

    tot_w_net = sum(grp_w_net.values())
    tot_w_sum = sum(grp_w_sum.values())
    raw_groups = [
        GlobalGroupImportance(
            group=grp,
            feature_count=len(GROUP_FEATURE_INDICES[grp]),
            rank=0,
            covered_population_weighted_mean_absolute_net_group_attribution=grp_w_net[grp],
            mean_absolute_net_group_attribution=grp_s_net[grp],
            covered_population_weighted_sum_of_mean_absolute_feature_attributions=grp_w_sum[grp],
            sum_of_mean_absolute_feature_attributions=grp_s_sum[grp],
            net_group_importance_share=(grp_w_net[grp] / tot_w_net) if tot_w_net > 0.0 else 0.0,
            feature_magnitude_sum_share=(grp_w_sum[grp] / tot_w_sum) if tot_w_sum > 0.0 else 0.0,
            covered_population_weighted_signed_mean_net_group_attribution=grp_w_signed[grp],
            signed_mean_net_group_attribution=grp_s_signed[grp],
        )
        for grp in CANONICAL_GROUP_ORDER
    ]
    sorted_groups = sorted(
        raw_groups,
        key=lambda g: (
            -g.covered_population_weighted_mean_absolute_net_group_attribution,
            g.group,
        ),
    )
    ranked_groups = tuple(
        GlobalGroupImportance(
            group=g.group,
            feature_count=g.feature_count,
            rank=idx + 1,
            covered_population_weighted_mean_absolute_net_group_attribution=(
                g.covered_population_weighted_mean_absolute_net_group_attribution
            ),
            mean_absolute_net_group_attribution=g.mean_absolute_net_group_attribution,
            covered_population_weighted_sum_of_mean_absolute_feature_attributions=(
                g.covered_population_weighted_sum_of_mean_absolute_feature_attributions
            ),
            sum_of_mean_absolute_feature_attributions=g.sum_of_mean_absolute_feature_attributions,
            net_group_importance_share=g.net_group_importance_share,
            feature_magnitude_sum_share=g.feature_magnitude_sum_share,
            covered_population_weighted_signed_mean_net_group_attribution=(
                g.covered_population_weighted_signed_mean_net_group_attribution
            ),
            signed_mean_net_group_attribution=g.signed_mean_net_group_attribution,
        )
        for idx, g in enumerate(sorted_groups)
    )
    return ranked_features, ranked_groups, signed_status

def _cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    norm_a = float(np.linalg.norm(vec_a))
    norm_b = float(np.linalg.norm(vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    val = float(np.dot(vec_a, vec_b) / (norm_a * norm_b))
    return float(max(-1.0, min(1.0, val)))

def _build_slices_and_coverage(
    *,
    stats_cells: Sequence[StratumSufficientStats],
    raw_matrices_by_key: dict[tuple[PredictionCategory, str | None], list[np.ndarray]] | None,
    reused_local_cache_count: int,
    newly_computed_count: int,
    budget_excluded_strata: Sequence[ExcludedStratumRecord],
    low_coverage_threshold: float,
    max_subgraph_exclusion_rate: float,
    require_minimum_coverage: bool,
    is_pooled_dataset: bool,
) -> GlobalAggregationResult:
    include_quantiles = not is_pooled_dataset and raw_matrices_by_key is not None
    quantiles_status: QuantilesStatusType = (
        "computed" if include_quantiles else "run_level_only_non_additive"
    )

    covered_cells = [c for c in stats_cells if c.explained_count > 0]
    if not covered_cells:
        raise AppException(
            message="No candidate flows completed faithful subgraph parity checks.",
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            error_code="GLOBAL_EXPLANATION_NO_VALID_SAMPLES",
        )

    total_pop = sum(c.population_count for c in stats_cells) + sum(
        ex.population_count for ex in budget_excluded_strata
    )
    covered_pop = sum(c.population_count for c in covered_cells)
    explained_flows = sum(c.explained_count for c in covered_cells)
    attempted_candidates = sum(c.attempted_count for c in stats_cells)
    oversized_excluded = sum(c.oversized_subgraph_excluded_count for c in stats_cells)

    represented_cov = float(covered_pop / total_pop) if total_pop > 0 else 0.0
    sampled_frac = float(explained_flows / total_pop) if total_pop > 0 else 0.0
    attempted_frac = float(attempted_candidates / total_pop) if total_pop > 0 else 0.0
    exclusion_rate = (
        float(oversized_excluded / attempted_candidates) if attempted_candidates > 0 else 0.0
    )

    excluded_list: list[ExcludedStratumRecord] = list(budget_excluded_strata)
    for c in stats_cells:
        if c.explained_count == 0 and c.population_count > 0:
            reason: ExclusionReasonType = (
                "all_candidates_exceeded_subgraph_limits"
                if c.oversized_subgraph_excluded_count >= c.attempted_count and c.attempted_count > 0
                else "candidate_attempt_budget_exhausted"
            )
            excluded_list.append(
                ExcludedStratumRecord(
                    category=c.category,
                    predicted_class=c.predicted_class,
                    population_count=c.population_count,
                    raw_population_weight=float(c.population_count / total_pop) if total_pop > 0 else 0.0,
                    exclusion_reason=reason,
                )
            )

    strata_cov_records: list[StratumCoverageRecord] = []
    for c in sorted(
        stats_cells,
        key=lambda x: (_CATEGORY_PRIORITY[x.category], x.predicted_class or "", x.category),
    ):
        raw_w = float(c.population_count / total_pop) if total_pop > 0 else 0.0
        cov_w = (
            float(c.population_count / covered_pop)
            if (c.explained_count > 0 and covered_pop > 0)
            else 0.0
        )
        s_samp = float(c.explained_count / c.population_count) if c.population_count > 0 else 0.0
        s_excl = (
            float(c.oversized_subgraph_excluded_count / c.attempted_count)
            if c.attempted_count > 0
            else 0.0
        )
        strata_cov_records.append(
            StratumCoverageRecord(
                category=c.category,
                predicted_class=c.predicted_class,
                explained_target=c.explained_target if c.explained_count > 0 else None,
                population_count=c.population_count,
                target_quota=c.target_quota,
                attempted_count=c.attempted_count,
                explained_count=c.explained_count,
                oversized_subgraph_excluded_count=c.oversized_subgraph_excluded_count,
                stratum_sampled_fraction=s_samp,
                stratum_oversized_excluded_rate=s_excl,
                raw_population_weight=raw_w,
                covered_population_weight=cov_w,
            )
        )

    is_low_cov = (
        represented_cov < float(low_coverage_threshold)
        or exclusion_rate > float(max_subgraph_exclusion_rate)
    )
    if is_low_cov:
        cov_status: CoverageStatusType = "low_coverage"
    elif excluded_list and any(e.exclusion_reason == "budget_below_active_strata" for e in excluded_list):
        cov_status = "partial_budget_truncated"
    elif excluded_list or oversized_excluded > 0:
        cov_status = "partial_subgraph_exclusions"
    else:
        cov_status = "complete"

    is_partial = cov_status != "complete"

    if require_minimum_coverage and is_low_cov:
        raise AppException(
            message=(
                f"Global explanation coverage below minimum requirement "
                f"(represented_population_coverage={represented_cov:.3f}, "
                f"oversized_subgraph_excluded_rate={exclusion_rate:.3f})."
            ),
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            error_code="INSUFFICIENT_EXPLANATION_COVERAGE",
            details={
                "represented_population_coverage": represented_cov,
                "oversized_subgraph_excluded_rate": exclusion_rate,
                "coverage_status": cov_status,
            },
        )

    coverage = GlobalCoverageMetrics(
        total_population_flows=total_pop,
        explained_flows=explained_flows,
        covered_population_flows=covered_pop,
        attempted_candidates=attempted_candidates,
        reused_local_cache_count=int(reused_local_cache_count),
        newly_computed_count=int(newly_computed_count),
        oversized_subgraph_excluded_count=oversized_excluded,
        represented_population_coverage=represented_cov,
        sampled_flow_fraction=sampled_frac,
        attempted_flow_fraction=attempted_frac,
        oversized_subgraph_excluded_rate=exclusion_rate,
        coverage_status=cov_status,
        is_partial_coverage=is_partial,
        excluded_strata=tuple(excluded_list),
        strata_coverage=tuple(strata_cov_records),
    )

    all_raw_mats: list[np.ndarray] | None = None
    if include_quantiles and raw_matrices_by_key is not None:
        all_raw_mats = [
            mat
            for c in covered_cells
            for mat in raw_matrices_by_key.get((c.category, c.predicted_class), [])
        ]

    top_features, top_groups, signed_status = _compute_feature_and_group_tables_from_cells(
        cells=covered_cells,
        raw_matrices=all_raw_mats,
        include_quantiles=include_quantiles,
    )

    by_obj_list: list[GlobalObjectiveSummary] = []
    for obj in sorted({c.explained_target for c in covered_cells}):
        obj_cells = [c for c in covered_cells if c.explained_target == obj]
        obj_mats = (
            [m for c in obj_cells for m in raw_matrices_by_key.get((c.category, c.predicted_class), [])]
            if (include_quantiles and raw_matrices_by_key is not None)
            else None
        )
        o_feats, o_grps, _ = _compute_feature_and_group_tables_from_cells(
            cells=obj_cells,
            raw_matrices=obj_mats,
            include_quantiles=include_quantiles,
        )
        by_obj_list.append(
            GlobalObjectiveSummary(
                explained_target=obj,
                flow_count=sum(c.explained_count for c in obj_cells),
                population_flows=sum(c.population_count for c in obj_cells),
                features=o_feats,
                groups=o_grps,
            )
        )

    by_cat_list: list[GlobalCategorySummary] = []
    for cat in sorted({c.category for c in covered_cells}, key=lambda k: _CATEGORY_PRIORITY[k]):
        cat_cells = [c for c in covered_cells if c.category == cat]
        cat_mats = (
            [m for c in cat_cells for m in raw_matrices_by_key.get((c.category, c.predicted_class), [])]
            if (include_quantiles and raw_matrices_by_key is not None)
            else None
        )
        c_feats, c_grps, _ = _compute_feature_and_group_tables_from_cells(
            cells=cat_cells,
            raw_matrices=cat_mats,
            include_quantiles=include_quantiles,
        )
        cat_pop = sum(c.population_count for c in cat_cells)
        cat_exp = sum(c.explained_count for c in cat_cells)
        note = (
            _UNKNOWN_SEMANTIC_NOTE
            if cat == "UNKNOWN"
            else f"Category '{cat}' attributions reflect homogeneous '{cat_cells[0].explained_target}' scoring."
        )
        unique_classes = {c.predicted_class for c in cat_cells}
        single_cls = next(iter(unique_classes)) if (cat != "UNKNOWN" and len(unique_classes) == 1) else None
        by_cat_list.append(
            GlobalCategorySummary(
                category=cat,
                predicted_class=None if cat == "UNKNOWN" else single_cls,
                is_confirmed_attack=(cat in {"KNOWN_ATTACK", "NOVEL_ATTACK"}),
                interpretation_note=note,
                explained_target=cat_cells[0].explained_target,
                population_count=cat_pop,
                explained_count=cat_exp,
                raw_population_weight=float(cat_pop / total_pop) if total_pop > 0 else 0.0,
                covered_population_weight=float(cat_pop / covered_pop) if covered_pop > 0 else 0.0,
                features=c_feats,
                groups=c_grps,
            )
        )

    cls_keys = sorted(
        {
            (c.category, c.predicted_class)
            for c in covered_cells
            if c.category != "UNKNOWN" and c.predicted_class is not None
        },
        key=lambda x: (_CATEGORY_PRIORITY[x[0]], x[1] or ""),
    )
    raw_class_data: list[
        tuple[
            Literal["NORMAL", "KNOWN_ATTACK", "NOVEL_ATTACK"],
            str,
            list[StratumSufficientStats],
            tuple[GlobalFeatureImportance, ...],
            tuple[GlobalGroupImportance, ...],
            np.ndarray,
        ]
    ] = []
    for c_cat, c_name in cls_keys:
        assert c_name is not None and c_cat != "UNKNOWN"
        cls_cells = [
            c for c in covered_cells if c.category == c_cat and c.predicted_class == c_name
        ]
        cls_mats = (
            [m for c in cls_cells for m in raw_matrices_by_key.get((c.category, c.predicted_class), [])]
            if (include_quantiles and raw_matrices_by_key is not None)
            else None
        )
        p_feats, p_grps, _ = _compute_feature_and_group_tables_from_cells(
            cells=cls_cells,
            raw_matrices=cls_mats,
            include_quantiles=include_quantiles,
        )
        by_idx_p = {f.feature_index: f.importance_share for f in p_feats}
        share_vec = np.array([by_idx_p[j] for j in range(NUM_EXPLAINED_GROUPS)], dtype=np.float64)
        raw_class_data.append((c_cat, c_name, cls_cells, p_feats, p_grps, share_vec))

    class_profiles: list[GlobalClassProfile] = []
    for i, (c_cat, c_name, cls_cells, p_feats, p_grps, share_vec) in enumerate(raw_class_data):
        others = [item[5] for k, item in enumerate(raw_class_data) if k != i]
        if others:
            other_mean = np.mean(np.stack(others, axis=0), axis=0)
        else:
            other_mean = np.zeros(NUM_EXPLAINED_GROUPS, dtype=np.float64)
        distinctive: list[DistinctiveFeature] = []
        for desc in FEATURE_DESCRIPTORS:
            j = desc.index
            distinctive.append(
                DistinctiveFeature(
                    feature_index=j,
                    feature_name=desc.name,
                    display_name=desc.display_name,
                    group=desc.group,
                    class_importance_share=float(share_vec[j]),
                    mean_other_class_share=float(other_mean[j]),
                    contrast_delta=float(share_vec[j] - other_mean[j]),
                )
            )
        distinctive_sorted = tuple(
            sorted(distinctive, key=lambda d: (-d.contrast_delta, d.feature_index))[:10]
        )
        cls_pop = sum(c.population_count for c in cls_cells)
        cls_exp = sum(c.explained_count for c in cls_cells)
        class_profiles.append(
            GlobalClassProfile(
                class_name=c_name,
                category=c_cat,
                is_confirmed_attack=(c_cat in {"KNOWN_ATTACK", "NOVEL_ATTACK"}),
                explained_target=cls_cells[0].explained_target,
                population_count=cls_pop,
                explained_count=cls_exp,
                raw_population_weight=float(cls_pop / total_pop) if total_pop > 0 else 0.0,
                covered_population_weight=float(cls_pop / covered_pop) if covered_pop > 0 else 0.0,
                features=p_feats,
                groups=p_grps,
                distinctive_features=distinctive_sorted,
            )
        )

    pair_sims: list[PairwiseClassSimilarity] = []
    for i in range(len(raw_class_data)):
        for k in range(i + 1, len(raw_class_data)):
            pair_sims.append(
                PairwiseClassSimilarity(
                    class_a=raw_class_data[i][1],
                    class_b=raw_class_data[k][1],
                    cosine_similarity=_cosine_similarity(raw_class_data[i][5], raw_class_data[k][5]),
                )
            )

    limitations: list[str] = [
        _NON_UNBIASED_CAVEAT,
        _GROUP_CANCELLATION_NOTE,
    ]
    if any(c.category == "UNKNOWN" for c in covered_cells):
        limitations.append(_UNKNOWN_SEMANTIC_NOTE)
    if signed_status == "omitted_mixed_objectives":
        limitations.append(
            "Top-level signed_mean_shap is omitted (None) because flows mix predicted_similarity "
            "and unknown_rejection_deficit; inspect by_objective, by_category, or class_profiles."
        )
    if is_low_cov:
        limitations.insert(
            0,
            f"LOW COVERAGE WARNING: represented_population_coverage={represented_cov:.3f}, "
            f"oversized_subgraph_excluded_rate={exclusion_rate:.3f}. Results must not be treated "
            "as representative of the complete unexamined traffic population.",
        )
    elif is_partial:
        limitations.insert(
            0,
            f"Partial coverage notice (status='{cov_status}'): "
            f"represented_population_coverage={represented_cov:.3f}, "
            f"sampled_flow_fraction={sampled_frac:.3f}, "
            f"oversized_subgraph_excluded_rate={exclusion_rate:.3f}. "
            "Stratum representation does not mean every flow in covered strata was explained.",
        )
    if sampled_frac < 1.0 and not is_partial:
        limitations.append(
            f"Represented strata contain >=1 explained flow each (represented_population_coverage="
            f"{represented_cov:.3f}); actual explained sample fraction is {sampled_frac:.3f}."
        )
    if is_pooled_dataset:
        limitations.append(
            "Non-additive quantiles (median_abs_shap, p95_abs_shap) are omitted (None) at the "
            "multi-run dataset-pooled level and preserved per run."
        )

    return GlobalAggregationResult(
        signed_mean_status=signed_status,
        quantiles_status=quantiles_status,
        coverage=coverage,
        features=top_features,
        groups=top_groups,
        by_objective=tuple(by_obj_list),
        by_category=tuple(by_cat_list),
        class_profiles=tuple(class_profiles),
        pairwise_class_similarities=tuple(pair_sims),
        stratum_sufficient_statistics=tuple(stats_cells),
        limitations=tuple(limitations),
    )

def aggregate_local_shap_explanations(
    *,
    population_counts: dict[tuple[PredictionCategory, str | None], int],
    target_quotas: dict[tuple[PredictionCategory, str | None], int],
    attempted_counts: dict[tuple[PredictionCategory, str | None], int],
    oversized_excluded_counts: dict[tuple[PredictionCategory, str | None], int],
    reused_local_cache_count: int,
    newly_computed_count: int,
    local_results: Sequence[LocalFlowShapResult],
    budget_excluded_strata: Sequence[ExcludedStratumRecord] = (),
    low_coverage_threshold: float = 0.50,
    max_subgraph_exclusion_rate: float = 0.50,
    require_minimum_coverage: bool = False,
) -> GlobalAggregationResult:
    if not local_results:
        raise AppException(
            message="Zero candidate flows were faithfully explained inside subgraph constraints.",
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            error_code="GLOBAL_EXPLANATION_NO_VALID_SAMPLES",
        )

    grouped_vecs: dict[tuple[PredictionCategory, str | None], list[np.ndarray]] = {}
    grouped_obj: dict[tuple[PredictionCategory, str | None], set[ResolvedExplainTarget]] = {}
    for res in local_results:
        key = (res.category, res.predicted_class)
        grouped_vecs.setdefault(key, []).append(_compute_feature_vector_from_result(res))
        grouped_obj.setdefault(key, set()).add(res.explained_target)

    stats_cells: list[StratumSufficientStats] = []
    raw_mats: dict[tuple[PredictionCategory, str | None], list[np.ndarray]] = {}

    budget_ex_keys = {(ex.category, ex.predicted_class) for ex in budget_excluded_strata}
    active_keys = sorted(
        set(population_counts.keys()) - budget_ex_keys,
        key=lambda k: (_CATEGORY_PRIORITY[k[0]], k[1] or "", k[0]),
    )
    for key in active_keys:
        vecs = grouped_vecs.get(key, [])
        objs = grouped_obj.get(key, set())
        if len(objs) > 1:
            raise AppException(
                message=f"Inconsistent objectives inside stratum {key}: {sorted(objs)}.",
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                error_code="EXPLANATION_COMPUTATION_FAILED",
            )
        default_obj: ResolvedExplainTarget = (
            next(iter(objs))
            if objs
            else ("unknown_rejection_deficit" if key[0] == "UNKNOWN" else "predicted_similarity")
        )
        mat = np.stack(vecs, axis=0) if vecs else np.empty((0, NUM_EXPLAINED_GROUPS), dtype=np.float64)
        if vecs:
            raw_mats[key] = [mat]
        stats_cells.append(
            _build_sufficient_stats_from_matrix(
                category=key[0],
                predicted_class=key[1],
                explained_target=default_obj,
                population_count=int(population_counts.get(key, 0)),
                target_quota=int(target_quotas.get(key, 0)),
                attempted_count=int(attempted_counts.get(key, 0)),
                oversized_subgraph_excluded_count=int(oversized_excluded_counts.get(key, 0)),
                shap_matrix=mat,
            )
        )

    return _build_slices_and_coverage(
        stats_cells=stats_cells,
        raw_matrices_by_key=raw_mats,
        reused_local_cache_count=reused_local_cache_count,
        newly_computed_count=newly_computed_count,
        budget_excluded_strata=budget_excluded_strata,
        low_coverage_threshold=low_coverage_threshold,
        max_subgraph_exclusion_rate=max_subgraph_exclusion_rate,
        require_minimum_coverage=require_minimum_coverage,
        is_pooled_dataset=False,
    )

def pool_run_sufficient_statistics(
    *,
    run_coverages_and_stats: Sequence[
        tuple[GlobalCoverageMetrics, Sequence[StratumSufficientStats]]
    ],
    low_coverage_threshold: float = 0.50,
    max_subgraph_exclusion_rate: float = 0.50,
    require_minimum_coverage: bool = False,
) -> GlobalAggregationResult:
    if not run_coverages_and_stats:
        raise AppException(
            message="At least one verified run-level global artifact is required for pooling.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_EXPLANATION_REQUEST",
        )

    all_cells: list[StratumSufficientStats] = []
    reused_total = 0
    computed_total = 0
    budget_excluded: list[ExcludedStratumRecord] = []

    for cov, cells in run_coverages_and_stats:
        all_cells.extend(cells)
        reused_total += int(cov.reused_local_cache_count)
        computed_total += int(cov.newly_computed_count)
        for ex in cov.excluded_strata:
            if ex.exclusion_reason == "budget_below_active_strata":
                budget_excluded.append(ex)

    res = _build_slices_and_coverage(
        stats_cells=all_cells,
        raw_matrices_by_key=None,
        reused_local_cache_count=reused_total,
        newly_computed_count=computed_total,
        budget_excluded_strata=budget_excluded,
        low_coverage_threshold=low_coverage_threshold,
        max_subgraph_exclusion_rate=max_subgraph_exclusion_rate,
        require_minimum_coverage=require_minimum_coverage,
        is_pooled_dataset=True,
    )
    return GlobalAggregationResult(
        signed_mean_status=res.signed_mean_status,
        quantiles_status=res.quantiles_status,
        coverage=res.coverage,
        features=res.features,
        groups=res.groups,
        by_objective=res.by_objective,
        by_category=res.by_category,
        class_profiles=res.class_profiles,
        pairwise_class_similarities=res.pairwise_class_similarities,
        stratum_sufficient_statistics=res.stratum_sufficient_statistics,
        limitations=(*res.limitations, _SCREENED_POOLING_NOTE),
    )

def _rank_vector_spearman(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    s_a = pd.Series(vec_a).rank(method="average").to_numpy(dtype=np.float64)
    s_b = pd.Series(vec_b).rank(method="average").to_numpy(dtype=np.float64)
    std_a = float(np.std(s_a))
    std_b = float(np.std(s_b))
    if std_a == 0.0 or std_b == 0.0:
        return 1.0 if np.allclose(s_a, s_b) else 0.0
    corr = float(np.corrcoef(s_a, s_b)[0, 1])
    return float(max(-1.0, min(1.0, corr)))

def compare_global_shap_summaries(
    *,
    baseline_features: Sequence[GlobalFeatureImportance],
    candidate_features: Sequence[GlobalFeatureImportance],
    baseline_groups: Sequence[GlobalGroupImportance],
    candidate_groups: Sequence[GlobalGroupImportance],
    baseline_categories: Sequence[GlobalCategorySummary],
    candidate_categories: Sequence[GlobalCategorySummary],
    baseline_class_profiles: Sequence[GlobalClassProfile],
    candidate_class_profiles: Sequence[GlobalClassProfile],
    baseline_total_flows: int,
    candidate_total_flows: int,
) -> GlobalComparisonResult:
    base_cat_map = {c.category: c for c in baseline_categories}
    cand_cat_map = {c.category: c for c in candidate_categories}
    cat_deltas: list[CategoryDistributionDelta] = []
    for cat in ("NORMAL", "KNOWN_ATTACK", "UNKNOWN", "NOVEL_ATTACK"):
        b_pop = int(base_cat_map[cat].population_count) if cat in base_cat_map else 0
        c_pop = int(cand_cat_map[cat].population_count) if cat in cand_cat_map else 0
        b_rate = float(b_pop / baseline_total_flows) if baseline_total_flows > 0 else 0.0
        c_rate = float(c_pop / candidate_total_flows) if candidate_total_flows > 0 else 0.0
        cat_deltas.append(
            CategoryDistributionDelta(
                category=cat,
                baseline_population_count=b_pop,
                candidate_population_count=c_pop,
                baseline_rate=b_rate,
                candidate_rate=c_rate,
                rate_delta=float(c_rate - b_rate),
            )
        )

    b_feat_map = {f.feature_index: f for f in baseline_features}
    c_feat_map = {f.feature_index: f for f in candidate_features}
    b_vec = np.array([b_feat_map[j].importance_share for j in range(NUM_EXPLAINED_GROUPS)], dtype=np.float64)
    c_vec = np.array([c_feat_map[j].importance_share for j in range(NUM_EXPLAINED_GROUPS)], dtype=np.float64)

    b_top5 = {f.feature_index for f in sorted(baseline_features, key=lambda x: x.rank)[:5]}
    c_top5 = {f.feature_index for f in sorted(candidate_features, key=lambda x: x.rank)[:5]}
    b_top10 = {f.feature_index for f in sorted(baseline_features, key=lambda x: x.rank)[:10]}
    c_top10 = {f.feature_index for f in sorted(candidate_features, key=lambda x: x.rank)[:10]}

    jacc5 = float(len(b_top5 & c_top5) / len(b_top5 | c_top5)) if (b_top5 | c_top5) else 1.0
    jacc10 = float(len(b_top10 & c_top10) / len(b_top10 | c_top10)) if (b_top10 | c_top10) else 1.0

    feat_deltas: list[FeatureImportanceDelta] = []
    for j in range(NUM_EXPLAINED_GROUPS):
        bf = b_feat_map[j]
        cf = c_feat_map[j]
        feat_deltas.append(
            FeatureImportanceDelta(
                feature_index=j,
                feature_name=bf.feature_name,
                display_name=bf.display_name,
                group=bf.group,
                baseline_share=bf.importance_share,
                candidate_share=cf.importance_share,
                share_delta=float(cf.importance_share - bf.importance_share),
                baseline_rank=bf.rank,
                candidate_rank=cf.rank,
                rank_shift=int(bf.rank - cf.rank),
            )
        )
    feat_deltas_sorted = tuple(
        sorted(feat_deltas, key=lambda d: (-abs(d.share_delta), d.feature_index))
    )

    b_grp_map = {g.group: g for g in baseline_groups}
    c_grp_map = {g.group: g for g in candidate_groups}
    grp_deltas = tuple(
        sorted(
            [
                GroupImportanceDelta(
                    group=grp,
                    baseline_net_share=b_grp_map[grp].net_group_importance_share,
                    candidate_net_share=c_grp_map[grp].net_group_importance_share,
                    net_share_delta=float(
                        c_grp_map[grp].net_group_importance_share
                        - b_grp_map[grp].net_group_importance_share
                    ),
                    baseline_sum_share=b_grp_map[grp].feature_magnitude_sum_share,
                    candidate_sum_share=c_grp_map[grp].feature_magnitude_sum_share,
                    sum_share_delta=float(
                        c_grp_map[grp].feature_magnitude_sum_share
                        - b_grp_map[grp].feature_magnitude_sum_share
                    ),
                )
                for grp in CANONICAL_GROUP_ORDER
            ],
            key=lambda gd: (-abs(gd.net_share_delta), gd.group),
        )
    )

    transitions: list[UnknownToNovelTransitionSummary] = []
    stage_a_unk = base_cat_map.get("UNKNOWN")
    stage_b_unk = cand_cat_map.get("UNKNOWN")
    novel_profiles = [p for p in candidate_class_profiles if p.category == "NOVEL_ATTACK"]
    if stage_a_unk is not None and novel_profiles:
        a_unk_map = {f.feature_index: f for f in stage_a_unk.features}
        a_unk_vec = np.array(
            [a_unk_map[j].importance_share for j in range(NUM_EXPLAINED_GROUPS)], dtype=np.float64
        )
        rem_unk_cnt = int(stage_b_unk.population_count) if stage_b_unk is not None else 0
        for nov in novel_profiles:
            n_map = {f.feature_index: f for f in nov.features}
            n_vec = np.array(
                [n_map[j].importance_share for j in range(NUM_EXPLAINED_GROUPS)], dtype=np.float64
            )
            deltas_n = tuple(
                sorted(
                    [
                        FeatureImportanceDelta(
                            feature_index=j,
                            feature_name=n_map[j].feature_name,
                            display_name=n_map[j].display_name,
                            group=n_map[j].group,
                            baseline_share=a_unk_map[j].importance_share,
                            candidate_share=n_map[j].importance_share,
                            share_delta=float(
                                n_map[j].importance_share - a_unk_map[j].importance_share
                            ),
                            baseline_rank=a_unk_map[j].rank,
                            candidate_rank=n_map[j].rank,
                            rank_shift=int(a_unk_map[j].rank - n_map[j].rank),
                        )
                        for j in range(NUM_EXPLAINED_GROUPS)
                    ],
                    key=lambda d: (-abs(d.share_delta), d.feature_index),
                )[:10]
            )
            transitions.append(
                UnknownToNovelTransitionSummary(
                    novel_class_name=nov.class_name,
                    stage_a_unknown_objective=stage_a_unk.explained_target,
                    stage_b_novel_objective=nov.explained_target,
                    stage_a_unknown_count=stage_a_unk.population_count,
                    stage_b_novel_count=nov.population_count,
                    stage_b_remaining_unknown_count=rem_unk_cnt,
                    profile_cosine_similarity=_cosine_similarity(a_unk_vec, n_vec),
                    top_feature_shifts=deltas_n,
                    objective_shift_note=_STAGE_AB_OBJECTIVE_NOTE,
                )
            )

    limitations = [_STAGE_AB_OBJECTIVE_NOTE, _UNKNOWN_SEMANTIC_NOTE]
    return GlobalComparisonResult(
        category_distribution_deltas=tuple(cat_deltas),
        profile_cosine_similarity=_cosine_similarity(b_vec, c_vec),
        profile_spearman_correlation=_rank_vector_spearman(b_vec, c_vec),
        top5_jaccard_overlap=jacc5,
        top10_jaccard_overlap=jacc10,
        feature_deltas=feat_deltas_sorted,
        group_deltas=grp_deltas,
        unknown_to_novel_transitions=tuple(transitions),
        limitations=tuple(limitations),
    )
