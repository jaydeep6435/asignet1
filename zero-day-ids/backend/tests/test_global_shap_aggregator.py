
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from app.core.exceptions import AppException
from app.ml.global_shap_aggregator import (
    GROUP_FEATURE_INDICES,
    aggregate_local_shap_explanations,
    compare_global_shap_summaries,
    pool_run_sufficient_statistics,
    select_stratified_flow_candidates,
)
from app.ml.shap_explainer import (
    FEATURE_DESCRIPTORS,
    NUM_EXPLAINED_GROUPS,
    FeatureAttribution,
    LocalFlowShapResult,
    ResolvedExplainTarget,
    SubgraphParityReport,
)
from app.ml.zero_day_detector import PredictionCategory


def _make_fake_local_result(
    *,
    flow_id: int,
    category: PredictionCategory,
    predicted_class: str | None,
    shap_vec: np.ndarray,
    explained_target: ResolvedExplainTarget | None = None,
) -> LocalFlowShapResult:
    assert shap_vec.shape == (NUM_EXPLAINED_GROUPS,)
    target: ResolvedExplainTarget = (
        explained_target
        if explained_target is not None
        else ("unknown_rejection_deficit" if category == "UNKNOWN" else "predicted_similarity")
    )
    attrs: list[FeatureAttribution] = []
    group_totals: dict[str, float] = {}
    for desc in FEATURE_DESCRIPTORS:
        phi = float(shap_vec[desc.index])
        attrs.append(
            FeatureAttribution(
                feature_index=desc.index,
                feature_name=desc.name,
                display_name=desc.display_name,
                group=desc.group,
                raw_value=0.0,
                scaled_value=0.0,
                baseline_scaled_value=0.0,
                shap_value=phi,
                abs_shap_value=abs(phi),
            )
        )
        group_totals[desc.group] = group_totals.get(desc.group, 0.0) + phi

    sorted_attrs = tuple(sorted(attrs, key=lambda a: (-a.abs_shap_value, a.feature_index)))
    parity = SubgraphParityReport(
        embedding_max_abs_diff=0.0,
        similarity_max_abs_diff=0.0,
        full_category=category,
        sub_category=category,
        full_predicted_class=predicted_class,
        sub_predicted_class=predicted_class,
        full_max_similarity=0.8 if category != "UNKNOWN" else 0.3,
        sub_max_similarity=0.8 if category != "UNKNOWN" else 0.3,
        full_class_similarities={"BENIGN": 0.5},
        sub_class_similarities={"BENIGN": 0.5},
        threshold=0.5,
        rejected_as_unknown=(category == "UNKNOWN"),
        passed=True,
    )
    return LocalFlowShapResult(
        flow_id=flow_id,
        edge_id=flow_id - 1,
        src_ip="192.168.1.10",
        dst_ip="172.16.0.1",
        src_port=40000 + flow_id,
        dst_port=80,
        protocol="TCP",
        category=category,
        predicted_class=predicted_class,
        nearest_prototype_class=predicted_class or "BENIGN",
        nearest_rejected_prototype="BENIGN" if category == "UNKNOWN" else None,
        max_similarity=0.8 if category != "UNKNOWN" else 0.3,
        threshold=0.5,
        decision_margin=0.3 if category != "UNKNOWN" else -0.2,
        class_similarities={"BENIGN": 0.5},
        explained_target=target,
        target_class=predicted_class,
        base_value=0.2,
        explained_score=0.2 + float(np.sum(shap_vec)),
        reconstruction_error=0.0,
        background_mode="train_preprocessor_baseline",
        is_synthetic_baseline=True,
        background_description="synthetic",
        background_sample_count=1,
        nsamples=64,
        seed=42,
        l1_reg_used="False",
        subgraph_nodes=2,
        subgraph_edges=1,
        subgraph_hops=2,
        is_self_loop=False,
        parity_report=parity,
        attributions=sorted_attrs,
        group_totals=group_totals,
        limitations=(),
        duration_ms=1.0,
    )

def _preds_df(rows: list[tuple[int, PredictionCategory, str | None]]) -> pd.DataFrame:
    return pd.DataFrame(
        [{"flow_id": fid, "category": cat, "predicted_class": cls} for fid, cat, cls in rows]
    )

def test_deterministic_sampling_empty_small_and_imbalance() -> None:
    with pytest.raises(AppException) as empty_exc:
        select_stratified_flow_candidates(
            predictions_df=_preds_df([]),
            max_samples=16,
            min_stratum_samples=2,
            sampling_strategy="class_balanced",
            seed=42,
        )
    assert empty_exc.value.status_code == 422
    assert empty_exc.value.error_code == "EMPTY_RUN_NOT_EXPLAINABLE"

    small_df = _preds_df(
        [(fid, "NORMAL", "BENIGN") for fid in range(1, 5)]
        + [(fid, "UNKNOWN", None) for fid in range(5, 8)]
    )
    small_plan = select_stratified_flow_candidates(
        predictions_df=small_df,
        max_samples=20,
        min_stratum_samples=3,
        sampling_strategy="class_balanced",
        seed=42,
    )
    assert small_plan.effective_budget == 7
    assert sum(p.target_quota for p in small_plan.strata_plans) == 7
    assert small_plan.budget_excluded_strata == ()

    imb_rows: list[tuple[int, PredictionCategory, str | None]] = (
        [(i, "NORMAL", "BENIGN") for i in range(1, 501)]
        + [(i, "KNOWN_ATTACK", "BruteForce") for i in range(501, 551)]
        + [(i, "UNKNOWN", None) for i in range(551, 555)]
        + [(i, "NOVEL_ATTACK", "PortScan") for i in range(555, 557)]
    )
    df_imb = _preds_df(imb_rows)
    p1 = select_stratified_flow_candidates(
        predictions_df=df_imb,
        max_samples=20,
        min_stratum_samples=2,
        sampling_strategy="class_balanced",
        seed=99,
    )
    p2 = select_stratified_flow_candidates(
        predictions_df=df_imb.sample(frac=1.0, random_state=7),
        max_samples=20,
        min_stratum_samples=2,
        sampling_strategy="class_balanced",
        seed=99,
    )
    assert [(s.category, s.predicted_class, s.candidate_flow_ids[: s.target_quota]) for s in p1.strata_plans] == [
        (s.category, s.predicted_class, s.candidate_flow_ids[: s.target_quota]) for s in p2.strata_plans
    ]
    quotas = {(s.category, s.predicted_class): s.target_quota for s in p1.strata_plans}
    assert sum(quotas.values()) == 20
    assert quotas[("NOVEL_ATTACK", "PortScan")] == 2
    assert quotas[("UNKNOWN", None)] >= 2
    assert quotas[("NORMAL", "BENIGN")] > quotas[("KNOWN_ATTACK", "BruteForce")]

def test_m2_budget_smaller_than_active_strata_priority_and_partial_reporting() -> None:
    rows: list[tuple[int, PredictionCategory, str | None]] = (
        [(i, "NORMAL", "BENIGN") for i in range(1, 21)]
        + [(i, "KNOWN_ATTACK", "DoS") for i in range(21, 36)]
        + [(i, "KNOWN_ATTACK", "Bot") for i in range(36, 41)]
        + [(i, "NOVEL_ATTACK", "PortScan") for i in range(41, 45)]
        + [(i, "UNKNOWN", None) for i in range(45, 48)]
    )
    plan = select_stratified_flow_candidates(
        predictions_df=_preds_df(rows),
        max_samples=3,
        min_stratum_samples=3,
        sampling_strategy="class_balanced",
        seed=42,
    )
    assert [(s.category, s.predicted_class) for s in plan.strata_plans] == [
        ("UNKNOWN", None),
        ("NOVEL_ATTACK", "PortScan"),
        ("KNOWN_ATTACK", "DoS"),
    ]
    assert all(s.target_quota == 1 for s in plan.strata_plans)
    assert [(e.category, e.predicted_class, e.exclusion_reason) for e in plan.budget_excluded_strata] == [
        ("KNOWN_ATTACK", "Bot", "budget_below_active_strata"),
        ("NORMAL", "BENIGN", "budget_below_active_strata"),
    ]

    local_res = [
        _make_fake_local_result(
            flow_id=s.candidate_flow_ids[0],
            category=s.category,
            predicted_class=s.predicted_class,
            shap_vec=np.full(NUM_EXPLAINED_GROUPS, 0.1, dtype=np.float64),
        )
        for s in plan.strata_plans
    ]
    agg = aggregate_local_shap_explanations(
        population_counts=plan.population_counts,
        target_quotas={(s.category, s.predicted_class): s.target_quota for s in plan.strata_plans},
        attempted_counts={(s.category, s.predicted_class): 1 for s in plan.strata_plans},
        oversized_excluded_counts={},
        reused_local_cache_count=0,
        newly_computed_count=3,
        local_results=local_res,
        budget_excluded_strata=plan.budget_excluded_strata,
        low_coverage_threshold=0.50,
    )
    assert math.isclose(agg.coverage.represented_population_coverage, 22 / 47, rel_tol=1e-9)
    assert agg.coverage.coverage_status == "low_coverage"
    assert agg.coverage.is_partial_coverage is True
    assert len(agg.coverage.excluded_strata) == 2
    assert any("LOW COVERAGE WARNING" in note for note in agg.limitations)

    with pytest.raises(AppException) as low_exc:
        aggregate_local_shap_explanations(
            population_counts=plan.population_counts,
            target_quotas={(s.category, s.predicted_class): s.target_quota for s in plan.strata_plans},
            attempted_counts={(s.category, s.predicted_class): 1 for s in plan.strata_plans},
            oversized_excluded_counts={},
            reused_local_cache_count=0,
            newly_computed_count=3,
            local_results=local_res,
            budget_excluded_strata=plan.budget_excluded_strata,
            low_coverage_threshold=0.50,
            require_minimum_coverage=True,
        )
    assert low_exc.value.status_code == 422
    assert low_exc.value.error_code == "INSUFFICIENT_EXPLANATION_COVERAGE"

def test_h1_m1_cancellation_mixed_objectives_and_unknown_semantics() -> None:
    pb_idxs = GROUP_FEATURE_INDICES["packet_byte_stats"]
    vec_benign = np.zeros(NUM_EXPLAINED_GROUPS, dtype=np.float64)
    vec_benign[pb_idxs[0]] = 1.0
    vec_benign[pb_idxs[1]] = -0.9

    vec_unknown = np.zeros(NUM_EXPLAINED_GROUPS, dtype=np.float64)
    vec_unknown[pb_idxs[0]] = 2.0

    local_res = [
        _make_fake_local_result(flow_id=1, category="NORMAL", predicted_class="BENIGN", shap_vec=vec_benign),
        _make_fake_local_result(flow_id=2, category="UNKNOWN", predicted_class=None, shap_vec=vec_unknown),
    ]
    agg = aggregate_local_shap_explanations(
        population_counts={("NORMAL", "BENIGN"): 90, ("UNKNOWN", None): 10},
        target_quotas={("NORMAL", "BENIGN"): 1, ("UNKNOWN", None): 1},
        attempted_counts={("NORMAL", "BENIGN"): 1, ("UNKNOWN", None): 1},
        oversized_excluded_counts={},
        reused_local_cache_count=0,
        newly_computed_count=2,
        local_results=local_res,
    )

    assert agg.signed_mean_status == "omitted_mixed_objectives"
    by_idx = {f.feature_index: f for f in agg.features}
    assert math.isclose(by_idx[pb_idxs[0]].covered_population_weighted_mean_abs_shap, 1.1, rel_tol=1e-9)
    assert math.isclose(by_idx[pb_idxs[0]].sample_mean_abs_shap, 1.5, rel_tol=1e-9)
    assert by_idx[pb_idxs[0]].covered_population_weighted_signed_mean_shap is None
    assert by_idx[pb_idxs[0]].sample_signed_mean_shap is None

    cat_map = {c.category: c for c in agg.by_category}
    ben_grp = {g.group: g for g in cat_map["NORMAL"].groups}["packet_byte_stats"]
    assert math.isclose(ben_grp.mean_absolute_net_group_attribution, 0.1, rel_tol=1e-9)
    assert math.isclose(ben_grp.sum_of_mean_absolute_feature_attributions, 1.9, rel_tol=1e-9)
    assert math.isclose(ben_grp.signed_mean_net_group_attribution or 0.0, 0.1, rel_tol=1e-9)

    unk_cat = cat_map["UNKNOWN"]
    assert unk_cat.predicted_class is None
    assert unk_cat.is_confirmed_attack is False
    assert unk_cat.explained_target == "unknown_rejection_deficit"
    assert all(p.category != "UNKNOWN" for p in agg.class_profiles)

def test_represented_vs_oversized_exclusion_coverage_warning() -> None:
    vec = np.full(NUM_EXPLAINED_GROUPS, 0.25, dtype=np.float64)
    res_benign = _make_fake_local_result(flow_id=1, category="NORMAL", predicted_class="BENIGN", shap_vec=vec)
    agg = aggregate_local_shap_explanations(
        population_counts={("NORMAL", "BENIGN"): 100},
        target_quotas={("NORMAL", "BENIGN"): 10},
        attempted_counts={("NORMAL", "BENIGN"): 20},
        oversized_excluded_counts={("NORMAL", "BENIGN"): 19},
        reused_local_cache_count=0,
        newly_computed_count=1,
        local_results=[res_benign],
        low_coverage_threshold=0.50,
        max_subgraph_exclusion_rate=0.50,
    )
    cov = agg.coverage
    assert math.isclose(cov.represented_population_coverage, 1.0, rel_tol=1e-9)
    assert math.isclose(cov.sampled_flow_fraction, 0.01, rel_tol=1e-9)
    assert math.isclose(cov.attempted_flow_fraction, 0.20, rel_tol=1e-9)
    assert math.isclose(cov.oversized_subgraph_excluded_rate, 0.95, rel_tol=1e-9)
    assert cov.coverage_status == "low_coverage"
    assert any("LOW COVERAGE WARNING" in note for note in agg.limitations)

def test_unequal_run_sufficient_statistics_pooling_and_stage_ab_comparison() -> None:
    v1 = np.zeros(NUM_EXPLAINED_GROUPS, dtype=np.float64)
    v1[0] = 0.2
    v2 = np.zeros(NUM_EXPLAINED_GROUPS, dtype=np.float64)
    v2[0] = 1.0

    agg1 = aggregate_local_shap_explanations(
        population_counts={("KNOWN_ATTACK", "BruteForce"): 100},
        target_quotas={("KNOWN_ATTACK", "BruteForce"): 2},
        attempted_counts={("KNOWN_ATTACK", "BruteForce"): 2},
        oversized_excluded_counts={},
        reused_local_cache_count=0,
        newly_computed_count=2,
        local_results=[
            _make_fake_local_result(flow_id=1, category="KNOWN_ATTACK", predicted_class="BruteForce", shap_vec=v1),
            _make_fake_local_result(flow_id=2, category="KNOWN_ATTACK", predicted_class="BruteForce", shap_vec=v1),
        ],
    )
    agg2 = aggregate_local_shap_explanations(
        population_counts={("KNOWN_ATTACK", "BruteForce"): 900},
        target_quotas={("KNOWN_ATTACK", "BruteForce"): 2},
        attempted_counts={("KNOWN_ATTACK", "BruteForce"): 2},
        oversized_excluded_counts={},
        reused_local_cache_count=0,
        newly_computed_count=2,
        local_results=[
            _make_fake_local_result(flow_id=101, category="KNOWN_ATTACK", predicted_class="BruteForce", shap_vec=v2),
            _make_fake_local_result(flow_id=102, category="KNOWN_ATTACK", predicted_class="BruteForce", shap_vec=v2),
        ],
    )
    pooled = pool_run_sufficient_statistics(
        run_coverages_and_stats=[
            (agg1.coverage, agg1.stratum_sufficient_statistics),
            (agg2.coverage, agg2.stratum_sufficient_statistics),
        ]
    )
    assert pooled.quantiles_status == "run_level_only_non_additive"
    f0 = {f.feature_index: f for f in pooled.features}[0]
    assert math.isclose(f0.covered_population_weighted_mean_abs_shap, 0.92, rel_tol=1e-9)
    assert math.isclose(f0.sample_mean_abs_shap, 0.60, rel_tol=1e-9)
    assert f0.median_abs_shap is None and f0.p95_abs_shap is None

    v_a = np.zeros(NUM_EXPLAINED_GROUPS, dtype=np.float64)
    v_a[1] = 0.8
    v_b = np.zeros(NUM_EXPLAINED_GROUPS, dtype=np.float64)
    v_b[2] = 0.9
    stage_a = aggregate_local_shap_explanations(
        population_counts={("NORMAL", "BENIGN"): 5, ("UNKNOWN", None): 5},
        target_quotas={("NORMAL", "BENIGN"): 1, ("UNKNOWN", None): 1},
        attempted_counts={("NORMAL", "BENIGN"): 1, ("UNKNOWN", None): 1},
        oversized_excluded_counts={},
        reused_local_cache_count=0,
        newly_computed_count=2,
        local_results=[
            _make_fake_local_result(flow_id=1, category="NORMAL", predicted_class="BENIGN", shap_vec=v1),
            _make_fake_local_result(flow_id=2, category="UNKNOWN", predicted_class=None, shap_vec=v_a),
        ],
    )
    stage_b = aggregate_local_shap_explanations(
        population_counts={("NORMAL", "BENIGN"): 5, ("NOVEL_ATTACK", "PortScan"): 4, ("UNKNOWN", None): 1},
        target_quotas={("NORMAL", "BENIGN"): 1, ("NOVEL_ATTACK", "PortScan"): 1, ("UNKNOWN", None): 1},
        attempted_counts={("NORMAL", "BENIGN"): 1, ("NOVEL_ATTACK", "PortScan"): 1, ("UNKNOWN", None): 1},
        oversized_excluded_counts={},
        reused_local_cache_count=0,
        newly_computed_count=3,
        local_results=[
            _make_fake_local_result(flow_id=1, category="NORMAL", predicted_class="BENIGN", shap_vec=v1),
            _make_fake_local_result(flow_id=2, category="NOVEL_ATTACK", predicted_class="PortScan", shap_vec=v_b),
            _make_fake_local_result(flow_id=3, category="UNKNOWN", predicted_class=None, shap_vec=v_a),
        ],
    )
    cmp = compare_global_shap_summaries(
        baseline_features=stage_a.features,
        candidate_features=stage_b.features,
        baseline_groups=stage_a.groups,
        candidate_groups=stage_b.groups,
        baseline_categories=stage_a.by_category,
        candidate_categories=stage_b.by_category,
        baseline_class_profiles=stage_a.class_profiles,
        candidate_class_profiles=stage_b.class_profiles,
        baseline_total_flows=10,
        candidate_total_flows=10,
    )
    assert len(cmp.unknown_to_novel_transitions) == 1
    trans = cmp.unknown_to_novel_transitions[0]
    assert trans.novel_class_name == "PortScan"
    assert trans.stage_a_unknown_objective == "unknown_rejection_deficit"
    assert trans.stage_b_novel_objective == "predicted_similarity"
    assert trans.stage_a_unknown_count == 5
    assert trans.stage_b_novel_count == 4
    assert trans.stage_b_remaining_unknown_count == 1
