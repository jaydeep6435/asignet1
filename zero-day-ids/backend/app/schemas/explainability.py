
from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.ml.global_shap_aggregator import (
    CoverageStatusType,
    ExclusionReasonType,
    PoolingSemanticsType,
    PopulationScreeningStatusType,
    QuantilesStatusType,
    SamplingStrategy,
    SignedMeanStatusType,
)
from app.ml.shap_explainer import (
    BackgroundMode,
    ExplainTargetMode,
    ResolvedExplainTarget,
)
from app.schemas.detection import PredictionCategoryType

_SHA256_PATTERN = r"^[0-9a-f]{64}$"

class ExplainFlowRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    target_mode: ExplainTargetMode = Field(
        default="auto",
        description="Explanation scoring objective ('auto', 'predicted_similarity', 'attack_vs_normal_margin', or 'unknown_rejection_deficit')",
    )
    background_mode: BackgroundMode = Field(
        default="train_preprocessor_baseline",
        description="Label-free KernelSHAP reference baseline selection mode",
    )
    reference_dataset_id: int | None = Field(
        default=None,
        ge=1,
        description="Reference TrafficDataset ID (required when background_mode='reference_dataset')",
    )
    reference_graph_id: int | None = Field(
        default=None,
        ge=1,
        description="Optional completed TrafficGraph ID belonging to reference_dataset_id",
    )
    max_background_samples: int = Field(
        default=16,
        ge=1,
        le=64,
        description="Maximum number of non-target reference flows drawn for empirical backgrounds",
    )
    nsamples: int | None = Field(
        default=None,
        ge=32,
        le=2048,
        description="KernelSHAP coalition sample count (defaults to configured default_explanation_nsamples=128; capped by max_explanation_nsamples)",
    )
    seed: int | None = Field(
        default=None,
        ge=0,
        le=2**31 - 1,
        description="Deterministic RNG seed for KernelSHAP sampling and background selection (defaults to configured default_explanation_seed=42)",
    )
    use_cache: bool = Field(
        default=True,
        description="Return verified cached explanation if available for exact provenance and config",
    )
    force_recompute: bool = Field(
        default=False,
        description="Recompute explanation with the verified active model snapshot and overwrite cache atomically",
    )

class ArtifactFileHashesSchema(BaseModel):

    model_config = ConfigDict(extra="forbid")

    checkpoint_sha256: str = Field(..., min_length=64, max_length=64, pattern=_SHA256_PATTERN)
    preprocessor_sha256: str = Field(..., min_length=64, max_length=64, pattern=_SHA256_PATTERN)
    prototype_bank_sha256: str = Field(..., min_length=64, max_length=64, pattern=_SHA256_PATTERN)
    threshold_calibration_sha256: str = Field(..., min_length=64, max_length=64, pattern=_SHA256_PATTERN)

class RuntimeStateHashesSchema(BaseModel):

    model_config = ConfigDict(extra="forbid")

    encoder_state_sha256: str = Field(..., min_length=64, max_length=64, pattern=_SHA256_PATTERN)
    prototype_bank_state_sha256: str = Field(..., min_length=64, max_length=64, pattern=_SHA256_PATTERN)
    preprocessor_state_sha256: str = Field(..., min_length=64, max_length=64, pattern=_SHA256_PATTERN)
    model_config_sha256: str = Field(..., min_length=64, max_length=64, pattern=_SHA256_PATTERN)

class PersistedRunProvenanceSchema(BaseModel):

    model_config = ConfigDict(extra="forbid")

    provenance_version: str
    experiment_id: str
    experiment_name: str
    lineage_id: str | None = None
    model_version_id: str | None = None
    inference_mode: Literal["stage_a", "stage_b"]
    zero_day_protocol: str
    threshold: float
    checkpoint_filename: str
    artifact_file_hashes: ArtifactFileHashesSchema
    runtime_state_hashes: RuntimeStateHashesSchema
    bundle_provenance_sha256: str = Field(..., min_length=64, max_length=64, pattern=_SHA256_PATTERN)

class ExplanationModelProvenanceSchema(BaseModel):

    model_config = ConfigDict(extra="forbid")

    provenance_version: str
    experiment_id: str
    experiment_name: str
    lineage_id: str | None = None
    model_version_id: str | None = None
    inference_mode: Literal["stage_a", "stage_b"]
    zero_day_protocol: str
    checkpoint_filename: str
    artifact_file_hashes: ArtifactFileHashesSchema
    runtime_state_hashes: RuntimeStateHashesSchema
    bundle_provenance_sha256: str = Field(..., min_length=64, max_length=64, pattern=_SHA256_PATTERN)

class ExplanationCacheMetadataSchema(BaseModel):

    model_config = ConfigDict(extra="forbid")

    cache_hit: bool
    cache_key: str = Field(..., min_length=64, max_length=64, pattern=_SHA256_PATTERN)
    provenance_digest: str = Field(..., min_length=64, max_length=64, pattern=_SHA256_PATTERN)
    payload_sha256: str = Field(..., min_length=64, max_length=64, pattern=_SHA256_PATTERN)
    schema_version: str
    shap_engine_version: str
    computed_at: datetime
    graph_artifacts_sha256: str = Field(..., min_length=64, max_length=64, pattern=_SHA256_PATTERN)
    predictions_sha256: str = Field(..., min_length=64, max_length=64, pattern=_SHA256_PATTERN)
    reference_graph_artifacts_sha256: str | None = Field(
        default=None,
        min_length=64,
        max_length=64,
        pattern=_SHA256_PATTERN,
    )

class SubgraphParitySchema(BaseModel):

    model_config = ConfigDict(extra="forbid")

    passed: bool
    embedding_max_abs_diff: float
    similarity_max_abs_diff: float
    full_category: PredictionCategoryType
    sub_category: PredictionCategoryType
    full_predicted_class: str | None = None
    sub_predicted_class: str | None = None
    full_max_similarity: float
    sub_max_similarity: float
    full_class_similarities: dict[str, float]
    sub_class_similarities: dict[str, float]
    threshold: float
    rejected_as_unknown: bool

class FeatureAttributionSchema(BaseModel):

    model_config = ConfigDict(extra="forbid")

    feature_index: int
    feature_name: str
    display_name: str
    group: str
    raw_value: float | str | None = None
    scaled_value: float
    baseline_scaled_value: float
    shap_value: float
    abs_shap_value: float

class FlowExplanationResponse(BaseModel):

    model_config = ConfigDict(extra="forbid")

    run_id: int
    dataset_id: int
    graph_id: int
    preprocessing_run_id: int
    flow_id: int
    edge_id: int
    src_ip: str
    dst_ip: str
    src_port: int
    dst_port: int
    protocol: str
    category: PredictionCategoryType
    predicted_class: str | None = None
    nearest_prototype_class: str
    nearest_rejected_prototype: str | None = None
    max_similarity: float
    threshold: float
    decision_margin: float
    class_similarities: dict[str, float]
    requested_target_mode: ExplainTargetMode
    explained_target: ResolvedExplainTarget
    target_class: str | None = None
    base_value: float
    explained_score: float
    reconstruction_error: float
    background_mode: BackgroundMode
    is_synthetic_baseline: bool
    background_description: str
    background_sample_count: int
    reference_dataset_id: int | None = None
    reference_graph_id: int | None = None
    max_background_samples: int
    nsamples: int
    seed: int
    l1_reg_used: str
    subgraph_nodes: int
    subgraph_edges: int
    subgraph_hops: int
    is_self_loop: bool
    parity: SubgraphParitySchema
    attributions: list[FeatureAttributionSchema]
    group_totals: dict[str, float]
    limitations: list[str]
    duration_ms: float
    model: ExplanationModelProvenanceSchema
    cache: ExplanationCacheMetadataSchema

class ExplainGlobalRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    target_mode: ExplainTargetMode = Field(default="auto")
    background_mode: BackgroundMode = Field(default="train_preprocessor_baseline")
    reference_dataset_id: int | None = Field(default=None, ge=1)
    reference_graph_id: int | None = Field(default=None, ge=1)
    max_background_samples: int = Field(default=16, ge=1, le=64)
    max_samples: int | None = Field(default=None, ge=1, le=256)
    min_stratum_samples: int | None = Field(default=None, ge=1, le=32)
    sampling_strategy: SamplingStrategy = Field(default="class_balanced")
    nsamples: int | None = Field(default=None, ge=32, le=2048)
    seed: int | None = Field(default=None, ge=0, le=2**31 - 1)
    use_cache: bool = Field(default=True)
    force_recompute: bool = Field(default=False)
    use_local_cache: bool = Field(default=True)
    require_minimum_coverage: bool = Field(default=False)

class DatasetGlobalExplainRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    run_id: int | None = Field(default=None, ge=1)
    run_ids: list[int] | None = Field(default=None)
    inference_mode: Literal["stage_a", "stage_b"] | None = Field(default=None)
    model_version_id: str | None = Field(default=None)
    target_mode: ExplainTargetMode = Field(default="auto")
    background_mode: BackgroundMode = Field(default="train_preprocessor_baseline")
    reference_dataset_id: int | None = Field(default=None, ge=1)
    reference_graph_id: int | None = Field(default=None, ge=1)
    max_background_samples: int = Field(default=16, ge=1, le=64)
    max_samples: int | None = Field(default=None, ge=1, le=256)
    min_stratum_samples: int | None = Field(default=None, ge=1, le=32)
    sampling_strategy: SamplingStrategy = Field(default="class_balanced")
    nsamples: int | None = Field(default=None, ge=32, le=2048)
    seed: int | None = Field(default=None, ge=0, le=2**31 - 1)
    use_cache: bool = Field(default=True)
    force_recompute: bool = Field(default=False)
    require_minimum_coverage: bool = Field(default=False)

class MultiDatasetGlobalExplainRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    dataset_ids: list[int] | None = Field(default=None)
    run_ids: list[int] | None = Field(default=None)
    inference_mode: Literal["stage_a", "stage_b"] | None = Field(default=None)
    model_version_id: str | None = Field(default=None)
    target_mode: ExplainTargetMode = Field(default="auto")
    background_mode: BackgroundMode = Field(default="train_preprocessor_baseline")
    reference_dataset_id: int | None = Field(default=None, ge=1)
    reference_graph_id: int | None = Field(default=None, ge=1)
    max_background_samples: int = Field(default=16, ge=1, le=64)
    max_samples: int | None = Field(default=None, ge=1, le=256)
    min_stratum_samples: int | None = Field(default=None, ge=1, le=32)
    sampling_strategy: SamplingStrategy = Field(default="class_balanced")
    nsamples: int | None = Field(default=None, ge=32, le=2048)
    seed: int | None = Field(default=None, ge=0, le=2**31 - 1)
    use_cache: bool = Field(default=True)
    force_recompute: bool = Field(default=False)
    require_minimum_coverage: bool = Field(default=False)

class RunPopulationIdentitySchema(BaseModel):

    model_config = ConfigDict(extra="forbid")

    run_id: int
    dataset_id: int
    source_file_hash: str = Field(..., min_length=64, max_length=64, pattern=_SHA256_PATTERN)
    preprocessing_run_id: int
    preprocessing_config_version: str
    extraction_config_compatibility_sha256: str = Field(
        ..., min_length=64, max_length=64, pattern=_SHA256_PATTERN
    )
    graph_id: int
    graph_artifacts_sha256: str = Field(..., min_length=64, max_length=64, pattern=_SHA256_PATTERN)
    predictions_sha256: str = Field(..., min_length=64, max_length=64, pattern=_SHA256_PATTERN)
    has_timestamps: bool
    population_flows: int = Field(..., ge=0)

class GlobalFeatureImportanceSchema(BaseModel):

    model_config = ConfigDict(extra="forbid")

    feature_index: int
    feature_name: str
    display_name: str
    group: str
    rank: int
    covered_population_weighted_mean_abs_shap: float
    sample_mean_abs_shap: float
    sample_std_abs_shap: float
    median_abs_shap: float | None = None
    p95_abs_shap: float | None = None
    max_abs_shap: float
    importance_share: float
    sample_importance_share: float
    top5_frequency: float
    covered_population_weighted_signed_mean_shap: float | None = None
    sample_signed_mean_shap: float | None = None
    signed_std_shap: float | None = None
    positive_fraction: float | None = None
    negative_fraction: float | None = None
    direction_consistency: float | None = None

class GlobalGroupImportanceSchema(BaseModel):

    model_config = ConfigDict(extra="forbid")

    group: str
    feature_count: int
    rank: int
    covered_population_weighted_mean_absolute_net_group_attribution: float
    mean_absolute_net_group_attribution: float
    covered_population_weighted_sum_of_mean_absolute_feature_attributions: float
    sum_of_mean_absolute_feature_attributions: float
    net_group_importance_share: float
    feature_magnitude_sum_share: float
    covered_population_weighted_signed_mean_net_group_attribution: float | None = None
    signed_mean_net_group_attribution: float | None = None

class ExcludedStratumSchema(BaseModel):

    model_config = ConfigDict(extra="forbid")

    category: PredictionCategoryType
    predicted_class: str | None = None
    population_count: int
    raw_population_weight: float
    exclusion_reason: ExclusionReasonType

class StratumCoverageSchema(BaseModel):

    model_config = ConfigDict(extra="forbid")

    category: PredictionCategoryType
    predicted_class: str | None = None
    explained_target: ResolvedExplainTarget | None = None
    population_count: int
    target_quota: int
    attempted_count: int
    explained_count: int
    oversized_subgraph_excluded_count: int
    stratum_sampled_fraction: float
    stratum_oversized_excluded_rate: float
    raw_population_weight: float
    covered_population_weight: float

class GlobalCoverageMetricsSchema(BaseModel):

    model_config = ConfigDict(extra="forbid")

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
    excluded_strata: list[ExcludedStratumSchema]
    strata_coverage: list[StratumCoverageSchema]

class GlobalObjectiveSummarySchema(BaseModel):

    model_config = ConfigDict(extra="forbid")

    explained_target: ResolvedExplainTarget
    flow_count: int
    population_flows: int
    features: list[GlobalFeatureImportanceSchema]
    groups: list[GlobalGroupImportanceSchema]

class GlobalCategorySummarySchema(BaseModel):

    model_config = ConfigDict(extra="forbid")

    category: PredictionCategoryType
    predicted_class: str | None = None
    is_confirmed_attack: bool
    interpretation_note: str
    explained_target: ResolvedExplainTarget
    population_count: int
    explained_count: int
    raw_population_weight: float
    covered_population_weight: float
    features: list[GlobalFeatureImportanceSchema]
    groups: list[GlobalGroupImportanceSchema]

class DistinctiveFeatureSchema(BaseModel):

    model_config = ConfigDict(extra="forbid")

    feature_index: int
    feature_name: str
    display_name: str
    group: str
    class_importance_share: float
    mean_other_class_share: float
    contrast_delta: float

class GlobalClassProfileSchema(BaseModel):

    model_config = ConfigDict(extra="forbid")

    class_name: str
    category: Literal["NORMAL", "KNOWN_ATTACK", "NOVEL_ATTACK"]
    is_confirmed_attack: bool
    explained_target: ResolvedExplainTarget
    population_count: int
    explained_count: int
    raw_population_weight: float
    covered_population_weight: float
    features: list[GlobalFeatureImportanceSchema]
    groups: list[GlobalGroupImportanceSchema]
    distinctive_features: list[DistinctiveFeatureSchema]

class ClassProfilePairwiseSimilaritySchema(BaseModel):

    model_config = ConfigDict(extra="forbid")

    class_a: str
    class_b: str
    cosine_similarity: float

class StratumSufficientStatsSchema(BaseModel):

    model_config = ConfigDict(extra="forbid")

    category: PredictionCategoryType
    predicted_class: str | None = None
    explained_target: ResolvedExplainTarget
    population_count: int
    target_quota: int
    attempted_count: int
    explained_count: int
    oversized_subgraph_excluded_count: int
    sum_abs_shap: list[float]
    sum_sq_abs_shap: list[float]
    sum_signed_shap: list[float]
    sum_sq_signed_shap: list[float]
    positive_count: list[int]
    negative_count: list[int]
    top5_hit_count: list[int]
    max_abs_shap: list[float]
    group_sum_abs_net: dict[str, float]
    group_sum_sq_abs_net: dict[str, float]
    group_sum_signed: dict[str, float]

class GlobalExplanationCacheMetadataSchema(BaseModel):

    model_config = ConfigDict(extra="forbid")

    cache_hit: bool
    cache_key: str = Field(..., min_length=64, max_length=64, pattern=_SHA256_PATTERN)
    provenance_digest: str = Field(..., min_length=64, max_length=64, pattern=_SHA256_PATTERN)
    payload_sha256: str = Field(..., min_length=64, max_length=64, pattern=_SHA256_PATTERN)
    global_schema_version: str
    local_schema_version: str
    shap_engine_version: str
    computed_at: datetime
    graph_artifacts_sha256: str = Field(..., min_length=64, max_length=64, pattern=_SHA256_PATTERN)
    predictions_sha256: str = Field(..., min_length=64, max_length=64, pattern=_SHA256_PATTERN)
    reference_graph_artifacts_sha256: str | None = Field(
        default=None,
        min_length=64,
        max_length=64,
        pattern=_SHA256_PATTERN,
    )

class DatasetGlobalCacheMetadataSchema(BaseModel):

    model_config = ConfigDict(extra="forbid")

    cache_hit: bool
    cache_key: str = Field(..., min_length=64, max_length=64, pattern=_SHA256_PATTERN)
    provenance_digest: str = Field(..., min_length=64, max_length=64, pattern=_SHA256_PATTERN)
    payload_sha256: str = Field(..., min_length=64, max_length=64, pattern=_SHA256_PATTERN)
    global_schema_version: str
    local_schema_version: str
    shap_engine_version: str
    computed_at: datetime
    source_run_cache_keys: list[str]
    extraction_config_compatibility_sha256: str = Field(
        ..., min_length=64, max_length=64, pattern=_SHA256_PATTERN
    )

class GlobalFlowExplanationResponse(BaseModel):

    model_config = ConfigDict(extra="forbid")

    run_id: int
    dataset_id: int
    graph_id: int
    preprocessing_run_id: int
    requested_target_mode: ExplainTargetMode
    background_mode: BackgroundMode
    reference_dataset_id: int | None = None
    reference_graph_id: int | None = None
    max_background_samples: int
    max_samples: int
    min_stratum_samples: int
    sampling_strategy: SamplingStrategy
    nsamples: int
    seed: int
    l1_reg_used: str
    signed_mean_status: SignedMeanStatusType
    quantiles_status: QuantilesStatusType
    population_identity: RunPopulationIdentitySchema
    coverage: GlobalCoverageMetricsSchema
    features: list[GlobalFeatureImportanceSchema]
    groups: list[GlobalGroupImportanceSchema]
    by_objective: list[GlobalObjectiveSummarySchema]
    by_category: list[GlobalCategorySummarySchema]
    class_profiles: list[GlobalClassProfileSchema]
    pairwise_class_similarities: list[ClassProfilePairwiseSimilaritySchema]
    stratum_sufficient_statistics: list[StratumSufficientStatsSchema]
    limitations: list[str]
    duration_ms: float
    model: ExplanationModelProvenanceSchema
    cache: GlobalExplanationCacheMetadataSchema

class DatasetGlobalExplanationResponse(BaseModel):

    model_config = ConfigDict(extra="forbid")

    dataset_ids: list[int]
    run_ids: list[int]
    pooling_semantics: PoolingSemanticsType
    population_screening_status: PopulationScreeningStatusType
    extraction_config_compatibility_sha256: str = Field(
        ..., min_length=64, max_length=64, pattern=_SHA256_PATTERN
    )
    requested_target_mode: ExplainTargetMode
    background_mode: BackgroundMode
    reference_dataset_id: int | None = None
    reference_graph_id: int | None = None
    max_background_samples: int
    max_samples: int
    min_stratum_samples: int
    sampling_strategy: SamplingStrategy
    nsamples: int
    seed: int
    l1_reg_used: str
    signed_mean_status: SignedMeanStatusType
    quantiles_status: QuantilesStatusType
    source_runs: list[RunPopulationIdentitySchema]
    coverage: GlobalCoverageMetricsSchema
    features: list[GlobalFeatureImportanceSchema]
    groups: list[GlobalGroupImportanceSchema]
    by_objective: list[GlobalObjectiveSummarySchema]
    by_category: list[GlobalCategorySummarySchema]
    class_profiles: list[GlobalClassProfileSchema]
    pairwise_class_similarities: list[ClassProfilePairwiseSimilaritySchema]
    limitations: list[str]
    duration_ms: float
    model: ExplanationModelProvenanceSchema
    cache: DatasetGlobalCacheMetadataSchema

class CategoryDistributionDeltaSchema(BaseModel):

    model_config = ConfigDict(extra="forbid")

    category: PredictionCategoryType
    baseline_population_count: int
    candidate_population_count: int
    baseline_rate: float
    candidate_rate: float
    rate_delta: float

class FeatureImportanceDeltaSchema(BaseModel):

    model_config = ConfigDict(extra="forbid")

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

class GroupImportanceDeltaSchema(BaseModel):

    model_config = ConfigDict(extra="forbid")

    group: str
    baseline_net_share: float
    candidate_net_share: float
    net_share_delta: float
    baseline_sum_share: float
    candidate_sum_share: float
    sum_share_delta: float

class UnknownToNovelTransitionSchema(BaseModel):

    model_config = ConfigDict(extra="forbid")

    novel_class_name: str
    stage_a_unknown_objective: ResolvedExplainTarget
    stage_b_novel_objective: ResolvedExplainTarget
    stage_a_unknown_count: int
    stage_b_novel_count: int
    stage_b_remaining_unknown_count: int
    profile_cosine_similarity: float
    top_feature_shifts: list[FeatureImportanceDeltaSchema]
    objective_shift_note: str

class GlobalExplanationComparisonResponse(BaseModel):

    model_config = ConfigDict(extra="forbid")

    baseline_run_id: int
    candidate_run_id: int
    same_dataset: bool
    same_graph: bool
    baseline_dataset_id: int
    candidate_dataset_id: int
    baseline_inference_mode: Literal["stage_a", "stage_b"]
    candidate_inference_mode: Literal["stage_a", "stage_b"]
    baseline_cache_key: str = Field(..., min_length=64, max_length=64, pattern=_SHA256_PATTERN)
    candidate_cache_key: str = Field(..., min_length=64, max_length=64, pattern=_SHA256_PATTERN)
    baseline_model: ExplanationModelProvenanceSchema
    candidate_model: ExplanationModelProvenanceSchema
    category_distribution_deltas: list[CategoryDistributionDeltaSchema]
    profile_cosine_similarity: float
    profile_spearman_correlation: float
    top5_jaccard_overlap: float
    top10_jaccard_overlap: float
    feature_deltas: list[FeatureImportanceDeltaSchema]
    group_deltas: list[GroupImportanceDeltaSchema]
    unknown_to_novel_transitions: list[UnknownToNovelTransitionSchema]
    limitations: list[str]

GlobalExplanationJobState = Literal["queued", "running", "completed", "failed"]

class GlobalExplanationJobStatusResponse(BaseModel):

    model_config = ConfigDict(extra="forbid")

    job_id: str = Field(..., min_length=1, max_length=64)
    run_id: int = Field(..., ge=1)
    cache_key: str = Field(..., min_length=64, max_length=64, pattern=_SHA256_PATTERN)
    status: GlobalExplanationJobState
    completed_flows: int = Field(..., ge=0)
    total_flows: int = Field(..., ge=0)
    reused_local_cache_count: int = Field(default=0, ge=0)
    newly_computed_count: int = Field(default=0, ge=0)
    deduplicated: bool = False
    error_code: str | None = None
    error_message: str | None = None
    created_at: datetime
    started_at: datetime | None = None
    completed_at: datetime | None = None
    result: GlobalFlowExplanationResponse | None = None
