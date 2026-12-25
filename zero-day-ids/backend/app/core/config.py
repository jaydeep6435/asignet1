
import json
from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_OPERATOR_ID_MAX_LEN = 128
_MIN_OPERATOR_TOKEN_LEN = 16

def _reject_duplicate_json_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    parsed: dict[str, object] = {}
    for key, value in pairs:
        if key in parsed:
            raise ValueError(f"Duplicate operator credential key '{key}' is not allowed.")
        parsed[key] = value
    return parsed

def _is_valid_operator_id(operator_id: str) -> bool:
    if not operator_id or len(operator_id) > _OPERATOR_ID_MAX_LEN:
        return False
    if operator_id != operator_id.strip() or "@" in operator_id:
        return False
    return all(ch.isalnum() or ch in {".", "_", "-"} for ch in operator_id) and operator_id[0].isalnum()

def _validate_operator_token(operator_id: str, token: object) -> str:
    if not isinstance(token, str):
        raise TypeError(f"Operator '{operator_id}' credential token must be a string.")
    if len(token) < _MIN_OPERATOR_TOKEN_LEN:
        raise ValueError(
            f"Operator '{operator_id}' credential token must be at least {_MIN_OPERATOR_TOKEN_LEN} characters."
        )
    if any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in token):
        raise ValueError(
            f"Operator '{operator_id}' credential token contains forbidden whitespace or control characters."
        )
    return token

def parse_operator_credentials_secret(
    secret: SecretStr | str | None,
) -> dict[str, tuple[str, ...]]:
    if secret is None:
        return {}
    raw_value = secret.get_secret_value() if isinstance(secret, SecretStr) else str(secret)
    raw_text = raw_value.strip()
    if not raw_text:
        return {}

    try:
        decoded = json.loads(raw_text, object_pairs_hook=_reject_duplicate_json_keys)
    except json.JSONDecodeError as exc:
        raise ValueError("OPERATOR_CREDENTIALS_JSON must be valid JSON.") from exc

    if not isinstance(decoded, dict):
        raise TypeError("OPERATOR_CREDENTIALS_JSON must be a JSON object mapping operator_id to token(s).")

    credentials: dict[str, tuple[str, ...]] = {}
    seen_casefolded: set[str] = set()
    for raw_op_id, raw_tokens in decoded.items():
        if not isinstance(raw_op_id, str) or not _is_valid_operator_id(raw_op_id):
            raise ValueError(
                "Each operator ID in OPERATOR_CREDENTIALS_JSON must be a non-empty alphanumeric/._- identifier without '@' or whitespace."
            )
        folded = raw_op_id.lower()
        if folded in seen_casefolded:
            raise ValueError(f"Case-insensitive duplicate operator ID '{raw_op_id}' is not allowed.")
        seen_casefolded.add(folded)

        if isinstance(raw_tokens, str):
            validated = (_validate_operator_token(raw_op_id, raw_tokens),)
        elif isinstance(raw_tokens, list) and len(raw_tokens) > 0:
            validated_list = [_validate_operator_token(raw_op_id, item) for item in raw_tokens]
            if len(set(validated_list)) != len(validated_list):
                raise ValueError(f"Operator '{raw_op_id}' credential list contains duplicate tokens.")
            validated = tuple(validated_list)
        else:
            raise ValueError(
                f"Operator '{raw_op_id}' credential must be a token string or non-empty list of token strings."
            )
        credentials[raw_op_id] = validated

    return credentials

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RAW_DATA_DIR = str(PROJECT_ROOT / "data" / "raw")
DEFAULT_PROCESSED_DATA_DIR = str(PROJECT_ROOT / "data" / "processed")
DEFAULT_BACKUPS_DIR = str(PROJECT_ROOT / "backups")
DEFAULT_EXPERIMENTS_DIR = str(PROJECT_ROOT / "experiments")
DEFAULT_CHECKPOINTS_DIR = str(PROJECT_ROOT / "models" / "checkpoints")
DEFAULT_MODEL_VERSIONS_DIR = str(PROJECT_ROOT / "models" / "versions")

class Settings(BaseSettings):

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    app_name: str = Field(default="Zero-Day IDS", description="Application name")
    app_version: str = Field(default="0.1.0", description="Application semantic version")
    environment: str = Field(default="development", description="Runtime environment")
    debug: bool = Field(default=True, description="Enable debug behavior")
    api_v1_prefix: str = Field(default="/api/v1", description="API v1 route prefix")

    host: str = Field(default="127.0.0.1", description="Bind host")
    port: int = Field(default=8000, description="Bind port")

    log_level: str = Field(default="INFO", description="Application log level")
    database_url: str = Field(
        default="sqlite:///./zero_day_ids.db",
        description="SQLAlchemy database connection string",
    )
    cors_origins: str = Field(
        default="http://localhost:5173,http://127.0.0.1:5173",
        description="Comma-separated or JSON array of allowed CORS origins",
    )

    raw_data_dir: str = Field(
        default=DEFAULT_RAW_DATA_DIR,
        description="Directory where validated raw traffic uploads are stored",
    )
    processed_data_dir: str = Field(
        default=DEFAULT_PROCESSED_DATA_DIR,
        description="Directory where processed Parquet artifacts are stored",
    )
    backups_dir: str = Field(
        default=DEFAULT_BACKUPS_DIR,
        description="Directory where immutable pre-reset database backups and recovery manifests are archived",
    )
    max_upload_size_mb: int = Field(
        default=500,
        ge=1,
        description="Maximum allowed upload file size in megabytes",
    )
    upload_chunk_size_bytes: int = Field(
        default=1024 * 1024,
        ge=1024,
        description="Streaming buffer size in bytes for file uploads",
    )
    experiments_dir: str = Field(
        default=DEFAULT_EXPERIMENTS_DIR,
        description="Directory where M4.1 baseline experiment bundles are stored",
    )
    checkpoints_dir: str = Field(
        default=DEFAULT_CHECKPOINTS_DIR,
        description="Directory where M3.2 encoder checkpoints are stored",
    )
    default_baseline_experiment_id: str | None = Field(
        default=None,
        description="Optional baseline experiment_id to load and verify automatically on startup",
    )
    max_inference_edges: int = Field(
        default=20_000,
        ge=1,
        description="Maximum allowed flow edge count for synchronous CPU graph inference",
    )
    max_inference_nodes: int = Field(
        default=50_000,
        ge=1,
        description="Maximum allowed unique node count for synchronous CPU graph inference",
    )
    max_inference_parquet_mb: int = Field(
        default=128,
        ge=1,
        description="Maximum allowed combined graph Parquet artifact size in megabytes",
    )
    max_concurrent_detections: int = Field(
        default=2,
        ge=1,
        description="Maximum concurrent CPU graph detection executions",
    )
    max_prediction_page_size: int = Field(
        default=1000,
        ge=1,
        le=5000,
        description="Maximum per-flow prediction items returned per paginated API response",
    )
    model_versions_dir: str = Field(
        default=DEFAULT_MODEL_VERSIONS_DIR,
        description="Directory where M3.4 continual learning versioned model lineages are stored",
    )
    default_model_lineage_id: str | None = Field(
        default=None,
        description="Optional Stage B lineage_id whose active version should be verified and loaded on startup",
    )
    operator_credentials_json: SecretStr | None = Field(
        default=None,
        description="JSON object mapping authenticated operator IDs to verification tokens (or active token lists)",
    )
    enforce_two_person_review: bool = Field(
        default=True,
        description="Require distinct authenticated proposer and approver identities on Stage B promotions",
    )
    max_concurrent_explanations: int = Field(
        default=1,
        ge=1,
        description="Maximum concurrent synchronous CPU SHAP explanation executions",
    )
    max_explanation_subgraph_nodes: int = Field(
        default=40000,
        ge=2,
        description="Maximum allowed unique node count inside a complete L-hop explanation subgraph",
    )
    max_explanation_subgraph_edges: int = Field(
        default=20000,
        ge=1,
        description="Maximum allowed edge count inside a complete L-hop explanation subgraph",
    )
    default_explanation_nsamples: int = Field(
        default=128,
        ge=32,
        le=2048,
        description="Default KernelSHAP coalition sample count for flow explanations",
    )
    max_explanation_nsamples: int = Field(
        default=512,
        ge=32,
        le=2048,
        description="Upper bound on KernelSHAP coalition sample count allowed per API request",
    )
    default_explanation_seed: int = Field(
        default=42,
        ge=0,
        le=2**31 - 1,
        description="Default deterministic RNG seed for KernelSHAP explanations",
    )
    explanation_eval_batch_size: int = Field(
        default=64,
        ge=1,
        le=256,
        description="Mini-batch size ceiling used when scoring KernelSHAP coalition subgraphs",
    )
    explanation_batch_edge_budget: int = Field(
        default=65536,
        ge=1024,
        le=1_000_000,
        description="Maximum batched edge count per CPU chunk for adaptive KernelSHAP batching",
    )
    explanation_max_wall_time_sec: float = Field(
        default=105.0,
        gt=0.0,
        le=600.0,
        description="Cooperative CPU wall-clock time budget in seconds for synchronous local SHAP",
    )
    explanation_embedding_atol: float = Field(
        default=1e-4,
        gt=0.0,
        le=1.0,
        description="Maximum allowed L_inf embedding drift between full-graph and L-hop subgraph",
    )
    explanation_similarity_atol: float = Field(
        default=1e-4,
        gt=0.0,
        le=1.0,
        description="Maximum allowed prototype cosine similarity drift between full-graph and L-hop subgraph",
    )
    default_global_explanation_samples: int = Field(
        default=32,
        ge=1,
        le=256,
        description="Default stratified flow sample budget for global SHAP explanations",
    )
    max_global_explanation_samples: int = Field(
        default=128,
        ge=1,
        le=256,
        description="Upper bound on stratified flow sample budget per global SHAP request",
    )
    default_global_explanation_nsamples: int = Field(
        default=64,
        ge=32,
        le=512,
        description="Default KernelSHAP coalition sample count per flow during global explainability",
    )
    min_global_stratum_samples: int = Field(
        default=3,
        ge=1,
        le=32,
        description="Default minimum target sample floor per active stratum when budget allows",
    )
    max_global_candidate_attempt_factor: int = Field(
        default=3,
        ge=1,
        le=10,
        description="Maximum candidate attempt multiplier when skipping oversized-subgraph flows",
    )
    global_explanation_low_coverage_threshold: float = Field(
        default=0.50,
        gt=0.0,
        le=1.0,
        description="Minimum represented_population_coverage below which status becomes low_coverage",
    )
    max_global_subgraph_exclusion_rate: float = Field(
        default=0.50,
        ge=0.0,
        le=1.0,
        description="Maximum oversized_subgraph_excluded_rate above which status becomes low_coverage",
    )
    max_alerts_per_detection_run: int = Field(
        default=500,
        ge=1,
        le=5000,
        description="Maximum alerts persisted per DetectionRun ranked by priority heuristic",
    )
    unknown_alert_min_deficit: float = Field(
        default=0.0,
        ge=0.0,
        le=2.0,
        description="Minimum threshold - max_similarity rejection deficit required for UNKNOWN candidate alert creation",
    )
    alert_high_margin_threshold: float = Field(
        default=0.15,
        ge=0.0,
        le=2.0,
        description="Model score margin above threshold mapped to CRITICAL triage priority heuristic for attacks",
    )
    alert_medium_margin_threshold: float = Field(
        default=0.03,
        ge=0.0,
        le=2.0,
        description="Model score margin above threshold mapped to HIGH triage priority heuristic for known attacks",
    )
    alert_unknown_high_deficit: float = Field(
        default=0.20,
        ge=0.0,
        le=2.0,
        description="Rejection deficit (threshold - max_similarity) mapped to HIGH triage priority heuristic for UNKNOWN candidates",
    )
    alert_unknown_medium_deficit: float = Field(
        default=0.05,
        ge=0.0,
        le=2.0,
        description="Rejection deficit mapped to MEDIUM triage priority heuristic for UNKNOWN candidates",
    )

    @model_validator(mode="after")
    def _validate_operator_credentials_format(self) -> "Settings":
        try:
            parse_operator_credentials_secret(self.operator_credentials_json)
        except TypeError as exc:
            raise ValueError(str(exc)) from exc
        if self.default_explanation_nsamples > self.max_explanation_nsamples:
            raise ValueError(
                "default_explanation_nsamples cannot exceed max_explanation_nsamples."
            )
        if self.default_global_explanation_samples > self.max_global_explanation_samples:
            raise ValueError(
                "default_global_explanation_samples cannot exceed max_global_explanation_samples."
            )
        if self.default_global_explanation_nsamples > self.max_explanation_nsamples:
            raise ValueError(
                "default_global_explanation_nsamples cannot exceed max_explanation_nsamples."
            )
        if self.min_global_stratum_samples > self.max_global_explanation_samples:
            raise ValueError(
                "min_global_stratum_samples cannot exceed max_global_explanation_samples."
            )
        if self.alert_medium_margin_threshold > self.alert_high_margin_threshold:
            raise ValueError(
                "alert_medium_margin_threshold cannot exceed alert_high_margin_threshold."
            )
        if self.alert_unknown_medium_deficit > self.alert_unknown_high_deficit:
            raise ValueError(
                "alert_unknown_medium_deficit cannot exceed alert_unknown_high_deficit."
            )
        return self

    def parsed_operator_credentials(self) -> dict[str, tuple[str, ...]]:
        return parse_operator_credentials_secret(self.operator_credentials_json)

    @property
    def max_upload_size_bytes(self) -> int:
        return self.max_upload_size_mb * 1024 * 1024

    @property
    def cors_origins_list(self) -> list[str]:
        raw = self.cors_origins.strip()
        if not raw:
            return []
        if raw.startswith("["):
            parsed = json.loads(raw)
            return [str(item).strip() for item in parsed if str(item).strip()]
        return [origin.strip() for origin in raw.split(",") if origin.strip()]

@lru_cache
def get_settings() -> Settings:
    return Settings()
