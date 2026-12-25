
from __future__ import annotations

import csv
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from fastapi import status
from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.core.exceptions import AppException
from app.ml.graph_dataset import (
    EdgeLabels,
    LoadedGraphArtifacts,
    build_partition_graph_view,
)

DatasetProfileName = Literal[
    "canonical_csv",
    "canonical_pcap",
    "cic_ids2017_traffic_labelling",
    "unsw_nb15_raw",
]
TimeUnit = Literal["s", "ms", "us"]
InvalidTimestampPolicy = Literal["skip_row", "set_none", "raise"]

_UNIT_SCALE_MAP: dict[TimeUnit, float] = {
    "s": 1.0,
    "ms": 1e-3,
    "us": 1e-6,
}

UNSW_NB15_RAW_HEADERS: tuple[str, ...] = (
    "srcip",
    "sport",
    "dstip",
    "dsport",
    "proto",
    "state",
    "dur",
    "sbytes",
    "dbytes",
    "sttl",
    "dttl",
    "sloss",
    "dloss",
    "service",
    "Sload",
    "Dload",
    "Spkts",
    "Dpkts",
    "swin",
    "dwin",
    "stcpb",
    "dtcpb",
    "smeansz",
    "dmeansz",
    "trans_depth",
    "res_bdy_len",
    "Sjit",
    "Djit",
    "Stime",
    "Ltime",
    "Sintpkt",
    "Dintpkt",
    "tcprtt",
    "synack",
    "ackdat",
    "is_sm_ips_ports",
    "ct_state_ttl",
    "ct_flw_http_mthd",
    "is_ftp_login",
    "ct_ftp_cmd",
    "ct_srv_src",
    "ct_srv_dst",
    "ct_dst_ltm",
    "ct_src_ltm",
    "ct_src_dport_ltm",
    "ct_dst_sport_ltm",
    "ct_dst_src_ltm",
    "attack_cat",
    "Label",
)

CIC_IDS2017_TIMESTAMP_FORMATS: tuple[str, ...] = (
    "%d/%m/%Y %H:%M:%S.%f",
    "%d/%m/%Y %H:%M:%S",
    "%d/%m/%Y %H:%M",
    "%Y-%m-%d %H:%M:%S.%f",
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%dT%H:%M:%S.%f",
    "%Y-%m-%dT%H:%M:%S",
)

class GraphWindowConfig(BaseModel):

    model_config = ConfigDict(extra="forbid")

    max_flows: int = Field(default=20_000, ge=1)
    min_flows: int = Field(default=1, ge=1)
    target_min_flows: int = Field(default=15_000, ge=1)
    min_distinct_classes: int = Field(default=2, ge=1)
    min_samples_per_class: int = Field(default=1, ge=1)
    required_classes: tuple[str, ...] = Field(default=())
    withheld_classes: tuple[str, ...] = Field(default=())
    strict_coverage: bool = Field(default=False)

    @model_validator(mode="after")
    def _validate_bounds(self) -> GraphWindowConfig:
        if self.min_flows > self.max_flows:
            raise ValueError(f"min_flows ({self.min_flows}) cannot exceed max_flows ({self.max_flows}).")
        req_clean = tuple(str(c).strip() for c in self.required_classes if str(c).strip())
        withheld_clean = tuple(str(c).strip() for c in self.withheld_classes if str(c).strip())
        overlap = set(req_clean) & set(withheld_clean)
        if overlap:
            raise ValueError(
                f"withheld_classes cannot overlap required_classes during selection: {sorted(overlap)}"
            )
        return self

class DatasetIngestionProfile(BaseModel):

    model_config = ConfigDict(extra="forbid")

    profile_name: DatasetProfileName
    display_name: str = Field(default="")
    description: str = Field(default="")
    source_format: Literal["csv", "pcap"]
    encoding: str = Field(default="utf-8-sig")
    fallback_encodings: tuple[str, ...] = Field(default=())
    has_header: bool = Field(default=True)
    explicit_headers: tuple[str, ...] | None = Field(default=None)
    allow_duplicate_extra_columns: bool = Field(default=False)
    column_mapping: dict[str, str] = Field(default_factory=dict)
    timestamp_formats: tuple[str, ...] = Field(default=())
    invalid_timestamp_policy: InvalidTimestampPolicy = Field(default="skip_row")
    duration_unit: TimeUnit = Field(default="s")
    iat_unit: TimeUnit = Field(default="s")
    label_column: str | None = Field(default=None)
    binary_label_column: str | None = Field(default=None)
    normalize_whitespace_labels: bool = Field(default=False)
    empty_benign_attack_cat_to_normal: bool = Field(default=False)
    default_window: GraphWindowConfig = Field(default_factory=GraphWindowConfig)

    @property
    def duration_scale(self) -> float:
        return _UNIT_SCALE_MAP[self.duration_unit]

    @property
    def iat_scale(self) -> float:
        return _UNIT_SCALE_MAP[self.iat_unit]

    @model_validator(mode="after")
    def _validate_profile_consistency(self) -> DatasetIngestionProfile:
        allowed_encodings = {"utf-8-sig", "utf-8", "cp1252"}
        if self.encoding.lower() not in allowed_encodings:
            raise ValueError(
                f"Unsupported CSV encoding '{self.encoding}'. Allowed: {sorted(allowed_encodings)}."
            )
        for fb in self.fallback_encodings:
            if fb.lower() not in allowed_encodings:
                raise ValueError(
                    f"Unsupported fallback encoding '{fb}'. Allowed: {sorted(allowed_encodings)}."
                )

        if not self.has_header and (not self.explicit_headers or len(self.explicit_headers) == 0):
            raise ValueError("explicit_headers must be supplied when has_header=False.")

        if self.explicit_headers is not None and any(
            not h.strip() for h in self.explicit_headers
        ):
            raise ValueError("explicit_headers cannot contain blank column names.")

        if self.empty_benign_attack_cat_to_normal and not self.binary_label_column:
            raise ValueError(
                "binary_label_column must be set when empty_benign_attack_cat_to_normal=True."
            )

        if self.source_format == "pcap" and (not self.has_header or self.duration_unit != "s" or self.iat_unit != "s"):
            raise ValueError("canonical_pcap profile must use seconds units and standard PCAP flow semantics.")

        return self

CANONICAL_CSV_PROFILE = DatasetIngestionProfile(
    profile_name="canonical_csv",
    display_name="Canonical Flow CSV",
    description="Headered CSV with canonical or standard flow column aliases, seconds units, and UTF-8 encoding.",
    source_format="csv",
    encoding="utf-8-sig",
    fallback_encodings=(),
    has_header=True,
    allow_duplicate_extra_columns=False,
    duration_unit="s",
    iat_unit="s",
)

CANONICAL_PCAP_PROFILE = DatasetIngestionProfile(
    profile_name="canonical_pcap",
    display_name="PCAP / PCAPNG Packet Capture",
    description="Raw packet capture (.pcap or .pcapng) streamed into canonical bidirectional flows in seconds.",
    source_format="pcap",
    duration_unit="s",
    iat_unit="s",
)

CIC_IDS2017_TRAFFIC_LABELLING_PROFILE = DatasetIngestionProfile(
    profile_name="cic_ids2017_traffic_labelling",
    display_name="CIC-IDS2017 TrafficLabelling CSV",
    description="CIC-IDS2017 TrafficLabelling / GeneratedLabelledFlows CSV (85 cols, microsecond units, cp1252 fallback).",
    source_format="csv",
    encoding="utf-8-sig",
    fallback_encodings=("cp1252",),
    has_header=True,
    allow_duplicate_extra_columns=True,
    timestamp_formats=CIC_IDS2017_TIMESTAMP_FORMATS,
    invalid_timestamp_policy="skip_row",
    duration_unit="us",
    iat_unit="us",
    label_column="Label",
    normalize_whitespace_labels=True,
)

UNSW_NB15_RAW_PROFILE = DatasetIngestionProfile(
    profile_name="unsw_nb15_raw",
    display_name="UNSW-NB15 Raw CSV",
    description="Headerless 49-column IP-bearing UNSW-NB15 raw CSV (seconds units, attack_cat + binary Label).",
    source_format="csv",
    encoding="utf-8-sig",
    fallback_encodings=(),
    has_header=False,
    explicit_headers=UNSW_NB15_RAW_HEADERS,
    allow_duplicate_extra_columns=False,
    duration_unit="s",
    iat_unit="s",
    label_column="attack_cat",
    binary_label_column="Label",
    normalize_whitespace_labels=True,
    empty_benign_attack_cat_to_normal=True,
)

_PROFILE_REGISTRY: dict[str, DatasetIngestionProfile] = {
    "canonical_csv": CANONICAL_CSV_PROFILE,
    "canonical_pcap": CANONICAL_PCAP_PROFILE,
    "cic_ids2017_traffic_labelling": CIC_IDS2017_TRAFFIC_LABELLING_PROFILE,
    "unsw_nb15_raw": UNSW_NB15_RAW_PROFILE,
}

def list_dataset_profiles() -> tuple[str, ...]:
    return tuple(_PROFILE_REGISTRY.keys())

def list_dataset_profile_definitions() -> tuple[DatasetIngestionProfile, ...]:
    return tuple(_PROFILE_REGISTRY.values())

def get_dataset_profile(profile_name: str) -> DatasetIngestionProfile:
    key = profile_name.strip()
    profile = _PROFILE_REGISTRY.get(key)
    if profile is None:
        raise AppException(
            message=(
                f"Unknown dataset profile '{profile_name}'. "
                f"Supported profiles: {list(_PROFILE_REGISTRY.keys())}."
            ),
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_DATASET_PROFILE",
        )
    return profile

_CIC_IDS2017_SIGNATURE_HEADERS: frozenset[str] = frozenset(
    {
        "flow id",
        "source ip",
        "destination ip",
        "flow duration",
        "total fwd packets",
        "total backward packets",
        "fwd header length",
        "label",
    }
)

def detect_csv_ingestion_profile(
    file_path: Path,
    *,
    encoding: str | None = None,
) -> DatasetIngestionProfile | None:
    candidate_encodings = (encoding,) if encoding else ("utf-8-sig", "cp1252")
    header_row: list[str] | None = None
    for enc in candidate_encodings:
        try:
            with file_path.open("r", encoding=enc, newline="") as fh:
                reader = csv.reader(fh)
                for row in reader:
                    if any(cell.strip() for cell in row):
                        header_row = row
                        break
            if header_row is not None:
                break
        except (OSError, UnicodeDecodeError, csv.Error):
            continue

    if not header_row or len(header_row) < 75:
        return None

    normalized = {cell.strip().lower() for cell in header_row if cell.strip()}
    if _CIC_IDS2017_SIGNATURE_HEADERS.issubset(normalized):
        return CIC_IDS2017_TRAFFIC_LABELLING_PROFILE
    return None

@dataclass(frozen=True)
class GraphWindowSelectionSummary:

    total_candidate_flows: int
    valid_timestamp_flows: int
    missing_or_invalid_timestamp_count: int
    selected_flows: int
    window_start_ts: float
    window_end_ts: float
    label_distribution: dict[str, int]
    unlabeled_selected_count: int
    coverage_achieved: bool
    warnings: tuple[str, ...]
    withheld_classes_ignored: tuple[str, ...]

@dataclass(frozen=True)
class GraphWindowSelectionResult:

    window_view: LoadedGraphArtifacts
    selected_edge_indices: np.ndarray
    selected_flow_ids: np.ndarray
    summary: GraphWindowSelectionSummary

def select_representative_graph_window(
    artifacts: LoadedGraphArtifacts,
    *,
    config: GraphWindowConfig | None = None,
    edge_labels: EdgeLabels | None = None,
    view_name: str = "representative_window",
) -> GraphWindowSelectionResult:
    cfg = config or GraphWindowConfig()
    edges_df = artifacts.edges_df
    total_candidates = len(edges_df)

    if total_candidates == 0:
        raise AppException(
            message="Cannot select a graph window from an empty graph artifact.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="EMPTY_GRAPH_FOR_WINDOW",
        )

    start_series = pd.to_numeric(edges_df["flow_start_ts"], errors="coerce").to_numpy(dtype=np.float64)
    end_series = pd.to_numeric(edges_df["flow_end_ts"], errors="coerce").to_numpy(dtype=np.float64)
    flow_ids_arr = edges_df["flow_id"].astype(np.int64).to_numpy()

    valid_mask = np.isfinite(start_series)
    valid_positions = np.flatnonzero(valid_mask)
    missing_ts_count = int(total_candidates - len(valid_positions))

    if len(valid_positions) == 0:
        raise AppException(
            message=(
                "No flows with finite numeric flow_start_ts timestamps are available for "
                "chronological graph-window selection."
            ),
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="NO_VALID_TIMESTAMPS_FOR_WINDOW",
        )

    warnings: list[str] = []
    if missing_ts_count > 0:
        warnings.append(
            f"Excluded {missing_ts_count} flow(s) with missing or non-finite flow_start_ts from chronological windowing."
        )

    if len(valid_positions) < cfg.min_flows:
        raise AppException(
            message=(
                f"Only {len(valid_positions)} timestamped flow(s) available, below configured "
                f"min_flows={cfg.min_flows}."
            ),
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INSUFFICIENT_FLOWS_FOR_WINDOW",
        )

    valid_starts = start_series[valid_positions]
    valid_ends = np.where(np.isfinite(end_series[valid_positions]), end_series[valid_positions], valid_starts)
    valid_fids = flow_ids_arr[valid_positions]
    sort_order = np.lexsort((valid_fids, valid_ends, valid_starts))
    ordered_indices = valid_positions[sort_order]

    m_valid = len(ordered_indices)
    window_size = min(cfg.max_flows, m_valid)
    if window_size < cfg.target_min_flows:
        warnings.append(
            f"Selected window contains {window_size} flow(s), fewer than target_min_flows={cfg.target_min_flows}."
        )

    withheld_set = {c.strip() for c in cfg.withheld_classes if c.strip()}
    required_set = {c.strip() for c in cfg.required_classes if c.strip()}

    raw_labels_ordered: list[str | None] | None = None
    if edge_labels is not None:
        if len(edge_labels.flow_ids) != total_candidates or not np.array_equal(edge_labels.flow_ids, flow_ids_arr):
            raise AppException(
                message="edge_labels flow_ids do not align with artifacts edges_df.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="FLOW_LABEL_ALIGNMENT_MISMATCH",
            )
        raw_labels_ordered = [edge_labels.raw_labels[int(idx)] for idx in ordered_indices.tolist()]

    best_start = 0
    if raw_labels_ordered is not None and window_size < m_valid and (
        cfg.min_distinct_classes > 1 or len(required_set) > 0
    ):
        observable_labels: list[str | None] = [
            None if (lbl is None or lbl in withheld_set) else lbl
            for lbl in raw_labels_ordered
        ]
        counts: Counter[str] = Counter()
        for lbl in observable_labels[:window_size]:
            if lbl is not None:
                counts[lbl] += 1

        def _score_window(cnt: Counter[str]) -> tuple[int, int, int, int]:
            req_met = sum(1 for r in required_set if cnt.get(r, 0) >= cfg.min_samples_per_class)
            distinct_met = sum(1 for c_val in cnt.values() if c_val >= cfg.min_samples_per_class)
            total_distinct = len(cnt)
            min_cov_count = min((cnt[k] for k in cnt if cnt[k] > 0), default=0)
            return (req_met, distinct_met, total_distinct, min_cov_count)

        best_score = _score_window(counts)
        for left in range(1, m_valid - window_size + 1):
            out_lbl = observable_labels[left - 1]
            in_lbl = observable_labels[left + window_size - 1]
            if out_lbl is not None:
                counts[out_lbl] -= 1
                if counts[out_lbl] <= 0:
                    del counts[out_lbl]
            if in_lbl is not None:
                counts[in_lbl] += 1

            score = _score_window(counts)
            if score > best_score:
                best_score = score
                best_start = left

    selected_indices = ordered_indices[best_start : best_start + window_size].astype(np.int64)
    selected_fids = flow_ids_arr[selected_indices]

    label_dist: dict[str, int] = {}
    unlabeled_count = 0
    known_eval_counts: Counter[str] = Counter()
    if edge_labels is not None:
        raw_selected = [edge_labels.raw_labels[int(idx)] for idx in selected_indices.tolist()]
        all_counts: Counter[str] = Counter()
        for lbl in raw_selected:
            if lbl is None:
                unlabeled_count += 1
            else:
                all_counts[lbl] += 1
                if lbl not in withheld_set:
                    known_eval_counts[lbl] += 1
        label_dist = {k: int(all_counts[k]) for k in sorted(all_counts.keys())}

    coverage_achieved = True
    if edge_labels is not None:
        missing_required = sorted(
            r for r in required_set if known_eval_counts.get(r, 0) < cfg.min_samples_per_class
        )
        if missing_required:
            coverage_achieved = False
            warnings.append(
                f"Requested class coverage incomplete; missing or below min_samples_per_class={cfg.min_samples_per_class}: {missing_required}."
            )
        covered_distinct = sum(
            1 for v in known_eval_counts.values() if v >= cfg.min_samples_per_class
        )
        if covered_distinct < cfg.min_distinct_classes:
            coverage_achieved = False
            warnings.append(
                f"Achieved {covered_distinct} non-withheld class(es) with >= {cfg.min_samples_per_class} sample(s), below requested min_distinct_classes={cfg.min_distinct_classes}."
            )
    elif cfg.required_classes or cfg.min_distinct_classes > 1:
        coverage_achieved = False
        warnings.append(
            "No edge_labels supplied; multi-class coverage could not be verified for selected chronological window."
        )

    if not coverage_achieved and cfg.strict_coverage:
        raise AppException(
            message="Failed to select a representative chronological graph window satisfying requested class coverage: "
            + " ".join(warnings),
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INSUFFICIENT_WINDOW_CLASS_COVERAGE",
            details={"warnings": warnings, "label_distribution": label_dist},
        )

    window_view = build_partition_graph_view(
        artifacts,
        selected_indices,
        view_name=view_name,
    )

    sel_starts = start_series[selected_indices]
    summary = GraphWindowSelectionSummary(
        total_candidate_flows=total_candidates,
        valid_timestamp_flows=m_valid,
        missing_or_invalid_timestamp_count=missing_ts_count,
        selected_flows=len(selected_indices),
        window_start_ts=float(np.min(sel_starts)),
        window_end_ts=float(np.max(sel_starts)),
        label_distribution=label_dist,
        unlabeled_selected_count=unlabeled_count,
        coverage_achieved=coverage_achieved,
        warnings=tuple(warnings),
        withheld_classes_ignored=tuple(sorted(withheld_set)),
    )

    return GraphWindowSelectionResult(
        window_view=window_view,
        selected_edge_indices=selected_indices,
        selected_flow_ids=selected_fids,
        summary=summary,
    )

def build_window_selection_metadata(result: GraphWindowSelectionResult) -> dict[str, Any]:
    s = result.summary
    return {
        "total_candidate_flows": s.total_candidate_flows,
        "valid_timestamp_flows": s.valid_timestamp_flows,
        "missing_or_invalid_timestamp_count": s.missing_or_invalid_timestamp_count,
        "selected_flows": s.selected_flows,
        "window_start_ts": s.window_start_ts,
        "window_end_ts": s.window_end_ts,
        "label_distribution": dict(s.label_distribution),
        "unlabeled_selected_count": s.unlabeled_selected_count,
        "coverage_achieved": s.coverage_achieved,
        "warnings": list(s.warnings),
        "withheld_classes_ignored": list(s.withheld_classes_ignored),
    }
