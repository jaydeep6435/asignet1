
from __future__ import annotations

import codecs
import csv
import hashlib
import math
import re
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from fastapi import status

from app.core.exceptions import AppException
from app.core.logging import get_logger

if TYPE_CHECKING:
    from app.ml.dataset_profiles import DatasetIngestionProfile

logger = get_logger(__name__)

REQUIRED_CANONICAL_FIELDS: tuple[str, ...] = (
    "protocol",
    "flow_duration_sec",
    "fwd_packets",
    "bwd_packets",
    "fwd_bytes",
    "bwd_bytes",
)

OPTIONAL_INT_FIELDS: tuple[str, ...] = (
    "src_port",
    "dst_port",
    "total_packets",
    "total_bytes",
    "syn_count",
    "ack_count",
    "fin_count",
    "rst_count",
    "psh_count",
    "urg_count",
)

OPTIONAL_FLOAT_FIELDS: tuple[str, ...] = (
    "flow_start_ts",
    "flow_end_ts",
    "pkt_len_min",
    "pkt_len_max",
    "pkt_len_mean",
    "pkt_len_std",
    "iat_min",
    "iat_max",
    "iat_mean",
    "iat_std",
)

OPTIONAL_STR_FIELDS: tuple[str, ...] = (
    "src_ip",
    "dst_ip",
)

CANONICAL_COLUMN_ALIASES: dict[str, tuple[str, ...]] = {
    "protocol": ("protocol", "proto", "protocol_name"),
    "flow_duration_sec": ("flow_duration_sec", "flow_duration", "dur", "duration"),
    "fwd_packets": ("fwd_packets", "tot_fwd_pkts", "total_fwd_packets", "spkts", "src_pkts"),
    "bwd_packets": (
        "bwd_packets",
        "tot_bwd_pkts",
        "total_backward_packets",
        "dpkts",
        "dst_pkts",
    ),
    "fwd_bytes": (
        "fwd_bytes",
        "totlen_fwd_pkts",
        "total_length_of_fwd_packets",
        "total_length_of_fwd_packet",
        "sbytes",
        "src_bytes",
    ),
    "bwd_bytes": (
        "bwd_bytes",
        "totlen_bwd_pkts",
        "total_length_of_bwd_packets",
        "total_length_of_bwd_packet",
        "dbytes",
        "dst_bytes",
    ),
    "src_ip": ("src_ip", "source_ip", "srcip", "source_address", "sip"),
    "dst_ip": ("dst_ip", "destination_ip", "dstip", "dest_ip", "destination_address", "dip"),
    "src_port": ("src_port", "source_port", "sport"),
    "dst_port": ("dst_port", "destination_port", "dport", "dest_port", "dsport"),
    "flow_start_ts": ("flow_start_ts", "timestamp", "stime", "start_time"),
    "flow_end_ts": ("flow_end_ts", "ltime", "end_time"),
    "total_packets": ("total_packets", "tot_pkts"),
    "total_bytes": ("total_bytes", "tot_bytes"),
    "pkt_len_min": ("pkt_len_min", "min_packet_length", "packet_length_min"),
    "pkt_len_max": ("pkt_len_max", "max_packet_length", "packet_length_max"),
    "pkt_len_mean": ("pkt_len_mean", "packet_length_mean"),
    "pkt_len_std": ("pkt_len_std", "packet_length_std"),
    "iat_min": ("iat_min", "flow_iat_min"),
    "iat_max": ("iat_max", "flow_iat_max"),
    "iat_mean": ("iat_mean", "flow_iat_mean"),
    "iat_std": ("iat_std", "flow_iat_std"),
    "syn_count": ("syn_count", "syn_flag_cnt", "syn_flag_count"),
    "ack_count": ("ack_count", "ack_flag_cnt", "ack_flag_count"),
    "fin_count": ("fin_count", "fin_flag_cnt", "fin_flag_count"),
    "rst_count": ("rst_count", "rst_flag_cnt", "rst_flag_count"),
    "psh_count": ("psh_count", "psh_flag_cnt", "psh_flag_count"),
    "urg_count": ("urg_count", "urg_flag_cnt", "urg_flag_count"),
}

LABEL_COLUMN_ALIASES: tuple[str, ...] = (
    "label",
    "attack_cat",
    "attack_category",
    "attack_type",
    "class",
    "target",
    "is_attack",
)

PROTOCOL_NUMBER_MAP: dict[str, str] = {
    "1": "ICMP",
    "6": "TCP",
    "17": "UDP",
    "58": "ICMP",
}

_ALIAS_LOOKUP: dict[str, str] = {
    alias: canonical
    for canonical, aliases in CANONICAL_COLUMN_ALIASES.items()
    for alias in aliases
}

SUPPORTED_CSV_ENCODINGS: tuple[str, ...] = ("utf-8-sig", "utf-8", "cp1252")
_BINARY_CONTROL_BYTES_RE = re.compile(rb"[\x00-\x08\x0e-\x1f\x7f]")
_MISSING_TEXT_TOKENS: frozenset[str] = frozenset({"", "nan", "null", "none", "na"})
_HEX_INT_RE = re.compile(r"^[+-]?0[xX][0-9a-fA-F]+$")
_IAT_SCALE_FIELDS: frozenset[str] = frozenset({"iat_min", "iat_max", "iat_mean", "iat_std"})

class _InvalidTimestampValue(ValueError):
    pass

def validate_csv_encoding_choice(encoding: str) -> str:
    norm = encoding.strip().lower()
    if norm not in SUPPORTED_CSV_ENCODINGS:
        raise AppException(
            message=(
                f"Unsupported CSV encoding '{encoding}'. "
                f"Supported encodings: {list(SUPPORTED_CSV_ENCODINGS)}."
            ),
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="UNSUPPORTED_CSV_ENCODING",
        )
    return norm

def resolve_csv_encoding(
    file_path: Path,
    *,
    encoding: str = "utf-8-sig",
    fallback_encodings: tuple[str, ...] = (),
    error_code: str = "CSV_ENCODING_ERROR",
) -> str:
    primary = validate_csv_encoding_choice(encoding)
    candidates: list[str] = [primary]
    for fb in fallback_encodings:
        norm_fb = validate_csv_encoding_choice(fb)
        if norm_fb not in candidates:
            candidates.append(norm_fb)

    with file_path.open("rb") as raw_fh:
        while True:
            chunk = raw_fh.read(65_536)
            if not chunk:
                break
            if _BINARY_CONTROL_BYTES_RE.search(chunk) is not None:
                raise AppException(
                    message="Invalid CSV file: binary or NUL control bytes detected.",
                    status_code=status.HTTP_400_BAD_REQUEST,
                    error_code=error_code,
                )

    for candidate in candidates:
        decoder = codecs.getincrementaldecoder(candidate)(errors="strict")
        try:
            with file_path.open("rb") as raw_fh:
                while True:
                    chunk = raw_fh.read(65_536)
                    if not chunk:
                        break
                    decoder.decode(chunk, final=False)
                decoder.decode(b"", final=True)
            return candidate
        except UnicodeDecodeError:
            continue

    raise AppException(
        message=f"CSV encoding error: file could not be decoded using {candidates}.",
        status_code=status.HTTP_400_BAD_REQUEST,
        error_code=error_code,
    )

def normalize_column_name(raw_name: str) -> str:
    cleaned = raw_name.strip().lower()
    cleaned = re.sub(r"[\s\-/.]+", "_", cleaned)
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    return cleaned

def _normalize_protocol(raw_value: str) -> str:
    val = raw_value.strip()
    if not val:
        raise ValueError("Empty protocol value")
    if val in PROTOCOL_NUMBER_MAP:
        return PROTOCOL_NUMBER_MAP[val]
    if val.isdigit():
        return f"OTHER_{int(val)}"
    if val.endswith(".0") and val[:-2].isdigit():
        int_key = val[:-2]
        return PROTOCOL_NUMBER_MAP.get(int_key, f"OTHER_{int(int_key)}")
    upper = val.upper()
    if upper in {"TCP", "UDP", "ICMP"}:
        return upper
    return upper

def _parse_int(
    raw_value: str,
    field_name: str,
    *,
    required: bool,
    allow_negative: bool = False,
) -> int | None:
    text = raw_value.strip()
    if text.lower() in _MISSING_TEXT_TOKENS:
        if required:
            raise ValueError(f"Missing required integer field '{field_name}'")
        return None
    val = float(text)
    if not math.isfinite(val):
        raise ValueError(f"Non-finite integer field '{field_name}': {text}")
    if not val.is_integer():
        raise ValueError(f"Non-integer value for integer field '{field_name}': {text}")
    int_val = int(val)
    if not allow_negative and int_val < 0:
        raise ValueError(f"Negative value not allowed for '{field_name}': {int_val}")
    return int_val

def _parse_port(raw_value: str, field_name: str) -> int | None:
    text = raw_value.strip()
    lowered = text.lower()
    if lowered in _MISSING_TEXT_TOKENS or text == "-":
        return None

    if _HEX_INT_RE.match(text):
        port_val = int(text, 16)
    else:
        parsed = _parse_int(text, field_name, required=False, allow_negative=True)
        if parsed is None:
            return None
        port_val = parsed

    if port_val < 0 or port_val > 65535:
        raise ValueError(f"Port value out of valid range [0, 65535] for '{field_name}': {port_val}")
    return port_val

def _parse_float(raw_value: str, field_name: str, *, required: bool) -> float | None:
    text = raw_value.strip()
    if text.lower() in _MISSING_TEXT_TOKENS:
        if required:
            raise ValueError(f"Missing required float field '{field_name}'")
        return None
    val = float(text)
    if not math.isfinite(val):
        if required:
            raise ValueError(f"Non-finite float field '{field_name}': {text}")
        return None
    return val

def _parse_timestamp(
    raw_value: str,
    field_name: str,
    *,
    timestamp_formats: tuple[str, ...] = (),
    invalid_timestamp_policy: Literal["skip_row", "set_none", "raise"] = "skip_row",
) -> tuple[float | None, bool]:
    text = raw_value.strip()
    if text.lower() in _MISSING_TEXT_TOKENS:
        return None, False

    try:
        numeric_val = float(text)
        if math.isfinite(numeric_val):
            return numeric_val, False
        return None, False
    except ValueError:
        pass

    for fmt in timestamp_formats:
        try:
            dt = datetime.strptime(text, fmt)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=UTC)
            return float(dt.timestamp()), False
        except ValueError:
            continue

    if invalid_timestamp_policy == "set_none":
        return None, True
    if invalid_timestamp_policy == "raise":
        raise AppException(
            message=f"Invalid timestamp syntax for '{field_name}': '{text}'.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_TIMESTAMP_FORMAT",
        )
    raise _InvalidTimestampValue(f"Invalid timestamp value for '{field_name}': '{text}'")

@dataclass(frozen=True)
class CsvSchemaResolution:

    raw_headers: tuple[str, ...]
    normalized_headers: tuple[str, ...]
    canonical_to_source_idx: dict[str, int]
    label_source_indices: dict[str, int]
    extra_source_indices: dict[str, int]
    missing_optional_fields: tuple[str, ...]
    direction_available: bool
    graph_capable: bool
    graph_capability_reason: str
    resolved_encoding: str = "utf-8-sig"
    has_header: bool = True

@dataclass(frozen=True)
class CsvIngestionStats:

    total_rows_read: int
    valid_rows: int
    malformed_rows_skipped: int
    duplicate_rows_detected: int
    duplicate_rows_removed: int
    chunks_processed: int
    direction_available: bool
    graph_capable: bool
    invalid_timestamps: int = 0

@dataclass(frozen=True)
class CsvChunk:

    canonical_flows: list[dict[str, Any]]
    labels: list[dict[str, Any]]
    extra_features: list[dict[str, Any]]

@dataclass(frozen=True)
class CsvIngestionResult:

    schema: CsvSchemaResolution
    canonical_flows: list[dict[str, Any]]
    labels: list[dict[str, Any]]
    extra_features: list[dict[str, Any]]
    stats: CsvIngestionStats

def resolve_csv_schema(
    raw_headers: list[str],
    column_mapping: dict[str, str] | None = None,
    label_column: str | None = None,
    *,
    allow_duplicate_extra_columns: bool = False,
    binary_label_column: str | None = None,
    resolved_encoding: str = "utf-8-sig",
    has_header: bool = True,
) -> CsvSchemaResolution:
    if not raw_headers or all(not h.strip() for h in raw_headers):
        raise AppException(
            message="CSV file has an empty or missing header row.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="EMPTY_CSV_HEADER",
        )

    normalized_headers = [normalize_column_name(h) for h in raw_headers]
    seen_norm: dict[str, list[tuple[int, str]]] = {}
    for idx, (raw_h, norm_h) in enumerate(zip(raw_headers, normalized_headers, strict=True)):
        seen_norm.setdefault(norm_h, []).append((idx, raw_h))

    label_norm_override = normalize_column_name(label_column) if label_column else None
    binary_norm_override = (
        normalize_column_name(binary_label_column) if binary_label_column else None
    )

    explicit_map: dict[str, str] = {}
    if column_mapping:
        for src_col, target_col in column_mapping.items():
            norm_src = normalize_column_name(src_col)
            if norm_src not in seen_norm:
                raise AppException(
                    message=f"Explicitly mapped source column '{src_col}' not found in CSV header.",
                    status_code=status.HTTP_400_BAD_REQUEST,
                    error_code="INVALID_COLUMN_MAPPING",
                )
            if norm_src in LABEL_COLUMN_ALIASES or (
                label_norm_override and norm_src == label_norm_override
            ):
                raise AppException(
                    message=(
                        f"Label column '{src_col}' cannot be mapped into model input features."
                    ),
                    status_code=status.HTTP_400_BAD_REQUEST,
                    error_code="LABEL_LEAKAGE_PREVENTED",
                )
            if target_col not in CANONICAL_COLUMN_ALIASES:
                raise AppException(
                    message=f"Unknown canonical target column '{target_col}'.",
                    status_code=status.HTTP_400_BAD_REQUEST,
                    error_code="INVALID_COLUMN_MAPPING",
                )
            explicit_map[norm_src] = target_col

    if label_norm_override and label_norm_override not in seen_norm:
        raise AppException(
            message=f"Configured label column '{label_column}' not found in CSV header.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_LABEL_COLUMN",
        )

    ambiguous_duplicates: dict[str, list[str]] = {}
    for norm_h, matches in seen_norm.items():
        if len(matches) <= 1:
            continue
        is_canonical_or_label = (
            norm_h in explicit_map
            or norm_h in _ALIAS_LOOKUP
            or norm_h in LABEL_COLUMN_ALIASES
            or (label_norm_override is not None and norm_h == label_norm_override)
            or (binary_norm_override is not None and norm_h == binary_norm_override)
        )
        if is_canonical_or_label or not allow_duplicate_extra_columns:
            ambiguous_duplicates[norm_h] = [raw for _, raw in matches]

    if ambiguous_duplicates:
        raise AppException(
            message=f"Ambiguous duplicate normalized headers detected: {ambiguous_duplicates}",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="AMBIGUOUS_COLUMN_MAPPING",
            details=ambiguous_duplicates,
        )

    canonical_candidates: dict[str, list[tuple[int, str]]] = {}
    label_source_indices: dict[str, int] = {}
    extra_source_indices: dict[str, int] = {}
    used_extra_keys: set[str] = set()
    norm_seen_counts: dict[str, int] = {}

    for idx, (raw_h, norm_h) in enumerate(zip(raw_headers, normalized_headers, strict=True)):
        if (
            norm_h == label_norm_override
            or norm_h == binary_norm_override
            or norm_h in LABEL_COLUMN_ALIASES
        ):
            label_key = raw_h.strip() if raw_h.strip() in {"flow_id", "source_row_index"} else raw_h
            if label_key in {"flow_id", "source_row_index"}:
                label_key = f"{label_key}_label"
            label_source_indices[label_key] = idx
            continue

        if norm_h in explicit_map:
            target = explicit_map[norm_h]
            canonical_candidates.setdefault(target, []).append((idx, raw_h))
            continue

        auto_target = _ALIAS_LOOKUP.get(norm_h)
        if auto_target is not None:
            canonical_candidates.setdefault(auto_target, []).append((idx, raw_h))
            continue

        occ = norm_seen_counts.get(norm_h, 0)
        norm_seen_counts[norm_h] = occ + 1
        base_extra = raw_h.strip() or f"extra_{idx}"
        if (
            occ == 0
            and raw_h not in {"flow_id", "source_row_index"}
            and raw_h not in used_extra_keys
        ):
            out_extra = raw_h
        else:
            dup_num = max(1, occ)
            candidate_extra = f"{base_extra}_dup{dup_num}"
            while (
                candidate_extra in used_extra_keys
                or candidate_extra in {"flow_id", "source_row_index"}
                or normalize_column_name(candidate_extra) in _ALIAS_LOOKUP
                or normalize_column_name(candidate_extra) in LABEL_COLUMN_ALIASES
            ):
                dup_num += 1
                candidate_extra = f"{base_extra}_dup{dup_num}"
            out_extra = candidate_extra

        used_extra_keys.add(out_extra)
        extra_source_indices[out_extra] = idx

    conflicts = {
        target: [raw for _, raw in matches]
        for target, matches in canonical_candidates.items()
        if len(matches) > 1
    }
    if conflicts:
        raise AppException(
            message=(
                "Ambiguous column mapping: multiple source columns map to the same "
                "canonical field. Provide an explicit column_mapping."
            ),
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="AMBIGUOUS_COLUMN_MAPPING",
            details=conflicts,
        )

    canonical_to_source_idx = {
        target: matches[0][0] for target, matches in canonical_candidates.items()
    }

    missing_required = [
        field for field in REQUIRED_CANONICAL_FIELDS if field not in canonical_to_source_idx
    ]
    if missing_required:
        raise AppException(
            message=f"CSV schema is missing required canonical fields: {missing_required}",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="MISSING_REQUIRED_COLUMNS",
            details={"missing_required_columns": missing_required},
        )

    all_optional = OPTIONAL_STR_FIELDS + OPTIONAL_INT_FIELDS + OPTIONAL_FLOAT_FIELDS
    missing_optional = tuple(
        field for field in all_optional if field not in canonical_to_source_idx
    )

    has_ips = "src_ip" in canonical_to_source_idx and "dst_ip" in canonical_to_source_idx
    graph_reason = (
        "Both src_ip and dst_ip are mapped for host-IP graph construction."
        if has_ips
        else "Missing src_ip and/or dst_ip columns; IP-based host graph construction unavailable."
    )

    return CsvSchemaResolution(
        raw_headers=tuple(raw_headers),
        normalized_headers=tuple(normalized_headers),
        canonical_to_source_idx=canonical_to_source_idx,
        label_source_indices=label_source_indices,
        extra_source_indices=extra_source_indices,
        missing_optional_fields=missing_optional,
        direction_available=has_ips,
        graph_capable=has_ips,
        graph_capability_reason=graph_reason,
        resolved_encoding=resolved_encoding,
        has_header=has_header,
    )

def _canonicalize_row(
    row: list[str],
    row_index: int,
    flow_id: int,
    schema: CsvSchemaResolution,
    *,
    timestamp_formats: tuple[str, ...] = (),
    invalid_timestamp_policy: Literal["skip_row", "set_none", "raise"] = "skip_row",
    duration_scale: float = 1.0,
    iat_scale: float = 1.0,
    target_label_column: str | None = None,
    binary_label_column: str | None = None,
    normalize_whitespace_labels: bool = False,
    empty_benign_attack_cat_to_normal: bool = False,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], bool]:
    idx_map = schema.canonical_to_source_idx

    protocol = _normalize_protocol(row[idx_map["protocol"]])
    raw_duration = _parse_float(
        row[idx_map["flow_duration_sec"]], "flow_duration_sec", required=True
    )
    fwd_packets = _parse_int(row[idx_map["fwd_packets"]], "fwd_packets", required=True)
    bwd_packets = _parse_int(row[idx_map["bwd_packets"]], "bwd_packets", required=True)
    fwd_bytes = _parse_int(row[idx_map["fwd_bytes"]], "fwd_bytes", required=True)
    bwd_bytes = _parse_int(row[idx_map["bwd_bytes"]], "bwd_bytes", required=True)

    assert raw_duration is not None
    assert fwd_packets is not None
    assert bwd_packets is not None
    assert fwd_bytes is not None
    assert bwd_bytes is not None

    record: dict[str, Any] = {
        "flow_id": flow_id,
        "source_row_index": row_index,
        "src_ip": None,
        "dst_ip": None,
        "src_port": None,
        "dst_port": None,
        "protocol": protocol,
        "flow_start_ts": None,
        "flow_end_ts": None,
        "flow_duration_sec": float(raw_duration) * duration_scale,
        "fwd_packets": fwd_packets,
        "bwd_packets": bwd_packets,
        "fwd_bytes": fwd_bytes,
        "bwd_bytes": bwd_bytes,
        "total_packets": fwd_packets + bwd_packets,
        "total_bytes": fwd_bytes + bwd_bytes,
    }

    for field in OPTIONAL_STR_FIELDS:
        if field in idx_map:
            val = row[idx_map[field]].strip()
            record[field] = val if val else None

    for field in OPTIONAL_INT_FIELDS:
        if field in idx_map:
            if field in {"src_port", "dst_port"}:
                record[field] = _parse_port(row[idx_map[field]], field)
            else:
                parsed_int = _parse_int(row[idx_map[field]], field, required=False)
                if parsed_int is not None or field not in {"total_packets", "total_bytes"}:
                    record[field] = parsed_int
        elif field not in {"total_packets", "total_bytes"}:
            record[field] = None

    row_invalid_timestamp = False
    for field in OPTIONAL_FLOAT_FIELDS:
        if field in idx_map:
            if field in {"flow_start_ts", "flow_end_ts"}:
                ts_val, ts_bad = _parse_timestamp(
                    row[idx_map[field]],
                    field,
                    timestamp_formats=timestamp_formats,
                    invalid_timestamp_policy=invalid_timestamp_policy,
                )
                record[field] = ts_val
                row_invalid_timestamp = row_invalid_timestamp or ts_bad
            else:
                f_val = _parse_float(row[idx_map[field]], field, required=False)
                if f_val is not None and field in _IAT_SCALE_FIELDS:
                    f_val = float(f_val) * iat_scale
                record[field] = f_val
        else:
            record[field] = None

    label_record: dict[str, Any] = {"flow_id": flow_id, "source_row_index": row_index}
    for raw_col, col_idx in schema.label_source_indices.items():
        raw_cell = row[col_idx]
        val = " ".join(raw_cell.split()) if normalize_whitespace_labels else raw_cell.strip()
        label_record[raw_col] = val

    if empty_benign_attack_cat_to_normal and binary_label_column:
        target_cat_norm = normalize_column_name(target_label_column or "attack_cat")
        binary_norm = normalize_column_name(binary_label_column)
        matched_cat_key = next(
            (k for k in schema.label_source_indices if normalize_column_name(k) == target_cat_norm),
            None,
        )
        matched_bin_key = next(
            (k for k in schema.label_source_indices if normalize_column_name(k) == binary_norm),
            None,
        )
        if matched_cat_key is not None and matched_bin_key is not None:
            cat_val = str(label_record.get(matched_cat_key, "")).strip()
            bin_val = str(label_record.get(matched_bin_key, "")).strip()
            is_explicit_benign = False
            if bin_val:
                try:
                    bin_num = float(bin_val)
                    if math.isfinite(bin_num) and bin_num == 0.0:
                        is_explicit_benign = True
                except ValueError:
                    is_explicit_benign = False
            if cat_val == "" and is_explicit_benign:
                label_record[matched_cat_key] = "Normal"

    extra_record: dict[str, Any] = {"flow_id": flow_id, "source_row_index": row_index}
    for out_col, col_idx in schema.extra_source_indices.items():
        extra_record[out_col] = row[col_idx]

    return record, label_record, extra_record, row_invalid_timestamp

def _feature_fingerprint(record: dict[str, Any]) -> str:
    hasher = hashlib.sha256()
    for key in sorted(record.keys()):
        if key in {"flow_id", "source_row_index"}:
            continue
        hasher.update(f"{key}={record[key]!r}|".encode())
    return hasher.hexdigest()

def _full_record_fingerprint(
    flow_record: dict[str, Any],
    label_record: dict[str, Any],
    extra_record: dict[str, Any],
) -> str:
    hasher = hashlib.sha256()
    for section_name, section in (
        ("flow", flow_record),
        ("label", label_record),
        ("extra", extra_record),
    ):
        for key in sorted(section.keys()):
            if key in {"flow_id", "source_row_index"}:
                continue
            hasher.update(f"{section_name}.{key}={section[key]!r}|".encode())
    return hasher.hexdigest()

class CsvFlowIngestor:

    def __init__(self, chunk_size: int = 50_000) -> None:
        if chunk_size < 1:
            raise ValueError("chunk_size must be >= 1")
        self.chunk_size = chunk_size

    def iter_chunks(
        self,
        file_path: Path,
        *,
        column_mapping: dict[str, str] | None = None,
        label_column: str | None = None,
        deduplicate: bool = False,
        profile: DatasetIngestionProfile | None = None,
        encoding: str | None = None,
        fallback_encodings: tuple[str, ...] | None = None,
        has_header: bool | None = None,
        explicit_headers: tuple[str, ...] | list[str] | None = None,
        allow_duplicate_extra_columns: bool | None = None,
        timestamp_formats: tuple[str, ...] | None = None,
        invalid_timestamp_policy: Literal["skip_row", "set_none", "raise"] | None = None,
        duration_scale: float | None = None,
        iat_scale: float | None = None,
        binary_label_column: str | None = None,
        normalize_whitespace_labels: bool | None = None,
        empty_benign_attack_cat_to_normal: bool | None = None,
        track_duplicates: bool = True,
    ) -> tuple[CsvSchemaResolution, Iterator[CsvChunk], dict[str, int]]:
        if profile is not None and profile.source_format != "csv":
            raise AppException(
                message=f"Dataset profile '{profile.profile_name}' is not a CSV profile.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="INVALID_DATASET_PROFILE",
            )

        eff_encoding = (
            encoding
            if encoding is not None
            else (profile.encoding if profile is not None else "utf-8-sig")
        )
        eff_fallbacks = (
            fallback_encodings
            if fallback_encodings is not None
            else (profile.fallback_encodings if profile is not None else ())
        )
        eff_has_header = (
            has_header
            if has_header is not None
            else (profile.has_header if profile is not None else True)
        )
        eff_explicit_headers = (
            list(explicit_headers)
            if explicit_headers is not None
            else (
                list(profile.explicit_headers)
                if profile is not None and profile.explicit_headers is not None
                else None
            )
        )
        eff_allow_dup_extra = (
            allow_duplicate_extra_columns
            if allow_duplicate_extra_columns is not None
            else (profile.allow_duplicate_extra_columns if profile is not None else False)
        )
        eff_ts_formats = (
            timestamp_formats
            if timestamp_formats is not None
            else (profile.timestamp_formats if profile is not None else ())
        )
        eff_ts_policy = (
            invalid_timestamp_policy
            if invalid_timestamp_policy is not None
            else (profile.invalid_timestamp_policy if profile is not None else "skip_row")
        )
        eff_dur_scale = (
            duration_scale
            if duration_scale is not None
            else (profile.duration_scale if profile is not None else 1.0)
        )
        eff_iat_scale = (
            iat_scale
            if iat_scale is not None
            else (profile.iat_scale if profile is not None else 1.0)
        )
        if not math.isfinite(eff_dur_scale) or eff_dur_scale <= 0.0:
            raise AppException(
                message=f"duration_scale must be finite and positive, got {eff_dur_scale}.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="INVALID_UNIT_SCALE",
            )
        if not math.isfinite(eff_iat_scale) or eff_iat_scale <= 0.0:
            raise AppException(
                message=f"iat_scale must be finite and positive, got {eff_iat_scale}.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="INVALID_UNIT_SCALE",
            )

        eff_label_col = (
            label_column
            if label_column is not None
            else (profile.label_column if profile is not None else None)
        )
        eff_binary_label_col = (
            binary_label_column
            if binary_label_column is not None
            else (profile.binary_label_column if profile is not None else None)
        )
        eff_norm_ws_labels = (
            normalize_whitespace_labels
            if normalize_whitespace_labels is not None
            else (profile.normalize_whitespace_labels if profile is not None else False)
        )
        eff_empty_benign_normal = (
            empty_benign_attack_cat_to_normal
            if empty_benign_attack_cat_to_normal is not None
            else (profile.empty_benign_attack_cat_to_normal if profile is not None else False)
        )
        merged_col_mapping: dict[str, str] | None = None
        if profile is not None and profile.column_mapping:
            merged_col_mapping = {**profile.column_mapping, **(column_mapping or {})}
        else:
            merged_col_mapping = column_mapping

        resolved_encoding = resolve_csv_encoding(
            file_path,
            encoding=eff_encoding,
            fallback_encodings=eff_fallbacks,
            error_code="CSV_ENCODING_ERROR",
        )

        try:
            with file_path.open("r", encoding=resolved_encoding, newline="") as probe_fh:
                probe_reader = csv.reader(probe_fh, strict=True)
                first_non_empty: list[str] | None = None
                for row in probe_reader:
                    if row and any(cell.strip() for cell in row):
                        first_non_empty = row
                        break
        except UnicodeDecodeError as exc:
            raise AppException(
                message=f"CSV encoding error: file is not valid {resolved_encoding}.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="CSV_ENCODING_ERROR",
            ) from exc
        except csv.Error as exc:
            raise AppException(
                message=f"Malformed CSV header syntax: {exc}",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="MALFORMED_CSV_SYNTAX",
            ) from exc

        if first_non_empty is None:
            raise AppException(
                message="CSV file is empty.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="EMPTY_CSV_DATASET",
            )

        if eff_has_header:
            raw_headers = first_non_empty
        else:
            if not eff_explicit_headers:
                raise AppException(
                    message="explicit_headers must be supplied when has_header=False.",
                    status_code=status.HTTP_400_BAD_REQUEST,
                    error_code="EMPTY_CSV_HEADER",
                )
            if len(first_non_empty) != len(eff_explicit_headers):
                raise AppException(
                    message=(
                        f"Headerless CSV row width ({len(first_non_empty)}) does not match "
                        f"supplied schema width ({len(eff_explicit_headers)})."
                    ),
                    status_code=status.HTTP_400_BAD_REQUEST,
                    error_code="HEADERLESS_SCHEMA_WIDTH_MISMATCH",
                )
            raw_headers = eff_explicit_headers

        schema = resolve_csv_schema(
            raw_headers=raw_headers,
            column_mapping=merged_col_mapping,
            label_column=eff_label_col,
            allow_duplicate_extra_columns=eff_allow_dup_extra,
            binary_label_column=eff_binary_label_col,
            resolved_encoding=resolved_encoding,
            has_header=eff_has_header,
        )

        counters = {
            "total_rows_read": 0,
            "valid_rows": 0,
            "malformed_rows_skipped": 0,
            "duplicate_rows_detected": 0,
            "duplicate_rows_removed": 0,
            "chunks_processed": 0,
            "invalid_timestamps": 0,
        }

        def _chunk_generator() -> Iterator[CsvChunk]:
            keep_hashes = track_duplicates or deduplicate
            seen_feature_hashes: set[str] = set()
            seen_full_hashes: set[str] = set()
            next_flow_id = 1
            expected_len = len(schema.raw_headers)

            try:
                with file_path.open("r", encoding=resolved_encoding, newline="") as fh:
                    reader = csv.reader(fh, strict=True)
                    header_consumed = not eff_has_header

                    flows_buf: list[dict[str, Any]] = []
                    labels_buf: list[dict[str, Any]] = []
                    extras_buf: list[dict[str, Any]] = []
                    data_row_idx = 0

                    for row in reader:
                        if not row or all(not cell.strip() for cell in row):
                            continue
                        if not header_consumed:
                            header_consumed = True
                            continue

                        data_row_idx += 1
                        if data_row_idx == 1 and row[0].startswith("\ufeff"):
                            row = [row[0].lstrip("\ufeff"), *row[1:]]

                        counters["total_rows_read"] += 1

                        if len(row) != expected_len:
                            counters["malformed_rows_skipped"] += 1
                            logger.debug(
                                "Skipping malformed CSV row %s: expected %s cols, got %s",
                                data_row_idx,
                                expected_len,
                                len(row),
                            )
                            continue

                        try:
                            flow_rec, label_rec, extra_rec, row_bad_ts = _canonicalize_row(
                                row=row,
                                row_index=data_row_idx,
                                flow_id=next_flow_id,
                                schema=schema,
                                timestamp_formats=eff_ts_formats,
                                invalid_timestamp_policy=eff_ts_policy,
                                duration_scale=eff_dur_scale,
                                iat_scale=eff_iat_scale,
                                target_label_column=eff_label_col,
                                binary_label_column=eff_binary_label_col,
                                normalize_whitespace_labels=eff_norm_ws_labels,
                                empty_benign_attack_cat_to_normal=eff_empty_benign_normal,
                            )
                        except _InvalidTimestampValue as exc:
                            counters["invalid_timestamps"] += 1
                            counters["malformed_rows_skipped"] += 1
                            logger.debug(
                                "Skipping CSV row %s due to invalid timestamp: %s",
                                data_row_idx,
                                exc,
                            )
                            continue
                        except (ValueError, TypeError) as exc:
                            counters["malformed_rows_skipped"] += 1
                            logger.debug("Skipping invalid CSV row %s: %s", data_row_idx, exc)
                            continue

                        if row_bad_ts:
                            counters["invalid_timestamps"] += 1

                        if keep_hashes:
                            fp = _feature_fingerprint(flow_rec)
                            if fp in seen_feature_hashes:
                                counters["duplicate_rows_detected"] += 1
                                if deduplicate:
                                    full_fp = _full_record_fingerprint(
                                        flow_rec, label_rec, extra_rec
                                    )
                                    if full_fp in seen_full_hashes:
                                        counters["duplicate_rows_removed"] += 1
                                        continue
                                    seen_full_hashes.add(full_fp)
                            else:
                                seen_feature_hashes.add(fp)
                                if deduplicate:
                                    seen_full_hashes.add(
                                        _full_record_fingerprint(flow_rec, label_rec, extra_rec)
                                    )

                        next_flow_id += 1
                        counters["valid_rows"] += 1
                        flows_buf.append(flow_rec)
                        labels_buf.append(label_rec)
                        extras_buf.append(extra_rec)

                        if len(flows_buf) >= self.chunk_size:
                            counters["chunks_processed"] += 1
                            yield CsvChunk(
                                canonical_flows=flows_buf,
                                labels=labels_buf,
                                extra_features=extras_buf,
                            )
                            flows_buf, labels_buf, extras_buf = [], [], []

                    if flows_buf:
                        counters["chunks_processed"] += 1
                        yield CsvChunk(
                            canonical_flows=flows_buf,
                            labels=labels_buf,
                            extra_features=extras_buf,
                        )
            except UnicodeDecodeError as exc:
                raise AppException(
                    message=f"CSV encoding error while streaming rows under '{resolved_encoding}'.",
                    status_code=status.HTTP_400_BAD_REQUEST,
                    error_code="CSV_ENCODING_ERROR",
                ) from exc
            except csv.Error as exc:
                raise AppException(
                    message=f"Malformed CSV syntax while streaming rows: {exc}",
                    status_code=status.HTTP_400_BAD_REQUEST,
                    error_code="MALFORMED_CSV_SYNTAX",
                ) from exc

        return schema, _chunk_generator(), counters

    def ingest_csv(
        self,
        file_path: Path,
        *,
        column_mapping: dict[str, str] | None = None,
        label_column: str | None = None,
        deduplicate: bool = False,
        profile: DatasetIngestionProfile | None = None,
        encoding: str | None = None,
        fallback_encodings: tuple[str, ...] | None = None,
        has_header: bool | None = None,
        explicit_headers: tuple[str, ...] | list[str] | None = None,
        allow_duplicate_extra_columns: bool | None = None,
        timestamp_formats: tuple[str, ...] | None = None,
        invalid_timestamp_policy: Literal["skip_row", "set_none", "raise"] | None = None,
        duration_scale: float | None = None,
        iat_scale: float | None = None,
        binary_label_column: str | None = None,
        normalize_whitespace_labels: bool | None = None,
        empty_benign_attack_cat_to_normal: bool | None = None,
        track_duplicates: bool = True,
    ) -> CsvIngestionResult:
        schema, chunk_iter, counters = self.iter_chunks(
            file_path,
            column_mapping=column_mapping,
            label_column=label_column,
            deduplicate=deduplicate,
            profile=profile,
            encoding=encoding,
            fallback_encodings=fallback_encodings,
            has_header=has_header,
            explicit_headers=explicit_headers,
            allow_duplicate_extra_columns=allow_duplicate_extra_columns,
            timestamp_formats=timestamp_formats,
            invalid_timestamp_policy=invalid_timestamp_policy,
            duration_scale=duration_scale,
            iat_scale=iat_scale,
            binary_label_column=binary_label_column,
            normalize_whitespace_labels=normalize_whitespace_labels,
            empty_benign_attack_cat_to_normal=empty_benign_attack_cat_to_normal,
            track_duplicates=track_duplicates,
        )

        all_flows: list[dict[str, Any]] = []
        all_labels: list[dict[str, Any]] = []
        all_extras: list[dict[str, Any]] = []

        for chunk in chunk_iter:
            all_flows.extend(chunk.canonical_flows)
            all_labels.extend(chunk.labels)
            all_extras.extend(chunk.extra_features)

        if counters["total_rows_read"] == 0 or counters["valid_rows"] == 0:
            raise AppException(
                message="CSV file contains no valid flow records.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="EMPTY_CSV_DATASET",
            )

        stats = CsvIngestionStats(
            total_rows_read=counters["total_rows_read"],
            valid_rows=counters["valid_rows"],
            malformed_rows_skipped=counters["malformed_rows_skipped"],
            duplicate_rows_detected=counters["duplicate_rows_detected"],
            duplicate_rows_removed=counters["duplicate_rows_removed"],
            chunks_processed=counters["chunks_processed"],
            direction_available=schema.direction_available,
            graph_capable=schema.graph_capable,
            invalid_timestamps=counters["invalid_timestamps"],
        )

        return CsvIngestionResult(
            schema=schema,
            canonical_flows=all_flows,
            labels=all_labels,
            extra_features=all_extras,
            stats=stats,
        )
