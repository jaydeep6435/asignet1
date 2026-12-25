
from dataclasses import fields
from pathlib import Path

import pytest

from app.core.exceptions import AppException
from app.ml.dataset_profiles import (
    CIC_IDS2017_TRAFFIC_LABELLING_PROFILE,
    UNSW_NB15_RAW_HEADERS,
    UNSW_NB15_RAW_PROFILE,
)
from app.services.csv_ingestor import CsvFlowIngestor, normalize_column_name
from app.services.flow_extractor import FlowRecord


def _write_csv(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path

def test_supported_column_aliases_and_protocol_normalization(tmp_path: Path) -> None:
    csv_path = _write_csv(
        tmp_path / "aliases.csv",
        (
            "Src IP,Dst IP,Source Port,Destination Port,Proto,Dur,"
            "Spkts,Dpkts,Sbytes,Dbytes,SYN Flag Cnt,Label\n"
            "192.168.1.10,10.0.0.5,51000,443,6,1.25,10,8,1200,900,1,BENIGN\n"
        ),
    )

    result = CsvFlowIngestor().ingest_csv(csv_path)
    assert result.stats.valid_rows == 1
    flow = result.canonical_flows[0]
    assert flow["src_ip"] == "192.168.1.10"
    assert flow["dst_ip"] == "10.0.0.5"
    assert flow["src_port"] == 51000
    assert flow["dst_port"] == 443
    assert flow["protocol"] == "TCP"
    assert flow["flow_duration_sec"] == pytest.approx(1.25)
    assert flow["fwd_packets"] == 10
    assert flow["bwd_packets"] == 8
    assert flow["fwd_bytes"] == 1200
    assert flow["bwd_bytes"] == 900
    assert flow["total_packets"] == 18
    assert flow["total_bytes"] == 2100
    assert flow["syn_count"] == 1

def test_column_name_normalization() -> None:
    assert normalize_column_name(" Destination Port ") == "destination_port"
    assert normalize_column_name("Fwd-Packet/Length.Mean") == "fwd_packet_length_mean"
    assert normalize_column_name("  TOT_FWD__PKTS  ") == "tot_fwd_pkts"

def test_ambiguous_alias_rejection(tmp_path: Path) -> None:
    csv_path = _write_csv(
        tmp_path / "ambiguous.csv",
        (
            "Src IP,source_ip,Dst IP,protocol,flow_duration,fwd_packets,bwd_packets,"
            "fwd_bytes,bwd_bytes\n"
            "1.1.1.1,2.2.2.2,3.3.3.3,TCP,1.0,1,1,60,60\n"
        ),
    )

    with pytest.raises(AppException) as exc_info:
        CsvFlowIngestor().ingest_csv(csv_path)
    assert exc_info.value.error_code == "AMBIGUOUS_COLUMN_MAPPING"
    assert exc_info.value.status_code == 400

def test_missing_required_columns_rejected(tmp_path: Path) -> None:
    csv_path = _write_csv(
        tmp_path / "missing_req.csv",
        "src_ip,dst_ip,protocol\n10.0.0.1,10.0.0.2,TCP\n",
    )

    with pytest.raises(AppException) as exc_info:
        CsvFlowIngestor().ingest_csv(csv_path)
    assert exc_info.value.error_code == "MISSING_REQUIRED_COLUMNS"

def test_missing_optional_columns_remain_none(tmp_path: Path) -> None:
    csv_path = _write_csv(
        tmp_path / "minimal.csv",
        "protocol,duration,fwd_packets,bwd_packets,fwd_bytes,bwd_bytes\nUDP,0.5,2,1,120,60\n",
    )

    result = CsvFlowIngestor().ingest_csv(csv_path)
    flow = result.canonical_flows[0]
    assert "iat_mean" in result.schema.missing_optional_fields
    assert "syn_count" in result.schema.missing_optional_fields
    assert flow["iat_mean"] is None
    assert flow["syn_count"] is None
    assert flow["pkt_len_std"] is None

def test_extra_source_specific_feature_preservation(tmp_path: Path) -> None:
    csv_path = _write_csv(
        tmp_path / "extra.csv",
        (
            "protocol,duration,fwd_packets,bwd_packets,fwd_bytes,bwd_bytes,ct_srv_src,custom_tag\n"
            "TCP,2.0,3,2,300,200,7,edge_sensor_a\n"
        ),
    )

    result = CsvFlowIngestor().ingest_csv(csv_path)
    flow = result.canonical_flows[0]
    extra = result.extra_features[0]
    assert "ct_srv_src" not in flow
    assert "custom_tag" not in flow
    assert extra["flow_id"] == flow["flow_id"]
    assert extra["ct_srv_src"] == "7"
    assert extra["custom_tag"] == "edge_sensor_a"

def test_label_isolation_and_leakage_prevention(tmp_path: Path) -> None:
    csv_path = _write_csv(
        tmp_path / "labeled.csv",
        (
            "protocol,duration,fwd_packets,bwd_packets,fwd_bytes,bwd_bytes,attack_cat,Label\n"
            "TCP,1.0,5,3,500,300,Exploits,1\n"
        ),
    )

    result = CsvFlowIngestor().ingest_csv(csv_path)
    flow = result.canonical_flows[0]
    extra = result.extra_features[0]
    label_rec = result.labels[0]

    assert "Label" not in flow and "attack_cat" not in flow
    assert "Label" not in extra and "attack_cat" not in extra
    assert label_rec["Label"] == "1"
    assert label_rec["attack_cat"] == "Exploits"

    with pytest.raises(AppException) as exc_info:
        CsvFlowIngestor().ingest_csv(
            csv_path,
            column_mapping={"Label": "syn_count"},
        )
    assert exc_info.value.error_code == "LABEL_LEAKAGE_PREVENTED"

def test_duplicate_rows_preserved_when_deduplicate_false(tmp_path: Path) -> None:
    csv_path = _write_csv(
        tmp_path / "dups.csv",
        (
            "protocol,duration,fwd_packets,bwd_packets,fwd_bytes,bwd_bytes,Label\n"
            "UDP,0.1,1,1,64,64,BENIGN\n"
            "UDP,0.1,1,1,64,64,BENIGN\n"
        ),
    )

    result = CsvFlowIngestor().ingest_csv(csv_path)
    assert result.stats.valid_rows == 2
    assert result.stats.duplicate_rows_detected == 1
    assert result.stats.duplicate_rows_removed == 0
    assert len(result.canonical_flows) == 2

def test_explicit_deduplication_removes_duplicates_and_aligns_outputs(tmp_path: Path) -> None:
    csv_path = _write_csv(
        tmp_path / "dedup_opt_in.csv",
        (
            "protocol,duration,fwd_packets,bwd_packets,fwd_bytes,bwd_bytes,extra_col,Label\n"
            "UDP,0.1,1,1,64,64,a,BENIGN\n"
            "UDP,0.1,1,1,64,64,a,BENIGN\n"
            "TCP,0.5,2,2,120,120,c,ATTACK\n"
        ),
    )

    result = CsvFlowIngestor().ingest_csv(csv_path, deduplicate=True)
    assert result.stats.total_rows_read == 3
    assert result.stats.duplicate_rows_detected == 1
    assert result.stats.duplicate_rows_removed == 1
    assert result.stats.valid_rows == 2
    assert len(result.canonical_flows) == 2
    assert [lbl["Label"] for lbl in result.labels] == ["BENIGN", "ATTACK"]
    assert [ext["extra_col"] for ext in result.extra_features] == ["a", "c"]

def test_deduplicate_preserves_conflicting_labels(tmp_path: Path) -> None:
    csv_path = _write_csv(
        tmp_path / "dedup_conflict_label.csv",
        (
            "protocol,duration,fwd_packets,bwd_packets,fwd_bytes,bwd_bytes,Label\n"
            "UDP,0.1,1,1,64,64,BENIGN\n"
            "UDP,0.1,1,1,64,64,ATTACK\n"
        ),
    )

    result = CsvFlowIngestor().ingest_csv(csv_path, deduplicate=True)
    assert result.stats.duplicate_rows_detected == 1
    assert result.stats.duplicate_rows_removed == 0
    assert result.stats.valid_rows == 2
    assert [lbl["Label"] for lbl in result.labels] == ["BENIGN", "ATTACK"]

def test_deduplicate_preserves_different_extra_features(tmp_path: Path) -> None:
    csv_path = _write_csv(
        tmp_path / "dedup_diff_extra.csv",
        (
            "protocol,duration,fwd_packets,bwd_packets,fwd_bytes,bwd_bytes,sensor,Label\n"
            "UDP,0.1,1,1,64,64,sensor_a,BENIGN\n"
            "UDP,0.1,1,1,64,64,sensor_b,BENIGN\n"
        ),
    )

    result = CsvFlowIngestor().ingest_csv(csv_path, deduplicate=True)
    assert result.stats.duplicate_rows_detected == 1
    assert result.stats.duplicate_rows_removed == 0
    assert result.stats.valid_rows == 2
    assert [ext["sensor"] for ext in result.extra_features] == ["sensor_a", "sensor_b"]

def test_direction_preservation_vs_unavailable_direction(tmp_path: Path) -> None:
    with_ips = _write_csv(
        tmp_path / "with_ips.csv",
        "src_ip,dst_ip,protocol,duration,fwd_packets,bwd_packets,fwd_bytes,bwd_bytes\n"
        "10.0.0.2,10.0.0.1,TCP,1.0,2,1,100,50\n",
    )
    res_with = CsvFlowIngestor().ingest_csv(with_ips)
    assert res_with.stats.direction_available is True
    assert res_with.stats.graph_capable is True
    assert res_with.canonical_flows[0]["src_ip"] == "10.0.0.2"
    assert res_with.canonical_flows[0]["dst_ip"] == "10.0.0.1"

    no_ips = _write_csv(
        tmp_path / "no_ips.csv",
        "protocol,duration,fwd_packets,bwd_packets,fwd_bytes,bwd_bytes\n"
        "TCP,1.0,2,1,100,50\n",
    )
    res_without = CsvFlowIngestor().ingest_csv(no_ips)
    assert res_without.stats.direction_available is False
    assert res_without.stats.graph_capable is False
    assert res_without.canonical_flows[0]["src_ip"] is None
    assert res_without.canonical_flows[0]["dst_ip"] is None

def test_malformed_rows_counted_and_skipped_cleanly(tmp_path: Path) -> None:
    csv_path = _write_csv(
        tmp_path / "malformed.csv",
        (
            "protocol,duration,fwd_packets,bwd_packets,fwd_bytes,bwd_bytes\n"
            "TCP,1.0,2,1,100,50\n"
            "TCP,1.0,2\n"
            "TCP,inf,2,1,100,50\n"
            "UDP,bad_float,2,1,100,50\n"
            "UDP,2.0,4,2,200,100\n"
        ),
    )

    result = CsvFlowIngestor().ingest_csv(csv_path)
    assert result.stats.total_rows_read == 5
    assert result.stats.valid_rows == 2
    assert result.stats.malformed_rows_skipped == 3

def test_empty_csv_files_rejected(tmp_path: Path) -> None:
    empty_file = _write_csv(tmp_path / "empty.csv", "")
    with pytest.raises(AppException) as exc1:
        CsvFlowIngestor().ingest_csv(empty_file)
    assert exc1.value.error_code == "EMPTY_CSV_DATASET"

    header_only = _write_csv(
        tmp_path / "header_only.csv",
        "protocol,duration,fwd_packets,bwd_packets,fwd_bytes,bwd_bytes\n",
    )
    with pytest.raises(AppException) as exc2:
        CsvFlowIngestor().ingest_csv(header_only)
    assert exc2.value.error_code == "EMPTY_CSV_DATASET"

def test_encoding_error_raises_structured_error(tmp_path: Path) -> None:
    bad_utf8 = tmp_path / "bad_encoding.csv"
    bad_utf8.write_bytes(b"protocol,duration\n\xff\xfe\xfd,1.0\n")

    with pytest.raises(AppException) as exc_info:
        CsvFlowIngestor().ingest_csv(bad_utf8)
    assert exc_info.value.error_code == "CSV_ENCODING_ERROR"

def test_chunked_reading_and_row_count_accuracy(tmp_path: Path) -> None:
    rows = ["protocol,duration,fwd_packets,bwd_packets,fwd_bytes,bwd_bytes"]
    for i in range(1, 6):
        rows.append(f"TCP,{i}.0,{i},1,{i * 100},50")
    csv_path = _write_csv(tmp_path / "chunked.csv", "\n".join(rows) + "\n")

    result = CsvFlowIngestor(chunk_size=2).ingest_csv(csv_path)
    assert result.stats.chunks_processed == 3
    assert result.stats.total_rows_read == 5
    assert result.stats.valid_rows == 5
    assert [r["source_row_index"] for r in result.canonical_flows] == [1, 2, 3, 4, 5]

def test_canonical_output_schema_matches_pcap_flow_record(tmp_path: Path) -> None:
    csv_path = _write_csv(
        tmp_path / "schema_check.csv",
        "protocol,duration,fwd_packets,bwd_packets,fwd_bytes,bwd_bytes\nTCP,1.0,1,1,60,60\n",
    )

    result = CsvFlowIngestor().ingest_csv(csv_path)
    flow_record_fields = {f.name for f in fields(FlowRecord)}
    csv_keys = set(result.canonical_flows[0].keys())
    assert flow_record_fields.issubset(csv_keys)
    assert "source_row_index" in csv_keys

def test_malformed_csv_header_syntax_and_cleanup(tmp_path: Path) -> None:
    bad_header = _write_csv(
        tmp_path / "bad_header.csv",
        'protocol,"bad"quote,duration,fwd_packets,bwd_packets,fwd_bytes,bwd_bytes\n'
        "TCP,x,1.0,1,1,60,60\n",
    )

    with pytest.raises(AppException) as exc_info:
        CsvFlowIngestor().ingest_csv(bad_header)
    assert exc_info.value.status_code == 400
    assert exc_info.value.error_code == "MALFORMED_CSV_SYNTAX"

    bad_header.unlink()
    assert not bad_header.exists()

def test_malformed_csv_row_syntax_during_streaming_and_cleanup(tmp_path: Path) -> None:
    bad_row = _write_csv(
        tmp_path / "bad_row.csv",
        "protocol,duration,fwd_packets,bwd_packets,fwd_bytes,bwd_bytes,extra\n"
        'TCP,1.0,1,1,60,60,"ok"\n'
        'TCP,1.0,1,1,60,60,"bad"quote\n',
    )

    with pytest.raises(AppException) as exc_info:
        CsvFlowIngestor(chunk_size=1).ingest_csv(bad_row)
    assert exc_info.value.status_code == 400
    assert exc_info.value.error_code == "MALFORMED_CSV_SYNTAX"

    bad_row.unlink()
    assert not bad_row.exists()

def test_integer_parsing_accepts_exact_and_rejects_fractional_or_negative(tmp_path: Path) -> None:
    csv_path = _write_csv(
        tmp_path / "int_validation.csv",
        (
            "protocol,duration,fwd_packets,bwd_packets,fwd_bytes,bwd_bytes\n"
            "TCP,1.0,10,0,10.0,0\n"
            "TCP,1.0,10.7,1,100,50\n"
            "TCP,1.0,-1,1,100,50\n"
            "TCP,1.0,nan,1,100,50\n"
            "TCP,1.0,inf,1,100,50\n"
        ),
    )

    result = CsvFlowIngestor().ingest_csv(csv_path)
    assert result.stats.total_rows_read == 5
    assert result.stats.valid_rows == 1
    assert result.stats.malformed_rows_skipped == 4
    flow = result.canonical_flows[0]
    assert flow["fwd_packets"] == 10
    assert flow["bwd_packets"] == 0
    assert flow["fwd_bytes"] == 10
    assert flow["bwd_bytes"] == 0

def test_cic_ids2017_profile_cp1252_duplicate_extras_timestamps_and_units(tmp_path: Path) -> None:
    header = (
        " Source IP , Destination IP , Source Port , Destination Port , Protocol ,"
        " Timestamp , Flow Duration , Total Fwd Packets , Total Backward Packets ,"
        " Total Length of Fwd Packets , Total Length of Bwd Packets ,"
        " Flow IAT Mean , Fwd Header Length , Fwd Header Length , Label \n"
    )
    row0 = (
        "192.168.10.5,172.16.0.1,54321,80,6,"
        "03/07/2017 08:55:58,1500000,4,2,640,320,"
        "Infinity,80,80,Web Attack  \u2013  Brute Force \n"
    )
    row1 = (
        "192.168.10.6,172.16.0.1,54322,443,6,"
        "7/5/2017 11:22,250000,2,2,200,200,"
        "-Infinity,40,40,BENIGN\n"
    )
    row2 = (
        "192.168.10.7,172.16.0.1,54323,53,17,"
        "not-a-timestamp,100000,1,1,60,60,"
        "NaN,20,20,PortScan\n"
    )
    csv_path = tmp_path / "cic_sample.csv"
    raw_bytes = (header + row0 + row1 + row2).encode("cp1252")
    assert b"\x96" in raw_bytes
    csv_path.write_bytes(raw_bytes)

    result = CsvFlowIngestor().ingest_csv(csv_path, profile=CIC_IDS2017_TRAFFIC_LABELLING_PROFILE)
    assert result.stats.total_rows_read == 3
    assert result.stats.valid_rows == 2
    assert result.stats.malformed_rows_skipped == 1

    flow0, flow1 = result.canonical_flows
    assert flow0["protocol"] == "TCP"
    assert flow0["flow_duration_sec"] == pytest.approx(1.5)
    assert flow0["iat_mean"] is None
    assert flow0["flow_start_ts"] is not None and flow0["flow_start_ts"] > 1.4e9
    assert flow1["flow_duration_sec"] == pytest.approx(0.25)
    assert flow1["iat_mean"] is None
    assert flow1["flow_start_ts"] is not None

    extra_keys0 = list(result.extra_features[0].keys())
    assert " Fwd Header Length " in extra_keys0
    assert "Fwd Header Length_dup1" in extra_keys0

    assert result.labels[0][" Label "] == "Web Attack \u2013 Brute Force"
    assert result.labels[1][" Label "] == "BENIGN"

def test_cic_profile_still_rejects_required_non_finite_and_canonical_duplicate(tmp_path: Path) -> None:
    bad_req = tmp_path / "bad_req.csv"
    bad_req.write_text(
        "Source IP,Destination IP,Protocol,Flow Duration,Total Fwd Packets,"
        "Total Backward Packets,Total Length of Fwd Packets,Total Length of Bwd Packets,Label\n"
        "10.0.0.1,10.0.0.2,TCP,Infinity,1,1,50,50,BENIGN\n",
        encoding="utf-8",
    )
    with pytest.raises(AppException) as exc_req:
        CsvFlowIngestor().ingest_csv(bad_req, profile=CIC_IDS2017_TRAFFIC_LABELLING_PROFILE)
    assert exc_req.value.error_code == "EMPTY_CSV_DATASET"

    mixed_req = tmp_path / "mixed_req.csv"
    mixed_req.write_text(
        "Source IP,Destination IP,Protocol,Flow Duration,Total Fwd Packets,"
        "Total Backward Packets,Total Length of Fwd Packets,Total Length of Bwd Packets,Label\n"
        "10.0.0.1,10.0.0.2,TCP,Infinity,1,1,50,50,BENIGN\n"
        "10.0.0.3,10.0.0.4,TCP,500000,1,1,50,50,BENIGN\n",
        encoding="utf-8",
    )
    mixed_res = CsvFlowIngestor().ingest_csv(
        mixed_req, profile=CIC_IDS2017_TRAFFIC_LABELLING_PROFILE
    )
    assert mixed_res.stats.valid_rows == 1
    assert mixed_res.stats.malformed_rows_skipped == 1
    assert mixed_res.canonical_flows[0]["src_ip"] == "10.0.0.3"

    dup_canon = tmp_path / "dup_canon.csv"
    dup_canon.write_text(
        "Source IP,Source IP,Destination IP,Protocol,Flow Duration,Total Fwd Packets,"
        "Total Backward Packets,Total Length of Fwd Packets,Total Length of Bwd Packets,Label\n"
        "10.0.0.1,10.0.0.1,10.0.0.2,TCP,1000,1,1,50,50,BENIGN\n",
        encoding="utf-8",
    )
    with pytest.raises(AppException) as exc_dup:
        CsvFlowIngestor().ingest_csv(dup_canon, profile=CIC_IDS2017_TRAFFIC_LABELLING_PROFILE)
    assert exc_dup.value.error_code == "AMBIGUOUS_COLUMN_MAPPING"

def _make_unsw_row(
    *,
    srcip: str = "175.45.176.0",
    sport: str = "13284",
    dstip: str = "149.171.126.18",
    dsport: str = "80",
    proto: str = "tcp",
    dur: str = "0.5",
    sbytes: str = "500",
    dbytes: str = "250",
    spkts: str = "4",
    dpkts: str = "2",
    stime: str = "1424220000",
    ltime: str = "1424220001",
    attack_cat: str = "",
    label: str = "0",
) -> str:
    row_map = {col: "0" for col in UNSW_NB15_RAW_HEADERS}
    row_map.update(
        {
            "srcip": srcip,
            "sport": sport,
            "dstip": dstip,
            "dsport": dsport,
            "proto": proto,
            "state": "FIN",
            "dur": dur,
            "sbytes": sbytes,
            "dbytes": dbytes,
            "service": "http",
            "Spkts": spkts,
            "Dpkts": dpkts,
            "Stime": stime,
            "Ltime": ltime,
            "Sintpkt": "0.01",
            "attack_cat": attack_cat,
            "Label": label,
        }
    )
    return ",".join(row_map[col] for col in UNSW_NB15_RAW_HEADERS)

def test_unsw_nb15_headerless_profile_ports_labels_and_width_validation(tmp_path: Path) -> None:
    csv_path = tmp_path / "UNSW-NB15_sample.csv"
    lines = [
        _make_unsw_row(sport="-", dsport="0x000b", attack_cat="", label="0"),
        _make_unsw_row(sport="40001", dsport="443", attack_cat=" Reconnaissance ", label="1"),
        _make_unsw_row(sport="40002", dsport="443", attack_cat="Backdoor", label="1"),
        _make_unsw_row(sport="40003", dsport="443", attack_cat="Backdoors", label="1"),
        _make_unsw_row(sport="40004", dsport="80", attack_cat="", label=""),
        _make_unsw_row(sport="40005", dsport="80", attack_cat="", label="1"),
    ]
    csv_path.write_bytes(("\ufeff" + "\n".join(lines) + "\n").encode("utf-8"))

    result = CsvFlowIngestor().ingest_csv(csv_path, profile=UNSW_NB15_RAW_PROFILE)
    assert result.stats.valid_rows == 6
    assert result.canonical_flows[0]["src_ip"] == "175.45.176.0"
    assert result.canonical_flows[0]["src_port"] is None
    assert result.canonical_flows[0]["dst_port"] == 11
    assert result.canonical_flows[0]["flow_duration_sec"] == pytest.approx(0.5)

    assert result.labels[0]["attack_cat"] == "Normal"
    assert result.labels[1]["attack_cat"] == "Reconnaissance"
    assert result.labels[2]["attack_cat"] == "Backdoor"
    assert result.labels[3]["attack_cat"] == "Backdoors"
    assert result.labels[4]["attack_cat"] == ""
    assert result.labels[5]["attack_cat"] == ""

    bad_width = tmp_path / "UNSW_bad_width.csv"
    bad_width.write_text("175.45.176.0,100,149.171.126.18,80\n", encoding="utf-8")
    with pytest.raises(AppException) as exc_width:
        CsvFlowIngestor().ingest_csv(bad_width, profile=UNSW_NB15_RAW_PROFILE)
    assert exc_width.value.error_code == "HEADERLESS_SCHEMA_WIDTH_MISMATCH"

    bad_port = tmp_path / "UNSW_bad_port.csv"
    bad_port.write_text(
        _make_unsw_row(dsport="70000") + "\n" + _make_unsw_row(dsport="80") + "\n",
        encoding="utf-8",
    )
    bad_port_res = CsvFlowIngestor().ingest_csv(bad_port, profile=UNSW_NB15_RAW_PROFILE)
    assert bad_port_res.stats.malformed_rows_skipped == 1
    assert bad_port_res.stats.valid_rows == 1

    bad_port_only = tmp_path / "UNSW_bad_port_only.csv"
    bad_port_only.write_text(_make_unsw_row(dsport="70000") + "\n", encoding="utf-8")
    with pytest.raises(AppException) as exc_port:
        CsvFlowIngestor().ingest_csv(bad_port_only, profile=UNSW_NB15_RAW_PROFILE)
    assert exc_port.value.error_code == "EMPTY_CSV_DATASET"

def test_track_duplicates_disabled_skips_hashing_and_preserves_rows(tmp_path: Path) -> None:
    csv_path = _write_csv(
        tmp_path / "dup.csv",
        (
            "src_ip,dst_ip,protocol,duration,fwd_packets,bwd_packets,fwd_bytes,bwd_bytes\n"
            "10.0.0.1,10.0.0.2,TCP,1.0,2,2,100,100\n"
            "10.0.0.1,10.0.0.2,TCP,1.0,2,2,100,100\n"
        ),
    )
    result = CsvFlowIngestor().ingest_csv(csv_path, deduplicate=False, track_duplicates=False)
    assert result.stats.valid_rows == 2
    assert result.stats.duplicate_rows_detected == 0
    assert result.stats.duplicate_rows_removed == 0
