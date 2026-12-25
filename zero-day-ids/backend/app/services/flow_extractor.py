
from __future__ import annotations

import math
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from fastapi import status
from scapy.error import Scapy_Exception
from scapy.layers.inet import ICMP, IP, TCP, UDP
from scapy.layers.inet6 import IPv6, IPv6ExtHdrFragment, _IPv6ExtHdr
from scapy.packet import Packet
from scapy.utils import PcapNgReader, PcapReader

from app.core.exceptions import AppException
from app.core.logging import get_logger

logger = get_logger(__name__)

FlowSourceType = Literal["pcap", "pcapng"]

@dataclass
class _OnlineStats:

    count: int = 0
    mean: float = 0.0
    m2: float = 0.0
    min_val: float = 0.0
    max_val: float = 0.0

    def update(self, value: float) -> None:
        if self.count == 0:
            self.count = 1
            self.mean = value
            self.m2 = 0.0
            self.min_val = value
            self.max_val = value
            return

        self.count += 1
        delta = value - self.mean
        self.mean += delta / self.count
        delta2 = value - self.mean
        self.m2 += delta * delta2
        self.min_val = min(self.min_val, value)
        self.max_val = max(self.max_val, value)

    @property
    def std(self) -> float:
        if self.count < 2:
            return 0.0
        return math.sqrt(max(0.0, self.m2 / self.count))

@dataclass
class _ActiveFlow:

    flow_id: int
    src_ip: str
    dst_ip: str
    src_port: int
    dst_port: int
    protocol: str
    start_ts: float
    end_ts: float
    last_ts: float
    fwd_packets: int = 0
    bwd_packets: int = 0
    fwd_bytes: int = 0
    bwd_bytes: int = 0
    syn_count: int = 0
    ack_count: int = 0
    fin_count: int = 0
    rst_count: int = 0
    psh_count: int = 0
    urg_count: int = 0
    pkt_len_stats: _OnlineStats = field(default_factory=_OnlineStats)
    iat_stats: _OnlineStats = field(default_factory=_OnlineStats)

    def to_record(self) -> FlowRecord:
        total_packets = self.fwd_packets + self.bwd_packets
        total_bytes = self.fwd_bytes + self.bwd_bytes
        duration = max(0.0, self.end_ts - self.start_ts)
        has_iat = total_packets >= 2 and self.iat_stats.count > 0

        return FlowRecord(
            flow_id=self.flow_id,
            src_ip=self.src_ip,
            dst_ip=self.dst_ip,
            src_port=self.src_port,
            dst_port=self.dst_port,
            protocol=self.protocol,
            flow_start_ts=self.start_ts,
            flow_end_ts=self.end_ts,
            flow_duration_sec=duration,
            fwd_packets=self.fwd_packets,
            bwd_packets=self.bwd_packets,
            fwd_bytes=self.fwd_bytes,
            bwd_bytes=self.bwd_bytes,
            total_packets=total_packets,
            total_bytes=total_bytes,
            pkt_len_min=self.pkt_len_stats.min_val,
            pkt_len_max=self.pkt_len_stats.max_val,
            pkt_len_mean=self.pkt_len_stats.mean,
            pkt_len_std=self.pkt_len_stats.std,
            iat_min=self.iat_stats.min_val if has_iat else 0.0,
            iat_max=self.iat_stats.max_val if has_iat else 0.0,
            iat_mean=self.iat_stats.mean if has_iat else 0.0,
            iat_std=self.iat_stats.std if has_iat else 0.0,
            syn_count=self.syn_count,
            ack_count=self.ack_count,
            fin_count=self.fin_count,
            rst_count=self.rst_count,
            psh_count=self.psh_count,
            urg_count=self.urg_count,
        )

@dataclass(frozen=True)
class FlowRecord:

    flow_id: int
    src_ip: str
    dst_ip: str
    src_port: int
    dst_port: int
    protocol: str
    flow_start_ts: float
    flow_end_ts: float
    flow_duration_sec: float
    fwd_packets: int
    bwd_packets: int
    fwd_bytes: int
    bwd_bytes: int
    total_packets: int
    total_bytes: int
    pkt_len_min: float
    pkt_len_max: float
    pkt_len_mean: float
    pkt_len_std: float
    iat_min: float
    iat_max: float
    iat_mean: float
    iat_std: float
    syn_count: int
    ack_count: int
    fin_count: int
    rst_count: int
    psh_count: int
    urg_count: int

@dataclass(frozen=True)
class FlowExtractionStats:

    total_packets_read: int
    processed_packets: int
    extracted_flow_count: int
    skipped_non_ip_packets: int
    fragmented_packets_skipped: int
    malformed_packets_skipped: int
    other_protocol_packets: int
    out_of_order_packets: int

@dataclass(frozen=True)
class FlowExtractionResult:

    flows: list[FlowRecord]
    stats: FlowExtractionStats

FlowKey = tuple[tuple[str, int], tuple[str, int], str]

def _build_flow_key(
    src_ip: str,
    src_port: int,
    dst_ip: str,
    dst_port: int,
    protocol: str,
) -> FlowKey:
    ep_a = (src_ip, src_port)
    ep_b = (dst_ip, dst_port)
    if ep_a <= ep_b:
        return (ep_a, ep_b, protocol)
    return (ep_b, ep_a, protocol)

def _resolve_ipv6_upper_protocol(ip6_layer: IPv6) -> int:
    nh = int(ip6_layer.nh)
    layer = ip6_layer.payload
    while isinstance(layer, _IPv6ExtHdr):
        nh = int(layer.nh)
        layer = layer.payload
    return nh

def _extract_packet_info(
    pkt: Packet,
) -> tuple[str, str, int, int, str, int, str, bool, bool] | None:
    if IP in pkt:
        ip_layer = pkt[IP]
        if int(ip_layer.frag) > 0:
            return ("", "", 0, 0, "", 0, "", True, False)
        src_ip = str(ip_layer.src)
        dst_ip = str(ip_layer.dst)
        ip_len = int(ip_layer.len) if ip_layer.len is not None else len(bytes(ip_layer))
        proto_num = int(ip_layer.proto)
    elif IPv6 in pkt:
        ip6_layer = pkt[IPv6]
        if IPv6ExtHdrFragment in pkt and int(pkt[IPv6ExtHdrFragment].offset) > 0:
            return ("", "", 0, 0, "", 0, "", True, False)
        src_ip = str(ip6_layer.src)
        dst_ip = str(ip6_layer.dst)
        ip_len = (
            40 + int(ip6_layer.plen)
            if ip6_layer.plen is not None
            else len(bytes(ip6_layer))
        )
        proto_num = _resolve_ipv6_upper_protocol(ip6_layer)
    else:
        return None

    tcp_flags = ""
    is_other_proto = False

    if TCP in pkt:
        tcp_layer = pkt[TCP]
        protocol = "TCP"
        src_port = int(tcp_layer.sport)
        dst_port = int(tcp_layer.dport)
        tcp_flags = str(tcp_layer.flags)
    elif UDP in pkt:
        udp_layer = pkt[UDP]
        protocol = "UDP"
        src_port = int(udp_layer.sport)
        dst_port = int(udp_layer.dport)
    elif ICMP in pkt or proto_num in {1, 58}:
        protocol = "ICMP"
        src_port = 0
        dst_port = 0
    else:
        protocol = f"OTHER_{proto_num}"
        src_port = 0
        dst_port = 0
        is_other_proto = True

    return (
        src_ip,
        dst_ip,
        src_port,
        dst_port,
        protocol,
        max(0, ip_len),
        tcp_flags,
        False,
        is_other_proto,
    )

def _open_reader(file_path: Path, file_type: FlowSourceType) -> PcapReader | PcapNgReader:
    if file_type == "pcapng":
        return PcapNgReader(str(file_path))
    return PcapReader(str(file_path))

class PcapFlowExtractor:

    def __init__(
        self,
        idle_timeout_sec: float = 120.0,
        active_timeout_sec: float = 1800.0,
    ) -> None:
        self.idle_timeout_sec = idle_timeout_sec
        self.active_timeout_sec = active_timeout_sec

    def extract_flows(
        self,
        file_path: Path,
        file_type: FlowSourceType,
    ) -> FlowExtractionResult:
        active_flows: dict[FlowKey, _ActiveFlow] = {}
        completed_flows: list[FlowRecord] = []
        next_flow_id = 1

        total_packets_read = 0
        processed_packets = 0
        skipped_non_ip = 0
        fragmented_skipped = 0
        malformed_skipped = 0
        other_proto_packets = 0
        out_of_order_packets = 0

        try:
            reader = _open_reader(file_path, file_type)
        except (OSError, Scapy_Exception, EOFError, ValueError, struct.error) as exc:
            raise AppException(
                message=f"Unable to open {file_type.upper()} capture file: {exc}",
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                error_code="UNREADABLE_CAPTURE_FILE",
            ) from exc

        with reader:
            reader_iter = iter(reader)
            consecutive_reader_errors = 0
            while True:
                try:
                    pkt = next(reader_iter)
                    consecutive_reader_errors = 0
                except StopIteration:
                    break
                except (
                    Scapy_Exception,
                    EOFError,
                    OSError,
                    ValueError,
                    TypeError,
                    IndexError,
                    struct.error,
                ) as exc:
                    total_packets_read += 1
                    malformed_skipped += 1
                    consecutive_reader_errors += 1
                    logger.debug(
                        "Reader error at packet #%s: %s",
                        total_packets_read,
                        exc,
                    )
                    if processed_packets == 0 and consecutive_reader_errors >= 1:
                        raise AppException(
                            message=f"Capture file is unreadable or corrupted: {exc}",
                            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                            error_code="UNREADABLE_CAPTURE_FILE",
                        ) from exc
                    if consecutive_reader_errors >= 3:
                        logger.warning(
                            "Stopping capture stream after %s consecutive reader errors.",
                            consecutive_reader_errors,
                        )
                        break
                    continue

                total_packets_read += 1
                try:
                    pkt_ts = float(pkt.time)
                    parsed = _extract_packet_info(pkt)
                except (
                    Scapy_Exception,
                    ValueError,
                    TypeError,
                    AttributeError,
                    IndexError,
                    KeyError,
                ) as exc:
                    malformed_skipped += 1
                    logger.debug("Skipping malformed packet #%s: %s", total_packets_read, exc)
                    continue

                if parsed is None:
                    skipped_non_ip += 1
                    continue

                (
                    src_ip,
                    dst_ip,
                    src_port,
                    dst_port,
                    protocol,
                    ip_len,
                    tcp_flags,
                    is_fragment,
                    is_other_proto,
                ) = parsed

                if is_fragment:
                    fragmented_skipped += 1
                    continue

                if is_other_proto:
                    other_proto_packets += 1

                processed_packets += 1
                key = _build_flow_key(src_ip, src_port, dst_ip, dst_port, protocol)
                existing = active_flows.get(key)

                if existing is not None and (
                    (pkt_ts - existing.last_ts) > self.idle_timeout_sec
                    or (pkt_ts - existing.start_ts) > self.active_timeout_sec
                ):
                    completed_flows.append(existing.to_record())
                    del active_flows[key]
                    existing = None

                if existing is None:
                    existing = _ActiveFlow(
                        flow_id=next_flow_id,
                        src_ip=src_ip,
                        dst_ip=dst_ip,
                        src_port=src_port,
                        dst_port=dst_port,
                        protocol=protocol,
                        start_ts=pkt_ts,
                        end_ts=pkt_ts,
                        last_ts=pkt_ts,
                    )
                    next_flow_id += 1
                    active_flows[key] = existing
                else:
                    if pkt_ts < existing.last_ts:
                        out_of_order_packets += 1
                        iat = 0.0
                    else:
                        iat = pkt_ts - existing.last_ts
                        existing.last_ts = pkt_ts

                    existing.iat_stats.update(iat)
                    existing.start_ts = min(existing.start_ts, pkt_ts)
                    existing.end_ts = max(existing.end_ts, pkt_ts)

                if src_ip == existing.src_ip and src_port == existing.src_port:
                    existing.fwd_packets += 1
                    existing.fwd_bytes += ip_len
                else:
                    existing.bwd_packets += 1
                    existing.bwd_bytes += ip_len

                existing.pkt_len_stats.update(float(ip_len))

                if tcp_flags:
                    if "S" in tcp_flags:
                        existing.syn_count += 1
                    if "A" in tcp_flags:
                        existing.ack_count += 1
                    if "F" in tcp_flags:
                        existing.fin_count += 1
                    if "R" in tcp_flags:
                        existing.rst_count += 1
                    if "P" in tcp_flags:
                        existing.psh_count += 1
                    if "U" in tcp_flags:
                        existing.urg_count += 1

        for remaining in active_flows.values():
            completed_flows.append(remaining.to_record())

        completed_flows.sort(key=lambda flow: flow.flow_id)

        stats = FlowExtractionStats(
            total_packets_read=total_packets_read,
            processed_packets=processed_packets,
            extracted_flow_count=len(completed_flows),
            skipped_non_ip_packets=skipped_non_ip,
            fragmented_packets_skipped=fragmented_skipped,
            malformed_packets_skipped=malformed_skipped,
            other_protocol_packets=other_proto_packets,
            out_of_order_packets=out_of_order_packets,
        )
        return FlowExtractionResult(flows=completed_flows, stats=stats)
