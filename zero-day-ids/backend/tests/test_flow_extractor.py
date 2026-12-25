
import math
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from scapy.error import Scapy_Exception
from scapy.layers.inet import ICMP, IP, TCP, UDP
from scapy.layers.inet6 import (
    IPv6,
    IPv6ExtHdrDestOpt,
    IPv6ExtHdrFragment,
    IPv6ExtHdrHopByHop,
    IPv6ExtHdrRouting,
)
from scapy.layers.l2 import ARP, Ether
from scapy.packet import Raw
from scapy.utils import wrpcap, wrpcapng

from app.core.exceptions import AppException
from app.services.flow_extractor import PcapFlowExtractor


def _eth() -> Ether:
    return Ether(src="00:11:22:33:44:55", dst="66:77:88:99:aa:bb")

def _set_time(pkt, ts: float):
    pkt.time = ts
    return pkt

def test_ipv4_bidirectional_tcp_flow_and_flags(tmp_path: Path) -> None:
    pcap_path = tmp_path / "tcp_bidir.pcap"
    p1 = _set_time(
        Ether() / IP(src="192.168.1.10", dst="10.0.0.5") / TCP(sport=50000, dport=443, flags="S"),
        1000.0,
    )
    p2 = _set_time(
        Ether() / IP(src="10.0.0.5", dst="192.168.1.10") / TCP(sport=443, dport=50000, flags="SA"),
        1000.5,
    )
    p3 = _set_time(
        Ether()
        / IP(src="192.168.1.10", dst="10.0.0.5")
        / TCP(sport=50000, dport=443, flags="PA")
        / b"hello-aegis",
        1001.5,
    )
    wrpcap(str(pcap_path), [p1, p2, p3])

    result = PcapFlowExtractor().extract_flows(pcap_path, "pcap")
    assert result.stats.total_packets_read == 3
    assert result.stats.processed_packets == 3
    assert result.stats.extracted_flow_count == 1

    flow = result.flows[0]
    assert flow.src_ip == "192.168.1.10"
    assert flow.dst_ip == "10.0.0.5"
    assert flow.src_port == 50000
    assert flow.dst_port == 443
    assert flow.protocol == "TCP"
    assert flow.fwd_packets == 2
    assert flow.bwd_packets == 1
    assert flow.total_packets == 3
    expected_lengths = [40.0, 40.0, 51.0]
    expected_mean = sum(expected_lengths) / 3.0
    expected_std = math.sqrt(
        sum((val - expected_mean) ** 2 for val in expected_lengths) / 3.0
    )
    assert flow.fwd_bytes == 91
    assert flow.bwd_bytes == 40
    assert flow.total_bytes == 131
    assert flow.pkt_len_min == pytest.approx(40.0, abs=1e-6)
    assert flow.pkt_len_max == pytest.approx(51.0, abs=1e-6)
    assert flow.pkt_len_mean == pytest.approx(expected_mean, abs=1e-6)
    assert flow.pkt_len_std == pytest.approx(expected_std, abs=1e-6)
    assert flow.flow_duration_sec == pytest.approx(1.5, abs=1e-6)
    assert flow.iat_min == pytest.approx(0.5, abs=1e-6)
    assert flow.iat_max == pytest.approx(1.0, abs=1e-6)
    assert flow.iat_mean == pytest.approx(0.75, abs=1e-6)
    assert flow.iat_std == pytest.approx(0.25, abs=1e-6)
    assert flow.syn_count == 2
    assert flow.ack_count == 2
    assert flow.psh_count == 1
    assert flow.fin_count == 0
    assert flow.rst_count == 0
    assert flow.urg_count == 0

def test_ipv6_bidirectional_udp_flow(tmp_path: Path) -> None:
    pcap_path = tmp_path / "ipv6_udp.pcap"
    p1 = _set_time(
        _eth() / IPv6(src="2001:db8::1", dst="2001:db8::2") / UDP(sport=5353, dport=53) / b"q",
        2000.0,
    )
    p2 = _set_time(
        _eth() / IPv6(src="2001:db8::2", dst="2001:db8::1") / UDP(sport=53, dport=5353) / b"resp",
        2000.2,
    )
    wrpcap(str(pcap_path), [p1, p2])

    result = PcapFlowExtractor().extract_flows(pcap_path, "pcap")
    assert result.stats.extracted_flow_count == 1
    flow = result.flows[0]
    assert flow.protocol == "UDP"
    assert flow.src_ip == "2001:db8::1"
    assert flow.dst_ip == "2001:db8::2"
    assert flow.fwd_packets == 1
    assert flow.bwd_packets == 1

def test_pcapng_extraction(tmp_path: Path) -> None:
    pcapng_path = tmp_path / "capture.pcapng"
    p1 = _set_time(
        Ether() / IP(src="10.1.1.1", dst="10.1.1.2") / UDP(sport=1234, dport=8080) / b"abc",
        3000.0,
    )
    wrpcapng(str(pcapng_path), [p1])

    result = PcapFlowExtractor().extract_flows(pcapng_path, "pcapng")
    assert result.stats.extracted_flow_count == 1
    flow = result.flows[0]
    assert flow.protocol == "UDP"
    assert flow.total_packets == 1
    assert flow.iat_mean == 0.0
    assert flow.iat_std == 0.0

def test_icmp_non_ip_and_other_protocols(tmp_path: Path) -> None:
    pcap_path = tmp_path / "mixed_protos.pcap"
    arp = _set_time(Ether() / ARP(psrc="192.168.1.1", pdst="192.168.1.2"), 4000.0)
    icmp = _set_time(Ether() / IP(src="192.168.1.1", dst="192.168.1.2") / ICMP(), 4001.0)
    gre = _set_time(Ether() / IP(src="192.168.1.1", dst="192.168.1.3", proto=47) / b"gre", 4002.0)
    wrpcap(str(pcap_path), [arp, icmp, gre])

    result = PcapFlowExtractor().extract_flows(pcap_path, "pcap")
    assert result.stats.total_packets_read == 3
    assert result.stats.skipped_non_ip_packets == 1
    assert result.stats.other_protocol_packets == 1
    assert result.stats.extracted_flow_count == 2

    protos = {flow.protocol for flow in result.flows}
    assert protos == {"ICMP", "OTHER_47"}
    assert all(flow.src_port == 0 and flow.dst_port == 0 for flow in result.flows)

def test_idle_and_active_timeout_boundaries_preserve_both_flows(tmp_path: Path) -> None:
    pcap_path = tmp_path / "timeouts.pcap"
    p1 = _set_time(
        Ether() / IP(src="10.0.0.1", dst="10.0.0.2") / TCP(sport=1111, dport=80, flags="S"),
        100.0,
    )
    p2 = _set_time(
        Ether() / IP(src="10.0.0.1", dst="10.0.0.2") / TCP(sport=1111, dport=80, flags="S"),
        115.0,
    )
    p3 = _set_time(
        Ether() / IP(src="10.0.0.1", dst="10.0.0.2") / TCP(sport=1111, dport=80, flags="A"),
        124.0,
    )
    p4 = _set_time(
        Ether() / IP(src="10.0.0.1", dst="10.0.0.2") / TCP(sport=1111, dport=80, flags="A"),
        136.0,
    )
    wrpcap(str(pcap_path), [p1, p2, p3, p4])

    extractor = PcapFlowExtractor(idle_timeout_sec=10.0, active_timeout_sec=20.0)
    result = extractor.extract_flows(pcap_path, "pcap")
    assert result.stats.extracted_flow_count == 3
    assert [flow.total_packets for flow in result.flows] == [1, 2, 1]

def test_ipv6_extension_headers_tcp_udp_and_other_protocol(tmp_path: Path) -> None:
    pcap_path = tmp_path / "ipv6_exthdr.pcap"
    tcp_ext = _set_time(
        _eth()
        / IPv6(src="2001:db8::10", dst="2001:db8::20")
        / IPv6ExtHdrHopByHop()
        / IPv6ExtHdrDestOpt()
        / TCP(sport=44444, dport=443, flags="S"),
        2100.0,
    )
    udp_ext = _set_time(
        _eth()
        / IPv6(src="2001:db8::10", dst="2001:db8::30")
        / IPv6ExtHdrRouting()
        / UDP(sport=5000, dport=53)
        / b"dns",
        2101.0,
    )
    other_ext = _set_time(
        _eth()
        / IPv6(src="2001:db8::10", dst="2001:db8::40")
        / IPv6ExtHdrHopByHop(nh=132)
        / Raw(b"sctp-payload"),
        2102.0,
    )
    wrpcap(str(pcap_path), [tcp_ext, udp_ext, other_ext])

    result = PcapFlowExtractor().extract_flows(pcap_path, "pcap")
    assert result.stats.extracted_flow_count == 3
    protos = {flow.protocol for flow in result.flows}
    assert protos == {"TCP", "UDP", "OTHER_132"}

def test_idle_timeout_exact_boundary_vs_just_greater(tmp_path: Path) -> None:
    equal_pcap = tmp_path / "idle_equal.pcap"
    p1 = _set_time(_eth() / IP(src="10.0.0.1", dst="10.0.0.2") / UDP(sport=1, dport=2), 100.0)
    p2 = _set_time(_eth() / IP(src="10.0.0.1", dst="10.0.0.2") / UDP(sport=1, dport=2), 110.0)
    wrpcap(str(equal_pcap), [p1, p2])

    extractor = PcapFlowExtractor(idle_timeout_sec=10.0, active_timeout_sec=100.0)
    equal_res = extractor.extract_flows(equal_pcap, "pcap")
    assert equal_res.stats.extracted_flow_count == 1
    assert equal_res.flows[0].total_packets == 2

    greater_pcap = tmp_path / "idle_greater.pcap"
    p3 = _set_time(_eth() / IP(src="10.0.0.1", dst="10.0.0.2") / UDP(sport=1, dport=2), 100.0)
    p4 = _set_time(_eth() / IP(src="10.0.0.1", dst="10.0.0.2") / UDP(sport=1, dport=2), 110.001)
    wrpcap(str(greater_pcap), [p3, p4])

    greater_res = extractor.extract_flows(greater_pcap, "pcap")
    assert greater_res.stats.extracted_flow_count == 2
    assert [f.total_packets for f in greater_res.flows] == [1, 1]

def test_active_timeout_exact_boundary_vs_just_greater(tmp_path: Path) -> None:
    equal_pcap = tmp_path / "active_equal.pcap"
    p1 = _set_time(_eth() / IP(src="10.0.0.1", dst="10.0.0.2") / UDP(sport=1, dport=2), 100.0)
    p2 = _set_time(_eth() / IP(src="10.0.0.1", dst="10.0.0.2") / UDP(sport=1, dport=2), 110.0)
    p3 = _set_time(_eth() / IP(src="10.0.0.1", dst="10.0.0.2") / UDP(sport=1, dport=2), 120.0)
    wrpcap(str(equal_pcap), [p1, p2, p3])

    extractor = PcapFlowExtractor(idle_timeout_sec=15.0, active_timeout_sec=20.0)
    equal_res = extractor.extract_flows(equal_pcap, "pcap")
    assert equal_res.stats.extracted_flow_count == 1
    assert equal_res.flows[0].total_packets == 3

    greater_pcap = tmp_path / "active_greater.pcap"
    p4 = _set_time(_eth() / IP(src="10.0.0.1", dst="10.0.0.2") / UDP(sport=1, dport=2), 100.0)
    p5 = _set_time(_eth() / IP(src="10.0.0.1", dst="10.0.0.2") / UDP(sport=1, dport=2), 110.0)
    p6 = _set_time(_eth() / IP(src="10.0.0.1", dst="10.0.0.2") / UDP(sport=1, dport=2), 120.001)
    wrpcap(str(greater_pcap), [p4, p5, p6])

    greater_res = extractor.extract_flows(greater_pcap, "pcap")
    assert greater_res.stats.extracted_flow_count == 2
    assert [f.total_packets for f in greater_res.flows] == [2, 1]

def test_first_vs_non_first_fragments_ipv4_and_ipv6(tmp_path: Path) -> None:
    pcap_path = tmp_path / "fragments_all.pcap"
    v4_first = _set_time(
        _eth() / IP(src="10.0.0.1", dst="10.0.0.2", flags="MF", frag=0) / UDP(sport=11, dport=22) / b"first",
        5000.0,
    )
    v4_non_first = _set_time(
        _eth() / IP(src="10.0.0.1", dst="10.0.0.2", frag=5, proto=17) / b"later",
        5001.0,
    )
    v6_first = _set_time(
        _eth()
        / IPv6(src="2001:db8::1", dst="2001:db8::2")
        / IPv6ExtHdrFragment(offset=0, m=1)
        / UDP(sport=33, dport=44)
        / b"first6",
        5002.0,
    )
    v6_non_first = _set_time(
        _eth() / IPv6(src="2001:db8::1", dst="2001:db8::2") / IPv6ExtHdrFragment(offset=5, m=0) / b"later6",
        5003.0,
    )
    wrpcap(str(pcap_path), [v4_first, v4_non_first, v6_first, v6_non_first])

    result = PcapFlowExtractor().extract_flows(pcap_path, "pcap")
    assert result.stats.total_packets_read == 4
    assert result.stats.processed_packets == 2
    assert result.stats.fragmented_packets_skipped == 2
    assert result.stats.extracted_flow_count == 2
    assert {f.protocol for f in result.flows} == {"UDP"}

def test_reader_unreadable_file_raises_and_closes_reader(tmp_path: Path) -> None:
    bad_file = tmp_path / "corrupt.pcap"
    bad_file.write_bytes(b"corrupt")

    mock_reader = MagicMock()
    mock_reader.__enter__.return_value = mock_reader
    mock_reader.__exit__.return_value = False
    mock_reader.__iter__.return_value = iter([1])
    mock_reader.__iter__.side_effect = None

    def failing_iter(_self):
        yield_raiser = MagicMock()
        yield_raiser.__next__.side_effect = Scapy_Exception("Corrupted PCAP record")
        return yield_raiser

    mock_reader.__iter__ = failing_iter

    with (
        patch("app.services.flow_extractor._open_reader", return_value=mock_reader),
        pytest.raises(AppException) as exc_info,
    ):
        PcapFlowExtractor().extract_flows(bad_file, "pcap")

    assert exc_info.value.error_code == "UNREADABLE_CAPTURE_FILE"
    mock_reader.__exit__.assert_called_once()

def test_reader_midstream_iteration_error_skips_and_closes(tmp_path: Path) -> None:
    pcap_path = tmp_path / "midstream.pcap"
    valid_pkt = _set_time(
        _eth() / IP(src="10.0.0.1", dst="10.0.0.2") / UDP(sport=1000, dport=2000),
        8000.0,
    )

    class FlakyReader:
        def __init__(self) -> None:
            self.closed = False
            self.step = 0

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            self.closed = True
            return False

        def __iter__(self):
            return self

        def __next__(self):
            self.step += 1
            if self.step == 1:
                return valid_pkt
            if self.step == 2:
                raise EOFError("Truncated trailing record")
            raise StopIteration

    flaky = FlakyReader()
    with patch("app.services.flow_extractor._open_reader", return_value=flaky):
        result = PcapFlowExtractor().extract_flows(pcap_path, "pcap")

    assert flaky.closed is True
    assert result.stats.processed_packets == 1
    assert result.stats.malformed_packets_skipped == 1
    assert result.stats.extracted_flow_count == 1

def test_out_of_order_timestamps_handled_without_negative_iat(tmp_path: Path) -> None:
    pcap_path = tmp_path / "ooo.pcap"
    p1 = _set_time(
        Ether() / IP(src="10.0.0.1", dst="10.0.0.2") / UDP(sport=1000, dport=2000),
        6005.0,
    )
    p2 = _set_time(
        Ether() / IP(src="10.0.0.1", dst="10.0.0.2") / UDP(sport=1000, dport=2000),
        6002.0,
    )
    p3 = _set_time(
        Ether() / IP(src="10.0.0.1", dst="10.0.0.2") / UDP(sport=1000, dport=2000),
        6007.0,
    )
    wrpcap(str(pcap_path), [p1, p2, p3])

    result = PcapFlowExtractor().extract_flows(pcap_path, "pcap")
    assert result.stats.out_of_order_packets == 1
    flow = result.flows[0]
    assert flow.flow_start_ts == pytest.approx(6002.0, abs=1e-4)
    assert flow.flow_end_ts == pytest.approx(6007.0, abs=1e-4)
    assert flow.flow_duration_sec == pytest.approx(5.0, abs=1e-4)
    assert flow.iat_min >= 0.0

def test_malformed_packet_skipped_without_crashing_stream(tmp_path: Path) -> None:
    pcap_path = tmp_path / "malformed.pcap"
    p1 = _set_time(
        Ether() / IP(src="10.0.0.1", dst="10.0.0.2") / UDP(sport=1000, dport=2000),
        7000.0,
    )
    p2 = _set_time(
        Ether() / IP(src="10.0.0.1", dst="10.0.0.2") / UDP(sport=1000, dport=2000),
        7001.0,
    )
    wrpcap(str(pcap_path), [p1, p2])

    from app.services import flow_extractor as fe_mod

    original_extract = fe_mod._extract_packet_info
    call_count = 0

    def flaky_extract(pkt):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            raise ValueError("Simulated truncated packet decode error")
        return original_extract(pkt)

    with patch.object(fe_mod, "_extract_packet_info", side_effect=flaky_extract):
        result = PcapFlowExtractor().extract_flows(pcap_path, "pcap")

    assert result.stats.total_packets_read == 2
    assert result.stats.malformed_packets_skipped == 1
    assert result.stats.processed_packets == 1
    assert result.stats.extracted_flow_count == 1
