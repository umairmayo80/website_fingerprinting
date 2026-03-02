"""
pcap2csv_wf.py — Convert .pcap files to website fingerprinting trace CSVs.

Schema output:
    time,size,direction
    float, int, +1|-1

Usage
-----
Convert all pcaps in data/pcap/:
    python collect/pcap2csv_wf.py

Verify schema on first trace only:
    python collect/pcap2csv_wf.py --verify

Options
-------
--pcap-dir DIR      source directory of .pcap files    [default: data/pcap/]
--csv-dir  DIR      output directory for .csv files    [default: data/trace_csv/]
--verify            print first 5 rows of first trace and exit
--min-packets N     WARN threshold (default: 10)
"""

import argparse
import csv
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent.parent   # website_fingerprinting/
sys.path.insert(0, str(_HERE))
import config

try:
    from scapy.all import rdpcap, IP, TCP
    from scapy.error import Scapy_Exception
except ImportError:
    sys.exit(
        "[ERROR] scapy not installed.\n"
        "  pip install scapy"
    )


# ──────────────────────────────────────────────────────────────────────────────

def _detect_local_ip(packets) -> str | None:
    """
    Auto-detect local (client) IP from the first outgoing TCP SYN to port 443.
    Falls back to first TCP src if no SYN found.
    """
    # Pass 1: look for TCP SYN to port 443
    for pkt in packets:
        if pkt.haslayer(IP) and pkt.haslayer(TCP):
            tcp = pkt[TCP]
            if tcp.dport == 443 and (tcp.flags & 0x02):   # SYN flag
                return pkt[IP].src
    # Pass 2: first TCP packet to port 443
    for pkt in packets:
        if pkt.haslayer(IP) and pkt.haslayer(TCP):
            tcp = pkt[TCP]
            if tcp.dport == 443:
                return pkt[IP].src
    return None


def _convert_pcap(pcap_path: Path, csv_path: Path, min_packets: int) -> dict:
    """
    Convert one pcap → CSV.
    Returns a stats dict: {pcap, csv, n_packets, status}.
    """
    try:
        packets = rdpcap(str(pcap_path))
    except (Scapy_Exception, Exception) as exc:
        return {"pcap": pcap_path.name, "csv": "", "n_packets": 0,
                "status": f"read_error:{exc}"}

    local_ip = _detect_local_ip(packets)
    if local_ip is None:
        return {"pcap": pcap_path.name, "csv": "", "n_packets": 0,
                "status": "WARN:no_https_packets_found"}

    # Filter: HTTPS-only TCP packets (port 443, both directions)
    https_pkts = [
        pkt for pkt in packets
        if pkt.haslayer(IP) and pkt.haslayer(TCP)
        and (pkt[TCP].dport == 443 or pkt[TCP].sport == 443)
    ]

    if not https_pkts:
        return {"pcap": pcap_path.name, "csv": "", "n_packets": 0,
                "status": "WARN:no_443_packets"}

    t0 = float(https_pkts[0].time)
    rows = []
    for pkt in https_pkts:
        t   = float(pkt.time) - t0
        sz  = len(pkt[IP])           # IP-layer size (consistent, no link-layer padding)
        src = pkt[IP].src
        direction = 1 if src == local_ip else -1
        rows.append((t, sz, direction))

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["time", "size", "direction"])
        writer.writerows(rows)

    n = len(rows)
    status = "ok"
    if n < min_packets:
        status = f"WARN:low_packets({n})"

    return {"pcap": pcap_path.name, "csv": csv_path.name,
            "n_packets": n, "status": status}


# ──────────────────────────────────────────────────────────────────────────────

def convert_all(pcap_dir: Path, csv_dir: Path, min_packets: int) -> list[dict]:
    pcap_files = sorted(pcap_dir.glob("*.pcap"))
    if not pcap_files:
        print(f"[WARN] No .pcap files found in {pcap_dir}")
        return []

    print(f"[INFO] Converting {len(pcap_files)} pcap files  →  {csv_dir}")
    results = []
    for pcap_path in pcap_files:
        stem    = pcap_path.stem        # e.g. "bbc_1"
        csv_path = csv_dir / f"{stem}.csv"
        stats   = _convert_pcap(pcap_path, csv_path, min_packets)
        icon    = "✓" if stats["status"] == "ok" else "⚠"
        print(f"  {icon}  {stats['pcap']:30s}  packets={stats['n_packets']:5d}  {stats['status']}")
        results.append(stats)

    n_ok   = sum(1 for r in results if r["status"] == "ok")
    n_warn = len(results) - n_ok
    print(f"\n[DONE] {n_ok} ok, {n_warn} warnings")
    return results


def verify_schema(pcap_dir: Path, csv_dir: Path, min_packets: int):
    """Convert first pcap only and print first 5 rows."""
    pcap_files = sorted(pcap_dir.glob("*.pcap"))
    if not pcap_files:
        sys.exit(f"[ERROR] No .pcap files in {pcap_dir}")

    pcap_path = pcap_files[0]
    csv_path  = csv_dir / f"{pcap_path.stem}.csv"
    stats     = _convert_pcap(pcap_path, csv_path, min_packets)

    print(f"\n── Verify: {pcap_path.name} ──")
    print(f"  Packets : {stats['n_packets']}")
    print(f"  Status  : {stats['status']}")
    if csv_path.exists():
        print(f"  Schema  : {csv_path}")
        with open(csv_path) as f:
            for i, line in enumerate(f):
                print(f"    {line}", end="")
                if i >= 5:
                    break
    print()


# ──────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Convert WFP pcaps to CSV traces")
    parser.add_argument("--pcap-dir",     default=str(config.PCAP_DIR))
    parser.add_argument("--csv-dir",      default=str(config.TRACE_CSV_DIR))
    parser.add_argument("--min-packets",  type=int, default=config.MIN_PACKETS)
    parser.add_argument("--verify",       action="store_true",
                        help="Print sample rows from first trace and exit")
    args = parser.parse_args()

    pcap_dir = Path(args.pcap_dir)
    csv_dir  = Path(args.csv_dir)
    csv_dir.mkdir(parents=True, exist_ok=True)

    if args.verify:
        verify_schema(pcap_dir, csv_dir, args.min_packets)
    else:
        convert_all(pcap_dir, csv_dir, args.min_packets)


if __name__ == "__main__":
    main()
