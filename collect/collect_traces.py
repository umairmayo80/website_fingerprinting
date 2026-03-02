"""
collect_traces.py — Website traffic capture orchestrator (Task 2).

Usage
-----
Selenium mode (default, headless Chrome):
    python collect/collect_traces.py

Manual mode (user opens browser manually):
    python collect/collect_traces.py --manual

Dry-run (verify setup without writing files):
    python collect/collect_traces.py --dry-run

Options
-------
--sites FILE        path to tab-separated websites.txt  [default: collect/websites.txt]
--pcap-dir DIR      output directory for .pcap files    [default: data/pcap/]
--samples N         traces per website                  [default: 10]
--manual            print tshark command + wait for Enter instead of Selenium
--skip-failed       continue past bot-detection failures instead of aborting
--dry-run           launch tshark + Chrome briefly then exit without writing files
"""

import argparse
import csv
import grp
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

# ── Bootstrap path so config is importable from any cwd ───────────────────
_HERE = Path(__file__).resolve().parent.parent   # website_fingerprinting/
sys.path.insert(0, str(_HERE))
import config

# ── Optional Selenium import (not needed in --manual mode) ────────────────
try:
    from selenium import webdriver
    from selenium.webdriver.chrome.options import Options as ChromeOptions
    from selenium.webdriver.chrome.service import Service
    from selenium.webdriver.support.ui import WebDriverWait
    from webdriver_manager.chrome import ChromeDriverManager
    _SELENIUM_OK = True
except ImportError:
    _SELENIUM_OK = False


# ══════════════════════════════════════════════════════════════════════════════
# Pre-flight checks
# ══════════════════════════════════════════════════════════════════════════════

def _check_tshark() -> str:
    """Return path to tshark or abort with a helpful message."""
    tshark = shutil.which("tshark")
    if not tshark:
        sys.exit(
            "[ERROR] tshark not found.\n"
            "  Install:  sudo apt install tshark\n"
            "  Then add your user to the wireshark group:\n"
            "            sudo usermod -aG wireshark $USER\n"
            "  Log out and back in for the group change to take effect."
        )
    # Check wireshark group membership
    try:
        wshark_gid = grp.getgrnam("wireshark").gr_gid
        user_groups = os.getgroups()
        if wshark_gid not in user_groups:
            sys.exit(
                "[ERROR] Your user is not in the 'wireshark' group.\n"
                "  Fix:  sudo usermod -aG wireshark $USER\n"
                "  Then log out and back in."
            )
    except KeyError:
        pass  # wireshark group may not exist on all distros — tshark will fail loudly anyway
    return tshark


def _detect_interface() -> str:
    """Return the default route network interface (e.g. 'eth0', 'wlan0')."""
    try:
        out = subprocess.check_output(
            ["ip", "route", "get", "8.8.8.8"], text=True
        )
        # line: "8.8.8.8 via ... dev <iface> ..."
        for token in out.split():
            if token not in {"8.8.8.8", "via", "dev", "src", "uid", "cache"}:
                # first non-keyword token after 'dev'
                pass
        parts = out.split()
        dev_idx = parts.index("dev")
        return parts[dev_idx + 1]
    except Exception as exc:
        sys.exit(f"[ERROR] Cannot detect network interface: {exc}\n"
                 "  Set it manually with: ip route get 8.8.8.8")


def _load_sites(path: Path) -> list[tuple[str, str]]:
    """Parse websites.txt → list of (label, url). Skips comment lines."""
    sites = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t", 1)
            if len(parts) != 2:
                print(f"[WARN] Skipping malformed line: {line!r}")
                continue
            sites.append((parts[0].strip(), parts[1].strip()))
    return sites


# ══════════════════════════════════════════════════════════════════════════════
# tshark helpers
# ══════════════════════════════════════════════════════════════════════════════

def _start_tshark(tshark_bin: str, iface: str, out_path: Path) -> subprocess.Popen:
    """Launch tshark capturing HTTPS traffic only. Returns Popen handle."""
    cmd = [
        tshark_bin,
        "-i", iface,
        "-f", config.TSHARK_FILTER,   # "tcp port 443"
        "-w", str(out_path),
    ]
    return subprocess.Popen(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def _stop_tshark(proc: subprocess.Popen, timeout: float = 5.0):
    """Gracefully stop tshark, then SIGKILL if needed."""
    try:
        proc.send_signal(signal.SIGINT)
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def _pcap_packet_count(pcap_path: Path) -> int:
    """Return number of packets in a pcap using tshark -r."""
    try:
        out = subprocess.check_output(
            ["tshark", "-r", str(pcap_path), "-q", "-z", "io,stat,0"],
            stderr=subprocess.DEVNULL, text=True
        )
        # Line like: |   0.000000-  x.x | <n>  |
        for line in out.splitlines():
            if "|" in line and "Frames" not in line and "Duration" not in line and "IO" not in line:
                parts = [p.strip() for p in line.split("|") if p.strip()]
                if len(parts) >= 2:
                    try:
                        return int(parts[1])
                    except ValueError:
                        continue
    except Exception:
        pass
    return -1


# ══════════════════════════════════════════════════════════════════════════════
# Selenium helpers
# ══════════════════════════════════════════════════════════════════════════════

def _make_chrome_options(profile_dir: str) -> ChromeOptions:
    opts = ChromeOptions()
    opts.add_argument("--headless=new")        # Chrome >= 112
    opts.add_argument("--disable-quic")        # force TCP/TLS, no UDP QUIC
    opts.add_argument("--incognito")
    opts.add_argument("--no-sandbox")
    opts.add_argument("--disable-dev-shm-usage")
    opts.add_argument(f"--user-data-dir={profile_dir}")
    opts.add_argument("--window-size=1920,1080")
    return opts


def _wait_for_load(driver, timeout: float = 30.0):
    """Wait until document.readyState == 'complete'."""
    WebDriverWait(driver, timeout).until(
        lambda d: d.execute_script("return document.readyState") == "complete"
    )


# ══════════════════════════════════════════════════════════════════════════════
# Collection loop — Selenium mode
# ══════════════════════════════════════════════════════════════════════════════

def collect_selenium(
    sites: list[tuple[str, str]],
    pcap_dir: Path,
    tshark_bin: str,
    iface: str,
    dry_run: bool,
    skip_failed: bool,
    log_writer,
) -> None:
    if not _SELENIUM_OK:
        sys.exit(
            "[ERROR] selenium / webdriver-manager not installed.\n"
            "  pip install selenium webdriver-manager"
        )

    service = Service(ChromeDriverManager().install())

    for label, url in sites:
        for i in range(1, config.N_SAMPLES + 1):
            pcap_path = pcap_dir / f"{label}_{i}.pcap"
            print(f"\n[{label}] sample {i}/{config.N_SAMPLES}  →  {url}")

            profile_dir = tempfile.mkdtemp(prefix="wfp_chrome_")
            tshark_proc = None
            status = "ok"
            byte_size = 0
            n_packets = 0
            screenshot_path = ""

            try:
                if not dry_run:
                    tshark_proc = _start_tshark(tshark_bin, iface, pcap_path)
                    time.sleep(0.5)   # give tshark a moment to start capturing

                opts = _make_chrome_options(profile_dir)
                driver = webdriver.Chrome(service=service, options=opts)

                try:
                    if dry_run:
                        print(f"  [dry-run] would navigate to {url}")
                        time.sleep(1)
                    else:
                        driver.get(url)
                        _wait_for_load(driver, timeout=30.0)
                        time.sleep(config.PAGE_SETTLE_SECS)
                        # Attempt to save a screenshot for verification
                        try:
                            screenshot_path = config.SCREENSHOT_DIR / f"{label}_{i}.png"
                            driver.save_screenshot(str(screenshot_path))
                        except Exception as exc:
                            print(f"  [WARN] screenshot failed: {exc}")
                except Exception as exc:
                    status = f"load_error: {exc}"
                    print(f"  [WARN] {status}")
                    if not skip_failed:
                        raise
                finally:
                    driver.quit()

            except Exception as exc:
                status = f"error: {exc}"
                print(f"  [ERROR] {status}")
            finally:
                if tshark_proc:
                    _stop_tshark(tshark_proc)
                shutil.rmtree(profile_dir, ignore_errors=True)

            if not dry_run and pcap_path.exists():
                byte_size = pcap_path.stat().st_size
                n_packets = _pcap_packet_count(pcap_path)
                if n_packets < config.MIN_PACKETS:
                    status = f"WARN:low_packets({n_packets})"
                    print(f"  [WARN] Only {n_packets} packets — likely failed load, consider re-capture")

            print(f"  status={status}  size={byte_size}B  packets={n_packets}")
            log_writer.writerow({
                "timestamp": datetime.utcnow().isoformat(),
                "label": label, "sample": i, "url": url,
                "pcap_path": str(pcap_path), "byte_size": byte_size,
                "n_packets": n_packets, "status": status,
                "screenshot_path": str(screenshot_path) if screenshot_path else "",
            })

            if dry_run:
                print("[dry-run] Exiting after first sample.")
                return

            time.sleep(config.INTER_SAMPLE_SECS)


# ══════════════════════════════════════════════════════════════════════════════
# Collection loop — Manual mode
# ══════════════════════════════════════════════════════════════════════════════

def collect_manual(
    sites: list[tuple[str, str]],
    pcap_dir: Path,
    iface: str,
    log_writer,
) -> None:
    print("\n[INFO] MANUAL MODE — you control the browser.")
    print(f"[INFO] Interface detected: {iface}\n")

    for label, url in sites:
        for i in range(1, config.N_SAMPLES + 1):
            pcap_path = pcap_dir / f"{label}_{i}.pcap"
            print(f"\n══ [{label}] sample {i}/{config.N_SAMPLES} ══")
            print(f"[INFO] Run in ANOTHER terminal:")
            print(f"")
            print(f"  tshark -i {iface} -f \"tcp port 443\" -w {pcap_path}")
            print(f"")
            print(f"[INFO] Then open this URL in your browser:")
            print(f"  {url}")
            print(f"")
            input("[ACTION] Press Enter HERE once the page has fully loaded...")

            # Stop tshark by telling user
            print("[INFO] You can now stop tshark in the other terminal (Ctrl-C).")
            input("[ACTION] Press Enter again once tshark has stopped...")

            status = "ok"
            byte_size = 0
            n_packets = 0
            screenshot_path = ""
            if pcap_path.exists():
                byte_size = pcap_path.stat().st_size
                n_packets = _pcap_packet_count(pcap_path)
                if n_packets < config.MIN_PACKETS:
                    status = f"WARN:low_packets({n_packets})"
                    print(f"  [WARN] Only {n_packets} packets captured.")
            else:
                status = "WARN:no_pcap"
                print(f"  [WARN] Expected pcap not found: {pcap_path}")

            log_writer.writerow({
                "timestamp": datetime.utcnow().isoformat(),
                "label": label, "sample": i, "url": url,
                "pcap_path": str(pcap_path), "byte_size": byte_size,
                "n_packets": n_packets, "status": status,
                "screenshot_path": str(screenshot_path),
            })


# ══════════════════════════════════════════════════════════════════════════════
# Entry point
# ══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="WFP traffic collector")
    parser.add_argument("--sites",       default=str(config.WEBSITES_FILE))
    parser.add_argument("--pcap-dir",    default=str(config.PCAP_DIR))
    parser.add_argument("--samples",     type=int, default=config.N_SAMPLES)
    parser.add_argument("--manual",      action="store_true")
    parser.add_argument("--skip-failed", action="store_true")
    parser.add_argument("--dry-run",     action="store_true")
    args = parser.parse_args()

    sites_file = Path(args.sites)
    pcap_dir   = Path(args.pcap_dir)
    pcap_dir.mkdir(parents=True, exist_ok=True)

    config.N_SAMPLES = args.samples   # allow CLI override

    tshark_bin = _check_tshark()
    iface      = _detect_interface()
    sites      = _load_sites(sites_file)

    print(f"[INFO] Interface : {iface}")
    print(f"[INFO] Sites     : {len(sites)}")
    print(f"[INFO] Samples   : {config.N_SAMPLES} per site  ({len(sites) * config.N_SAMPLES} total)")
    print(f"[INFO] Output    : {pcap_dir}")
    print(f"[INFO] Filter    : {config.TSHARK_FILTER}")
    if args.dry_run:
        print("[INFO] DRY-RUN — no files will be written\n")

    log_fields = ["timestamp", "label", "sample", "url", "pcap_path",
                  "byte_size", "n_packets", "status", "screenshot_path"]
    log_path   = config.COLLECTION_LOG
    log_path.parent.mkdir(parents=True, exist_ok=True)

    with open(log_path, "w", newline="") as log_fh:
        log_writer = csv.DictWriter(log_fh, fieldnames=log_fields)
        log_writer.writeheader()

        if args.manual:
            collect_manual(sites, pcap_dir, iface, log_writer)
        else:
            collect_selenium(sites, pcap_dir, tshark_bin, iface,
                             args.dry_run, args.skip_failed, log_writer)

    print(f"\n[DONE] Log written to {log_path}")


if __name__ == "__main__":
    main()
