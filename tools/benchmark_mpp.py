#!/usr/bin/env python3

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time

from datetime import datetime
from pathlib import Path
from urllib.parse import urlsplit


def read_text(path):
    try:
        return Path(path).read_text(errors="replace").strip()
    except Exception:
        return ""


def read_int(path):
    try:
        return int(read_text(path))
    except Exception:
        return None


def run_text(cmd):
    try:
        p = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=5
        )
        return p.stdout.strip()
    except Exception:
        return ""


def safe_url(url):
    url = (url or "").strip()
    if not url.startswith("rtsp://"):
        raise ValueError(f"invalid RTSP URL: {url!r}")
    return url


def camera_host(url):
    try:
        return urlsplit(url).hostname or "unknown"
    except Exception:
        return "unknown"


def route_iface(ip):
    out = run_text(["ip", "route", "get", ip])
    m = re.search(r"\bdev\s+(\S+)", out)
    return m.group(1) if m else None


def build_streams(count, url_a, url_b, max_a, max_b):
    if count < 1:
        raise ValueError("streams must be >= 1")

    if count > max_a + max_b:
        raise ValueError(
            f"{count} streams exceeds source limit "
            f"{max_a + max_b}"
        )

    a_count = (count + 1) // 2
    b_count = count - a_count

    if b_count > max_b:
        a_count += b_count - max_b
        b_count = max_b

    if a_count > max_a:
        b_count += a_count - max_a
        a_count = max_a

    if a_count > max_a or b_count > max_b:
        raise ValueError(
            f"cannot allocate {count}: "
            f"A max={max_a}, B max={max_b}"
        )

    streams = []

    for i in range(max(a_count, b_count)):
        if i < a_count:
            streams.append(("A", url_a))
        if i < b_count:
            streams.append(("B", url_b))

    return streams, a_count, b_count


def read_cpu():
    line = read_text("/proc/stat").splitlines()
    if not line:
        return None

    parts = line[0].split()
    if not parts or parts[0] != "cpu":
        return None

    v = [int(x) for x in parts[1:]]
    while len(v) < 8:
        v.append(0)

    user, nice, system, idle, iowait, irq, softirq, steal = v[:8]
    idle_all = idle + iowait
    total = (
        user + nice + system + idle +
        iowait + irq + softirq + steal
    )

    return total, idle_all


def read_proc_ticks(pid):
    try:
        text = Path(f"/proc/{pid}/stat").read_text()
        pos = text.rfind(")")
        fields = text[pos + 2:].split()

        utime = int(fields[11])
        stime = int(fields[12])

        return utime + stime
    except Exception:
        return None


def read_proc_status(pid):
    result = {
        "proc_rss_mb": None,
        "proc_vmsize_mb": None,
        "proc_threads": None,
        "proc_fds": None
    }

    text = read_text(f"/proc/{pid}/status")

    for line in text.splitlines():
        if line.startswith("VmRSS:"):
            result["proc_rss_mb"] = int(line.split()[1]) / 1024.0
        elif line.startswith("VmSize:"):
            result["proc_vmsize_mb"] = int(line.split()[1]) / 1024.0
        elif line.startswith("Threads:"):
            result["proc_threads"] = int(line.split()[1])

    try:
        result["proc_fds"] = len(os.listdir(f"/proc/{pid}/fd"))
    except Exception:
        pass

    return result


def read_mem():
    values = {}

    for line in read_text("/proc/meminfo").splitlines():
        if ":" not in line:
            continue

        key, value = line.split(":", 1)
        parts = value.split()

        if not parts:
            continue

        try:
            values[key] = int(parts[0]) / 1024.0
        except Exception:
            pass

    return {
        "mem_available_mb": values.get("MemAvailable"),
        "mem_free_mb": values.get("MemFree"),
        "swap_free_mb": values.get("SwapFree"),
        "cma_total_mb": values.get("CmaTotal"),
        "cma_free_mb": values.get("CmaFree")
    }


def read_net(ifaces):
    counters = {}

    for line in read_text("/proc/net/dev").splitlines():
        if ":" not in line:
            continue

        name, values = line.split(":", 1)
        name = name.strip()

        if name not in ifaces:
            continue

        fields = values.split()

        if len(fields) >= 16:
            counters[name] = (
                int(fields[0]),
                int(fields[8])
            )

    rx = sum(v[0] for v in counters.values())
    tx = sum(v[1] for v in counters.values())

    return rx, tx


def read_temperatures():
    temps = {}

    for zone in Path("/sys/class/thermal").glob("thermal_zone*"):
        typ = read_text(zone / "type")
        val = read_int(zone / "temp")

        if not typ or val is None:
            continue

        temp_c = val / 1000.0 if val > 1000 else float(val)
        temps[typ] = temp_c

    return {
        "temp_soc_c": temps.get("soc-thermal"),
        "temp_npu_c": temps.get("npu-thermal"),
        "temp_max_c": max(temps.values()) if temps else None
    }


def read_freqs():
    result = {}

    nodes = {
        "npu_mhz": "/sys/class/devfreq/fdab0000.npu/cur_freq",
        "dmc_mhz": "/sys/class/devfreq/dmc/cur_freq",
        "gpu_mhz": "/sys/class/devfreq/fb000000.gpu/cur_freq"
    }

    for key, path in nodes.items():
        val = read_int(path)
        result[key] = val / 1_000_000.0 if val is not None else None

    cpu_freqs = []

    for policy in sorted(
        Path("/sys/devices/system/cpu/cpufreq").glob("policy*")
    ):
        val = read_int(policy / "scaling_cur_freq")

        if val is not None:
            cpu_freqs.append(val / 1000.0)

    result["cpu_freq_min_mhz"] = (
        min(cpu_freqs) if cpu_freqs else None
    )
    result["cpu_freq_max_mhz"] = (
        max(cpu_freqs) if cpu_freqs else None
    )

    return result


def read_vpu_clk():
    values = []

    for path in Path("/proc/mpp_service").glob("*/clk_core"):
        val = read_int(path)

        if val is not None:
            values.append(val)

    if not values:
        return None

    val = max(values)

    if val > 10_000_000:
        return val / 1_000_000.0

    if val > 10_000:
        return val / 1000.0

    return float(val)


def read_mpp():
    root = Path("/proc/mpp_service")

    result = {
        "mpp_sessions": None,
        "mpp_rkvdec_sessions": None,
        "mpp_memory_mib": None,
        "mpp_load_raw": "",
        "mpp_sessions_raw": ""
    }

    if not root.exists():
        return result

    summary = read_text(root / "sessions-summary")
    load = read_text(root / "load")

    result["mpp_sessions_raw"] = summary
    result["mpp_load_raw"] = load

    if summary:
        result["mpp_sessions"] = len(
            re.findall(r"\bsession:\s*pid=", summary)
        )

        devices = re.findall(
            r"device:\s*([^\n]+)",
            summary,
            flags=re.I
        )

        result["mpp_rkvdec_sessions"] = sum(
            1 for dev in devices
            if "rkvdec" in dev.lower()
        )

        mem = re.findall(
            r"memory:\s*([\d.]+)\s*MiB",
            summary,
            flags=re.I
        )

        if mem:
            result["mpp_memory_mib"] = sum(float(x) for x in mem)

    return result


def field(block, name):
    m = re.search(
        rf"^{re.escape(name)}\s*:\s*([0-9.]+)",
        block,
        flags=re.M
    )

    if not m:
        return None

    return float(m.group(1))


def parse_benchmark(text):
    result = {
        "streams": [],
        "aggregate": {}
    }

    matches = list(
        re.finditer(
            r"========== STREAM\s+(\d+)\s+==========",
            text
        )
    )

    agg_pos = text.find("========== AGGREGATE ==========")

    for index, match in enumerate(matches):
        start = match.end()

        if index + 1 < len(matches):
            end = matches[index + 1].start()
        elif agg_pos >= 0:
            end = agg_pos
        else:
            end = len(text)

        block = text[start:end]

        result["streams"].append({
            "index": int(match.group(1)),
            "packets": field(block, "Packets"),
            "decoded_frames": field(block, "Decoded frames"),
            "packet_fps": field(block, "Packet FPS"),
            "decode_fps": field(block, "Decode FPS"),
            "completeness": field(block, "Completeness")
        })

    if agg_pos >= 0:
        block = text[agg_pos:]

        result["aggregate"] = {
            "streams": field(block, "Streams"),
            "window_sec": field(block, "Window"),
            "packets": field(block, "Packets"),
            "decoded_frames": field(block, "Decoded frames"),
            "expected_fps": field(block, "Expected FPS"),
            "total_decode_fps": field(block, "Total decode FPS"),
            "min_stream_fps": field(block, "Min stream FPS"),
            "completeness": field(block, "Completeness")
        }

    return result


def avg(rows, key):
    values = [
        r[key] for r in rows
        if r.get(key) is not None
    ]

    return sum(values) / len(values) if values else None


def vmax(rows, key):
    values = [
        r[key] for r in rows
        if r.get(key) is not None
    ]

    return max(values) if values else None


def vmin(rows, key):
    values = [
        r[key] for r in rows
        if r.get(key) is not None
    ]

    return min(values) if values else None


class Monitor:
    def __init__(self, pid, ifaces):
        self.pid = pid
        self.ifaces = ifaces
        self.prev_t = None
        self.prev_cpu = None
        self.prev_proc_ticks = None
        self.prev_net = None
        self.cpu_count = os.cpu_count() or 1

    def sample(self, phase):
        now = time.monotonic()
        cpu = read_cpu()
        proc_ticks = read_proc_ticks(self.pid)
        net = read_net(self.ifaces)

        system_cpu = None
        process_cpu = None
        rx_mbps = None
        tx_mbps = None

        if (
            self.prev_t is not None and
            self.prev_cpu is not None and
            cpu is not None
        ):
            total_delta = cpu[0] - self.prev_cpu[0]
            idle_delta = cpu[1] - self.prev_cpu[1]

            if total_delta > 0:
                system_cpu = (
                    1.0 -
                    idle_delta / total_delta
                ) * 100.0

                if (
                    proc_ticks is not None and
                    self.prev_proc_ticks is not None
                ):
                    proc_delta = proc_ticks - self.prev_proc_ticks

                    process_cpu = (
                        proc_delta /
                        total_delta *
                        self.cpu_count *
                        100.0
                    )

        if self.prev_t is not None and self.prev_net is not None:
            dt = now - self.prev_t

            if dt > 0:
                rx_mbps = (
                    (net[0] - self.prev_net[0]) *
                    8.0 / dt / 1_000_000.0
                )

                tx_mbps = (
                    (net[1] - self.prev_net[1]) *
                    8.0 / dt / 1_000_000.0
                )

        self.prev_t = now
        self.prev_cpu = cpu
        self.prev_proc_ticks = proc_ticks
        self.prev_net = net

        row = {
            "timestamp": datetime.now().isoformat(timespec="milliseconds"),
            "phase": phase,
            "system_cpu_pct": system_cpu,
            "process_cpu_pct": process_cpu,
            "net_rx_mbps": rx_mbps,
            "net_tx_mbps": tx_mbps
        }

        row.update(read_proc_status(self.pid))
        row.update(read_mem())
        row.update(read_temperatures())
        row.update(read_freqs())

        mpp = read_mpp()

        row["mpp_sessions"] = mpp["mpp_sessions"]
        row["mpp_rkvdec_sessions"] = mpp["mpp_rkvdec_sessions"]
        row["mpp_memory_mib"] = mpp["mpp_memory_mib"]
        row["vpu_clk_mhz"] = read_vpu_clk()

        return row, mpp


def write_monitor_csv(path, rows):
    if not rows:
        return

    keys = list(rows[0].keys())

    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def dmesg_snapshot():
    text = run_text(["dmesg", "--ctime"])

    if not text:
        text = run_text(["dmesg"])

    pattern = re.compile(
        r"mpp|rkvdec|vcodec|iommu|dma|cma|timeout|reset|error|fail",
        re.I
    )

    lines = [
        line for line in text.splitlines()
        if pattern.search(line)
    ]

    return "\n".join(lines[-500:])


def configure_mpp_load(interval_ms):
    path = Path("/proc/mpp_service/load_interval")

    if not path.exists():
        return None, False

    old = read_text(path)

    try:
        path.write_text(str(interval_ms))
        return old, True
    except Exception:
        return old, False


def restore_mpp_load(old, changed):
    if not changed or old is None:
        return

    try:
        Path("/proc/mpp_service/load_interval").write_text(old)
    except Exception:
        pass


def run_one(
    args,
    streams,
    camera_a_count,
    camera_b_count,
    run_index,
    out_dir,
    ifaces
):
    count = len(streams)

    run_dir = out_dir / f"streams_{count:02d}_run_{run_index}"
    run_dir.mkdir(parents=True, exist_ok=True)

    binary = str(Path(args.binary).resolve())

    cmd = [
        binary,
        str(args.warmup),
        str(args.duration),
        str(args.expected_fps)
    ]

    cmd += [url for _, url in streams]

    if shutil.which("stdbuf"):
        cmd = ["stdbuf", "-oL", "-eL"] + cmd

    print()
    print("=" * 72)
    print(
        f"[PY] streams={count} "
        f"camera_A={camera_a_count} "
        f"camera_B={camera_b_count} "
        f"run={run_index}"
    )
    print("=" * 72)

    phase = {"value": "startup"}
    log_lines = []
    log_lock = threading.Lock()

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1
    )

    def reader():
        assert proc.stdout is not None

        for line in proc.stdout:
            print(line, end="")

            with log_lock:
                log_lines.append(line)

            if "[MPP TEST] warmup" in line:
                phase["value"] = "warmup"

            elif "[MPP TEST] measurement started" in line:
                phase["value"] = "measurement"

            elif "========== AGGREGATE" in line:
                phase["value"] = "report"

    reader_thread = threading.Thread(
        target=reader,
        daemon=True
    )

    reader_thread.start()

    monitor = Monitor(proc.pid, ifaces)
    monitor_rows = []
    mpp_rows = []

    try:
        while proc.poll() is None:
            row, mpp = monitor.sample(phase["value"])
            monitor_rows.append(row)

            mpp_rows.append({
                "timestamp": row["timestamp"],
                "phase": row["phase"],
                "sessions": mpp["mpp_sessions"],
                "rkvdec_sessions": mpp["mpp_rkvdec_sessions"],
                "memory_mib": mpp["mpp_memory_mib"],
                "load": mpp["mpp_load_raw"],
                "sessions_summary": mpp["mpp_sessions_raw"]
            })

            time.sleep(args.sample_interval)

    except KeyboardInterrupt:
        print("\n[PY] interrupted, stopping benchmark...")
        proc.terminate()

    try:
        returncode = proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        returncode = proc.wait()

    reader_thread.join(timeout=2)

    with log_lock:
        log_text = "".join(log_lines)

    (run_dir / "benchmark.log").write_text(
        log_text,
        errors="replace"
    )

    write_monitor_csv(
        run_dir / "monitor.csv",
        monitor_rows
    )

    with (run_dir / "mpp_samples.jsonl").open("w") as f:
        for row in mpp_rows:
            f.write(
                json.dumps(
                    row,
                    ensure_ascii=False
                ) + "\n"
            )

    (run_dir / "dmesg_filtered.txt").write_text(
        dmesg_snapshot(),
        errors="replace"
    )

    parsed = parse_benchmark(log_text)

    for item in parsed["streams"]:
        idx = item["index"]

        if idx < len(streams):
            item["camera"] = streams[idx][0]

    measurement = [
        row for row in monitor_rows
        if row["phase"] == "measurement"
    ]

    if not measurement:
        measurement = monitor_rows

    aggregate = parsed.get("aggregate", {})

    completeness = aggregate.get("completeness")
    min_stream_fps = aggregate.get("min_stream_fps")

    passed = (
        returncode == 0 and
        completeness is not None and
        min_stream_fps is not None and
        completeness >= args.min_completeness and
        min_stream_fps >= args.min_stream_fps
    )

    monitor_summary = {
        "avg_system_cpu_pct": avg(measurement, "system_cpu_pct"),
        "max_system_cpu_pct": vmax(measurement, "system_cpu_pct"),
        "avg_process_cpu_pct": avg(measurement, "process_cpu_pct"),
        "max_process_cpu_pct": vmax(measurement, "process_cpu_pct"),
        "avg_process_rss_mb": avg(measurement, "proc_rss_mb"),
        "max_process_rss_mb": vmax(measurement, "proc_rss_mb"),
        "max_process_threads": vmax(measurement, "proc_threads"),
        "max_process_fds": vmax(measurement, "proc_fds"),
        "min_mem_available_mb": vmin(measurement, "mem_available_mb"),
        "min_cma_free_mb": vmin(measurement, "cma_free_mb"),
        "avg_net_rx_mbps": avg(measurement, "net_rx_mbps"),
        "max_net_rx_mbps": vmax(measurement, "net_rx_mbps"),
        "max_temp_c": vmax(measurement, "temp_max_c"),
        "avg_dmc_mhz": avg(measurement, "dmc_mhz"),
        "avg_vpu_clk_mhz": avg(measurement, "vpu_clk_mhz"),
        "avg_mpp_sessions": avg(measurement, "mpp_sessions"),
        "max_mpp_sessions": vmax(measurement, "mpp_sessions"),
        "avg_mpp_memory_mib": avg(measurement, "mpp_memory_mib"),
        "max_mpp_memory_mib": vmax(measurement, "mpp_memory_mib")
    }

    result = {
        "streams": count,
        "camera_a_streams": camera_a_count,
        "camera_b_streams": camera_b_count,
        "run": run_index,
        "returncode": returncode,
        "pass": passed,
        "benchmark": parsed,
        "monitor": monitor_summary
    }

    (run_dir / "result.json").write_text(
        json.dumps(
            result,
            ensure_ascii=False,
            indent=2
        )
    )

    row = {
        "streams": count,
        "camera_a": camera_a_count,
        "camera_b": camera_b_count,
        "run": run_index,
        "result": "PASS" if passed else "FAIL",
        "returncode": returncode,
        "total_decode_fps": aggregate.get("total_decode_fps"),
        "min_stream_fps": aggregate.get("min_stream_fps"),
        "completeness_pct": aggregate.get("completeness"),
        **monitor_summary
    }

    print()
    print(
        f"[PY] result={'PASS' if passed else 'FAIL'} "
        f"decode={row['total_decode_fps']} FPS "
        f"min={row['min_stream_fps']} FPS "
        f"complete={row['completeness_pct']}%"
    )

    return row


def write_summary(out_dir, rows):
    csv_path = out_dir / "summary.csv"

    if rows:
        with csv_path.open("w", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=list(rows[0].keys())
            )
            writer.writeheader()
            writer.writerows(rows)

    md = [
        "# RK3588S RTSP + MPP Benchmark",
        "",
        "| 路数 | A/B | 结果 | 总解码FPS | 最低单路FPS | 完整率 | CPU均值 | RSS峰值MB | RX均值Mbps | CMA最低MB | 最高温度 |",
        "|---:|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    ]

    def fmt(v, digits=2):
        if v is None:
            return "-"
        return f"{v:.{digits}f}"

    for row in rows:
        md.append(
            "| "
            f"{row['streams']} | "
            f"{row['camera_a']}/{row['camera_b']} | "
            f"{row['result']} | "
            f"{fmt(row['total_decode_fps'])} | "
            f"{fmt(row['min_stream_fps'])} | "
            f"{fmt(row['completeness_pct'])}% | "
            f"{fmt(row['avg_system_cpu_pct'])}% | "
            f"{fmt(row['max_process_rss_mb'])} | "
            f"{fmt(row['avg_net_rx_mbps'])} | "
            f"{fmt(row['min_cma_free_mb'])} | "
            f"{fmt(row['max_temp_c'])}℃ |"
        )

    (out_dir / "summary.md").write_text(
        "\n".join(md) + "\n"
    )


def main():
    parser = argparse.ArgumentParser(
        description="RK3588S multi-RTSP MPP benchmark controller"
    )

    parser.add_argument(
        "--binary",
        default="./test_multi_rtsp_mpp"
    )

    parser.add_argument(
        "--streams",
        default="6,8,10,12,16,20,24,28,32,36,40"
    )

    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--duration", type=int, default=15)
    parser.add_argument("--expected-fps", type=float, default=25.0)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--cooldown", type=float, default=3.0)
    parser.add_argument("--sample-interval", type=float, default=1.0)
    parser.add_argument("--max-a", type=int, default=20)
    parser.add_argument("--max-b", type=int, default=10)
    parser.add_argument(
        "--min-completeness",
        type=float,
        default=99.0
    )

    parser.add_argument(
        "--min-stream-fps",
        type=float,
        default=24.5
    )

    parser.add_argument(
        "--rtsp-a",
        default=os.environ.get("RTSP_A", "")
    )

    parser.add_argument(
        "--rtsp-b",
        default=os.environ.get("RTSP_B", "")
    )

    parser.add_argument("--output", default="")
    parser.add_argument("--stop-on-fail", action="store_true")

    args = parser.parse_args()

    try:
        args.rtsp_a = safe_url(args.rtsp_a)
        args.rtsp_b = safe_url(args.rtsp_b)
    except ValueError as exc:
        print(f"[PY] {exc}", file=sys.stderr)
        print(
            "[PY] please export RTSP_A and RTSP_B",
            file=sys.stderr
        )
        return 1

    binary = Path(args.binary)

    if not binary.exists():
        print(
            f"[PY] benchmark binary not found: {binary}",
            file=sys.stderr
        )
        return 1

    try:
        counts = [
            int(x.strip())
            for x in args.streams.split(",")
            if x.strip()
        ]
    except ValueError:
        print("[PY] invalid --streams", file=sys.stderr)
        return 1

    max_streams = args.max_a + args.max_b

    for count in counts:
        if count > max_streams:
            print(
                f"[PY] {count} exceeds two-camera limit "
                f"{max_streams}",
                file=sys.stderr
            )
            return 1

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    out_dir = Path(
        args.output or
        f"results/mpp_benchmark_{timestamp}"
    )

    out_dir.mkdir(parents=True, exist_ok=True)

    host_a = camera_host(args.rtsp_a)
    host_b = camera_host(args.rtsp_b)

    ifaces = set()

    for host in (host_a, host_b):
        iface = route_iface(host)

        if iface:
            ifaces.add(iface)

    if not ifaces:
        ifaces = {"eth0"}

    metadata = {
        "time": datetime.now().isoformat(),
        "camera_a_host": host_a,
        "camera_b_host": host_b,
        "max_camera_a": args.max_a,
        "max_camera_b": args.max_b,
        "interfaces": sorted(ifaces),
        "kernel": run_text(["uname", "-a"]),
        "mpp_version": read_text("/proc/mpp_service/version"),
        "mpp_supports_device": read_text(
            "/proc/mpp_service/supports-device"
        ),
        "dmc_governor": read_text(
            "/sys/class/devfreq/dmc/governor"
        ),
        "dmc_min_freq": read_text(
            "/sys/class/devfreq/dmc/min_freq"
        ),
        "dmc_max_freq": read_text(
            "/sys/class/devfreq/dmc/max_freq"
        ),
        "npu_governor": read_text(
            "/sys/class/devfreq/fdab0000.npu/governor"
        )
    }

    (out_dir / "metadata.json").write_text(
        json.dumps(
            metadata,
            ensure_ascii=False,
            indent=2
        )
    )

    print(f"[PY] Camera A: {host_a}, max={args.max_a}")
    print(f"[PY] Camera B: {host_b}, max={args.max_b}")
    print(f"[PY] Network interface: {', '.join(sorted(ifaces))}")
    print(f"[PY] Output: {out_dir}")

    old_interval, interval_changed = configure_mpp_load(
        max(100, int(args.sample_interval * 1000))
    )

    if Path("/proc/mpp_service/load").exists():
        if interval_changed:
            print("[PY] MPP hardware load sampling enabled")
        else:
            print(
                "[PY] MPP load exists, but load_interval "
                "is not writable; continuing"
            )

    all_rows = []

    try:
        for count in counts:
            streams, a_count, b_count = build_streams(
                count,
                args.rtsp_a,
                args.rtsp_b,
                args.max_a,
                args.max_b
            )

            for run_index in range(1, args.repeat + 1):
                row = run_one(
                    args,
                    streams,
                    a_count,
                    b_count,
                    run_index,
                    out_dir,
                    ifaces
                )

                all_rows.append(row)
                write_summary(out_dir, all_rows)

                if (
                    args.stop_on_fail and
                    row["result"] == "FAIL"
                ):
                    print("[PY] stop-on-fail triggered")
                    return 2

                if args.cooldown > 0:
                    time.sleep(args.cooldown)

    finally:
        restore_mpp_load(
            old_interval,
            interval_changed
        )

    write_summary(out_dir, all_rows)

    print()
    print("=" * 72)
    print(f"[PY] finished: {out_dir}")
    print(f"[PY] summary: {out_dir / 'summary.md'}")
    print("=" * 72)

    return 0


if __name__ == "__main__":
    sys.exit(main())
