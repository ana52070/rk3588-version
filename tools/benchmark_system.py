#!/usr/bin/env python3

import argparse
import csv
import json
import shutil
import subprocess
import sys
import threading
import time

from datetime import datetime
from pathlib import Path
from urllib.parse import urlsplit

from benchmark_mpp import Monitor, avg, route_iface, vmax, vmin


def parse_kv(line):
    result = {}

    for item in line.strip().split():
        if "=" not in item:
            continue

        key, value = item.split("=", 1)

        try:
            result[key] = float(value)
        except ValueError:
            result[key] = value

    return result


def write_csv(path, rows):
    if not rows:
        return

    keys = []

    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)

    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(
        description="RK3588S X路解码 + Y路YOLO整机容量测试"
    )
    parser.add_argument("--binary", default="./test_system_capacity")
    parser.add_argument("--url", required=True)
    parser.add_argument("--streams", type=int, required=True)
    parser.add_argument("--infer-streams", type=int, required=True)
    parser.add_argument("--model", default="")
    parser.add_argument("--task", choices=["obb", "hbb"], default="obb")
    parser.add_argument("--threshold", type=float, default=0.25)
    parser.add_argument("--min-infer-fps", type=float, default=25.0)
    parser.add_argument("--expected-fps", type=float, default=25.0)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--duration", type=int, default=15)
    parser.add_argument("--sample-interval", type=float, default=1.0)
    parser.add_argument(
        "--output-dir",
        default="results/system_capacity"
    )
    args = parser.parse_args()

    if args.streams < 1:
        parser.error("--streams 必须大于 0")

    if args.infer_streams < 0 or args.infer_streams > args.streams:
        parser.error("--infer-streams 必须位于 0 和 --streams 之间")

    if args.infer_streams > 0 and not args.model:
        parser.error("存在推理路时必须提供 --model")

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(args.output_dir) / (
        f"streams_{args.streams:02d}_"
        f"infer_{args.infer_streams:02d}_"
        f"{run_id}"
    )
    run_dir.mkdir(parents=True, exist_ok=True)

    binary = str(Path(args.binary).resolve())
    command = [
        binary,
        "--url", args.url,
        "--streams", str(args.streams),
        "--infer-streams", str(args.infer_streams),
        "--task", args.task,
        "--threshold", str(args.threshold),
        "--expected-fps", str(args.expected_fps),
        "--min-infer-fps", str(args.min_infer_fps),
        "--warmup", str(args.warmup),
        "--duration", str(args.duration)
    ]

    if args.model:
        command += ["--model", args.model]

    if shutil.which("stdbuf"):
        command = ["stdbuf", "-oL", "-eL"] + command

    host = urlsplit(args.url).hostname or ""
    interface = route_iface(host)

    ifaces = {interface} if interface else set()

    print("[PY] command:", " ".join(command))
    print("[PY] monitor interface:", interface or "unresolved")

    phase = {"value": "startup"}
    log_lines = []
    log_lock = threading.Lock()

    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1
    )

    def read_output():
        assert process.stdout is not None

        for line in process.stdout:
            print(line, end="")

            with log_lock:
                log_lines.append(line)

            if "[CAPACITY] warmup_started" in line:
                phase["value"] = "warmup"
            elif "[CAPACITY] measurement_started" in line:
                phase["value"] = "measurement"
            elif "[CAPACITY] measurement_finished" in line:
                phase["value"] = "report"

    reader = threading.Thread(target=read_output, daemon=True)
    reader.start()

    monitor = Monitor(process.pid, ifaces)
    monitor_rows = []

    try:
        while process.poll() is None:
            row, _ = monitor.sample(phase["value"])
            monitor_rows.append(row)
            time.sleep(max(0.1, args.sample_interval))
    except KeyboardInterrupt:
        print("\n[PY] 收到中断，正在停止测试...")
        process.terminate()

    try:
        returncode = process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()
        returncode = process.wait()

    reader.join(timeout=2)

    with log_lock:
        log_text = "".join(log_lines)

    (run_dir / "capacity.log").write_text(
        log_text,
        encoding="utf-8",
        errors="replace"
    )
    write_csv(run_dir / "monitor.csv", monitor_rows)

    infer_rows = []
    decode_rows = []
    aggregate = {}

    for line in log_lines:
        if "[CAPACITY][INFER]" in line:
            infer_rows.append(parse_kv(line))
        elif "[CAPACITY][DECODE]" in line:
            decode_rows.append(parse_kv(line))
        elif "[CAPACITY][AGGREGATE]" in line:
            aggregate = parse_kv(line)

    measurement_rows = [
        row for row in monitor_rows
        if row.get("phase") == "measurement"
    ]

    if not measurement_rows:
        measurement_rows = monitor_rows

    monitor_summary = {
        "avg_system_cpu_pct": avg(
            measurement_rows, "system_cpu_pct"
        ),
        "max_system_cpu_pct": vmax(
            measurement_rows, "system_cpu_pct"
        ),
        "avg_process_cpu_pct": avg(
            measurement_rows, "process_cpu_pct"
        ),
        "max_process_cpu_pct": vmax(
            measurement_rows, "process_cpu_pct"
        ),
        "max_process_rss_mb": vmax(
            measurement_rows, "proc_rss_mb"
        ),
        "min_mem_available_mb": vmin(
            measurement_rows, "mem_available_mb"
        ),
        "min_cma_free_mb": vmin(
            measurement_rows, "cma_free_mb"
        ),
        "avg_net_rx_mbps": avg(
            measurement_rows, "net_rx_mbps"
        ),
        "max_net_rx_mbps": vmax(
            measurement_rows, "net_rx_mbps"
        ),
        "max_temp_c": vmax(
            measurement_rows, "temp_max_c"
        ),
        "avg_npu_mhz": avg(
            measurement_rows, "npu_mhz"
        ),
        "avg_dmc_mhz": avg(
            measurement_rows, "dmc_mhz"
        ),
        "avg_vpu_clk_mhz": avg(
            measurement_rows, "vpu_clk_mhz"
        ),
        "max_mpp_sessions": vmax(
            measurement_rows, "mpp_sessions"
        )
    }

    passed = (
        returncode == 0 and
        aggregate.get("result") == "PASS"
    )

    result = {
        "pass": passed,
        "returncode": returncode,
        "arguments": vars(args),
        "interface": interface,
        "decode": decode_rows,
        "infer": infer_rows,
        "aggregate": aggregate,
        "monitor": monitor_summary
    }

    (run_dir / "result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    print()
    print(
        f"[PY] result={'PASS' if passed else 'FAIL'} "
        f"decode_min={aggregate.get('min_decode_fps')} "
        f"infer_min={aggregate.get('min_infer_fps')} "
        f"cpu_max={monitor_summary.get('max_system_cpu_pct')}% "
        f"mem_available_min={monitor_summary.get('min_mem_available_mb')} MB"
    )
    print(f"[PY] output={run_dir}")

    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
