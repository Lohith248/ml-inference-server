"""Turn benchmarks/results/<mode>_stats.csv (Locust) into benchmarks/results.md."""

import csv
import os
import platform
import subprocess
from datetime import date

RESULTS = os.path.join(os.path.dirname(__file__), "results")
MODES = [
    ("naive", "Naive (MAX_BATCH_SIZE=1, no Redis)"),
    ("batching", "Dynamic batching (max 32, 50ms, no Redis)"),
    ("cache", "Batching + Redis cache (100% hits after warm-up)"),
]


def aggregated(mode):
    with open(os.path.join(RESULTS, f"{mode}_stats.csv"), newline="") as f:
        return next(r for r in csv.DictReader(f) if r["Name"] == "Aggregated")


def sh(cmd):
    try:
        out = subprocess.check_output(cmd, shell=True, stderr=subprocess.DEVNULL)
        return out.decode("utf-8", errors="replace").strip()
    except subprocess.CalledProcessError:
        return "unknown"


rows = []
for mode, label in MODES:
    a = aggregated(mode)
    fail = int(a["Failure Count"])
    total = int(a["Request Count"])
    rows.append(
        f"| {label} | {float(a['Requests/s']):.0f} | {a['50%']} | {a['99%']} | "
        f"{total} | {fail} ({100 * fail / max(total, 1):.1f}%) |"
    )

users = os.getenv("USERS", "100")
run_time = os.getenv("RUN_TIME", "60s")
cpu = sh("powershell -Command \"(Get-CimInstance Win32_Processor).Name\"") if os.name == "nt" else sh("lscpu | grep 'Model name' | cut -d: -f2")
out = f"""# Benchmark results

Measured {date.today()} with `benchmarks/run.sh` (Locust {users} users, {run_time} per mode, `RATE_LIMIT=off`).
Server: docker compose, 1 uvicorn worker, ONNX Runtime CPU. Client (Locust) ran on the same machine, so it competes for CPU.

Hardware: {cpu or 'unknown'} | {os.cpu_count()} logical cores | {platform.platform()} | {sh('docker --version')}

| Mode | Throughput (req/s) | P50 (ms) | P99 (ms) | Requests | Failures |
|------|-------------------:|---------:|---------:|---------:|----------|
{chr(10).join(rows)}

Raw Locust CSVs are in `benchmarks/results/` (gitignored); rerun the script to regenerate.
"""
with open(os.path.join(os.path.dirname(__file__), "results.md"), "w", encoding="utf-8") as f:
    f.write(out)
print(out)
