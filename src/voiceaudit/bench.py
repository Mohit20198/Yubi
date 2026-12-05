"""Benchmark throughput (1/2/4 workers), latency percentiles, and 100k/day extrapolation."""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from voiceaudit.generator import generate_split
from voiceaudit.pipeline import audit_single_raw, ensure_tier2_model, run_pipeline
from voiceaudit.policy import load_policy
from voiceaudit.tier2 import Tier2ModelBundle


def _get_cpu_model() -> str:
    sys_name = platform.system()
    try:
        if sys_name == "Darwin":
            out = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
            if out:
                return out
        elif sys_name == "Linux":
            cpuinfo = Path("/proc/cpuinfo")
            if cpuinfo.exists():
                for line in cpuinfo.read_text(encoding="utf-8").splitlines():
                    if line.lower().startswith("model name"):
                        return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or platform.machine() or "unknown"


def _get_ram_gb() -> Optional[float]:
    sys_name = platform.system()
    try:
        if sys_name == "Darwin":
            raw = subprocess.check_output(
                ["sysctl", "-n", "hw.memsize"],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
            return round(int(raw) / (1024**3), 2)
        elif sys_name == "Linux":
            meminfo = Path("/proc/meminfo")
            if meminfo.exists():
                for line in meminfo.read_text(encoding="utf-8").splitlines():
                    if line.startswith("MemTotal:"):
                        kb = int(line.split()[1])
                        return round(kb / (1024**2), 2)
    except Exception:
        pass
    return None


def _latency_percentiles_ms(latencies_ms: List[float]) -> Dict[str, float]:
    arr = np.array(latencies_ms, dtype=np.float64)
    return {
        "p50_ms": round(float(np.percentile(arr, 50)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "p99_ms": round(float(np.percentile(arr, 99)), 4),
        "mean_ms": round(float(np.mean(arr)), 4),
    }


def run_benchmarks(
    policy_path: str | Path = "policies/policy_v1.yaml",
    n_calls: int = 1000,
    seed: int = 4242,
    worker_counts: Optional[List[int]] = None,
) -> Dict[str, Any]:
    if worker_counts is None:
        worker_counts = [1, 2, 4]

    policy = load_policy(policy_path)
    calls, _ = generate_split("bench", n_calls=n_calls, seed=seed, use_heldout_pool=False)

    # Measure per-call latency for Tier 1 only (pure audit function, excluding DB commit)
    t1_latencies_ms: List[float] = []
    for idx, c in enumerate(calls):
        t0 = time.perf_counter()
        audit_single_raw(c, policy, fallback_idx=idx, tier2_bundle=None)
        t1_latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    # Measure per-call latency for Tier 1 + Tier 2 (using trained bundle when available)
    model_path = ensure_tier2_model()
    bundle = Tier2ModelBundle.load(model_path) if model_path else None
    t12_latencies_ms: List[float] = []
    t12_escalated_ms: List[float] = []
    if bundle is not None:
        for idx, c in enumerate(calls):
            t0 = time.perf_counter()
            v, _ = audit_single_raw(c, policy, fallback_idx=idx, tier2_bundle=bundle)
            dt = (time.perf_counter() - t0) * 1000.0
            t12_latencies_ms.append(dt)
            if v.tier2_invoked:
                t12_escalated_ms.append(dt)

    # End-to-end throughput across 1, 2, 4 workers with fresh SQLite WAL DB per run
    throughput_results: Dict[str, Dict[str, Any]] = {}
    with tempfile.TemporaryDirectory() as tmpdir:
        for w in worker_counts:
            db_path = Path(tmpdir) / f"bench_w{w}.db"
            t0 = time.perf_counter()
            verdicts = run_pipeline(
                calls,
                policy=policy,
                db_path=db_path,
                workers=w,
                tier2_model_path=model_path,
            )
            elapsed = time.perf_counter() - t0
            cps = len(verdicts) / elapsed if elapsed > 0 else 0.0
            est_100k_sec = 100_000.0 / cps if cps > 0 else None
            throughput_results[f"workers_{w}"] = {
                "workers": w,
                "n_calls": len(verdicts),
                "wall_sec": round(elapsed, 4),
                "calls_per_sec": round(cps, 2),
                "extrapolated_100k_sec": round(est_100k_sec, 2) if est_100k_sec else None,
                "extrapolated_100k_min": round(est_100k_sec / 60.0, 2) if est_100k_sec else None,
            }

    # 10x burst test: 100k/day avg = 1.157 calls/sec; 10x burst = 11.57 calls/sec
    # Simulate 10x burst of 1200 calls (~100s of 10x traffic) processed in one batch at 2 workers
    burst_calls = calls[:1000]
    with tempfile.TemporaryDirectory() as tmpdir:
        db_burst = Path(tmpdir) / "burst.db"
        t0 = time.perf_counter()
        burst_verdicts = run_pipeline(
            burst_calls,
            policy=policy,
            db_path=db_burst,
            workers=2,
            tier2_model_path=model_path,
        )
        burst_sec = time.perf_counter() - t0
    burst_cps = len(burst_verdicts) / burst_sec if burst_sec > 0 else 0.0
    target_10x_cps = (100_000.0 / 86400.0) * 10.0

    return {
        "environment": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "cpu_model": _get_cpu_model(),
            "cpu_cores_logical": os.cpu_count(),
            "ram_gb": _get_ram_gb(),
            "workload_size": n_calls,
            "seed": seed,
            "policy_version": policy.policy_version,
        },
        "latency": {
            "tier1_only": _latency_percentiles_ms(t1_latencies_ms),
            "tier1_plus_tier2": (
                _latency_percentiles_ms(t12_latencies_ms) if t12_latencies_ms else None
            ),
            "tier1_plus_tier2_escalated_only": (
                _latency_percentiles_ms(t12_escalated_ms) if t12_escalated_ms else None
            ),
        },
        "throughput": throughput_results,
        "burst_10x": {
            "baseline_avg_cps": round(100_000.0 / 86400.0, 3),
            "target_10x_burst_cps": round(target_10x_cps, 2),
            "measured_batch_calls": len(burst_verdicts),
            "measured_wall_sec": round(burst_sec, 4),
            "measured_burst_cps": round(burst_cps, 2),
            "headroom_vs_10x": round(burst_cps / target_10x_cps, 2),
        },
        "note": "100k wall-clock is extrapolated linearly from measured n=1000 single-node SQLite WAL runs.",
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run VoiceAudit throughput and latency benchmarks.")
    parser.add_argument("--policy", default="policies/policy_v1.yaml")
    parser.add_argument("--n-calls", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=4242)
    parser.add_argument("--out", default="results/bench.json")
    args = parser.parse_args(argv)

    rep = run_benchmarks(policy_path=args.policy, n_calls=args.n_calls, seed=args.seed)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(rep, indent=2), encoding="utf-8")

    print("=== VoiceAudit Benchmark Summary ===")
    env = rep["environment"]
    print(f"Env: Python {env['python_version']}, {env['cpu_model']} ({env['cpu_cores_logical']} cores), RAM={env['ram_gb']} GB")
    t1 = rep["latency"]["tier1_only"]
    print(f"Tier 1 latency: p50={t1['p50_ms']}ms, p95={t1['p95_ms']}ms, p99={t1['p99_ms']}ms")
    t12 = rep["latency"].get("tier1_plus_tier2")
    if t12:
        print(f"Tier 1+2 latency: p50={t12['p50_ms']}ms, p95={t12['p95_ms']}ms, p99={t12['p99_ms']}ms")
    for k, v in rep["throughput"].items():
        print(
            f"  {k}: {v['calls_per_sec']} calls/sec "
            f"({v['wall_sec']}s for {v['n_calls']} calls, "
            f"extrapolated 100k={v['extrapolated_100k_min']} min)"
        )
    b = rep["burst_10x"]
    print(
        f"10x burst: measured={b['measured_burst_cps']} calls/sec vs target={b['target_10x_burst_cps']} calls/sec "
        f"({b['headroom_vs_10x']}x headroom)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
