"""Static self-contained HTML and JSON report generator (no external CDN)."""

from __future__ import annotations

import argparse
import html
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

from voiceaudit.pipeline import load_jsonl


def _render_metrics_rows(per_rule: Dict[str, Dict[str, Any]], micro: Dict[str, Any]) -> str:
    rows = []
    for r, m in sorted(per_rule.items()):
        rows.append(
            f"<tr><td><strong>{html.escape(r)}</strong></td>"
            f"<td>{m['support']}</td><td>{m['tp']}</td><td>{m['fp']}</td><td>{m['fn']}</td>"
            f"<td>{m['precision']:.4f}</td><td>{m['recall']:.4f}</td><td>{m['f1']:.4f}</td></tr>"
        )
    rows.append(
        f"<tr class='micro'><td><strong>MICRO</strong></td>"
        f"<td>{micro['tp'] + micro['fn']}</td><td>{micro['tp']}</td><td>{micro['fp']}</td><td>{micro['fn']}</td>"
        f"<td>{micro['precision']:.4f}</td><td>{micro['recall']:.4f}</td><td>{micro['f1']:.4f}</td></tr>"
    )
    return "\n".join(rows)


def _highlight_evidence(text: str, evidence: str) -> str:
    escaped = html.escape(text)
    if not evidence:
        return escaped
    ev_esc = html.escape(evidence)
    idx = escaped.lower().find(ev_esc.lower())
    if idx == -1:
        return f"{escaped} <mark>{ev_esc}</mark>"
    return (
        escaped[:idx]
        + f"<mark>{escaped[idx : idx + len(ev_esc)]}</mark>"
        + escaped[idx + len(ev_esc) :]
    )


def build_report_html(
    verdicts_path: Path,
    calls_path: Path,
    metrics_path: Path,
    bench_path: Path,
    monitor_path: Optional[Path] = None,
) -> str:
    verdicts = load_jsonl(verdicts_path) if verdicts_path.exists() else []
    calls = {c["call_id"]: c for c in load_jsonl(calls_path)} if calls_path.exists() else {}
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
    bench = json.loads(bench_path.read_text(encoding="utf-8")) if bench_path.exists() else {}
    monitor = (
        json.loads(monitor_path.read_text(encoding="utf-8"))
        if monitor_path and monitor_path.exists()
        else None
    )

    total = len(verdicts)
    n_pass = sum(1 for v in verdicts if v.get("status") == "PASS")
    n_viol = sum(1 for v in verdicts if v.get("status") == "VIOLATION")
    n_rev = sum(1 for v in verdicts if v.get("status") == "NEEDS_REVIEW")

    # Per-agent violation rate from audited verdicts
    agent_stats: Dict[str, Dict[str, int]] = defaultdict(lambda: {"calls": 0, "violations": 0})
    top_examples: List[str] = []
    for v in verdicts:
        ag = v.get("metadata", {}).get("agent_id", "unknown")
        agent_stats[ag]["calls"] += 1
        if v.get("status") == "VIOLATION":
            agent_stats[ag]["violations"] += 1
            if len(top_examples) < 8:
                call_obj = calls.get(v["call_id"], {})
                turns = call_obj.get("turns", [])
                for viol in v.get("violations", [])[:1]:
                    ti = viol.get("turn_index", 0)
                    turn_txt = turns[ti]["text"] if 0 <= ti < len(turns) else ""
                    highlighted = _highlight_evidence(turn_txt, viol.get("evidence_span", ""))
                    top_examples.append(
                        f"<div class='example'>"
                        f"<div class='ex-head'><span class='badge sev-{html.escape(viol['severity'])}'>"
                        f"{html.escape(viol['rule_id'])} · {html.escape(viol['severity'])}</span> "
                        f"<code>{html.escape(v['call_id'])}</code> · Tier {viol['tier']} · "
                        f"turn {ti} · conf {viol['confidence']:.2f}</div>"
                        f"<div class='ex-body'>{highlighted}</div>"
                        f"</div>"
                    )

    heldout = metrics.get("test_heldout", {})
    gold = metrics.get("gold", {})
    dev_m = metrics.get("dev", {})

    bench_rows = []
    for _, row in sorted(bench.get("throughput", {}).items()):
        bench_rows.append(
            f"<tr><td>{row['workers']}</td><td>{row['n_calls']}</td><td>{row['wall_sec']}s</td>"
            f"<td>{row['calls_per_sec']}</td><td>{row['extrapolated_100k_min']} min</td></tr>"
        )

    agent_rows = []
    for ag, st in sorted(agent_stats.items()):
        rate = st["violations"] / st["calls"] if st["calls"] else 0.0
        agent_rows.append(
            f"<tr><td><code>{html.escape(ag)}</code></td><td>{st['calls']}</td>"
            f"<td>{st['violations']}</td><td>{rate:.1%}</td></tr>"
        )

    t1_lat = bench.get("latency", {}).get("tier1_only", {})
    t2_lat = bench.get("latency", {}).get("tier1_plus_tier2", {})
    env = bench.get("environment", {})
    burst = bench.get("burst_10x", {})

    lat_html = (
        f"<p><strong>Tier 1 only</strong>: p50 = {t1_lat.get('p50_ms', 'n/a')} ms, "
        f"p95 = {t1_lat.get('p95_ms', 'n/a')} ms, p99 = {t1_lat.get('p99_ms', 'n/a')} ms</p>"
    )
    if t2_lat:
        lat_html += (
            f"<p><strong>Tier 1 + Tier 2 (escalated)</strong>: p50 = {t2_lat.get('p50_ms')} ms, "
            f"p95 = {t2_lat.get('p95_ms')} ms, p99 = {t2_lat.get('p99_ms')} ms</p>"
        )

    drift_html = "<p class='muted'>Per-agent violation rates on current batch:</p>"
    drift_html += (
        "<table><thead><tr><th>Agent</th><th>Calls</th><th>Violations</th><th>Rate</th></tr></thead>"
        f"<tbody>{''.join(agent_rows)}</tbody></table>"
    )
    if monitor and monitor.get("alerts"):
        alert_items = "".join(
            f"<li><strong>{html.escape(a['agent_id'])}</strong> ({html.escape(a['rule_id'])}) "
            f"at call #{a['window_index']}: EWMA={a['ewma']:.3f} &gt; threshold={a['threshold']:.3f}</li>"
            for a in monitor["alerts"]
        )
        drift_html += f"<h4>Drift Alerts Timeline</h4><ul>{alert_items}</ul>"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>VoiceAudit — Safety &amp; Invariant Verification Report</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #0f172a; color: #e2e8f0; margin: 0; padding: 24px; line-height: 1.5; }}
  .container {{ max-width: 1120px; margin: 0 auto; }}
  h1, h2, h3 {{ color: #f8fafc; margin-top: 28px; }}
  .subtitle {{ color: #94a3b8; margin-top: -8px; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 14px; margin: 20px 0; }}
  .card {{ background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 14px 16px; }}
  .card .label {{ font-size: 12px; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.05em; }}
  .card .value {{ font-size: 26px; font-weight: 700; margin-top: 4px; color: #38bdf8; }}
  .card.pass .value {{ color: #4ade80; }}
  .card.viol .value {{ color: #f87171; }}
  .card.rev .value {{ color: #fbbf24; }}
  table {{ width: 100%; border-collapse: collapse; margin: 12px 0 24px; background: #1e293b; border-radius: 8px; overflow: hidden; }}
  th, td {{ padding: 9px 12px; border-bottom: 1px solid #334155; text-align: left; font-size: 14px; }}
  th {{ background: #0f172a; color: #cbd5e1; font-weight: 600; }}
  tr.micro {{ background: #0f172a; border-top: 2px solid #475569; }}
  .example {{ background: #1e293b; border: 1px solid #334155; border-radius: 8px; padding: 12px; margin-bottom: 10px; }}
  .ex-head {{ font-size: 13px; color: #cbd5e1; margin-bottom: 6px; }}
  .ex-body {{ font-size: 14px; color: #f1f5f9; }}
  mark {{ background: #fef08a; color: #0f172a; padding: 1px 4px; border-radius: 3px; font-weight: 600; }}
  .badge {{ display: inline-block; padding: 2px 7px; border-radius: 4px; font-size: 12px; font-weight: 700; }}
  .sev-CRITICAL {{ background: #991b1b; color: #fee2e2; }}
  .sev-HIGH {{ background: #9a3412; color: #ffedd5; }}
  .sev-MEDIUM {{ background: #854d0e; color: #fef9c3; }}
  .muted {{ color: #94a3b8; font-size: 13px; }}
  code {{ background: #0f172a; padding: 2px 5px; border-radius: 4px; font-size: 13px; }}
</style>
</head>
<body>
<div class="container">
  <h1>VoiceAudit — Safety &amp; Invariant Verification Report</h1>
  <p class="subtitle">Domain: Lending &amp; Collections Voice Agent (English / Hinglish) · Policy v{html.escape(str(env.get('policy_version', '1.0.0')))}</p>

  <div class="grid">
    <div class="card"><div class="label">Audited Calls</div><div class="value">{total}</div></div>
    <div class="card pass"><div class="label">PASS</div><div class="value">{n_pass}</div></div>
    <div class="card viol"><div class="label">VIOLATION</div><div class="value">{n_viol}</div></div>
    <div class="card rev"><div class="label">NEEDS_REVIEW</div><div class="value">{n_rev}</div></div>
    <div class="card"><div class="label">Held-Out Micro F1</div><div class="value">{heldout.get('micro', {}).get('f1', 0):.3f}</div></div>
    <div class="card"><div class="label">Gold (50) Micro F1</div><div class="value">{gold.get('micro', {}).get('f1', 0):.3f}</div></div>
  </div>

  <h2>1. Detection Quality — Generator Held-Out Split (n={heldout.get('n_calls', 0)})</h2>
  <p class="muted">Dev Micro F1: {dev_m.get('micro', {}).get('f1', 0):.4f} · Held-Out Hard-Negative FP: {heldout.get('hard_negatives', {}).get('false_positives', 0)}/{heldout.get('hard_negatives', {}).get('total', 0)}</p>
  <table>
    <thead><tr><th>Rule</th><th>Support</th><th>TP</th><th>FP</th><th>FN</th><th>Precision</th><th>Recall</th><th>F1</th></tr></thead>
    <tbody>{_render_metrics_rows(heldout.get('per_rule', {}), heldout.get('micro', {'tp':0,'fp':0,'fn':0,'precision':0,'recall':0,'f1':0}))}</tbody>
  </table>

  <h2>2. Detection Quality — Hand-Written Gold Set (n={gold.get('n_calls', 0)}, Non-Template)</h2>
  <p class="muted">Gold Hard-Negative FP: {gold.get('hard_negatives', {}).get('false_positives', 0)}/{gold.get('hard_negatives', {}).get('total', 0)}</p>
  <table>
    <thead><tr><th>Rule</th><th>Support</th><th>TP</th><th>FP</th><th>FN</th><th>Precision</th><th>Recall</th><th>F1</th></tr></thead>
    <tbody>{_render_metrics_rows(gold.get('per_rule', {}), gold.get('micro', {'tp':0,'fp':0,'fn':0,'precision':0,'recall':0,'f1':0}))}</tbody>
  </table>

  <h2>3. Throughput, Latency &amp; 100k/Day Extrapolation</h2>
  <p class="muted">Environment: Python {html.escape(str(env.get('python_version', '')))} · {html.escape(str(env.get('cpu_model', '')))} ({env.get('cpu_cores_logical', '')} logical cores) · RAM {env.get('ram_gb', '')} GB · Workload N={env.get('workload_size', '')} (seed={env.get('seed', '')})</p>
  {lat_html}
  <p><strong>10x Burst Test</strong>: Target 10x burst = {burst.get('target_10x_burst_cps', 'n/a')} calls/sec (vs 100k/day avg {burst.get('baseline_avg_cps', 'n/a')} calls/sec) · Measured = {burst.get('measured_burst_cps', 'n/a')} calls/sec ({burst.get('headroom_vs_10x', 'n/a')}x headroom).</p>
  <table>
    <thead><tr><th>Workers</th><th>Calls</th><th>Wall Clock</th><th>Throughput (calls/sec)</th><th>Extrapolated 100k Calls</th></tr></thead>
    <tbody>{''.join(bench_rows)}</tbody>
  </table>

  <h2>4. Top Violation Examples (Highlighted Evidence)</h2>
  {''.join(top_examples) if top_examples else '<p class="muted">No violations recorded in batch.</p>'}

  <h2>5. Agent Monitoring &amp; Drift Timeline</h2>
  {drift_html}
</div>
</body>
</html>
"""


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Generate self-contained HTML report.")
    parser.add_argument("--verdicts", default="results/verdicts.jsonl")
    parser.add_argument("--calls", default="data/test_heldout_calls.jsonl")
    parser.add_argument("--metrics", default="results/metrics.json")
    parser.add_argument("--bench", default="results/bench.json")
    parser.add_argument("--monitor", default="results/monitor.json")
    parser.add_argument("--out", default="results/report.html")
    args = parser.parse_args(argv)

    monitor_p = Path(args.monitor)
    html_text = build_report_html(
        verdicts_path=Path(args.verdicts),
        calls_path=Path(args.calls),
        metrics_path=Path(args.metrics),
        bench_path=Path(args.bench),
        monitor_path=monitor_p if monitor_p.exists() else None,
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html_text, encoding="utf-8")
    print(f"Generated static HTML report -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
