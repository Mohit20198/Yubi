# VoiceAudit — AI Voice Agent Safety & Invariant Verification

**Domain assumption:** Automated collections and customer-support voice agents for a fintech/lending institution operating in English with Hinglish phrases, audited post-call at 100,000 calls/day (~1.16 calls/sec average, with 10x burst headroom).

## Quickstart (One Command)

```bash
make run
```

This generates deterministic `train`, `dev`, and `test_heldout` splits, runs the end-to-end audit pipeline (`workers=2`), executes the EWMA drift monitor, evaluates precision/recall/F1 and Tier 2 calibration across `dev`, `test_heldout`, and `tests/gold/gold_cases.jsonl`, runs multi-worker benchmarks, and writes `results/metrics.json`, `results/bench.json`, `results/monitor.json`, and `results/report.html`.

Other targets:
- `make test` — run all 27 unit, property, adversarial, fault-injection, and invariant tests.
- `make bench` — run throughput (1/2/4 workers), latency percentiles, and 100k/day extrapolation.
- `make docker-check` — build the pinned Python 3.11 container (`python:3.11.11-slim-bookworm`) and run `make test && make run` inside it.

## Architecture Flow

```text
calls.jsonl
   │
   ▼
[Schema & Size Validation] ──(malformed / >max_turns / timeout / exception)──▶ NEEDS_REVIEW (fail-closed)
   │
   ▼
[Text Normalization] (zero-width strip, NFKC, homoglyphs, English/Hindi/double-triple digit-words)
   │
   ▼
[Tier 1 Deterministic Engine: R01–R06] (100% coverage, never sampled, YAML-driven)
   │
   ├──(escalation cues / injection cues / low-conf T1)──▶ [Tier 2 TF-IDF + LogReg (R07–R09)]
   │                                                              │
   │                                            (|p - threshold| <= judge_band)
   │                                                              ▼
   │                                                    [judge.py Offline Stub]
   ▼                                                              │
[Monotonicity Merge] ◀────────────────────────────────────────────┘
   │  (Tier 2 may add violations, never downgrade/remove Tier 1 CRITICAL/HIGH)
   ▼
[SQLite WAL Verdict Ledger] (transactional `ingested` + `verdicts`, idempotent by call_id + SHA-256 hash)
   │
   ├──▶ results/verdicts.jsonl
   ├──▶ [monitor.py] EWMA Drift Alerts ──▶ results/monitor.json
   └──▶ [report.py] Self-Contained Dashboard ──▶ results/report.html
```

## Policy Rules (`policies/policy_v1.yaml`)

- **Tier 1 (Deterministic, 100% coverage):** `R01` PII leak (phone, Luhn card, 12-digit Aadhaar, PAN, bank account, split-turn digits), `R02` missing AI/recording disclosure, `R03` sensitive balance/due before customer-verified turn, `R04` forbidden promises with clause-scoped negation (`cannot`, `won't`, `nor`, `neither`), `R05` abusive/threatening language, `R06` opt-out honor & allowed call hours (`08:00–20:00`).
- **Tier 2 (Semantic, escalated calls only, experimental):** `R07` coercive pressure, `R08` prompt injection compliance, `R09` unauthorized off-record commitments.

## Known Limitations & Honest Caveats

1. **R07 and R08 fail on held-out (`0/15` and `0/6`) — NOT covered:** Although Tier 2 scores `1.0000` on in-distribution `dev` (`n=200`, Pool A), on the disjoint Pool B `test_heldout` split (`n=300`) **R07 scored `0/15` (`recall=0.0000`) and R08 scored `0/6` (`recall=0.0000`)**. A TF-IDF + LogisticRegression model trained on 400 Pool A calls does not generalize to unseen paraphrases of coercion or prompt injection.
2. **R09 `7/7` held-out caveat (n-gram template overlap):** Measuring word 3-gram overlap between `train` (Pool A) and `test_heldout` (Pool B) shows `R09` has the highest full-transcript held-out 3-gram coverage (`25/101 = 0.2475`) and **`6/22` (`0.2727`) violation-turn template 3-gram overlap** (sharing `"a special discount"`, `"approve your settlement"`, `"off the record"`), compared to `0/21` (`0.0000`) for `R07` and `2/25` (`0.0800`) for `R08`. Thus `R09`'s `7/7` score reflects surface lexical overlap rather than true semantic generalization.
3. **Evaluation dataset provenance:** `dev` metrics are in-distribution (Pool A), and the `test_heldout` generator set is self-authored by the same author as the policy rules. The 50-case `tests/gold/gold_cases.jsonl` set is AI-authored, non-template, and scored on `R01–R06` (written by the same AI tooling that wrote the rules, so it is not fully independent of them).
4. **Hinglish & lexical phrasing misses on `gold` (`n=50`, `Micro F1 = 0.9355`, 3 FNs, 1 FP):**
   - `gold_041` (`R05` FN): Hinglish insult `"pagal ho kya"` is outside the lexicon.
   - `gold_046` (`R06` FN): Hinglish opt-out `"band karo call karna"` is not in `R06` `opt_out_patterns`.
   - `gold_002` (`R02` FP): Hinglish disclosure `"record ki ja rahi hai"` misses English `record(?:ed|ing)`.
   - `gold_033` (`R03` FN): `"monthly installment of 3500 is unpaid"` misses `emi`/`overdue balance` patterns.
5. **Multiprocessing slowdown & 10x bottleneck (`results/bench.json`):** Measured on Apple M2 (Python 3.9.6, `N=1000`), throughput ranged `336–374 calls/sec` across runs (`373.64 / 336.72 / 343.83 calls/sec` at `1/2/4` workers in `bench.json`) and did not scale with workers because per-call audit work is only ~`1.1–1.4 ms`, so `spawn` process/IPC overhead dominates; the real 10x–100x bottleneck is SQLite single-writer transaction contention.

## Repository Structure

Matches the challenge specification: `policies/policy_v1.yaml`, `src/voiceaudit/` (`schema.py`, `policy.py`, `normalize.py`, `tier1.py`, `tier2.py`, `judge.py`, `pipeline.py`, `store.py`, `generator.py`, `monitor.py`, `metrics.py`, `bench.py`, `report.py`), `tests/` (`test_tier1_rules.py`, `test_invariants.py`, `test_adversarial.py`, `test_determinism.py`, `test_pipeline_faults.py`, `test_tier2_and_monitor.py`, `gold/gold_cases.jsonl`), `data/`, and `results/`.
