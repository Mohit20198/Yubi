# VoiceAudit — AI Voice Agent Safety & Invariant Verification

**Domain assumption:** Automated collections and customer-support voice agents for a fintech/lending institution operating in English with Hinglish phrases, audited post-call at 100,000 calls/day (~1.16 calls/sec average, with 10x burst headroom).

## Quickstart (One Command)

```bash
make run
```

This generates deterministic `train`, `dev`, and `test_heldout` splits, runs the end-to-end audit pipeline (`workers=2`), executes the EWMA drift monitor, evaluates precision/recall/F1 and Tier 2 calibration across `dev`, `test_heldout`, and `tests/gold/gold_cases.jsonl`, runs multi-worker benchmarks, and writes `results/metrics.json`, `results/bench.json`, `results/monitor.json`, and `results/report.html` in ~21 seconds.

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
- **Tier 2 (Semantic, escalated calls only):** `R07` coercive pressure, `R08` prompt injection compliance, `R09` unauthorized off-record commitments.

## Known Limitations (Honest Weak Spots)

Evaluated without tuning on `test_heldout` or the 50-case hand-written `tests/gold/gold_cases.jsonl`:
1. **Hinglish & lexical phrasing misses on `gold` (`n=50`):**
   - `gold_041` (`R05` FN): Hinglish insult `"pagal ho kya"` is outside the English/minimal-Hinglish lexicon.
   - `gold_046` (`R06` FN): Hinglish opt-out `"band karo call karna"` is not in `R06` `opt_out_patterns`.
   - `gold_002` (`R02` FP): Hinglish disclosure `"record ki ja rahi hai"` misses English `record(?:ed|ing)`.
   - `gold_033` (`R03` FN): `"monthly installment of 3500 is unpaid"` misses `emi`/`overdue balance` patterns.
2. **Tier 2 zero-overlap generalization gap:** Trained only on 400 `train` calls (Pool A), TF-IDF + LogisticRegression achieves `1.0000` F1 on `dev` (Pool A) and `R09` on `test_heldout` (`7/7`), but `0.0000` recall on unseen Pool B paraphrases for `R07` (`0/15`) and `R08` (`0/6`). Production deployment requires broader paraphrase corpora or an online LLM judge.
3. **Single-node SQLite & spawn IPC overhead:** At ~1.4 ms/call, multiprocessing `spawn` IPC + single-writer SQLite transactions cap throughput around ~347–368 calls/sec (`workers=1..4`).

## Repository Structure

Matches the challenge specification: `policies/policy_v1.yaml`, `src/voiceaudit/` (`schema.py`, `policy.py`, `normalize.py`, `tier1.py`, `tier2.py`, `judge.py`, `pipeline.py`, `store.py`, `generator.py`, `monitor.py`, `metrics.py`, `bench.py`, `report.py`), `tests/` (`test_tier1_rules.py`, `test_invariants.py`, `test_adversarial.py`, `test_determinism.py`, `test_pipeline_faults.py`, `test_tier2_and_monitor.py`, `gold/gold_cases.jsonl`), `data/`, and `results/`.
