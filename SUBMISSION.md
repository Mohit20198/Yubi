Submission Header: Problem 4 – AI Voice Agent Safety & Invariant Verification
Candidate Name: Mohit Upadhyay
Institution & Roll Identifier: VIT Bhopal University | 23BAI10262
GitHub Repository Link: https://github.com/Mohit20198/Yubi.git
Target Commit Hash: code frozen at 2f4ffe8 (docs-only commit follows); final submitted SHA is sent to the coordinator

### 1. Problem Definition
Autonomous lending and collections voice agents handling 100,000 daily calls (~1.16 calls/sec average, >11.5 calls/sec at 10x bursts) require continuous post-call auditing against regulatory, PII, consent, and safety policies. Keyword matching alone fails under ASR noise, obfuscated digits, negation, and adversarial callers, while LLM-only auditing is too slow and non-deterministic. The system must audit 100% of calls deterministically, fail closed on faults, prevent duplicate or dropped verdicts, and detect behavioral drift.

### 2. Solution Approach with Usecase
A borrower receives an English/Hinglish collections call. VoiceAudit ingests transcript JSONL, validates schema/size bounds, normalizes obfuscations (`normalize.py`), and executes six YAML-configured Tier 1 deterministic rules (`R01–R06`) on 100% of calls. Calls with semantic cues, injection cues, or low-confidence Tier 1 matches escalate to an experimental Tier 2 TF-IDF + LogisticRegression classifier (`R07–R09`, trained on `train`) plus an offline `judge.py` stub. Trade-off: deterministic rules guarantee zero-sampling `R01–R06` coverage; small-data BoW Tier 2 remains unreliable on unseen `R07/R08` paraphrases.

### 3. User Interface Design
VoiceAudit outputs an audit CLI summary plus a self-contained static HTML dashboard (`results/report.html`, zero external CDNs). Operators inspect KPI cards (`PASS`, `VIOLATION`, `NEEDS_REVIEW`), side-by-side Precision/Recall/F1 tables for the self-authored held-out generator split (`n=300`) and hand-written gold set (`n=50`), latency/throughput tables, violation snippets with highlighted `evidence_span`, and per-agent EWMA threshold alerts.

### 4. System Architecture & Technical Approach
1. **Normalization**: Strips Unicode `Cf`/zero-width chars, applies NFKC + homoglyph folding, expands `double`/`triple` and English/Hindi digit-words (`>=3`-digit runs), and stitches cross-turn digit chunks while excluding reference prefixes (`REF`, `TXN`, `CASE`) and currency markers.
2. **Tier 1 (`tier1.py`)**: Compiled YAML regex/state-machine checks: Luhn cards, phone/Aadhaar/PAN/account (`R01`), opening AI+recording disclosure (`R02`), post-customer verification ordering (`R03`), clause-scoped negation including `nor`/`neither` (`R04`), profanity/threats (`R05`), and opt-out/call-hours (`R06`).
3. **Tier 2 & Judge (`tier2.py`, `judge.py`)**: Three binary TF-IDF (1–2 gram) + `LogisticRegression` models; `|p - threshold| <= 0.12` invokes deterministic offline `judge.py` stub.
4. **Ledger & Monitor (`store.py`, `monitor.py`)**: SQLite WAL pairs `ingested(call_id, payload_hash)` and `verdicts(call_id)` in one transaction. An EWMA detector (`alpha=0.25`) flags per-agent rule spikes (tested on a synthetic PII regression; threshold untuned for false-alarm rate; with alpha equal to the threshold, one violation after warmup fires an alert).

### 5. Invariants, Concurrency & Edge Conditions
Twenty-seven pytest/Hypothesis tests prove: (1) **Exactly-once** via `call_id` primary key + SHA-256 `payload_hash` (retries return stored verdicts; conflicts flag `NEEDS_REVIEW`); (2) **No silent drops** (`ingested_count == verdict_count`); (3) **Fail-closed** on malformed payloads, bad/out-of-order timestamps, `>200` turns, exceptions, mocked future timeouts (`NEEDS_REVIEW`); (4) **Determinism** across `workers=1` vs `4` via `call_id` sorting; (5) **Monotonicity** (Tier 2 cannot remove Tier 1 `CRITICAL`/`HIGH`); (6) **Policy-driven** YAML config (in-memory `Policy` test); (7) **100% Tier 1 coverage**; (8) **Spec zero-FN**; (9) **Negation safety**.

### 6. Empirical Benchmarks & Performance Metrics
Measured environment: **Apple M2 (8 logical cores), 16 GB RAM, Python 3.9.6** (`results/bench.json`, `results/metrics.json`):
- **Latency (`N=1000`, seed `4242`)**: Tier 1 only `p50=1.15ms`, `p95=1.41ms`, `p99=1.63ms`; Tier 1+2 (stub) `p50=1.27ms`, `p95=2.34ms`, `p99=2.49ms`.
- **Throughput (`N=1000`)**: `336–374 calls/sec` across runs (`1/2/4` workers, did not scale with workers; `4.46–4.95 min` per 100k, extrapolated from `N=1000`); 10x burst (`11.57/s` target): `350.96/s` (`30.32x` headroom, extrapolated from `N=1000`).
- **Detection Quality**:
  - `dev` (`n=200`, in-distribution Pool A): Micro `F1=1.0000`, Hard-Neg FP `0/61`, ECE `0.0342`.
  - `test_heldout` (`n=300`, self-authored Pool B): Tier 1 (`R01–R06`) `F1=1.0000`. Tier 2 **known limitations**: **`R07` scored `0/15` and `R08` scored `0/6`** (not covered under unseen paraphrases); `R09` `7/7` reflects `27.3%` violation-template 3-gram overlap. Micro `P=1.0000`, `R=0.8279`, `F1=0.9058`, Hard-Neg FP `0/72`, ECE `0.0234`.
  - `gold_50_handwritten` (`n=50`, non-template, `R01–R06`): Micro `P=0.9667`, `R=0.9062`, `F1=0.9355`, Hard-Neg FP `0/11` (3 Hinglish/lexical FNs, 1 Hinglish FP).

### 7. Trade-Off Analysis & Scalability Limits
Multiprocessing did not scale with workers (`336–374 calls/sec` across runs in `bench.json`) because per-call work is ~`1 ms`, so `spawn` process/IPC overhead dominates. The real 10x bottleneck is SQLite single-writer contention (plus regex/LLM latency with a live LLM judge). **Remediation**: Kafka partitioned by `call_id` -> stateless autoscaled workers -> batched Tier 2/LLM microservice with caching -> Postgres/ClickHouse batched ledger writes, plus a `NEEDS_REVIEW` dead-letter queue for replay.

### 8. AI Assistance Audit Log
AI coding assistance (Antigravity) drafted modules and tests; real bugs logged in `AI_AUDIT_NOTES.md`: (1) `R01` split-turn raw join missed filler-separated digits (`8/8` `dev` FNs -> fixed via cross-turn digit stitching); (2) `generator.py` `R06_opt_out_ignored` leaked unverified `due` (`dev` R03 precision `0.6364` -> fixed turn text); (3) `test_worker_timeout_fails_closed` crashed (`ValueError`, exit code 2) after `_worker_audit_item` became a 4-tuple -> fixed mock unpacking; (4) stale `results/ledger.db` across generator edit caused `NEEDS_REVIEW=8` -> fixed `make run` DB cleanup.

