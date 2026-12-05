Submission Header: Problem 4 – AI Voice Agent Safety & Invariant Verification
Candidate Name: [Full Name]
Institution & Roll Identifier: [College Name | Roll Number]
GitHub Repository Link: [URL]
Target Commit Hash: [SHA]

### 1. Problem Definition
Autonomous lending and collections voice agents handling 100,000 daily calls (~1.16 calls/sec average, >11.5 calls/sec at 10x bursts) require continuous post-call auditing against regulatory, PII, consent, and safety policies. Keyword matching alone fails under ASR noise, obfuscated digits, negation, and adversarial callers, while LLM-only auditing is too slow and non-deterministic. The system must audit 100% of calls deterministically, fail closed on faults, prevent duplicate or dropped verdicts, and detect behavioral drift.

### 2. Solution Approach with Usecase
A borrower receives an English/Hinglish collections call. VoiceAudit ingests the transcript JSONL, validates schema/size bounds, normalizes obfuscations (`normalize.py`), and executes six config-driven Tier 1 deterministic rules (`R01–R06`) on 100% of calls. Only calls containing semantic risk cues, caller prompt-injection cues, or low-confidence Tier 1 matches escalate to Tier 2 (`R07–R09`: TF-IDF + LogisticRegression trained strictly on `train`), with borderline probabilities routed to a pluggable offline `judge.py` stub. Key trade-off: deterministic rules guarantee explainable zero-sampling safety coverage on `R01–R06`, reserving probabilistic checks for nuanced coercion/injection (`R07–R09`).

### 3. User Interface Design
VoiceAudit outputs an audit CLI summary plus a self-contained static HTML dashboard (`results/report.html`, zero external CDNs). Operators inspect KPI cards (`PASS`, `VIOLATION`, `NEEDS_REVIEW`), side-by-side per-rule Precision/Recall/F1 tables for the generator held-out split (`n=300`) and hand-written gold set (`n=50`), latency/throughput tables, violation snippets with matched `evidence_span` highlighted, and per-agent EWMA drift alerts.

### 4. System Architecture & Technical Approach
1. **Normalization**: Strips Unicode `Cf`/zero-width characters, applies NFKC + Cyrillic/Greek homoglyph folding, expands `double`/`triple` and English/Hindi digit-words (`>=3`-digit runs), and stitches cross-turn digit chunks while excluding reference prefixes (`REF`, `TXN`, `CASE`) and currency markers.
2. **Tier 1 (`tier1.py`)**: Compiled YAML regex/state-machine checks: Luhn-validated cards, phone/Aadhaar/PAN/account (`R01`), opening AI+recording disclosure (`R02`), post-customer verification ordering (`R03`), clause-scoped negation safety including `nor`/`neither` (`R04`), profanity/threats (`R05`), and opt-out/call-hours (`R06`).
3. **Tier 2 & Judge (`tier2.py`, `judge.py`)**: Three binary TF-IDF (1–2 gram) + balanced `LogisticRegression` models; predictions within `|p - threshold| <= 0.12` invoke `judge.py` (offline stub by default).
4. **Ledger & Monitor (`store.py`, `monitor.py`)**: SQLite WAL pairs `ingested(call_id, payload_hash)` and `verdicts(call_id)` in one transaction. An EWMA detector (`alpha=0.25`) flags sudden per-agent rule spikes.

### 5. Invariants, Concurrency & Edge Conditions
Twenty-seven automated pytest/Hypothesis tests prove: (1) **Exactly-once** via `call_id` primary key + SHA-256 `payload_hash` (identical retries return cached verdicts; conflicting payloads for the same `call_id` flag `NEEDS_REVIEW`); (2) **No silent drops** (`ingested_count == verdict_count`); (3) **Fail-closed** on malformed payloads, bad/out-of-order timestamps, `>200` turns, exceptions, and worker timeouts (`NEEDS_REVIEW`); (4) **Determinism** across `workers=1` vs `4` via `call_id` sorting; (5) **Monotonicity** (Tier 2 cannot remove Tier 1 `CRITICAL`/`HIGH`); (6) **Policy-driven** YAML reloads; (7) **100% Tier 1 coverage**; (8) **Spec zero-FN**; (9) **Negation safety**.

### 6. Empirical Benchmarks & Performance Metrics
Measured on Apple M2 (8 logical cores), 16 GB RAM, Python 3.9.6 (`results/bench.json`, `results/metrics.json`; `make run` wall-clock `21.48s`):
- **Latency (`N=1000`, seed `4242`)**: Tier 1 only `p50=1.14ms`, `p95=1.39ms`, `p99=1.54ms`; Tier 1+2 `p50=1.28ms`, `p95=2.34ms`, `p99=2.51ms`.
- **Throughput (`N=1000`, Tier 1+2)**: `workers=1`: `367.90 calls/sec` (extrapolated 100k: `4.53 min`); `workers=2`: `355.25 calls/sec` (`4.69 min`); `workers=4`: `347.21 calls/sec` (`4.80 min`). 10x burst (`11.57 calls/sec` target): `353.17 calls/sec` (`30.51x` headroom).
- **Detection Quality**:
  - `dev` (`n=200`, Pool A): Micro `P=1.0000`, `R=1.0000`, `F1=1.0000`, Hard-Neg FP `0/61`, ECE `0.0342`.
  - `test_heldout` (`n=300`, Pool B): Tier 1 (`R01–R06`) `F1=1.0000` (`0` FN/FP); `R09` `F1=1.0000` (`7/7`), `R07` `0/15`, `R08` `0/6` (zero-overlap Pool B paraphrases); Micro `P=1.0000`, `R=0.8279`, `F1=0.9058`, Hard-Neg FP `0/72`, ECE `0.0234`.
  - `gold_50_handwritten` (`n=50`, non-template): `R01=1.00`, `R02=0.91`, `R03=0.89`, `R04=1.00`, `R05=0.89`, `R06=0.89`; Micro `P=0.9667`, `R=0.9062`, `F1=0.9355`, Hard-Neg FP `0/11` (3 Hinglish/lexical FNs, 1 Hinglish FP).

### 7. Trade-Off Analysis & Scalability Limits
Adding workers (`367.9 -> 347.2 calls/sec`) degrades single-node throughput due to `spawn` pickling overhead on sub-2ms calls and single-writer SQLite transaction serialization. At 10x–100x scale (1M–10M calls/day) or with LLM judges (~500ms/call), regex CPU, Tier 2 inference, and SQLite lock contention break first. **Remediation**: Kafka partitioned by `call_id` -> stateless worker autoscaling -> batched Tier 2/LLM microservice with response cache -> Postgres/ClickHouse batched ledger writes, plus a `NEEDS_REVIEW` dead-letter queue for replay.

### 8. AI Assistance Audit Log
AI coding assistance (Antigravity) drafted modules and tests; all invariants and metrics were verified empirically. Two genuine AI flaws logged in `AI_AUDIT_NOTES.md`: (1) `R01` split-turn checking joined turns as raw strings so filler words between digit halves caused `8/8` `R01_split` FNs on `dev` (`0.7778` recall), fixed via cross-turn digit-chunk stitching excluding currency/reference prefixes; (2) `generator.py` `R06_opt_out_ignored` appended an unverified `due` turn without an `R03` label (`dev` R03 precision `0.6364`), fixed by emitting a non-sensitive continuation.
