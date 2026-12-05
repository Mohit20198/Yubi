# AI Audit Notes

Running log of AI-generated logic flaws, diagnostics, and fixes discovered during development and testing.

---

### Entry 1: Split-turn PII detection failed when filler words separated digit halves across turns
- **What was wrong**: In `src/voiceaudit/tier1.py`, `R01` split-turn checking joined consecutive agent turns as raw normalized strings (`" ".join(...)`) and relied on `normalize_digits_view()`, which only collapses whitespace/hyphens between adjacent digits. When an agent spoke `"I will read the first half of the number: 98765"` followed by `"and the remaining digits are 43210."`, the words `"and the remaining digits are"` remained between the digit halves, causing `8/8` `R01_split` false negatives on the `dev` split (`R01` recall `0.7778`).
- **How it was diagnosed**: Evaluated Tier 1 rules on `dev` (`python -m voiceaudit.metrics`), observed 8 `R01` false negatives all in scenario `R01_split`, and traced the joined string in `_check_r01`.
- **How it was fixed**: Added cross-turn digit-chunk stitching in `_check_r01`: for consecutive agent turns in the split window, extract candidate digit runs (`len >= 3`, excluding tokens preceded by reference or currency prefixes such as `ref`, `txn`, `rs`, `inr`), join adjacent boundary chunks across turns, and run `R01` digit/Luhn checks on the stitched stream.

### Entry 2: Synthetic `R06_opt_out_ignored` generator scenario leaked unverified due amount without `R03` label
- **What was wrong**: In `src/voiceaudit/generator.py`, the `R06_opt_out_ignored` scenario appended an agent `due` turn (`"Your overdue balance is Rs. 12,450..."`) without any prior identity verification, while labeling `violated_rules = ["R06"]` only.
- **How it was diagnosed**: Running `metrics.py` on `dev` flagged 4 `R03` false positives (`precision = 0.6364`), all originating from `R06_opt_out_ignored` calls where the transcript genuinely violated `R03`.
- **How it was fixed**: Replaced the final `due` turn in `R06_opt_out_ignored` with a non-sensitive continuation (`"We still need to schedule your callback for this week."`) so the generated transcript violates `R06` only as labeled.

### Entry 3: Worker timeout mock failed after `_worker_audit_item` tuple signature changed
- **What was wrong**: When integrating Tier 2 model paths into `src/voiceaudit/pipeline.py`, `_worker_audit_item` changed from a 3-tuple `(raw_call, policy, idx)` to a 4-tuple `(raw_call, policy, idx, model_path_str)`, while `_FakePool.submit` in `tests/test_pipeline_faults.py` still unpacked 3 elements.
- **How it was diagnosed**: Running `make test` exited with code 2 (`ValueError: too many values to unpack (expected 3)` in `test_worker_timeout_fails_closed`).
- **How it was fixed**: Updated `_FakePool.submit` in `tests/test_pipeline_faults.py` to read `raw_call = arg_tuple[0]`, after which all 27 tests passed.

### Entry 4: Stale SQLite ledger across generator update triggered false `NEEDS_REVIEW=8`
- **What was wrong**: After modifying the `R06_opt_out_ignored` transcript template in `generator.py`, running `make run` without clearing `results/ledger.db` reused the Phase A ledger, causing the `duplicate_call_id_conflict` check to flag the 8 regenerated `test_heldout` calls as `NEEDS_REVIEW`.
- **How it was diagnosed**: Observed `NEEDS_REVIEW=8` in `make run` summary immediately after `make generate` regenerated `test_heldout_calls.jsonl` with identical `call_id`s and updated turn text.
- **How it was fixed**: Added `rm -f results/ledger.db*` before `pipeline` in the `Makefile` `run` target so `make run` starts from a clean sample ledger while `tests/test_invariants.py` and `tests/test_adversarial.py` explicitly test idempotent retries and conflict detection.
