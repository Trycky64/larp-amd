Unit V00 (simple): initial verification of the VUMA memory-optimization mission.
Files to review: knowledge/vuma/V00.md (report), knowledge/vuma/STATE.md, tools/vuma/review.py (new review wrapper; check it waits for codex exit, validates schema, refuses failed/empty verdicts).
Evidence to check: benchmarks/VUMA/baseline/play.log (strip ANSI escapes; parse lines "N fps, M ms/frame (P ms preparing: copies C ms X MB; G ms on the GPU; ...)" and "times between presents ... longest" and "waited for its pipeline in play ms="), benchmarks/VUMA/baseline/system.log, crates/larp-hle/src/modules/gameinput/script.rs:1-23, crates/larp-gpu/src/host.rs:13978-14095, git state (HEAD 5bb872e vs upstream/main 6b5c936).
The installations under %LOCALAPPDATA% are outside the repo; you may read them if the sandbox allows, otherwise check only repo-verifiable claims and say so.
Verify the numeric claims (medians, counts 13/20, 16 waits / 15.7 s) and that hypotheses are labelled as hypotheses. knowledge/missions/M03.json must be untouched and not presented as approved.

Round 2 — corrections after review V00-r1 (knowledge/vuma/reviews/V00-r1.json):
- All baseline statistics are now produced by the deterministic script tools/vuma/logstats.py (definitions in its docstring: world filter = draws/frame >= 1000, statistics.median, window attribution by timestamp only, spike windows counted from the first world record on). Its output is stored in benchmarks/VUMA/baseline/stats.json. Please re-run it and check the report against it: 313 records total vs 296 world records is now explicit; the 47.2 ms all-records median is mentioned separately.
- 19 spike windows (>400 ms) from the first world record; 13 contain >=1 wait by timestamp; no causation claimed. The earlier "302/20/13" counts used an arbitrary 23:54:05 cut-off and are removed.
- H1/H2 rewritten as open hypotheses with the test that would decide them; no GPU-bound claim.
- review.py now writes metadata for FAILED/INVALID outcomes too.

Round 3 — corrections after V00-r2: the non-reproducible 47.2 ms all-records parenthetical is removed; the copy statement is now qualified as the layer's own copy counter whose coverage of all RAM<->VRAM traffic is not established (to be checked in V02/V03). review.py: stdout reconfigured to UTF-8 (round 2 printed the verdict but crashed on a non-cp1252 character after archiving).

Round 4 — after V00-r3: the "no memory-related warning" claim is replaced by: 4 WARN lines in the ANSI-stripped log; the only memory-related one is the said-once larp_gpu::regions warning at 00:09:17 (len=388), which lies in no spike window.
