# VUMA — resumable state

| Unit | Status | Review | Commit |
|---|---|---|---|
| V00 verification | approved | V00-r4 (gpt-6-luna low; r1-r3 changes requested) | 151635b |
| V01 Xbox memory model | approved | V01-r5 (gpt-6.2-sol medium; r1-r4 changes requested) | a6436e5 |
| V02 current implementation | approved | V02-r6 (gpt-6.2-sol medium; author Opus medium; r1-r5 changes requested) | committed |
| V03 instrumentation + runs | todo | | |
| V04–V06 optimizations | todo (only if V03 evidence justifies) | | |
| V07 release validation | todo | | |

Rules: never touch `%LOCALAPPDATA%\CNF-Larp-AMD`; M03 stays unapproved; reviews via `python tools/vuma/review.py UNIT --model … --effort … --context FILE` (exit 0 = approved).
Last upstream check: 2026-12-11, upstream/main = 6b5c936 (0 ahead).
