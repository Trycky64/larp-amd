# Local RAG / mission runner

From the repository root, with the original `.venv`, local model files and ROCm Python in `~/crypto-ai/.venv-win` (override via `LARP_GPU_PYTHON`):

```powershell
python tools/optimization/rag.py doctor
python tools/optimization/rag.py search "GPU memory lifetime" --budget 4000
python tools/optimization/rag.py deps crates/larp-gpu/src/resource.rs
python tools/optimization/rag.py refs hand_out_resource
python tools/optimization/rag.py read crates/larp-gpu/src/resource.rs --start-line 100 --end-line 140
python tools/optimization/rag.py refresh
python tools/optimization/rag.py memory
python tools/optimization/mission.py batch --limit 1 --commit
```

`refresh` regenerates SCIP and the source SQLite database only when source content changes (or `--force`); it reuses per-file token plans and cached vectors by exact hashes. Original source bytes are never edited by the indexer. A failed/interrupted refresh must be resumed before indexed search. Direct `read` can read changed working-tree files. Cache databases and models stay outside Git. Only the original ROCm runtime is supported for vector queries; no packages are installed into Crypto-AI.

`mission.py run --id M07 --module larp-gpu --kind code --tier complex --task "specific task" --commit` executes one scoped mission. `batch --commit` executes the remaining initial analysis queue. A clean `optimization` worktree is required. The runner fetches upstream, refreshes the index, invokes Claude, validates report structure/evidence, invokes Codex read-only, revises at most once by default, then publishes approved memory and optionally commits locally. It never pushes. A failure leaves worktree and logs for inspection; no automatic reset. CLI flags are checked without inference by `mission.py doctor`; actual authenticated agent execution must be tested separately. The permitted shell commands are deliberately limited, and a missing permission may block a mission.

Config: `.agents/config.json`. Claude tiers are Haiku low / Sonnet medium / Opus medium / Opus high. Reviewer uses the previously configured `gpt-6-sol` alias with low/medium/medium/high effort; change the simple-tier reviewer alias to Luna only if verified locally. No Astra/xhigh/max. A context budget is local-tokenizer based, not a hard provider quota. `max_turns` is applied only if supported by Claude CLI help.

Persistent memory records verified evidence ranges, reviewed findings and decisions. Any source snapshot change marks earlier reports non-current; stored dependency hashes identify known impacted files. Partial SCIP coverage means unaffected reports on a new snapshot are still unverified, not silently trusted. Coverage records evidence, not proof of exhaustive understanding. Review and application benchmarks are separate gates.
