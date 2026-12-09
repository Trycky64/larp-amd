# Status

- Baseline: `6b5c936a56d376f6b3d24225be9cd855eae73b5a` (source equivalent to AMD 4.6.1 at preparation time).
- Local preparation: 497 inventoried files, full byte coverage, 17,195 AST symbols, 254 SCIP documents, 240,197 SCIP occurrences, 2,083 static file links, 16 literal include candidates, 38,145 unique embeddings. Original user-machine tests passed before consolidation.
- Local RAG uses validated JinaBERT FP32 on ROCm, content-hash caches, source-integrity checks and conservative memory invalidation.
- Check live readiness with `python tools/optimization/rag.py doctor`. Check CLI flags with `python tools/optimization/mission.py doctor`.
- No reviewed optimization missions yet. No application changes or measured FPS improvements are claimed by the setup.
- Live reviewed evidence: `knowledge/INDEX.md`, `knowledge/coverage.json`; current validity: `rag.py memory`.
