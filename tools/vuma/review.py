"""Independent read-only Codex review of one VUMA work unit.

usage: python tools/vuma/review.py UNIT --model gpt-6.2-sol --effort medium --context FILE

Runs `codex exec` in a read-only sandbox, waits for the process to exit, validates the
structured verdict with the same schema/validator as tools/optimization/mission.py and
archives prompt, stdout/stderr, metadata (every outcome) and the verdict (when produced) under knowledge/vuma/reviews/. Exit code:
0 approved, 2 changes requested, 1 failure (no usable verdict: never treated as approval).
"""
import argparse, json, subprocess, sys, datetime as dt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools' / 'optimization'))
from mission import SCHEMA, validate_review  # noqa: E402

OUT = ROOT / 'knowledge' / 'vuma' / 'reviews'
ALLOWED_MODELS = {'gpt-6.2-sol', 'gpt-6-luna'}
ALLOWED_EFFORTS = {'low', 'medium', 'high'}

PREAMBLE = """You are an independent reviewer (read-only). Repository: {root}, branch optimization, HEAD {head}.
Unit under review: {unit}. Verify claims against exact source, git history and the files named below; do not trust the author.
Check as applicable: functional correctness, memory coherence, CPU/GPU races, aliasing, barriers/fences, resource lifetime,
deadlocks, performance and graphical regressions, measurement validity, and duplication of upstream (upstream/main) work.
Do not modify files, do not run the game, do not commit. RAG (python tools/optimization/rag.py) is optional; source wins.
Return APPROVED with zero findings only if the unit is correct and its claims are supported; otherwise CHANGES_REQUESTED
with actionable findings (path and line when applicable; line 0 if none).

--- Author context ---
"""


def main():
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    p = argparse.ArgumentParser()
    p.add_argument('unit')
    p.add_argument('--model', required=True)
    p.add_argument('--effort', required=True)
    p.add_argument('--context', required=True)
    a = p.parse_args()
    if a.model not in ALLOWED_MODELS or a.effort not in ALLOWED_EFFORTS:
        sys.exit(f'refused model/effort {a.model}/{a.effort}')
    ctx = Path(a.context).read_text(encoding='utf-8')
    if not ctx.strip():
        sys.exit('empty context: nothing to review')
    head = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    OUT.mkdir(parents=True, exist_ok=True)
    n = 1
    while (OUT / f'{a.unit}-r{n}.prompt.txt').exists():
        n += 1
    base = OUT / f'{a.unit}-r{n}'
    prompt = PREAMBLE.format(root=ROOT, head=head, unit=a.unit) + ctx
    Path(f'{base}.prompt.txt').write_text(prompt, encoding='utf-8')
    target = Path(f'{base}.json')
    cmd = ['codex', 'exec', '-m', a.model, '-c', f'model_reasoning_effort={a.effort}', '-s', 'read-only',
           '--output-schema', str(SCHEMA), '-o', str(target), '-']
    started = dt.datetime.now(dt.timezone.utc).isoformat()
    r = subprocess.run(cmd, cwd=ROOT, input=prompt, capture_output=True, text=True, encoding='utf-8', errors='replace',
                       shell=(sys.platform == 'win32'))
    Path(f'{base}.log.txt').write_text(f'started {started}\nexit {r.returncode}\n--- stdout ---\n{r.stdout}\n--- stderr ---\n{r.stderr}',
                                       encoding='utf-8')
    meta = {'unit': a.unit, 'round': n, 'model': a.model, 'effort': a.effort, 'head': head, 'started': started,
            'exit': r.returncode}

    def finish(outcome):
        meta.update(outcome=outcome, finished=dt.datetime.now(dt.timezone.utc).isoformat())
        Path(f'{base}.meta.json').write_text(json.dumps(meta, indent=1), encoding='utf-8')

    if r.returncode != 0 or not target.exists():
        finish('FAILED'); print(f'REVIEW FAILED: exit {r.returncode}; see {base}.log.txt'); sys.exit(1)
    try:
        review = validate_review(json.loads(target.read_text(encoding='utf-8')))
    except (ValueError, json.JSONDecodeError) as e:
        finish(f'INVALID: {e}'); print(f'REVIEW INVALID: {e}'); sys.exit(1)
    finish(review['verdict'])
    print(json.dumps(review, indent=1, ensure_ascii=False))
    print(f'VERDICT {review["verdict"]} ({base.name})')
    sys.exit(0 if review['verdict'] == 'APPROVED' else 2)


if __name__ == '__main__':
    main()
