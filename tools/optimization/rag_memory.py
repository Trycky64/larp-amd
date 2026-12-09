"""Approved mission memory; stale evidence is never silently promoted."""
import contextlib
import json
import re
from collections import defaultdict, deque
from pathlib import Path
from rag_core import ROOT, INDEX, digest, fingerprint, snapshot, ro, atomic_text, atomic_json, require_fresh

KNOW = ROOT / 'knowledge'
MISSIONS = KNOW / 'missions'
REVIEWS = KNOW / 'reviews'
ID_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$')


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def validate_report(path, snap):
    report = read_json(path)
    if not isinstance(report, dict) or not isinstance(report.get('summary'), str) or not report['summary'].strip():
        raise ValueError('Report must have a nonempty summary')
    for key in ('evidence', 'findings', 'decisions', 'tests', 'limitations'):
        if not isinstance(report.get(key), list):
            raise ValueError(f'Report {key} must be a list')
    if not report['evidence']:
        raise ValueError('At least one source evidence item is required')
    checked = []
    for item in report['evidence']:
        p, a, b = item['path'], item['start_line'], item['end_line']
        if p not in snap or type(a) is not int or type(b) is not int or a < 1 or b < a:
            raise ValueError(f'Invalid evidence: {item}')
        raw = (ROOT / p).read_bytes()
        if digest(raw) != snap[p][0]:
            raise RuntimeError(f'Evidence changed: {p}')
        lines = raw.splitlines(keepends=True)
        if b > len(lines) or not isinstance(item.get('claim'), str) or not item['claim'].strip():
            raise ValueError(f'Invalid evidence range or claim: {item}')
        checked.append({'path': p, 'start_line': a, 'end_line': b, 'claim': item['claim'],
                        'file_sha256': snap[p][0], 'range_sha256': digest(b''.join(lines[a-1:b]))})
    for item in report['findings']:
        if item.get('status') not in {'hypothesis', 'observation', 'measured', 'already_upstream', 'rejected'}:
            raise ValueError('Invalid finding status')
        if not isinstance(item.get('title'), str) or not item['title'].strip():
            raise ValueError('Finding title required')
        ids = item.get('evidence')
        if not isinstance(ids, list) or not ids or any(type(i) is not int or not 0 <= i < len(checked) for i in ids):
            raise ValueError('Finding must reference evidence indices')
    for item in report['tests']:
        if not isinstance(item, dict) or item.get('result') not in {'PASS','FAIL','NOT_RUN'} or not isinstance(item.get('command'), str):
            raise ValueError('Invalid test record')
    if any(not isinstance(x,str) for x in report['decisions'] + report['limitations']):
        raise ValueError('Decisions and limitations must be strings')
    return report, checked


def dependency_hashes(evidence, snap):
    """Transitive outgoing reference dependencies, including literal includes.
    Not exhaustive: SCIP is config-specific. Whole-snapshot validity is also tracked.
    """
    require_fresh(snap)
    adj = defaultdict(set)
    with contextlib.closing(ro(INDEX)) as db:
        for a,b in db.execute('SELECT source_path,target_path FROM file_dependencies'):
            adj[a].add(b)
        for a,b in db.execute('SELECT source_path,target_path FROM include_edges'):
            adj[a].add(b)
    direct = {e['path'] for e in evidence}
    seen = set(direct)
    queue = deque(sorted(direct))
    while queue:
        for p in sorted(adj[queue.popleft()]):
            if p not in seen:
                seen.add(p); queue.append(p)
    return {p: snap[p][0] for p in sorted(seen) if p in snap}


def approved_records():
    if not REVIEWS.is_dir():
        return
    for p in sorted(REVIEWS.glob('*.json')):
        record = read_json(p)
        mid = p.stem
        if not ID_RE.fullmatch(mid) or record.get('mission_id') != mid or record.get('review',{}).get('verdict') != 'APPROVED' or record.get('review',{}).get('findings') != []:
            raise RuntimeError(f'Invalid review record: {p}')
        report_path = MISSIONS / (mid + '.json')
        if not report_path.is_file() or digest(report_path.read_bytes()) != record['report_sha256']:
            raise RuntimeError(f'Approved report altered or missing: {report_path}')
        yield record, read_json(report_path)


def validity(record, snap):
    if record['source_fingerprint'] == fingerprint(snap):
        return 'current', []
    changed = sorted(p for p,h in record.get('dependency_hashes',{}).items() if p not in snap or snap[p][0] != h)
    return ('stale_dependency' if changed else 'unverified_new_snapshot'), changed


def memory_view(module=None, limit=12):
    snap = snapshot()
    results = []
    for record, report in approved_records():
        if module and record['module'] != module:
            continue
        state, changed = validity(record, snap)
        results.append({'mission_id':record['mission_id'],'module':record['module'],'kind':record['kind'],
                        'state':state, 'changed_dependencies':changed[:12],
                        'summary':report['summary'], 'findings':report['findings'],
                        'evidence_paths':sorted({e['path'] for e in record['evidence']}),
                        'report':f"knowledge/missions/{record['mission_id']}.json",
                        'review':f"knowledge/reviews/{record['mission_id']}.json"})
    results.sort(key=lambda r:(r['state'] != 'current', r['mission_id']), reverse=False)
    return {'source_fingerprint':fingerprint(snap),'approved_count':len(results),
            'note':'Non-current records are historical hints; verify original code before reuse.', 'results':results[:limit]}


def regenerate():
    """Tracked derived catalogs are historical; live validity comes from memory_view."""
    grouped = defaultdict(list); coverage = defaultdict(list); findings=[]; decisions=[]
    for rec, report in approved_records():
        mid=rec['mission_id']; grouped[rec['module']].append((mid,report['summary']))
        for e in rec['evidence']:
            coverage[e['path']].append({'mission_id':mid,'start_line':e['start_line'],'end_line':e['end_line'],
                                       'file_sha256':e['file_sha256'],'source_fingerprint':rec['source_fingerprint']})
        findings.extend({'mission_id':mid, **x} for x in report['findings'])
        decisions.extend({'mission_id':mid, 'decision':x} for x in report['decisions'])
    lines=['# Reviewed mission memory','', 'Historical index. Run `python tools/optimization/rag.py memory` for live validity.',
           'Reviewed ranges are evidence, not proof of exhaustive file coverage.','']
    for module, reports in sorted(grouped.items()):
        lines += ['## '+module,'']
        for mid, summary in reports:
            lines.append(f'- [{mid}](missions/{mid}.json) — {" ".join(summary.split())} ([review](reviews/{mid}.json))')
        lines.append('')
    if not grouped: lines.append('No reviewed missions yet.')
    atomic_text(KNOW/'INDEX.md','\n'.join(lines)+'\n')
    atomic_json(KNOW/'coverage.json',{'meaning':'Reviewed evidence ranges, not exhaustive audit coverage','files':dict(sorted(coverage.items()))})
    for p,rows in ((KNOW/'findings.jsonl',findings),(KNOW/'decisions.jsonl',decisions)):
        atomic_text(p,''.join(json.dumps(x,ensure_ascii=True)+'\n' for x in rows))
