"""One entry point for the local code-intelligence engine."""
import argparse
import base64
import contextlib
import io
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from rag_core import (ROOT,CACHE,TOOLS,INDEX,VECTORS,digest,fingerprint,snapshot,source_paths,
                      indexed_snapshot,changed_sources,require_fresh,ro,run,script,lock,
                      environment,atomic_json,gpu_python,index_python,git_text)


def refresh(force=False):
    before=snapshot()
    changed=changed_sources(indexed_snapshot(),before) if INDEX.exists() else sorted(before)
    if force or changed:
        print(f'Rebuilding source index; changed files: {len(changed)}',flush=True)
        with tempfile.TemporaryDirectory(prefix='rag-refresh-',dir=CACHE) as tmp:
            stage=Path(tmp); scip=stage/'index.scip'; db=stage/'code-index.sqlite'; manifest=stage/'snapshot.json'
            atomic_json(manifest,before)
            run(['rustup','run','1.98.1','rust-analyzer','scip','.', '--output',scip,'--exclude-vendored-libraries','--num-threads','16'])
            if snapshot()!=before: raise RuntimeError('Sources changed during SCIP generation; retry')
            script('rebuild_index.py','--output',db,'--scip',scip,'--snapshot',manifest)
            if snapshot()!=before: raise RuntimeError('Sources changed during index build; retry')
            # Keep the preceding source index recoverable. The vector cache is never deleted.
            if INDEX.exists():
                shutil.copy2(INDEX,stage/'previous.sqlite')
                os.replace(stage/'previous.sqlite',CACHE/'code-index.previous.sqlite')
            os.replace(db,INDEX)
            os.replace(scip,CACHE/'index.scip')
    else:
        print('Source index already current.',flush=True)
    # If interrupted, the vector plan is stale/incomplete and search refuses it until refresh resumes.
    script('build_embeddings_gpu.py','--device','cuda','--batch-size','64','--threads','16',gpu=True)
    if snapshot()!=before: raise RuntimeError('Sources changed during vector refresh; retry')
    print('Refresh complete. Existing embeddings reused by content hash.',flush=True)


def status(full=False):
    current=snapshot(); indexed=indexed_snapshot(); changed=changed_sources(indexed,current)
    info={'source_files':len(current),'indexed_files':len(indexed),'source_bytes':sum(x[1] for x in current.values()),
          'source_fingerprint':fingerprint(current),'source_index_current':not changed,'changed_paths':changed[:30]}
    with contextlib.closing(ro(INDEX)) as db:
        for table in ('ast_symbols','scip_documents','scip_occurrences','chunks','symbol_definitions','file_dependencies','include_edges'):
            info[table]=db.execute(f'SELECT COUNT(*) FROM {table}').fetchone()[0]
        if full: info['source_sqlite_integrity']=db.execute('PRAGMA integrity_check').fetchone()[0]
        info['rust_without_scip']=[p for p, in db.execute("SELECT path FROM files WHERE path LIKE '%.rs' AND scip_covered=0 ORDER BY path")]
        files=db.execute('SELECT f.path,f.sha256,f.bytes,MAX(c.is_text) FROM files f JOIN chunks c ON c.path=f.path GROUP BY f.path,f.sha256,f.bytes ORDER BY f.path').fetchall()
    with contextlib.closing(ro(VECTORS)) as db:
        info['vector_units'],info['unique_texts']=db.execute('SELECT COUNT(*),COUNT(DISTINCT sha256) FROM units').fetchone()
        plan=db.execute("SELECT value FROM state WHERE key='plan'").fetchone()
        models=[]
        for mid,manifest in db.execute('SELECT id,manifest FROM models'):
            expected=digest(json.dumps(['ast-boundary-utf8-512-v1',mid,files],sort_keys=True).encode())
            m=json.loads(manifest)
            if plan==(expected,):
                n=db.execute('SELECT COUNT(DISTINCT u.sha256) FROM units u JOIN vectors v ON u.sha256=v.sha256 WHERE v.model_id=?',(mid,)).fetchone()[0]
                models.append({'model_id':mid,'device':m.get('device','cpu'),'cached_unique':n,'missing_unique':info['unique_texts']-n})
        info['active_vector_plans']=models
        info['vector_plan_complete']=not changed and any(m['device']=='cuda' and m['missing_unique']==0 for m in models)
        if full: info['vector_sqlite_integrity']=db.execute('PRAGMA integrity_check').fetchone()[0]
    return info


def query_worker(a):
    # This subprocess runs in the validated ROCm Python environment.
    import search_code
    import expand_context
    import build_embeddings_gpu as emb
    from transformers import AutoTokenizer
    before=require_fresh()
    if a.budget<256 or a.top<1 or a.expand<0: raise ValueError('Invalid search limits')
    seed_budget=a.budget if a.expand==0 else max(128,int(a.budget*.70))
    args=['search_code.py',a.query,'--top',str(a.top),'--budget',str(seed_budget),'--device','cuda','--mode',a.mode,'--path',a.path]
    if a.lexical_only: args.append('--lexical-only')
    old=sys.argv; stream=io.StringIO()
    try:
        sys.argv=args
        with contextlib.redirect_stdout(stream): search_code.main()
    finally: sys.argv=old
    seeds=json.loads(stream.getvalue())
    tok=AutoTokenizer.from_pretrained(str(emb.MODEL),local_files_only=True,trust_remote_code=False)
    out={'query':a.query,'budget_unit':'Jina tokenizer (not Claude/Codex tokenizer)','source_fingerprint':fingerprint(before),'seeds':[],'definitions':[]}
    def size(): return len(tok(json.dumps(out,ensure_ascii=True,indent=2),add_special_tokens=False,truncation=False,verbose=False)['input_ids'])
    for item in seeds:
        out['seeds'].append(item)
        if size()>a.budget: out['seeds'].pop()
    if a.expand and out['seeds']:
        expanded=expand_context.expand(out['seeds'],max_bytes=a.budget*4,max_results=a.expand)
        for item in expanded['results']:
            out['definitions'].append(item)
            if size()>a.budget: out['definitions'].pop()
    if size()>a.budget: raise RuntimeError('Metadata exceeds context budget')
    if snapshot()!=before: raise RuntimeError('Sources changed during retrieval')
    print(json.dumps(out,ensure_ascii=True,indent=2))


def read_exact(a):
    if a.path not in source_paths(): raise RuntimeError('Path is not a current repository source: '+a.path)
    p=ROOT/a.path; data=p.read_bytes()
    if a.start_byte is not None or a.end_byte is not None:
        if a.start_line is not None or a.end_line is not None: raise ValueError('Choose bytes or lines, not both')
        lo=0 if a.start_byte is None else a.start_byte; hi=len(data) if a.end_byte is None else a.end_byte
    else:
        # Only LF creates a new source line; retain CRLF bytes unchanged.
        offsets=[0]+[i+1 for i,b in enumerate(data) if b==10]
        if offsets[-1]!=len(data): offsets.append(len(data))
        n=max(0,len(offsets)-1); first=1 if a.start_line is None else a.start_line; last=n if a.end_line is None else a.end_line
        if n==0 and a.start_line is None and a.end_line is None: lo=hi=0
        else:
            if not 1<=first<=last<=n: raise ValueError(f'Invalid line range; file has {n} lines')
            lo,hi=offsets[first-1],offsets[last]
    if not 0<=lo<=hi<=len(data): raise ValueError('Invalid byte range')
    if hi-lo>a.max_bytes: raise ValueError(f'Range is {hi-lo} bytes; choose a smaller range or raise --max-bytes')
    raw=data[lo:hi]
    result={'path':a.path,'start_byte':lo,'end_byte':hi,'file_sha256':digest(data),'sha256':digest(raw)}
    try: result.update(encoding='utf-8',code=raw.decode('utf-8'))
    except UnicodeDecodeError: result.update(encoding='base64',data=base64.b64encode(raw).decode('ascii'))
    if p.read_bytes()!=data: raise RuntimeError('Source changed during read')
    return result


def refs(a):
    before=require_fresh()
    if a.limit<1 or not a.symbol.strip(): raise ValueError('Invalid query')
    with contextlib.closing(ro(INDEX)) as db:
        if a.symbol.startswith('local ') and not a.path: raise ValueError('Local SCIP symbols require an exact document path')
        if a.exact:
            rows=db.execute('SELECT path,symbol,symbol_roles,source_range FROM scip_occurrences WHERE symbol=? AND (?="" OR path=?) ORDER BY (symbol_roles&1) DESC,path,source_range LIMIT ?',(a.symbol,a.path,a.path,a.limit)).fetchall()
        else:
            rows=db.execute('SELECT path,symbol,symbol_roles,source_range FROM scip_occurrences WHERE instr(lower(symbol),lower(?))>0 AND symbol NOT LIKE \'local %\' AND (?="" OR path=?) ORDER BY (symbol_roles&1) DESC,length(symbol),path,source_range LIMIT ?',(a.symbol,a.path,a.path,a.limit)).fetchall()
    if snapshot()!=before: raise RuntimeError('Source changed during reference retrieval')
    return {'note':'SCIP ranges are zero-based, with document-specific column encoding; not a call graph.', 'results':[{'path':p,'symbol':s,'definition':bool(r&1),'roles':r,'range':json.loads(x)} for p,s,r,x in rows]}


def deps(a):
    before=require_fresh()
    with contextlib.closing(ro(INDEX)) as db:
        if a.path not in before: raise ValueError('Unknown source path')
        out={'path':a.path,'outgoing':db.execute('SELECT target_path,shared_symbols FROM file_dependencies WHERE source_path=? ORDER BY shared_symbols DESC,target_path LIMIT ?',(a.path,a.limit)).fetchall(),
             'incoming':db.execute('SELECT source_path,shared_symbols FROM file_dependencies WHERE target_path=? ORDER BY shared_symbols DESC,source_path LIMIT ?',(a.path,a.limit)).fetchall(),
             'literal_include_candidates':db.execute('SELECT source_path,target_path,source_line FROM include_edges WHERE source_path=? OR target_path=?',(a.path,a.path)).fetchall()}
    if snapshot()!=before: raise RuntimeError('Source changed during dependency retrieval')
    return out


def doctor():
    s=status(full=True)
    if not s['source_index_current'] or not s['vector_plan_complete'] or s['source_sqlite_integrity']!='ok' or s['vector_sqlite_integrity']!='ok':
        raise RuntimeError('Index not ready; run rag.py refresh: '+json.dumps(s))
    cli={}
    for cmd in ('git','rustup','claude','codex'):
        if not shutil.which(cmd): raise RuntimeError(f'Missing executable on PATH: {cmd}')
        cli[cmd]=run([cmd,'--version'],capture=True).stdout.strip()
    cli['index_python']=index_python(); cli['gpu_python']=gpu_python()
    # Local-only smoke test, no Claude/Codex inference.
    test=run([gpu_python(),TOOLS/'rag.py','_query','GPU memory allocation resource lifetime','--top','2','--expand','2','--budget','3000','--path','crates/larp-gpu/'],capture=True)
    parsed=json.loads(test.stdout)
    if not parsed['seeds']: raise RuntimeError('Empty search smoke test')
    s['cli']=cli;s['smoke_test']={'seeds':len(parsed['seeds']),'definitions':len(parsed['definitions']),'paths':[x['path'] for x in parsed['seeds']]}
    s['ready']=True
    return s


def make_parser():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='command',required=True)
    sub.add_parser('status'); sub.add_parser('doctor')
    r=sub.add_parser('refresh'); r.add_argument('--force',action='store_true')
    for name in ('search','_query'):
        q=sub.add_parser(name); q.add_argument('query');q.add_argument('--path',default='');q.add_argument('--mode',choices=['production','tests','all'],default='production');q.add_argument('--top',type=int,default=6);q.add_argument('--budget',type=int,default=5000);q.add_argument('--expand',type=int,default=4);q.add_argument('--lexical-only',action='store_true')
    q=sub.add_parser('read');q.add_argument('path');q.add_argument('--start-line',type=int);q.add_argument('--end-line',type=int);q.add_argument('--start-byte',type=int);q.add_argument('--end-byte',type=int);q.add_argument('--max-bytes',type=int,default=32768)
    q=sub.add_parser('refs');q.add_argument('symbol');q.add_argument('--path',default='');q.add_argument('--exact',action='store_true');q.add_argument('--limit',type=int,default=30)
    q=sub.add_parser('deps');q.add_argument('path');q.add_argument('--limit',type=int,default=20)
    q=sub.add_parser('memory');q.add_argument('--module');q.add_argument('--limit',type=int,default=12)
    return p


from rag_core import shared_lock


def main():
    a=make_parser().parse_args()
    if a.command=='_query': query_worker(a);return
    with (lock() if a.command == 'refresh' else shared_lock()):
        if a.command=='refresh': refresh(a.force);return
        if a.command=='search':
            require_fresh()
            args=[gpu_python(),TOOLS/'rag.py','_query',a.query,'--top',str(a.top),'--expand',str(a.expand),'--budget',str(a.budget),'--mode',a.mode,'--path',a.path]
            if a.lexical_only: args.append('--lexical-only')
            run(args);return
        if a.command=='status': out=status()
        elif a.command=='doctor': out=doctor()
        elif a.command=='read': out=read_exact(a)
        elif a.command=='refs': out=refs(a)
        elif a.command=='deps': out=deps(a)
        elif a.command=='memory':
            from rag_memory import memory_view
            out=memory_view(a.module,a.limit)
        print(json.dumps(out,ensure_ascii=True,indent=2))


if __name__=='__main__':
    try: main()
    except (RuntimeError,ValueError,OSError) as exc:
        print(f'RAG ERROR: {exc}',file=sys.stderr);sys.exit(1)
