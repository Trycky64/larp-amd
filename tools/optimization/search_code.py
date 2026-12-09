"""Read-only hybrid retrieval for the baseline LARP index."""
import argparse
import collections
import json
import re
import sqlite3
import os
import hashlib
from pathlib import Path

os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
import build_embeddings_gpu as emb
import numpy as np


def ro(path):
    return sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('query')
    p.add_argument('--path', default='', help='Literal path prefix')
    p.add_argument('--top', type=int, default=8)
    p.add_argument('--budget', type=int, default=4000, help='Maximum Jina tokenizer tokens for serialized results')
    p.add_argument('--device', choices=['cpu','cuda'], default='cuda')
    p.add_argument('--lexical-only', action='store_true')
    a = p.parse_args()
    if not a.query.strip() or a.top < 1 or a.budget < 1:
        p.error('Invalid query or limits')
    import torch
    from transformers import AutoTokenizer
    torch.set_num_threads(16)
    torch.set_float32_matmul_precision('highest')
    tok = AutoTokenizer.from_pretrained(str(emb.MODEL), local_files_only=True, trust_remote_code=False)
    src, db = ro(emb.SOURCE_DB), ro(emb.VECTOR_DB)
    files = emb.source_inventory(src)
    emb.verify_sources(files)
    hashes = {path: (sha, size) for path,sha,size,_ in files}
    mid, manifest = emb.model_id()
    # The corpus was generated with the ROCm runtime. CPU-only lexical search does not need its ID.
    if not a.lexical_only:
        if a.device != 'cuda' or not torch.cuda.is_available():
            raise RuntimeError('Use the validated ROCm runtime or --lexical-only')
        meta = json.loads(manifest)
        meta.update(device='cuda', hip=torch.version.hip, gpu=torch.cuda.get_device_name(0))
        mid = emb.digest(json.dumps(meta,sort_keys=True).encode())
        fingerprint = emb.digest(json.dumps([emb.SCHEME,mid,files],sort_keys=True).encode())
        if db.execute("SELECT value FROM state WHERE key='plan'").fetchone() != (fingerprint,):
            raise RuntimeError('Vector plan is stale or runtime changed')
        if emb.pending(db,mid):
            raise RuntimeError('Vector index is incomplete')
    units = db.execute('SELECT path,start_byte,end_byte,sha256 FROM units ORDER BY path,start_byte').fetchall()
    by_path = collections.defaultdict(list)
    by_hash = collections.defaultdict(list)
    for i,(path,lo,hi,h) in enumerate(units):
        if path.startswith(a.path):
            by_path[path].append(i)
            by_hash[h].append(i)
    scores = collections.defaultdict(float)
    evidence = collections.defaultdict(set)
    def add(rank, ids, channel):
        for i in ids:
            if channel not in evidence[i]:
                scores[i] += 1/(60+rank)
                evidence[i].add(channel)
    def overlap(path,lo,hi):
        return [i for i in by_path[path] if units[i][1] < hi and units[i][2] > lo]
    words = list(dict.fromkeys(re.findall(r'[^\W_]+(?:_[^\W_]+)*',a.query.lower())))
    stop = set('a an the to of in on for can could how what where is are be and or with by from it this'.split())
    terms = [w for w in words if w not in stop][:24] or words[:24]
    if terms:
        expression = ' OR '.join('"'+w+'"' for w in terms)
        rows = src.execute('''SELECT c.path,c.start_byte,c.end_byte FROM chunks_fts JOIN chunks c ON c.id=chunks_fts.rowid WHERE chunks_fts MATCH ? AND substr(c.path,1,length(?))=? ORDER BY bm25(chunks_fts) LIMIT 150''',(expression,a.path,a.path))
        for rank,(path,lo,hi) in enumerate(rows,1): add(rank,overlap(path,lo,hi),'fts')
        # AST identifiers, exact name before substring. No claim that these are resolved references.
        ast=[]
        for path,lo,hi,name in src.execute('SELECT path,start_byte,end_byte,name FROM ast_symbols WHERE substr(path,1,length(?))=?',(a.path,a.path)):
            n=name.lower(); strength=max((2 if n==w else 1 if w in n else 0 for w in terms),default=0)
            if strength: ast.append((-strength,hi-lo,path,lo,hi))
        for rank,(_,_,path,lo,hi) in enumerate(sorted(ast)[:150],1): add(rank,overlap(path,lo,hi),'ast')
    if not a.lexical_only and by_hash:
        model=emb.load_model().to(a.device)
        q=emb.encode(model,tok,[a.query])[0]
        keys=[]; vectors=[]
        for h,raw in db.execute('SELECT sha256,vector FROM vectors WHERE model_id=? ORDER BY sha256',(mid,)):
            if h in by_hash:
                keys.append(h); vectors.append(np.frombuffer(raw,dtype='<f4'))
        matrix=np.stack(vectors)
        if not np.isfinite(matrix).all() or not np.allclose(np.linalg.norm(matrix,axis=1),1,atol=1e-4):
            raise RuntimeError('Invalid cached vectors')
        similarities=matrix @ q
        for rank,j in enumerate(np.argsort(-similarities,kind='stable')[:150],1): add(rank,by_hash[keys[j]],'vector')
    result=[]; seen=set(); cache={}
    for i in sorted(scores,key=lambda i:(-scores[i],units[i])):
        path,lo,hi,h=units[i]
        if h in seen: continue
        if path not in cache: cache[path]=emb.verified_bytes(path,*hashes[path])
        data=cache[path]; raw=data[lo:hi]
        if hashlib.sha256(raw).hexdigest()!=h: raise RuntimeError('Stale chunk: '+path)
        item={'path':path,'start_byte':lo,'end_byte':hi,'start_line':data.count(b'\n',0,lo)+1,'end_line':data.count(b'\n',0,max(lo,hi-1))+1,'sha256':h,'channels':sorted(evidence[i]),'score':round(scores[i],8),'code':raw.decode('utf-8')}
        trial=json.dumps(result+[item],ensure_ascii=False,indent=2)
        if len(tok(trial,add_special_tokens=False,truncation=False,verbose=False)['input_ids']) > a.budget: continue
        result.append(item); seen.add(h)
        if len(result)>=a.top: break
    emb.verify_sources(files)
    print(json.dumps(result,ensure_ascii=True,indent=2))
    src.close(); db.close()

if __name__=='__main__': main()
