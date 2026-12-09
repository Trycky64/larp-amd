"""Local, restartable vector index for LARP-AMD's existing SQLite source index."""
import argparse
import bisect
import hashlib
import json
import os
import sqlite3
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / '.cache'
SOURCE_DB = CACHE / 'code-index.sqlite'
VECTOR_DB = CACHE / 'code-vectors.sqlite'
MODEL = ROOT / '.models/jina-local'
MAX_BYTES = 4096
MAX_TOKENS = 512  # Includes special tokens. Exact tokenizer, not an estimate.
DIM = 768
SCHEME = 'ast-boundary-utf8-512-v1'


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def verified_bytes(path, expected, size):
    data = (ROOT / path).read_bytes()
    if len(data) != size or digest(data) != expected:
        raise RuntimeError(f'Source index is stale: {path}')
    return data


def verify_sources(files):
    for path, expected, size, _ in files:
        verified_bytes(path, expected, size)


def model_id():
    import torch
    import transformers
    files = sorted(p for p in MODEL.iterdir() if p.is_file() and
                   (p.suffix in {'.py', '.json', '.safetensors'} or p.name == 'vocab.txt')
                   and p.name not in {'trainer_state.json', 'train_results.json'})
    manifest = {
        'files': {p.name: file_digest(p) for p in files},
        'model_revision': (ROOT / '.models/jina-code/revision.txt').read_text().strip(),
        'architecture_revision': (ROOT / '.models/jina-architecture/revision.txt').read_text().strip(),
        'torch': torch.__version__, 'transformers': transformers.__version__,
        'pooling': 'attention-mask-mean-l2-float32', 'scheme': SCHEME,
        'max_tokens': MAX_TOKENS, 'dimension': DIM,
    }
    encoded = json.dumps(manifest, sort_keys=True)
    return digest(encoded.encode()), encoded


def connect():
    db = sqlite3.connect(VECTOR_DB)
    db.execute('PRAGMA journal_mode=WAL')
    db.execute('PRAGMA foreign_keys=ON')
    db.executescript('''
    CREATE TABLE IF NOT EXISTS models (
        id TEXT PRIMARY KEY, manifest TEXT NOT NULL
    );
    CREATE TABLE IF NOT EXISTS state (
        key TEXT PRIMARY KEY, value TEXT NOT NULL
    );
    CREATE TABLE IF NOT EXISTS units (
        path TEXT NOT NULL, start_byte INTEGER NOT NULL, end_byte INTEGER NOT NULL,
        sha256 TEXT NOT NULL, token_count INTEGER NOT NULL,
        PRIMARY KEY(path, start_byte, end_byte)
    );
    CREATE INDEX IF NOT EXISTS units_hash ON units(sha256);
    CREATE TABLE IF NOT EXISTS vectors (
        model_id TEXT NOT NULL REFERENCES models(id), sha256 TEXT NOT NULL,
        vector BLOB NOT NULL CHECK(length(vector) = 3072),
        PRIMARY KEY(model_id, sha256)
    );
    ''')
    return db


def source_inventory(src):
    return src.execute('''
        SELECT f.path, f.sha256, f.bytes, MAX(c.is_text)
        FROM files f JOIN chunks c ON c.path=f.path
        GROUP BY f.path, f.sha256, f.bytes ORDER BY f.path
    ''').fetchall()


def utf8_boundary(data, pos, start):
    while start < pos < len(data) and data[pos] & 0xC0 == 0x80:
        pos -= 1
    return pos


def choose_end(data, start, end, boundaries):
    """Prefer AST boundaries, then line boundaries; never cut a UTF-8 character."""
    lower = start + (end - start) // 2
    i = bisect.bisect_right(boundaries, end) - 1
    if i >= 0 and lower <= boundaries[i] <= end and boundaries[i] > start:
        return utf8_boundary(data, boundaries[i], start)
    newline = data.rfind(b'\n', lower, end)
    if newline >= 0:
        return newline + 1
    return utf8_boundary(data, end, start)


def split_for_tokens(data, start, end, tokenizer):
    text = data[start:end].decode('utf-8', errors='strict')
    count = len(tokenizer(text, add_special_tokens=True, truncation=False,
                          verbose=False)['input_ids'])
    if count <= MAX_TOKENS:
        yield start, end, count
        return
    middle = start + (end - start) // 2
    cut = choose_end(data, start, middle, [])
    if cut <= start or cut >= end:
        raise RuntimeError('Cannot split token-heavy input without loss')
    yield from split_for_tokens(data, start, cut, tokenizer)
    yield from split_for_tokens(data, cut, end, tokenizer)


def boundaries_for(src, path):
    return sorted({point for row in src.execute('''
        SELECT start_byte, end_byte FROM ast_symbols WHERE path=?
        AND kind NOT IN ('use_declaration','extern_crate_declaration',
                         'preproc_include','preproc_def')
    ''', (path,)) for point in row})


def plan_key(mid, path, expected, size, is_text, boundaries):
    return digest(json.dumps([SCHEME, mid, path, expected, size, is_text, boundaries],
                             sort_keys=True).encode())


def check_units(db, path, data, expected, is_text):
    rows = db.execute('SELECT start_byte,end_byte,sha256,token_count FROM units WHERE path=? ORDER BY start_byte,end_byte',(path,)).fetchall()
    if not is_text:
        if rows: raise RuntimeError(f'Unexpected binary vector units: {path}')
        return 0,0
    cursor=0; rebuilt=hashlib.sha256(); tokens=0
    for lo,hi,h,n in rows:
        if lo!=cursor or not lo<hi<=len(data) or not 1<=n<=MAX_TOKENS:
            raise RuntimeError(f'Invalid cached unit coverage: {path}')
        raw=data[lo:hi]; raw.decode('utf-8',errors='strict')
        if digest(raw)!=h: raise RuntimeError(f'Cached unit hash mismatch: {path}')
        rebuilt.update(raw); cursor=hi; tokens+=n
    if cursor!=len(data) or rebuilt.hexdigest()!=expected:
        raise RuntimeError(f'Cached reconstruction failed: {path}')
    return len(rows),tokens


def seed_file_plans(src, db, files, mid, tokenizer, fingerprint):
    # Only called after the existing whole-corpus fingerprint matches.
    db.execute('CREATE TABLE IF NOT EXISTS file_plans(path TEXT PRIMARY KEY,plan_key TEXT NOT NULL)')
    current = {path: plan_key(mid,path,expected,size,is_text,boundaries_for(src,path))
               for path,expected,size,is_text in files}
    old = dict(db.execute('SELECT path,plan_key FROM file_plans'))
    if old:
        if old != current:
            prepare(src,db,files,tokenizer,fingerprint,mid)
        return
    with db:
        for path,expected,size,is_text in files:
            data=verified_bytes(path,expected,size)
            check_units(db,path,data,expected,is_text)
            db.execute('INSERT INTO file_plans VALUES (?,?)',(path,current[path]))
        verify_sources(files)
    print('Incremental file-plan metadata initialized.',flush=True)


def prepare(src, db, files, tokenizer, fingerprint, mid):
    counts = Counter()
    db.execute('CREATE TABLE IF NOT EXISTS file_plans(path TEXT PRIMARY KEY,plan_key TEXT NOT NULL)')
    db.execute('BEGIN IMMEDIATE')
    try:
        old = dict(db.execute('SELECT path,plan_key FROM file_plans'))
        live = {p for p,*_ in files}
        for (path,) in db.execute('SELECT DISTINCT path FROM units').fetchall():
            if path not in live: db.execute('DELETE FROM units WHERE path=?',(path,))
        for path in old.keys()-live:
            db.execute('DELETE FROM file_plans WHERE path=?',(path,))
        for path, expected, size, is_text in files:
            data = verified_bytes(path, expected, size)
            boundaries = boundaries_for(src,path)
            key=plan_key(mid,path,expected,size,is_text,boundaries)
            if old.get(path)==key:
                try:
                    n,t=check_units(db,path,data,expected,is_text)
                except (RuntimeError,UnicodeDecodeError):
                    pass  # Rebuild a corrupt or incomplete plan rather than silently using it.
                else:
                    counts['reused_files']+=1
                    counts['units']+=n; counts['tokens']+=t
                    counts['text_files']+=int(bool(is_text))
                    counts['text_bytes' if is_text else 'binary_bytes']+=size
                    continue
            counts['rebuilt_files']+=1
            db.execute('DELETE FROM units WHERE path=?',(path,))
            db.execute('INSERT OR REPLACE INTO file_plans VALUES (?,?)',(path,key))
            if not is_text:
                counts['binary_bytes']+=size
                continue
            counts['text_files'] += 1
            position = 0
            rebuilt = hashlib.sha256()
            rows = []
            while position < size:
                end = min(position + MAX_BYTES, size)
                if end < size:
                    end = choose_end(data, position, end, boundaries)
                if end <= position:
                    raise RuntimeError(f'Invalid range: {path}')
                cursor = position
                for lo, hi, tokens in split_for_tokens(data, position, end, tokenizer):
                    if lo != cursor or hi <= lo:
                        raise RuntimeError(f'Coverage gap: {path}')
                    raw = data[lo:hi]
                    rebuilt.update(raw)
                    rows.append((path, lo, hi, digest(raw), tokens))
                    counts['tokens'] += tokens
                    counts['text_bytes'] += len(raw)
                    cursor = hi
                if cursor != end:
                    raise RuntimeError(f'Coverage gap: {path}')
                position = end
            if rebuilt.hexdigest() != expected:
                raise RuntimeError(f'Reconstruction failed: {path}')
            db.executemany('INSERT INTO units VALUES (?,?,?,?,?)', rows)
            counts['units'] += len(rows)
        verify_sources(files)
        if counts['text_bytes'] + counts['binary_bytes'] != sum(r[2] for r in files):
            raise RuntimeError('Total byte coverage failed')
        db.execute('INSERT OR REPLACE INTO state VALUES (?,?)', ('plan', fingerprint))
        db.commit()
    except BaseException:
        db.rollback()
        raise
    print('Plan verified:', dict(counts), flush=True)

def load_model():
    import torch
    from transformers import AutoModel
    model, info = AutoModel.from_pretrained(
        str(MODEL), trust_remote_code=True, local_files_only=True,
        torch_dtype=torch.float32, output_loading_info=True)
    if info['missing_keys'] or info['unexpected_keys'] or info.get('mismatched_keys'):
        raise RuntimeError(f'Invalid model weights: {info}')
    return model.eval()


def encode(model, tokenizer, texts):
    import numpy as np
    import torch
    inputs = tokenizer(texts, padding=True, truncation=False, return_tensors='pt').to(next(model.parameters()).device)
    if inputs['input_ids'].shape[1] > MAX_TOKENS:
        raise RuntimeError('Token budget exceeded; refusing truncation')
    with torch.inference_mode():
        hidden = model(**inputs, return_dict=True).last_hidden_state.float()
        mask = inputs['attention_mask'].unsqueeze(-1).float()
        pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)
        vectors = torch.nn.functional.normalize(pooled, p=2, dim=1).cpu().numpy()
    if vectors.shape != (len(texts), DIM) or not np.isfinite(vectors).all():
        raise RuntimeError('Invalid embeddings')
    if not np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-4):
        raise RuntimeError('Invalid vector norm')
    return vectors.astype('<f4', copy=False)


def smoke_test(model, tokenizer):
    import numpy as np
    import torch
    texts = ['GPU memory allocation and VRAM management',
             'fn allocate_memory(size: usize) -> Buffer',
             'fn release_gpu_resource(resource: Resource)',
             'fn play_audio_sample(sample: AudioSample)']
    actual = encode(model, tokenizer, texts)
    with torch.inference_mode():
        reference = torch.as_tensor(model.encode(texts)).float()
        reference = torch.nn.functional.normalize(reference, dim=1).cpu().numpy()
    agreement = (actual * reference).sum(axis=1)
    if not np.allclose(agreement, 1.0, atol=1e-3):
        raise RuntimeError(f'Pooling does not match model.encode: {agreement}')
    sim = actual @ actual.T
    if min(sim[0, 1], sim[0, 2]) <= sim[0, 3]:
        raise RuntimeError('Semantic smoke test failed')
    print('Pooling matches model.encode:', agreement, flush=True)
    print('Similarity matrix:\n', sim, flush=True)


def pending(db, mid):
    return db.execute('''
        SELECT u.sha256, u.path, u.start_byte, u.end_byte, u.token_count
        FROM units u
        JOIN (SELECT sha256, MIN(rowid) AS rid FROM units GROUP BY sha256) x
        ON u.rowid=x.rid
        LEFT JOIN vectors v ON v.model_id=? AND v.sha256=u.sha256
        WHERE v.sha256 IS NULL ORDER BY u.path,u.start_byte
    ''', (mid,)).fetchall()


def reuse_cpu(db, mid, manifest, model, tokenizer, batch_size):
    import numpy as np
    cpu_id = 'af7af927a2dd53efd2371d86068f83437defe2f0adbb066298d299928037cd24'
    row = db.execute('SELECT manifest FROM models WHERE id=?', (cpu_id,)).fetchone()
    if row is None:
        raise RuntimeError('Expected CPU cache manifest missing')
    def comparable(raw):
        data = json.loads(raw)
        for key in ('torch', 'transformers', 'device', 'hip', 'gpu'):
            data.pop(key, None)
        return data
    if comparable(row[0]) != comparable(manifest):
        raise RuntimeError('Model artifacts or encoding scheme differ; refusing reuse')
    rows = db.execute("""
        SELECT u.sha256,u.path,u.start_byte,u.end_byte,u.token_count,v.vector
        FROM vectors v JOIN units u ON u.rowid=(SELECT MIN(rowid) FROM units WHERE sha256=v.sha256)
        WHERE v.model_id=? ORDER BY u.token_count,u.sha256
    """, (cpu_id,)).fetchall()
    if not rows:
        raise RuntimeError('No CPU vectors for current sources')
    n = min(512, len(rows))
    sample = [rows[i*(len(rows)-1)//max(n-1,1)] for i in range(n)]
    minimum, maximum = 1.0, 0.0
    for i in range(0,n,batch_size):
        batch = sample[i:i+batch_size]
        texts, refs = [], []
        for key,path,lo,hi,_,vec in batch:
            raw = (ROOT/path).read_bytes()[lo:hi]
            if digest(raw) != key:
                raise RuntimeError('Source changed during validation')
            texts.append(raw.decode('utf-8'))
            refs.append(np.frombuffer(vec, dtype='<f4'))
        refs = np.stack(refs)
        actual = encode(model, tokenizer, texts)
        if not np.isfinite(refs).all() or not np.allclose(np.linalg.norm(refs,axis=1),1,atol=1e-4):
            raise RuntimeError('Invalid cached CPU vector')
        minimum = min(minimum,float((actual*refs).sum(1).min()))
        maximum = max(maximum,float(np.abs(actual-refs).max()))
    print(f'CPU/GPU validation: {n} samples; lengths {sample[0][4]}..{sample[-1][4]}; min cosine {minimum}; max error {maximum}', flush=True)
    if minimum < .9999 or maximum > .0001:
        raise RuntimeError('CPU/GPU equivalence check failed; cache unchanged')
    with db:
        db.execute('CREATE TABLE IF NOT EXISTS vector_reuse (model_id TEXT, sha256 TEXT, source_model_id TEXT, validation TEXT, PRIMARY KEY(model_id,sha256))')
        validation=json.dumps(dict(samples=n,min_cosine=minimum,max_abs_error=maximum))
        for key,*_,vec in rows:
            cur=db.execute('INSERT OR IGNORE INTO vectors VALUES (?,?,?)',(mid,key,vec))
            if cur.rowcount:
                db.execute('INSERT INTO vector_reuse VALUES (?,?,?,?)',(mid,key,cpu_id,validation))
    print('CPU cache reused with provenance:',len(rows),flush=True)


def run():
    args = argparse.ArgumentParser()
    args.add_argument('--pilot', type=int, default=0, help='Encode at most N missing, distributed samples')
    args.add_argument('--plan-only', action='store_true')
    args.add_argument('--batch-size', type=int, default=8)
    args.add_argument('--threads', type=int, default=16)
    args.add_argument('--device', choices=['cpu','cuda'], default='cpu')
    args.add_argument('--reuse-cpu', action='store_true')
    opt = args.parse_args()
    if min(opt.batch_size, opt.threads) < 1 or opt.pilot < 0:
        args.error('Invalid numeric argument')
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    import torch
    from transformers import AutoTokenizer
    torch.set_num_threads(opt.threads)
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL), local_files_only=True,
                                               trust_remote_code=False)
    torch.set_float32_matmul_precision('highest')
    if opt.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('GPU unavailable')
    mid, manifest = model_id()
    if opt.device == 'cuda':
        meta = json.loads(manifest)
        meta.update(device='cuda', hip=torch.version.hip, gpu=torch.cuda.get_device_name(0))
        manifest = json.dumps(meta, sort_keys=True)
        mid = digest(manifest.encode())
    src = sqlite3.connect(SOURCE_DB.as_uri() + '?mode=ro', uri=True)
    db = connect()
    try:
        files = source_inventory(src)
        if len(files) != src.execute('SELECT COUNT(*) FROM files').fetchone()[0]:
            raise RuntimeError('Source chunk index incomplete')
        verify_sources(files)
        fingerprint = digest(json.dumps([SCHEME, mid, files], sort_keys=True).encode())
        db.execute('INSERT OR IGNORE INTO models VALUES (?,?)', (mid, manifest))
        db.commit()
        row = db.execute("SELECT value FROM state WHERE key='plan'").fetchone()
        if row is None or row[0] != fingerprint:
            prepare(src, db, files, tokenizer, fingerprint, mid)
        else:
            seed_file_plans(src, db, files, mid, tokenizer, fingerprint)
            print('Existing chunk plan reused.', flush=True)
        total, unique = db.execute('SELECT COUNT(*), COUNT(DISTINCT sha256) FROM units').fetchone()
        work = pending(db, mid)
        print(f'Model ID: {mid}\nUnits: {total:,}\nUnique texts: {unique:,}\nCached: {unique-len(work):,}\nPending: {len(work):,}', flush=True)
        if opt.plan_only or not work:
            return
        model = load_model()
        smoke_test(model, tokenizer)
        model = model.to(opt.device)
        if opt.reuse_cpu:
            if opt.device != 'cuda':
                raise RuntimeError('--reuse-cpu requires --device cuda')
            reuse_cpu(db, mid, manifest, model, tokenizer, opt.batch_size)
            work = pending(db, mid)
            print('Pending after verified reuse:', len(work), flush=True)
        if opt.pilot and len(work) > opt.pilot:
            n = len(work)
            work = [work[(i*n)//opt.pilot] for i in range(opt.pilot)]
        # Batch by approximate length to reduce padding overhead.
        work.sort(key=lambda r: r[4])
        start = time.perf_counter()
        completed = 0
        for i in range(0, len(work), opt.batch_size):
            batch = work[i:i+opt.batch_size]
            texts = []
            for key, path, lo, hi, _ in batch:
                with (ROOT / path).open('rb') as f:
                    f.seek(lo)
                    raw = f.read(hi-lo)
                if digest(raw) != key:
                    raise RuntimeError(f'Source changed: {path}:{lo}')
                texts.append(raw.decode('utf-8', errors='strict'))
            vectors = encode(model, tokenizer, texts)
            db.executemany('INSERT OR IGNORE INTO vectors VALUES (?,?,?)',
                           [(mid, row[0], vec.tobytes()) for row, vec in zip(batch, vectors)])
            db.commit()  # Each completed batch survives interruption.
            completed += len(batch)
            if completed % (opt.batch_size*10) == 0 or completed == len(work):
                elapsed = time.perf_counter() - start
                print(f'Encoded {completed:,}/{len(work):,} | {completed/max(elapsed, 1e-9):.2f} units/s', flush=True)
        verify_sources(files)
        print('Source integrity: PASS')
        print('Remaining unique texts:', len(pending(db, mid)))
        print('SQLite integrity:', db.execute('PRAGMA integrity_check').fetchone()[0])
    finally:
        db.close()
        src.close()


if __name__ == '__main__':
    run()
