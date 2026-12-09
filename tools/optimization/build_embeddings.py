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


def prepare(src, db, files, tokenizer, fingerprint):
    counts = Counter()
    db.execute('BEGIN IMMEDIATE')
    try:
        db.execute('DELETE FROM units')
        for path, expected, size, is_text in files:
            data = verified_bytes(path, expected, size)
            if not is_text:
                counts['binary_bytes'] += size
                continue  # Still covered by the original exact-byte index.
            counts['text_files'] += 1
            boundaries = sorted({point for row in src.execute('''
                SELECT start_byte, end_byte FROM ast_symbols WHERE path=?
                AND kind NOT IN ('use_declaration','extern_crate_declaration',
                                 'preproc_include','preproc_def')
            ''', (path,)) for point in row})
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
    inputs = tokenizer(texts, padding=True, truncation=False, return_tensors='pt')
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


def run():
    args = argparse.ArgumentParser()
    args.add_argument('--pilot', type=int, default=0, help='Encode at most N missing, distributed samples')
    args.add_argument('--plan-only', action='store_true')
    args.add_argument('--batch-size', type=int, default=8)
    args.add_argument('--threads', type=int, default=16)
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
    mid, manifest = model_id()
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
            prepare(src, db, files, tokenizer, fingerprint)
        else:
            print('Existing chunk plan reused.', flush=True)
        total, unique = db.execute('SELECT COUNT(*), COUNT(DISTINCT sha256) FROM units').fetchone()
        work = pending(db, mid)
        print(f'Model ID: {mid}\nUnits: {total:,}\nUnique texts: {unique:,}\nCached: {unique-len(work):,}\nPending: {len(work):,}', flush=True)
        if opt.plan_only or not work:
            return
        if opt.pilot and len(work) > opt.pilot:
            n = len(work)
            work = [work[(i*n)//opt.pilot] for i in range(opt.pilot)]
        model = load_model()
        smoke_test(model, tokenizer)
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
