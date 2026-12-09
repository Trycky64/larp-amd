"""Shared, deterministic source inventory and process helpers."""
import contextlib
import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / '.cache'
TOOLS = ROOT / 'tools/optimization'
INDEX = CACHE / 'code-index.sqlite'
VECTORS = CACHE / 'code-vectors.sqlite'
BASE = '6b5c936a56d376f6b3d24225be9cd855eae73b5a'
CONTROL = {'AGENTS.md', 'CLAUDE.md', 'PLAN.md', 'STATUS.md'}
INFRA = ('tools/optimization/', 'knowledge/', '.agents/', 'benchmarks/')


def digest(data):
    return hashlib.sha256(data).hexdigest()


def canonical(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=True, separators=(',', ':')).encode('ascii')


def git(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT)


def git_text(*args):
    return git(*args).decode('utf-8').strip()


def nul_paths(raw):
    return [p.decode('utf-8') for p in raw.split(b'\0') if p]


def is_infrastructure(path):
    return path in CONTROL or path == '.gitignore' or path.startswith(INFRA)


def source_paths():
    # The original inventory takes precedence over exclusions for new tooling.
    original = set(nul_paths(git('ls-tree', '-r', '--name-only', '-z', BASE)))
    paths = set(nul_paths(git('ls-files', '-z', '--cached', '--others', '--exclude-standard')))
    selected = []
    for path in sorted(paths):
        if path not in original and is_infrastructure(path):
            continue
        p = ROOT / path
        if p.is_symlink():
            raise RuntimeError(f'Unsupported source symlink: {path}')
        if not p.exists():  # a working-tree deletion
            continue
        if not p.is_file() or not p.resolve().is_relative_to(ROOT):
            raise RuntimeError(f'Unsupported source path: {path}')
        selected.append(path)
    return selected


def snapshot():
    out = {}
    for path in source_paths():
        p = ROOT / path
        raw = p.read_bytes()
        out[path] = [digest(raw), len(raw)]
    return out


def fingerprint(snap):
    return digest(canonical(snap))


def ro(path):
    return sqlite3.connect(Path(path).resolve().as_uri() + '?mode=ro', uri=True)


def indexed_snapshot():
    with contextlib.closing(ro(INDEX)) as db:
        return {p: [h, n] for p, h, n in db.execute('SELECT path,sha256,bytes FROM files')}


def changed_sources(before, after):
    return sorted(p for p in before.keys() | after.keys() if before.get(p) != after.get(p))


def require_fresh(snap=None):
    snap = snapshot() if snap is None else snap
    changed = changed_sources(indexed_snapshot(), snap)
    if changed:
        raise RuntimeError(f'Stale source index ({len(changed)} files): {changed[:12]}. Run rag.py refresh.')
    return snap


def gpu_python():
    default = Path.home() / 'crypto-ai/.venv-win/Scripts/python.exe'
    p = Path(os.environ.get('LARP_GPU_PYTHON', str(default))).expanduser()
    if not p.is_file():
        raise RuntimeError(f'ROCm Python not found: {p}. Set LARP_GPU_PYTHON.')
    return str(p)


def index_python():
    p = ROOT / '.venv/Scripts/python.exe'
    if os.name != 'nt':
        p = ROOT / '.venv/bin/python'
    if not p.is_file():
        raise RuntimeError(f'Index Python not found: {p}')
    return str(p)


def environment():
    env = {
        **os.environ,
        'PYTHONIOENCODING': 'utf-8',
        'PYTHONDONTWRITEBYTECODE': '1',
        'HF_HUB_OFFLINE': '1',
        'TRANSFORMERS_OFFLINE': '1',
    }

    rustup = shutil.which('rustup')

    if rustup is None:
        raise RuntimeError('rustup not found')

    sysroot = Path(subprocess.check_output(
        [rustup, 'run', '1.98.1', 'rustc', '--print', 'sysroot'],
        cwd=ROOT,
        text=True,
        encoding='utf-8',
        env=env,
    ).strip())

    rust_bin = sysroot / 'bin'

    if not (sysroot / 'lib/rustlib/src/rust/library').is_dir():
        raise RuntimeError('Rust 1.98.1 rust-src missing')

    env['PATH'] = str(rust_bin) + os.pathsep + env.get('PATH', '')
    env['RUSTUP_TOOLCHAIN'] = '1.98.1'
    env['RUSTC'] = str(rust_bin / ('rustc.exe' if os.name == 'nt' else 'rustc'))

    return env


def run(args, *, capture=False, env=None, input_text=None, check=True):
    # Prompts go via stdin, not via a shell command string.
    cmd=[str(x) for x in args]
    env = environment() if env is None else env
    cmd[0]=shutil.which(cmd[0], path=env.get('PATH')) or cmd[0]
    return subprocess.run(cmd, cwd=ROOT,
                          env=environment() if env is None else env,
                          input=input_text, text=True, encoding='utf-8',
                          stdout=subprocess.PIPE if capture else None,
                          stderr=None, check=check)


def script(name, *args, gpu=False, capture=False, env=None):
    return run([gpu_python() if gpu else index_python(), TOOLS / name, *args], capture=capture, env=env)


def atomic_text(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(text, encoding='utf-8', newline='\n')
    os.replace(tmp, path)


def atomic_json(path, obj):
    atomic_text(path, json.dumps(obj, indent=2, ensure_ascii=True) + '\n')



@contextlib.contextmanager
def shared_lock(name='rag'):
    p = CACHE / (name + '.lock')

    if not p.is_file():
        raise RuntimeError(
            'Lock not initialized; run rag.py refresh outside sandbox.'
        )

    with p.open('rb') as f:
        if os.name == 'nt':
            import ctypes
            import msvcrt
            from ctypes import wintypes

            class Overlapped(ctypes.Structure):
                _fields_ = [
                    ('Internal', ctypes.c_size_t),
                    ('InternalHigh', ctypes.c_size_t),
                    ('Offset', wintypes.DWORD),
                    ('OffsetHigh', wintypes.DWORD),
                    ('hEvent', wintypes.HANDLE),
                ]

            kernel = ctypes.WinDLL(
                'kernel32', use_last_error=True
            )

            acquire = kernel.LockFileEx
            acquire.argtypes = [
                wintypes.HANDLE,
                wintypes.DWORD,
                wintypes.DWORD,
                wintypes.DWORD,
                wintypes.DWORD,
                ctypes.POINTER(Overlapped),
            ]
            acquire.restype = wintypes.BOOL

            release = kernel.UnlockFileEx
            release.argtypes = [
                wintypes.HANDLE,
                wintypes.DWORD,
                wintypes.DWORD,
                wintypes.DWORD,
                ctypes.POINTER(Overlapped),
            ]
            release.restype = wintypes.BOOL

            handle = msvcrt.get_osfhandle(f.fileno())
            ov = Overlapped()

            # Shared, non-blocking lock on byte zero.
            if not acquire(handle, 1, 0, 1, 0, ctypes.byref(ov)):
                raise RuntimeError(
                    'Cannot acquire shared RAG lock: '
                    + str(ctypes.WinError(ctypes.get_last_error()))
                )

            try:
                yield
            finally:
                if not release(handle, 0, 1, 0, ctypes.byref(ov)):
                    raise ctypes.WinError(ctypes.get_last_error())

        else:
            import fcntl

            try:
                fcntl.flock(
                    f.fileno(),
                    fcntl.LOCK_SH | fcntl.LOCK_NB
                )
            except OSError as exc:
                raise RuntimeError(
                    'RAG refresh is running'
                ) from exc

            try:
                yield
            finally:
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)


@contextlib.contextmanager
def lock(name='rag'):
    CACHE.mkdir(exist_ok=True)
    p = CACHE / (name + '.lock')
    with p.open('a+b') as f:
        if f.tell() == 0:
            f.write(b'0'); f.flush()
        f.seek(0)
        if os.name == 'nt':
            import msvcrt
            acquire = lambda: msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            release = lambda: msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            acquire = lambda: fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            release = lambda: fcntl.flock(f.fileno(), fcntl.LOCK_UN)
        try:
            acquire()
        except OSError as e:
            raise RuntimeError(f'{name} is already running; stop the other process first.') from e
        try:
            yield
        finally:
            f.seek(0)
            release()


def changed_worktree():
    return sorted(set(nul_paths(git('diff', '--name-only', '--no-renames', '-z', 'HEAD', '--'))) |
                  set(nul_paths(git('ls-files', '--others', '--exclude-standard', '-z'))))


def worktree_fingerprint():
    out = {}
    for p in changed_worktree():
        path = ROOT / p
        if path.is_symlink():
            out[p] = ['symlink', os.readlink(path)]
        elif path.is_file():
            out[p] = [digest(path.read_bytes()), path.stat().st_mode]
        else:
            out[p] = None
    return digest(canonical([git_text('rev-parse', 'HEAD'), git_text('status', '--porcelain=v1', '-uall'), out]))
