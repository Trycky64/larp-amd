"""Read-only upstream monitoring; never merge, rebase or change source files."""
import argparse
import datetime as dt
import json
import subprocess
import threading
from pathlib import Path
from rag_core import ROOT, CACHE, BASE, atomic_json


def git(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT, timeout=120).decode('utf-8', errors='replace').strip()


def check():
    git('fetch', '--no-tags', 'upstream', '+refs/heads/main:refs/remotes/upstream/main')
    head = git('rev-parse', 'upstream/main')
    local = git('rev-parse', 'HEAD')
    common = git('merge-base', local, head)
    record = {'checked_at': dt.datetime.now(dt.timezone.utc).isoformat(), 'upstream_head': head,
              'local_head': local, 'merge_base': common,
              'commits_not_in_local': git('log', '--format=%h %s', f'{local}..{head}').splitlines(),
              'changed_paths': git('diff', '--name-status', common, head).splitlines(),
              'baseline_diff': git('diff', '--stat', BASE, head)}
    folder = CACHE / 'upstream'
    atomic_json(folder / (head + '.json'), record)
    atomic_json(folder / 'latest.json', record)
    print(f'Upstream {head}: {len(record["commits_not_in_local"])} commits not in local HEAD; {len(record["changed_paths"])} changed paths', flush=True)
    return record


class Watch:
    def __init__(self, interval=900):
        self.interval = interval
        self.stop = threading.Event()
        self.mutex = threading.Lock()
        self.error = None
        self.thread = None

    def poll(self):
        with self.mutex:
            record = check()
            if self.error is not None:
                raise RuntimeError('Periodic upstream check failed earlier: ' + self.error)
            return record

    def loop(self):
        while not self.stop.wait(self.interval):
            try:
                self.poll()
            except Exception as exc:
                self.error = str(exc)
                print('Upstream monitor failed: ' + self.error, flush=True)
                return

    def __enter__(self):
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.stop.set()
        self.thread.join()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--watch', action='store_true')
    p.add_argument('--interval', type=int, default=900)
    a = p.parse_args()
    if a.interval < 60: p.error('interval must be at least 60 seconds')
    with Watch(a.interval) as w:
        print(json.dumps(w.poll(), indent=2, ensure_ascii=True))
        if a.watch:
            try:
                while not w.stop.wait(1):
                    if w.error: raise RuntimeError(w.error)
            except KeyboardInterrupt:
                pass

if __name__ == '__main__':
    main()
