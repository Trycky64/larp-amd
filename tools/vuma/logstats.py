"""Deterministic statistics from a larp play.log (ANSI escapes stripped).

usage: python tools/vuma/logstats.py PLAY.LOG [--world-draws 1000] [--spike-ms 400] [--json OUT]

Definitions (all stated so numbers are reproducible):
- fps record: line `larp_gpu::host: F fps, M ms/frame (P ms preparing: copies C ms X MB; G ms on the GPU;
  B ms copying back Y MB), D draws/frame`. "world" records are those with D >= --world-draws (menus/loading draw ~3).
- medians: statistics.median (mean of the two middle values for an even count).
- present window: line `times between presents over N frames: ... longest Lms`. A window spans
  (previous window line timestamp, this line timestamp]. Spike window: longest > --spike-ms, counted only
  from the first world fps record onward.
- pipeline wait: line containing `waited for its pipeline in play` with field `ms=<n>`; attributed to the window
  whose span contains its timestamp (attribution by time only, not by duration).
- frame-weighted average fps = sum(N) / sum(window span seconds) over world windows.
"""
import argparse, json, re, statistics as st, datetime as dt
from pathlib import Path

ANSI = re.compile(r'\x1b\[[0-9;]*m')
TS = re.compile(r'^(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d+)Z')
FPS = re.compile(r'larp_gpu::host: ([\d.]+) fps, ([\d.]+) ms/frame \(([\d.]+) ms preparing: copies ([\d.]+) ms ([\d.]+) MB; '
                 r'([\d.]+) ms on the GPU; ([\d.]+) ms copying back ([\d.]+) MB\), (\d+) draws/frame')
WIN = re.compile(r'times between presents over (\d+) frames: shortest ([\d.]+) ms, median ([\d.]+), 95th percentile ([\d.]+), '
                 r'99th ([\d.]+), longest ([\d.]+)')
MEM = re.compile(r'memory: process (\d+) MB private and resident; host copies of title memory (\d+) alive (\d+) MB;.*?'
                 r'submissions started and not finished (\d+); objects waiting for one to finish (\d+)')
WAIT = re.compile(r'waited for its pipeline in play\s+ms=(\d+)')
CARD = re.compile(r"the card's own: budget (\d+) MB, in use (\d+) MB.*?the PC's shared with the card: budget (\d+) MB, in use (\d+) MB")


def ts(line):
    m = TS.match(line)
    return dt.datetime.fromisoformat(m.group(1)[:26]) if m else None


def summ(v):
    if not v:
        return None
    s = sorted(v)
    return {'n': len(v), 'median': round(st.median(v), 2), 'mean': round(st.mean(v), 2), 'min': s[0], 'max': s[-1]}


def analyse(path, world_draws=1000, spike_ms=400.0):
    lines = [ANSI.sub('', l) for l in Path(path).read_text(encoding='utf-8', errors='replace').splitlines()]
    fps, wins, mem, waits, card = [], [], [], [], []
    for l in lines:
        t = ts(l)
        if (m := FPS.search(l)):
            fps.append((t, [float(x) for x in m.groups()]))
        elif (m := WIN.search(l)):
            wins.append((t, int(m.group(1)), [float(x) for x in m.groups()[1:]]))
        elif (m := MEM.search(l)):
            mem.append((t, [int(x) for x in m.groups()]))
        elif (m := WAIT.search(l)):
            waits.append((t, int(m.group(1))))
        elif (m := CARD.search(l)):
            card.append((t, [int(x) for x in m.groups()]))
    world = [r for t, r in fps if r[8] >= world_draws]
    first_world = next((t for t, r in fps if r[8] >= world_draws), None)
    cols = ['fps', 'ms_frame', 'ms_preparing', 'ms_copies', 'mb_copies', 'ms_gpu', 'ms_copyback', 'mb_copyback', 'draws']
    out = {'log': str(path), 'fps_records_total': len(fps), 'world_draws_threshold': world_draws,
           'world_records': len(world), 'first_world_record': first_world and first_world.isoformat(),
           'world': {c: summ([r[i] for r in world]) for i, c in enumerate(cols)}}
    spikes, frames, secs, all_long = [], 0, 0.0, []
    for i, (t, n, v) in enumerate(wins):
        if i == 0 or first_world is None or t < first_world:
            continue
        prev = wins[i - 1][0]
        frames += n
        secs += (t - prev).total_seconds()
        all_long.append(v[4])
        if v[4] > spike_ms:
            w = [ms for (tw, ms) in waits if prev < tw <= t]
            spikes.append({'end': t.strftime('%H:%M:%S'), 'longest_ms': v[4], 'p99_ms': v[3], 'waits_in_window_ms': w})
    out['world_windows'] = len(all_long)
    out['frame_weighted_avg_fps'] = round(frames / secs, 2) if secs else None
    out['spike_threshold_ms'] = spike_ms
    out['spike_windows'] = len(spikes)
    out['spike_windows_with_pipeline_wait'] = sum(1 for s in spikes if s['waits_in_window_ms'])
    out['spikes'] = spikes
    out['pipeline_waits'] = {'count': len(waits), 'sum_ms': sum(m for _, m in waits), 'max_ms': max((m for _, m in waits), default=0),
                             'first': waits[0][0].isoformat() if waits else None}
    out['memory'] = {k: summ([r[i] for _, r in mem]) for i, k in
                     enumerate(['process_private_mb', 'host_copies', 'host_copies_mb', 'subs_in_flight', 'objects_waiting'])}
    out['card_memory'] = {k: summ([r[i] for _, r in card]) for i, k in
                          enumerate(['local_budget_mb', 'local_use_mb', 'shared_budget_mb', 'shared_use_mb'])} if card else None
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('log')
    p.add_argument('--world-draws', type=int, default=1000)
    p.add_argument('--spike-ms', type=float, default=400.0)
    p.add_argument('--json')
    a = p.parse_args()
    r = analyse(a.log, a.world_draws, a.spike_ms)
    s = json.dumps(r, indent=1)
    if a.json:
        Path(a.json).write_text(s, encoding='utf-8')
    print(s)


if __name__ == '__main__':
    main()
