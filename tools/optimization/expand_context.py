import argparse
import hashlib
import json
import sqlite3
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parents[2]
DB = ROOT / ".cache/code-index.sqlite"


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def read_source(conn, path, cache):
    if path not in cache:
        row = conn.execute(
            "SELECT sha256 FROM files WHERE path = ?",
            (path,)
        ).fetchone()

        if row is None:
            raise RuntimeError(f"Unindexed source: {path}")

        data = (ROOT / path).read_bytes()

        if sha256(data) != row[0]:
            raise RuntimeError(f"Stale source: {path}")

        cache[path] = data

    return cache[path]


def range_lines(raw):
    r = json.loads(raw)

    if len(r) == 3:
        return r[0] + 1, r[0] + 1

    if len(r) == 4:
        return r[0] + 1, r[2] + 1

    raise RuntimeError(f"Invalid SCIP range: {r}")


def overlap(a, b, c, d):
    return a <= d and c <= b


def expand(seeds, max_bytes, max_results):
    conn = sqlite3.connect(
        DB.resolve().as_uri() + "?mode=ro",
        uri=True
    )

    cache = {}
    candidates = defaultdict(
        lambda: {"score": 0.0, "symbols": set()}
    )

    try:
        for rank, seed in enumerate(seeds, 1):
            path = seed["path"]
            data = read_source(conn, path, cache)

            raw = data[
                seed["start_byte"]:seed["end_byte"]
            ]

            if sha256(raw) != seed["sha256"]:
                raise RuntimeError(
                    f"Invalid seed hash: {path}"
                )

            lo = seed["start_line"]
            hi = seed["end_line"]

            symbols = set()

            for symbol, source_range, roles in conn.execute("""
                SELECT symbol, source_range, symbol_roles
                FROM scip_occurrences
                WHERE path = ?
                  AND symbol != ''
            """, (path,)):
                a, b = range_lines(source_range)

                if not overlap(lo, hi, a, b):
                    continue

                if roles & 1:
                    continue

                symbols.add(symbol)

            for symbol in symbols:
                rows = conn.execute("""
                    SELECT path, source_range
                    FROM symbol_definitions
                    WHERE symbol = ?
                """, (symbol,)).fetchall()

                # SCIP local symbols are document-scoped.
                if symbol.startswith("local "):
                    rows = [
                        row for row in rows
                        if row[0] == path
                    ]

                # Penalize ambiguous or widespread symbols.
                weight = 1.0 / (
                    rank * max(1, len(rows))
                )

                for target, source_range in rows:
                    a, b = range_lines(source_range)

                    key = (target, a, b)

                    candidates[key]["score"] += weight
                    candidates[key]["symbols"].add(symbol)

        ranked = sorted(
            candidates.items(),
            key=lambda item: (
                -item[1]["score"], item[0]
            )
        )

        results = []
        used_bytes = 0

        occupied = defaultdict(list)

        for seed in seeds:
            occupied[seed["path"]].append((
                seed["start_byte"],
                seed["end_byte"]
            ))

        for (path, lo, hi), meta in ranked:
            if len(results) >= max_results:
                break

            data = read_source(conn, path, cache)

            node = conn.execute("""
                SELECT
                    kind, name,
                    start_byte, end_byte
                FROM ast_symbols
                WHERE path = ?
                  AND start_line <= ?
                  AND end_line >= ?
                  AND end_byte > start_byte
                ORDER BY
                    CASE WHEN kind IN (
                        'function_item',
                        'function_definition',
                        'const_item',
                        'static_item',
                        'struct_item',
                        'enum_item',
                        'type_item'
                    ) THEN 0 ELSE 1 END,
                    end_byte - start_byte
                LIMIT 1
            """, (path, lo, hi)).fetchone()

            if node and node[3] - node[2] <= 8192:
                kind, name, start, end = node
                complete_ast_node = True
            else:
                chunk = conn.execute("""
                    SELECT start_byte, end_byte
                    FROM chunks
                    WHERE path = ?
                      AND start_line <= ?
                      AND end_line >= ?
                      AND is_text = 1
                    ORDER BY
                        end_byte - start_byte
                    LIMIT 1
                """, (path, lo, hi)).fetchone()

                if chunk is None:
                    continue

                start, end = chunk
                kind, name = "fragment", ""
                complete_ast_node = False

            if any(
                start < b and a < end
                for a, b in occupied[path]
            ):
                continue

            raw = data[start:end]

            if used_bytes + len(raw) > max_bytes:
                continue

            try:
                code = raw.decode("utf-8")
            except UnicodeDecodeError:
                continue

            results.append({
                "path": path,
                "start_byte": start,
                "end_byte": end,
                "start_line": data.count(
                    b"\n", 0, start
                ) + 1,
                "end_line": data.count(
                    b"\n", 0, max(start, end - 1)
                ) + 1,
                "kind": kind,
                "name": name,
                "complete_ast_node": complete_ast_node,
                "sha256": sha256(raw),
                "channel": "scip_definition",
                "symbols": sorted(meta["symbols"]),
                "score": round(meta["score"], 8),
                "code": code
            })

            occupied[path].append((start, end))
            used_bytes += len(raw)

        # Detect changes during retrieval.
        for path, data in cache.items():
            if sha256((ROOT / path).read_bytes()) != sha256(data):
                raise RuntimeError(
                    f"Source changed during retrieval: {path}"
                )

        return {
            "seed_count": len(seeds),
            "candidate_definitions": len(candidates),
            "expanded_count": len(results),
            "expanded_bytes": used_bytes,
            "source_integrity": "PASS",
            "results": results
        }

    finally:
        conn.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("seeds", type=Path)
    parser.add_argument("--max-bytes", type=int, default=12000)
    parser.add_argument("--top", type=int, default=8)

    args = parser.parse_args()

    seeds = json.loads(
        args.seeds.read_text(encoding="utf-8-sig")
    )

    result = expand(seeds, args.max_bytes, args.top)

    print(json.dumps(result, indent=2, ensure_ascii=True))
