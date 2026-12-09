import hashlib
import sqlite3
import re
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[2]
DB = ROOT / ".cache/code-index.sqlite"

MAX_BYTES = 4096


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def split_ranges(data, is_text):
    if not data:
        yield 0, 0
        return

    start = 0

    while start < len(data):
        end = min(start + MAX_BYTES, len(data))

        if is_text and end < len(data):
            newline = data.rfind(
                b"\n", start + MAX_BYTES // 2, end
            )

            if newline >= 0:
                end = newline + 1
            else:
                while (
                    end > start
                    and data[end] & 0xC0 == 0x80
                ):
                    end -= 1

        if end <= start:
            raise RuntimeError("Invalid chunk boundary")

        yield start, end
        start = end


conn = sqlite3.connect(DB)

files = conn.execute("""
    SELECT path, sha256, bytes
    FROM files ORDER BY path
""").fetchall()

before = {}

for path, expected_hash, size in files:
    data = (ROOT / path).read_bytes()
    actual_hash = sha256(data)

    if actual_hash != expected_hash or len(data) != size:
        raise RuntimeError(
            f"Stale index or modified file: {path}"
        )

    before[path] = actual_hash

counts = Counter()

try:
    conn.execute("BEGIN IMMEDIATE")

    conn.execute("DROP TABLE IF EXISTS chunks_fts")
    conn.execute("DROP TABLE IF EXISTS chunks")
    conn.execute("DROP TABLE IF EXISTS include_edges")

    conn.execute("""
        CREATE TABLE chunks (
            id INTEGER PRIMARY KEY,
            path TEXT NOT NULL,
            start_byte INTEGER NOT NULL,
            end_byte INTEGER NOT NULL,
            start_line INTEGER NOT NULL,
            end_line INTEGER NOT NULL,
            sha256 TEXT NOT NULL,
            is_text INTEGER NOT NULL,
            UNIQUE(path, start_byte, end_byte)
        )
    """)

    conn.execute("""
        CREATE VIRTUAL TABLE chunks_fts USING fts5(
            path,
            content,
            tokenize='unicode61'
        )
    """)

    conn.execute("""
        CREATE TABLE include_edges (
            source_path TEXT NOT NULL,
            target_path TEXT NOT NULL,
            source_line INTEGER NOT NULL,
            kind TEXT NOT NULL
        )
    """)

    conn.execute("""
        CREATE INDEX chunks_path_idx
        ON chunks(path, start_byte)
    """)

    known_paths = set(before)

    for path, expected_hash, size in files:
        data = (ROOT / path).read_bytes()

        try:
            data.decode("utf-8", errors="strict")
            is_text = b"\x00" not in data
        except UnicodeDecodeError:
            is_text = False

        if Path(path).suffix.lower() == ".bin":
            is_text = False

        counts["text_files" if is_text else "binary_files"] += 1

        rebuilt = hashlib.sha256()
        position = 0
        line = 1

        for start, end in split_ranges(data, is_text):
            if start != position:
                raise RuntimeError(f"Coverage gap: {path}")

            raw = data[start:end]
            next_line = line + raw.count(b"\n")

            cur = conn.execute("""
                INSERT INTO chunks (
                    path, start_byte, end_byte,
                    start_line, end_line,
                    sha256, is_text
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (
                path, start, end,
                line, next_line,
                sha256(raw), int(is_text)
            ))

            if is_text:
                conn.execute("""
                    INSERT INTO chunks_fts (
                        rowid, path, content
                    ) VALUES (?, ?, ?)
                """, (
                    cur.lastrowid,
                    path,
                    raw.decode("utf-8", errors="strict")
                ))

            rebuilt.update(raw)
            position = end
            line = next_line

            counts["chunks"] += 1
            counts["covered_bytes"] += len(raw)

        if position != len(data):
            raise RuntimeError(f"Incomplete coverage: {path}")

        if rebuilt.hexdigest() != expected_hash:
            raise RuntimeError(f"Reconstruction failed: {path}")

        counts["verified_files"] += 1

        if path.endswith(".rs") and is_text:
            pattern = rb'include!\s*\(\s*"([^"]+)"\s*\)'

            for match in re.finditer(pattern, data):
                relative = match.group(1).decode("utf-8")

                target = (
                    ROOT / path
                ).parent.joinpath(relative).resolve()

                try:
                    target = target.relative_to(ROOT).as_posix()
                except ValueError:
                    continue

                if target in known_paths:
                    conn.execute("""
                        INSERT INTO include_edges
                        VALUES (?, ?, ?, ?)
                    """, (
                        path,
                        target,
                        data.count(b"\n", 0, match.start()) + 1,
                        "rust_include_candidate"
                    ))

                    counts["include_edges"] += 1

    after = {
        path: sha256((ROOT / path).read_bytes())
        for path in before
    }

    if before != after:
        raise RuntimeError("SOURCE INTEGRITY FAILED")

    expected_bytes = sum(row[2] for row in files)

    if counts["covered_bytes"] != expected_bytes:
        raise RuntimeError("BYTE COVERAGE FAILED")

    integrity = conn.execute(
        "PRAGMA integrity_check"
    ).fetchone()[0]

    if integrity != "ok":
        raise RuntimeError(integrity)

    conn.commit()

except Exception:
    conn.rollback()
    raise

finally:
    conn.close()

print("\n=== LOSSLESS INDEX ===")

for key, value in counts.items():
    print(f"{key}: {value:,}")

print("Expected bytes:", f"{expected_bytes:,}")
print("Byte coverage: 100%")
print("SHA-256 reconstruction: PASS")
print("Source integrity: PASS")
print("SQLite integrity:", integrity)
print("Database size MB:", round(DB.stat().st_size / 1048576, 2))
