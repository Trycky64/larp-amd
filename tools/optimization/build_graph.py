import sqlite3
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DB = ROOT / ".cache/code-index.sqlite"

start = time.perf_counter()
conn = sqlite3.connect(DB)

try:
    conn.execute("BEGIN IMMEDIATE")

    conn.execute("DROP TABLE IF EXISTS symbol_definitions")
    conn.execute("DROP TABLE IF EXISTS file_dependencies")

    conn.execute("""
        CREATE TABLE symbol_definitions AS
        SELECT DISTINCT
            path,
            symbol,
            source_range
        FROM scip_occurrences
        WHERE (symbol_roles & 1) != 0
          AND symbol != ''
    """)

    conn.execute("""
        CREATE INDEX symbol_definitions_idx
        ON symbol_definitions(symbol)
    """)

    conn.execute("""
        CREATE TABLE file_dependencies AS
        SELECT
            r.path AS source_path,
            d.path AS target_path,
            COUNT(DISTINCT r.symbol) AS shared_symbols
        FROM scip_occurrences r
        JOIN symbol_definitions d
            ON r.symbol = d.symbol
        WHERE (r.symbol_roles & 1) = 0
          AND r.symbol != ''
          AND r.symbol NOT LIKE 'local %'
          AND r.path != d.path
        GROUP BY r.path, d.path
    """)

    conn.execute("""
        CREATE INDEX dependencies_source_idx
        ON file_dependencies(source_path)
    """)

    conn.execute("""
        CREATE INDEX dependencies_target_idx
        ON file_dependencies(target_path)
    """)

    integrity = conn.execute(
        "PRAGMA integrity_check"
    ).fetchone()[0]

    if integrity != "ok":
        raise RuntimeError(integrity)

    conn.commit()

except Exception:
    conn.rollback()
    raise

print("\n=== DEPENDENCY GRAPH ===")

for table in [
    "symbol_definitions",
    "file_dependencies",
    "include_edges"
]:
    count = conn.execute(
        f"SELECT COUNT(*) FROM {table}"
    ).fetchone()[0]

    print(f"{table}: {count:,}")

print("\n=== MOST REFERENCED FILES ===")

for row in conn.execute("""
    SELECT
        target_path,
        COUNT(*) AS incoming_files,
        SUM(shared_symbols) AS symbol_links
    FROM file_dependencies
    GROUP BY target_path
    ORDER BY incoming_files DESC
    LIMIT 15
"""):
    print(*row)

for path in [
    "crates/larp-gpu/src/resource.rs",
    "crates/larp-gpu/src/sparse.rs",
    "crates/larp-shader/src/emit/by_hash.rs"
]:
    print("\n===", path, "===")

    print("Outgoing dependencies:")

    for row in conn.execute("""
        SELECT target_path, shared_symbols
        FROM file_dependencies
        WHERE source_path = ?
        ORDER BY shared_symbols DESC
        LIMIT 10
    """, (path,)):
        print(*row)

    print("Incoming dependencies:")

    for row in conn.execute("""
        SELECT source_path, shared_symbols
        FROM file_dependencies
        WHERE target_path = ?
        ORDER BY shared_symbols DESC
        LIMIT 10
    """, (path,)):
        print(*row)

print("\nSQLite integrity:", integrity)
print("Elapsed:", round(time.perf_counter() - start, 2), "s")

conn.close()
