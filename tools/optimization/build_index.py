import hashlib
import json
import sqlite3
import subprocess
from pathlib import Path

from tree_sitter import Language, Parser
import tree_sitter_rust
import tree_sitter_c
import tree_sitter_cpp
import scip_pb2

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / ".cache"
BASE = "6b5c936a56d376f6b3d24225be9cd855eae73b5a"
DB = CACHE / "code-index.sqlite"
TEMP = CACHE / "code-index.tmp.sqlite"

PARSERS = {
    ".rs": Parser(Language(tree_sitter_rust.language())),
    ".c": Parser(Language(tree_sitter_c.language())),
    ".h": Parser(Language(tree_sitter_cpp.language())),
    ".cpp": Parser(Language(tree_sitter_cpp.language())),
    ".hpp": Parser(Language(tree_sitter_cpp.language())),
    ".cc": Parser(Language(tree_sitter_cpp.language())),
}

NODE_TYPES = {
    "function_item",
    "function_signature_item",
    "function_definition",
    "struct_item",
    "enum_item",
    "trait_item",
    "impl_item",
    "mod_item",
    "const_item",
    "static_item",
    "type_item",
    "macro_definition",
    "struct_specifier",
    "class_specifier",
    "enum_specifier",
    "namespace_definition",
    "type_definition",
    "use_declaration",
    "extern_crate_declaration",
    "preproc_include",
    "preproc_def",
    "preproc_function_def",
}


def git(*args):
    return subprocess.check_output(
        ["git", *args], cwd=ROOT
    )


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def tracked_files():
    return [
        p.decode("utf-8")
        for p in git(
            "ls-tree", "-r", "--name-only", "-z", BASE
        ).split(b"\0")
        if p
    ]


def snapshot(paths):
    return {
        p: sha256((ROOT / p).read_bytes())
        for p in paths
    }


def walk(node):
    stack = [node]
    while stack:
        current = stack.pop()
        yield current
        stack.extend(reversed(current.named_children))


def node_name(node, data):
    child = node.child_by_field_name("name")

    if child is None:
        child = node.child_by_field_name("declarator")

    if child is None:
        return node.type

    return data[
        child.start_byte:child.end_byte
    ].decode("utf-8", errors="replace")


CACHE.mkdir(exist_ok=True)

paths = tracked_files()
before = snapshot(paths)

# Initial SCIP index belongs to the upstream baseline.
changed = git("diff", "--name-only", BASE, "--").decode(
    "utf-8"
).splitlines()

unexpected = [p for p in changed if p != ".gitignore"]

if unexpected:
    raise RuntimeError(
        "Baseline changed; refresh SCIP first: "
        + ", ".join(unexpected)
    )

index = scip_pb2.Index()
scip_data = (CACHE / "index.scip").read_bytes()
index.ParseFromString(scip_data)

indexed_paths = {
    d.relative_path.replace("\\", "/")
    for d in index.documents
}

if TEMP.exists():
    TEMP.unlink()

conn = sqlite3.connect(TEMP)

conn.executescript("""
CREATE TABLE metadata (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE files (
    path TEXT PRIMARY KEY,
    sha256 TEXT NOT NULL,
    bytes INTEGER NOT NULL,
    ast_covered INTEGER NOT NULL,
    ast_errors INTEGER NOT NULL,
    scip_covered INTEGER NOT NULL
);

CREATE TABLE ast_symbols (
    id INTEGER PRIMARY KEY,
    path TEXT NOT NULL,
    kind TEXT NOT NULL,
    name TEXT NOT NULL,
    start_byte INTEGER NOT NULL,
    end_byte INTEGER NOT NULL,
    start_line INTEGER NOT NULL,
    end_line INTEGER NOT NULL,
    sha256 TEXT NOT NULL
);

CREATE TABLE scip_symbols (
    path TEXT NOT NULL,
    symbol TEXT NOT NULL,
    payload BLOB NOT NULL
);

CREATE TABLE scip_occurrences (
    path TEXT NOT NULL,
    symbol TEXT NOT NULL,
    symbol_roles INTEGER NOT NULL,
    source_range TEXT NOT NULL,
    payload BLOB NOT NULL
);

CREATE TABLE scip_documents (
    path TEXT PRIMARY KEY,
    payload BLOB NOT NULL
);

CREATE INDEX ast_name_idx ON ast_symbols(name);
CREATE INDEX ast_path_idx ON ast_symbols(path);
CREATE INDEX scip_symbol_idx ON scip_symbols(symbol);
CREATE INDEX scip_occ_symbol_idx ON scip_occurrences(symbol);
CREATE INDEX scip_occ_path_idx ON scip_occurrences(path);
""")

for path in paths:
    data = (ROOT / path).read_bytes()
    parser = PARSERS.get(Path(path).suffix.lower())
    errors = 0

    if parser is not None:
        tree = parser.parse(data)
        rows = []

        for node in walk(tree.root_node):
            if node.is_error or node.is_missing:
                errors += 1

            if node.type not in NODE_TYPES:
                continue

            raw = data[node.start_byte:node.end_byte]

            rows.append((
                path,
                node.type,
                node_name(node, data),
                node.start_byte,
                node.end_byte,
                node.start_point[0] + 1,
                node.end_point[0] + 1,
                sha256(raw),
            ))

        conn.executemany("""
            INSERT INTO ast_symbols (
                path, kind, name,
                start_byte, end_byte,
                start_line, end_line, sha256
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, rows)

    conn.execute(
        "INSERT INTO files VALUES (?, ?, ?, ?, ?, ?)",
        (
            path,
            before[path],
            len(data),
            int(parser is not None),
            errors,
            int(path in indexed_paths),
        ),
    )

for doc in index.documents:
    path = doc.relative_path.replace("\\", "/")

    conn.execute(
        "INSERT INTO scip_documents VALUES (?, ?)",
        (path, doc.SerializeToString()),
    )

    conn.executemany(
        "INSERT INTO scip_symbols VALUES (?, ?, ?)",
        (
            (path, s.symbol, s.SerializeToString())
            for s in doc.symbols
        ),
    )

    conn.executemany(
        "INSERT INTO scip_occurrences VALUES (?, ?, ?, ?, ?)",
        (
            (
                path,
                o.symbol,
                o.symbol_roles,
                json.dumps(list(o.range)),
                o.SerializeToString(),
            )
            for o in doc.occurrences
        ),
    )

conn.executemany(
    "INSERT INTO metadata VALUES (?, ?)",
    [
        ("baseline", BASE),
        ("scip_sha256", sha256(scip_data)),
        ("scip_metadata", index.metadata.SerializeToString().hex()),
        ("schema_version", "1"),
    ],
)

after = snapshot(paths)

if before != after:
    conn.close()
    TEMP.unlink()
    raise RuntimeError("SOURCE INTEGRITY CHECK FAILED")

conn.commit()

integrity = conn.execute(
    "PRAGMA integrity_check"
).fetchone()[0]

if integrity != "ok":
    conn.close()
    raise RuntimeError(integrity)

print("\n=== INDEX RESULTS ===")

for table in [
    "files",
    "ast_symbols",
    "scip_documents",
    "scip_symbols",
    "scip_occurrences",
]:
    count = conn.execute(
        f"SELECT COUNT(*) FROM {table}"
    ).fetchone()[0]

    print(f"{table}: {count}")

print("\n=== AST COVERAGE ===")
print(conn.execute("""
    SELECT SUM(ast_covered), SUM(ast_errors)
    FROM files
""").fetchone())

print("\n=== AST ERRORS ===")
for row in conn.execute("""
    SELECT path, ast_errors
    FROM files
    WHERE ast_errors > 0
    ORDER BY ast_errors DESC
"""):
    print(*row)

print("\n=== RUST WITHOUT SCIP ===")
for row in conn.execute("""
    SELECT path, ast_covered
    FROM files
    WHERE path LIKE '%.rs'
    AND scip_covered = 0
"""):
    print(*row)

conn.close()
TEMP.replace(DB)

print("\nSQLite integrity:", integrity)
print("Source integrity: PASS")
print("Files verified:", len(paths))
print("Database size MB:", round(DB.stat().st_size / 1048576, 2))
print("Database:", DB)
