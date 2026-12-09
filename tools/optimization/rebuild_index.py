"""Rebuild the deterministic source index from a freshly generated SCIP file."""
import argparse
import hashlib
import json
import re
import sqlite3
from pathlib import Path
from collections import Counter
from tree_sitter import Language, Parser
import tree_sitter_rust
import tree_sitter_c
import tree_sitter_cpp
import scip_pb2
from rag_core import ROOT, BASE, snapshot, fingerprint, digest, git_text

PARSERS = {ext: Parser(Language(lang.language())) for ext,lang in {
    '.rs':tree_sitter_rust, '.c':tree_sitter_c, '.h':tree_sitter_cpp,
    '.cpp':tree_sitter_cpp, '.hpp':tree_sitter_cpp, '.cc':tree_sitter_cpp}.items()}
KINDS = set('function_item function_signature_item function_definition struct_item enum_item trait_item impl_item mod_item const_item static_item type_item macro_definition struct_specifier class_specifier enum_specifier namespace_definition type_definition use_declaration extern_crate_declaration preproc_include preproc_def preproc_function_def'.split())
MAX_BYTES=4096

SCHEMA = '''
CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL);
CREATE TABLE files(path TEXT PRIMARY KEY,sha256 TEXT NOT NULL,bytes INTEGER NOT NULL,ast_covered INTEGER NOT NULL,ast_errors INTEGER NOT NULL,scip_covered INTEGER NOT NULL);
CREATE TABLE ast_symbols(id INTEGER PRIMARY KEY,path TEXT NOT NULL,kind TEXT NOT NULL,name TEXT NOT NULL,start_byte INTEGER NOT NULL,end_byte INTEGER NOT NULL,start_line INTEGER NOT NULL,end_line INTEGER NOT NULL,sha256 TEXT NOT NULL);
CREATE TABLE scip_symbols(path TEXT NOT NULL,symbol TEXT NOT NULL,payload BLOB NOT NULL);
CREATE TABLE scip_occurrences(path TEXT NOT NULL,symbol TEXT NOT NULL,symbol_roles INTEGER NOT NULL,source_range TEXT NOT NULL,payload BLOB NOT NULL);
CREATE TABLE scip_documents(path TEXT PRIMARY KEY,payload BLOB NOT NULL);
CREATE TABLE chunks(id INTEGER PRIMARY KEY,path TEXT NOT NULL,start_byte INTEGER NOT NULL,end_byte INTEGER NOT NULL,start_line INTEGER NOT NULL,end_line INTEGER NOT NULL,sha256 TEXT NOT NULL,is_text INTEGER NOT NULL,UNIQUE(path,start_byte,end_byte));
CREATE VIRTUAL TABLE chunks_fts USING fts5(path,content,tokenize='unicode61');
CREATE TABLE include_edges(source_path TEXT NOT NULL,target_path TEXT NOT NULL,source_line INTEGER NOT NULL,kind TEXT NOT NULL);
'''

INDEXES = '''
CREATE INDEX ast_name_idx ON ast_symbols(name);
CREATE INDEX ast_path_idx ON ast_symbols(path);
CREATE INDEX scip_symbol_idx ON scip_symbols(symbol);
CREATE INDEX scip_occ_symbol_idx ON scip_occurrences(symbol);
CREATE INDEX scip_occ_path_idx ON scip_occurrences(path);
CREATE INDEX chunks_path_idx ON chunks(path,start_byte);
CREATE TABLE symbol_definitions AS SELECT DISTINCT path,symbol,source_range FROM scip_occurrences WHERE (symbol_roles & 1)!=0 AND symbol!='';
CREATE INDEX symbol_definitions_idx ON symbol_definitions(symbol);
CREATE TABLE file_dependencies AS SELECT r.path AS source_path,d.path AS target_path,COUNT(DISTINCT r.symbol) AS shared_symbols FROM scip_occurrences r JOIN symbol_definitions d ON r.symbol=d.symbol WHERE (r.symbol_roles & 1)=0 AND r.symbol!='' AND r.symbol NOT LIKE 'local %' AND r.path!=d.path GROUP BY r.path,d.path;
CREATE INDEX dependencies_source_idx ON file_dependencies(source_path);
CREATE INDEX dependencies_target_idx ON file_dependencies(target_path);
'''


def walk(node):
    stack=[node]
    while stack:
        n=stack.pop(); yield n; stack.extend(reversed(n.children))


def split_ranges(data,text):
    if not data:
        yield 0,0; return
    start=0
    while start<len(data):
        end=min(start+MAX_BYTES,len(data))
        if text and end<len(data):
            newline=data.rfind(b'\n',start+MAX_BYTES//2,end)
            if newline>=0: end=newline+1
            else:
                while end>start and data[end]&0xC0==0x80: end-=1
        if end<=start: raise RuntimeError('Invalid UTF-8 chunk boundary')
        yield start,end; start=end


def text_file(path,data):
    if Path(path).suffix.lower()=='.bin' or b'\x00' in data: return False
    try: data.decode('utf-8'); return True
    except UnicodeDecodeError: return False


def build(output, scip, expected):
    if snapshot()!=expected: raise RuntimeError('Source inventory changed before build')
    raw_scip=scip.read_bytes(); index=scip_pb2.Index(); index.ParseFromString(raw_scip)
    if not index.documents: raise RuntimeError('Empty SCIP index')
    docs={d.relative_path.replace('\\','/'):d for d in index.documents}
    if len(docs)!=len(index.documents): raise RuntimeError('Duplicate SCIP documents')
    if not set(docs)&set(expected): raise RuntimeError('SCIP has no source documents')
    if output.exists(): raise RuntimeError(f'Staging DB already exists: {output}')
    db=sqlite3.connect(output); counts=Counter()
    try:
        db.executescript(SCHEMA)
        for path,(h,size) in sorted(expected.items()):
            data=(ROOT/path).read_bytes()
            if len(data)!=size or digest(data)!=h: raise RuntimeError(f'Source changed: {path}')
            parser=PARSERS.get(Path(path).suffix.lower()); errors=0
            if parser:
                tree=parser.parse(data); rows=[]
                for n in walk(tree.root_node):
                    if n.is_error or n.is_missing: errors+=1
                    if n.type not in KINDS: continue
                    child=n.child_by_field_name('name') or n.child_by_field_name('declarator')
                    name=data[child.start_byte:child.end_byte].decode('utf-8','replace') if child is not None else n.type
                    rows.append((path,n.type,name,n.start_byte,n.end_byte,n.start_point[0]+1,n.end_point[0]+1,digest(data[n.start_byte:n.end_byte])))
                db.executemany('INSERT INTO ast_symbols(path,kind,name,start_byte,end_byte,start_line,end_line,sha256) VALUES (?,?,?,?,?,?,?,?)',rows)
                counts['ast_errors']+=errors; counts['ast_files']+=1
            db.execute('INSERT INTO files VALUES (?,?,?,?,?,?)',(path,h,size,int(parser is not None),errors,int(path in docs)))
            is_text=text_file(path,data); rebuilt=hashlib.sha256(); cursor=0; line=1
            for lo,hi in split_ranges(data,is_text):
                if lo!=cursor: raise RuntimeError(f'Coverage gap: {path}')
                raw=data[lo:hi]; next_line=line+raw.count(b'\n')
                rowid=db.execute('INSERT INTO chunks(path,start_byte,end_byte,start_line,end_line,sha256,is_text) VALUES (?,?,?,?,?,?,?)',(path,lo,hi,line,next_line,digest(raw),int(is_text))).lastrowid
                if is_text: db.execute('INSERT INTO chunks_fts(rowid,path,content) VALUES (?,?,?)',(rowid,path,raw.decode('utf-8')))
                rebuilt.update(raw); cursor=hi; line=next_line; counts['chunks']+=1; counts['bytes']+=len(raw)
            if cursor!=size or rebuilt.hexdigest()!=h: raise RuntimeError(f'Reconstruction failed: {path}')
            if path.endswith('.rs') and is_text:
                for match in re.finditer(rb'include!\s*\(\s*"([^"]+)"\s*\)',data):
                    target=(ROOT/path).parent.joinpath(match.group(1).decode('utf-8')).resolve()
                    if target.is_relative_to(ROOT):
                        target=target.relative_to(ROOT).as_posix()
                        if target in expected: db.execute('INSERT INTO include_edges VALUES (?,?,?,?)',(path,target,data.count(b'\n',0,match.start())+1,'rust_include_candidate'))
        for path,doc in docs.items():
            if path not in expected: continue
            db.execute('INSERT INTO scip_documents VALUES (?,?)',(path,doc.SerializeToString()))
            db.executemany('INSERT INTO scip_symbols VALUES (?,?,?)',((path,s.symbol,s.SerializeToString()) for s in doc.symbols))
            db.executemany('INSERT INTO scip_occurrences VALUES (?,?,?,?,?)',((path,o.symbol,o.symbol_roles,json.dumps(list(o.range)),o.SerializeToString()) for o in doc.occurrences))
        db.executemany('INSERT INTO metadata VALUES (?,?)', [('baseline',BASE),('head',git_text('rev-parse','HEAD')),('source_fingerprint',fingerprint(expected)),('scip_sha256',digest(raw_scip)),('scip_metadata',index.metadata.SerializeToString().hex()),('scip_skipped_documents',json.dumps(sorted(set(docs)-set(expected)))),('schema_version','2')])
        db.executescript(INDEXES)
        if counts['bytes']!=sum(x[1] for x in expected.values()) or snapshot()!=expected: raise RuntimeError('Source or byte coverage changed during build')
        if db.execute('PRAGMA integrity_check').fetchone()!=('ok',): raise RuntimeError('SQLite integrity failed')
        db.commit()
        for name in ('files','ast_symbols','scip_documents','scip_occurrences','symbol_definitions','file_dependencies','include_edges'):
            counts[name]=db.execute(f'SELECT COUNT(*) FROM {name}').fetchone()[0]
        print(json.dumps(dict(counts),indent=2)); print('Source and coverage integrity: PASS')
    finally: db.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--output',type=Path,required=True); p.add_argument('--scip',type=Path,required=True); p.add_argument('--snapshot',type=Path,required=True)
    a=p.parse_args(); build(a.output,a.scip,json.loads(a.snapshot.read_text(encoding='utf-8-sig')))
