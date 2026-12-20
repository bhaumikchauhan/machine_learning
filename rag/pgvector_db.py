"""MedCPT pieces in Postgres with pgvector (plan step V5). The container: pgvector/compose.yml.

Setup, once (PowerShell, from rag/):
    docker compose -f pgvector/compose.yml up -d
    $env:UV_CACHE_DIR="D:\\uv-cache"; uv pip install --python venv\\Scripts\\python.exe "psycopg[binary]" pgvector
Then in the notebook: conn = connect(); load_pieces(...); build_hnsw(conn).

Table `pieces`, one row per piece vector (as in the FAISS index), with the passage it belongs to stored next to it
(FAISS needed the separate `owner` array for that):
    row         integer primary key    the piece's row in medcpt_pieces.npy
    passage_id  bigint                 the passage it belongs to
    embedding   vector(768)

A search is `ORDER BY embedding <#> question LIMIT 300`. `<#>` is the NEGATIVE inner product (Postgres sorts
ascending), so the first rows have the largest dot product, as in FAISS. With the HNSW index, a query returns at
most `hnsw.ef_search` rows, so ef_search must be at least the 300 pieces asked for (pgvector allows up to 1,000).
With index scans switched off, Postgres reads every row: exact search.
"""
import re
import time

import psycopg
from pgvector.psycopg import register_vector

DSN = "host=127.0.0.1 port=5432 dbname=rag user=rag"
PIECES = 300


def connect():
    """A connection with the vector extension and numpy arrays registered as `vector`."""
    conn = psycopg.connect(DSN, autocommit=True)
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    register_vector(conn)
    return conn


def load_pieces(conn, pieces, owner, passage_ids):
    """Recreate the table and copy every piece in (binary COPY). Returns the seconds taken."""
    start = time.perf_counter()
    conn.execute("DROP TABLE IF EXISTS pieces")
    conn.execute("CREATE TABLE pieces (row integer PRIMARY KEY, passage_id bigint NOT NULL, "
                 f"embedding vector({pieces.shape[1]}) NOT NULL)")
    with conn.cursor() as cursor:
        with cursor.copy("COPY pieces (row, passage_id, embedding) FROM STDIN WITH (FORMAT BINARY)") as copy:
            copy.set_types(["int4", "int8", "vector"])
            for row, (vector, passage_row) in enumerate(zip(pieces, owner)):
                copy.write_row([row, int(passage_ids[passage_row]), vector])
    conn.execute("ANALYZE pieces")
    return time.perf_counter() - start


def build_hnsw(conn, links=16, build_list=64):
    """(Re)build the HNSW index on inner product (pgvector's defaults: m 16, ef_construction 64). Returns seconds."""
    conn.execute("DROP INDEX IF EXISTS pieces_hnsw")
    conn.execute("SET maintenance_work_mem = '1GB'")             # the whole graph fits in memory while building
    start = time.perf_counter()
    conn.execute(f"CREATE INDEX pieces_hnsw ON pieces USING hnsw (embedding vector_ip_ops) "
                 f"WITH (m = {int(links)}, ef_construction = {int(build_list)})")
    return time.perf_counter() - start


def query_plan(conn, question_vector, exact=False):
    """Postgres's plan for one search: shows whether it uses the HNSW index or reads every row."""
    conn.execute(f"SET enable_indexscan = {'off' if exact else 'on'}")
    rows = conn.execute("EXPLAIN SELECT passage_id FROM pieces ORDER BY embedding <#> %s LIMIT %s",
                        (question_vector, PIECES)).fetchall()
    return re.sub(r"'\[[^\]]*\]'::vector", "<question>", "\n".join(r[0] for r in rows))   # not the 768 numbers


def search(conn, question_vectors, k=100, ef_search=None, exact=False, pieces=PIECES):
    """Top k passage ids per question, and the seconds per question.

    One query per question, as a database client would send them. exact=True switches index scans off, so
    Postgres compares the question with every row; otherwise the HNSW index is used with the given ef_search.
    """
    conn.execute(f"SET enable_indexscan = {'off' if exact else 'on'}")
    if not exact:
        if ef_search is None or ef_search < pieces:
            raise ValueError(f"ef_search must be at least {pieces}: the index returns at most ef_search rows")
        conn.execute(f"SET hnsw.ef_search = {int(ef_search)}")
    ranked = []
    start = time.perf_counter()
    with conn.cursor() as cursor:
        for vector in question_vectors:
            cursor.execute("SELECT passage_id FROM pieces ORDER BY embedding <#> %s LIMIT %s", (vector, pieces))
            found, seen = [], set()
            for (passage_id,) in cursor:
                if passage_id not in seen:              # rows come best first: a passage's first row is its best piece
                    seen.add(passage_id)
                    found.append(int(passage_id))
                    if len(found) == k:
                        break
            ranked.append(found)
    seconds = (time.perf_counter() - start) / len(question_vectors)
    short = sum(len(r) < k for r in ranked)
    if short:
        print(f"  {short} questions got fewer than {k} passages from {pieces} pieces")
    return ranked, seconds
