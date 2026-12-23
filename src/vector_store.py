import json
import logging
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Callable, Optional
 
import chromadb
import psycopg
from dotenv import load_dotenv
from pgvector.psycopg import register_vector
from psycopg import sql
 
from embedder import embed_texts
 
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")
 
log = logging.getLogger("uvicorn.error")
 
CHROMA_PERSIST_DIR = os.getenv(
    "CHROMA_PERSIST_DIR", str(PROJECT_ROOT / "storage" / "chroma_db")
)
CHROMA_EMAIL_COLLECTION = os.getenv("CHROMA_EMAIL_COLLECTION", "email_summaries")
CHROMA_ATTACHMENT_COLLECTION = os.getenv(
    "CHROMA_ATTACHMENT_COLLECTION", "attachment_chunk_summaries"
)
STORAGE_EMAILS_DIR = PROJECT_ROOT / "storage" / "emails"
 
VECTOR_TABLE_NAME = os.getenv("VECTOR_TABLE_NAME", "email_message_vectors")
ATTACHMENT_TABLE_NAME = os.getenv("ATTACHMENT_TABLE_NAME", "email_attachments")
for _name in (VECTOR_TABLE_NAME, ATTACHMENT_TABLE_NAME):
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", _name):
        raise RuntimeError(f"Invalid table name: {_name}")
 
 
@lru_cache(maxsize=1)
def _get_chroma_client() -> chromadb.ClientAPI:
    Path(CHROMA_PERSIST_DIR).mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)
 
 
def _get_email_collection():
    client = _get_chroma_client()
    return client.get_or_create_collection(
        name=CHROMA_EMAIL_COLLECTION,
        metadata={"hnsw:space": "cosine"},
    )
 
 
def _get_attachment_collection():
    return _get_chroma_client().get_or_create_collection(
        name=CHROMA_ATTACHMENT_COLLECTION,
        metadata={"hnsw:space": "cosine"},
    )
 
 
def persist_attachment_outputs(
    email_uuid: str,
    pdf_uuid: str,
    filename: str,
    attachment_sha256: str,
    parsed: dict,
    chunks: list[dict],
    summary: dict,
    embed_fn: Callable[[list[str]], list[list[float]]] = embed_texts,
) -> None:
    """Store attachment artifacts and summary vectors in PostgreSQL and ChromaDB."""
    summarized_chunks = [
        chunk for chunk in chunks
        if isinstance(chunk.get("chunk_summary"), str)
        and chunk["chunk_summary"].strip()
    ]
    summary_texts = [chunk["chunk_summary"].strip() for chunk in summarized_chunks]
    complete_text = "\n\n".join(summary_texts) or f"{filename} {attachment_sha256}"
    vectors = embed_fn([*summary_texts, complete_text])
    if len(vectors) != len(summary_texts) + 1:
        raise RuntimeError("Embedding provider returned an unexpected number of vectors")
 
    chunk_embeddings = list(zip(summarized_chunks, vectors[:-1]))
    from db import save_attachment_artifacts
 
    save_attachment_artifacts(
        email_uuid=email_uuid,
        pdf_uuid=pdf_uuid,
        attachment_sha256=attachment_sha256,
        filename=filename,
        parsed=parsed,
        chunks=chunks,
        summary=summary,
        embeddings=chunk_embeddings,
    )
 
    attachment_json = json.dumps(summary, ensure_ascii=False)
    ids = [
        f"{email_uuid}__{attachment_sha256}__{chunk['chunk_id']}"
        for chunk in summarized_chunks
    ]
    documents = [chunk["chunk_summary"].strip() for chunk in summarized_chunks]
    metadatas = [
        {
            "email_uuid": str(email_uuid),
            "pdf_uuid": str(pdf_uuid),
            "attachment_sha256": str(attachment_sha256),
            "filename": str(filename),
            "chunk_id": str(chunk["chunk_id"]),
            "chunk_index": int(chunk["chunk_index"]),
            "page_number": int(chunk.get("page_number") or 0),
            "doc_type": "attachment_chunk_summary",
        }
        for chunk in summarized_chunks
    ]
    ids.append(f"{email_uuid}__{attachment_sha256}__complete_summary")
    documents.append(attachment_json)
    metadatas.append(
        {
            "email_uuid": str(email_uuid),
            "pdf_uuid": str(pdf_uuid),
            "attachment_sha256": str(attachment_sha256),
            "filename": str(filename),
            "doc_type": "attachment_summary_json",
        }
    )
    _get_attachment_collection().upsert(
        ids=ids,
        embeddings=vectors,
        documents=documents,
        metadatas=metadatas,
    )
 
 
def search_email_attachment_chunks(
    query: str,
    email_uuid: str,
    limit: int = 5,
    embed_fn: Callable[[list[str]], list[list[float]]] = embed_texts,
) -> list[dict]:
    """Find relevant summarized attachment chunks for one email UUID."""
    return _search_attachment_chunks(
        query,
        limit=limit,
        where={
            "$and": [
                {"doc_type": "attachment_chunk_summary"},
                {"email_uuid": str(email_uuid)},
            ]
        },
        embed_fn=embed_fn,
    )
 
 
def _search_attachment_chunks(
    query: str,
    limit: int,
    where: dict,
    embed_fn: Callable[[list[str]], list[list[float]]],
) -> list[dict]:
    query_vectors = embed_fn([query])
    if not query_vectors:
        return []
 
    collection = _get_attachment_collection()
    total = collection.count()
    if not total:
        return []
 
    result = collection.query(
        query_embeddings=[query_vectors[0]],
        n_results=min(limit, total),
        where=where,
        include=["documents", "metadatas", "distances", "embeddings"],
    )
    documents = (result.get("documents") or [[]])[0]
    metadatas = (result.get("metadatas") or [[]])[0]
    distances = (result.get("distances") or [[]])[0]
    embedding_data = result.get("embeddings")
    embeddings = embedding_data[0] if embedding_data is not None else []
    return [
        {
            **metadata,
            "chunk_summary": document,
            "similarity": float(1.0 - distance),
            "embedding": embedding.tolist() if hasattr(embedding, "tolist") else list(embedding),
        }
        for document, metadata, distance, embedding in zip(
            documents, metadatas, distances, embeddings
        )
    ]
def get_database_url() -> Optional[str]:
    url = os.getenv("DATABASE_URL")
    if url:
        return url
 
    dbname = os.getenv("PGDATABASE")
    user = os.getenv("PGUSER")
    password = os.getenv("PGPASSWORD")
    host = os.getenv("PGHOST", "localhost")
    port = os.getenv("PGPORT", "5432")
    if dbname and user:
        auth = f"{user}:{password}" if password else user
        return f"postgresql://{auth}@{host}:{port}/{dbname}"
    return None
 
 
def _connect() -> psycopg.Connection:
    dbname = os.getenv("PGDATABASE")
    user = os.getenv("PGUSER")
    if dbname and user:
        return psycopg.connect(
            host=os.getenv("PGHOST", "localhost"),
            port=os.getenv("PGPORT", "5432"),
            dbname=dbname,
            user=user,
            password=os.getenv("PGPASSWORD"),
        )
 
    dsn = get_database_url()
    if not dsn:
        raise RuntimeError(
            "Missing DATABASE_URL (or PGDATABASE/PGUSER) in .env"
        )
    return psycopg.connect(dsn)
 
 
def _pgvector_available(conn: psycopg.Connection) -> bool:
    row = conn.execute(
        "SELECT 1 FROM pg_available_extensions WHERE name = 'vector'"
    ).fetchone()
    return row is not None
 
 
def ensure_schema(conn: psycopg.Connection, dim: int) -> bool:
    """Create PostgreSQL tables (using pgvector if available, else DOUBLE PRECISION[])."""
    table = sql.Identifier(VECTOR_TABLE_NAME)
    use_pgvector = _pgvector_available(conn)
 
    if use_pgvector:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(conn)
        col_type = sql.SQL("vector({dim})").format(dim=sql.Literal(dim))
    else:
        col_type = sql.SQL("DOUBLE PRECISION[]")
 
    conn.execute(
        sql.SQL(
            """
            CREATE TABLE IF NOT EXISTS {table} (
                id BIGSERIAL PRIMARY KEY,
                email_id TEXT NOT NULL,
                sequence INTEGER NOT NULL,
                subject TEXT,
                sender_name TEXT,
                sender_email TEXT,
                sent_at TIMESTAMPTZ,
                summary TEXT NOT NULL,
                embedding {col_type} NOT NULL,
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                UNIQUE (email_id, sequence)
            )
            """
        ).format(table=table, col_type=col_type)
    )
 
    if use_pgvector:
        idx = sql.Identifier(f"{VECTOR_TABLE_NAME}_embedding_idx")
        conn.execute(
            sql.SQL(
                "CREATE INDEX IF NOT EXISTS {idx} ON {table} USING hnsw (embedding vector_cosine_ops)"
            ).format(idx=idx, table=table)
        )
 
    att_table = sql.Identifier(ATTACHMENT_TABLE_NAME)
    conn.execute(
        sql.SQL(
            """
            CREATE TABLE IF NOT EXISTS {att_table} (
                id BIGSERIAL PRIMARY KEY,
                email_id TEXT NOT NULL,
                filename TEXT NOT NULL,
                content_type TEXT NOT NULL,
                size_bytes BIGINT NOT NULL,
                sha256 TEXT NOT NULL,
                path TEXT NOT NULL,
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                UNIQUE (email_id, sha256, filename)
            )
            """
        ).format(att_table=att_table)
    )
 
    return use_pgvector
 
 
def _store_in_postgres(
    email_id: str,
    email: dict,
    messages: list[dict],
    msg_vectors: list[list[float]],
) -> None:
    """Persist email relational metadata and vectors in PostgreSQL when configured."""
    if not messages or not msg_vectors:
        return
 
    table = sql.Identifier(VECTOR_TABLE_NAME)
    upsert_stmt = sql.SQL(
        """
        INSERT INTO {table} (
            email_id, sequence, subject, sender_name, sender_email, sent_at, summary, embedding
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (email_id, sequence) DO UPDATE SET
            subject = EXCLUDED.subject,
            sender_name = EXCLUDED.sender_name,
            sender_email = EXCLUDED.sender_email,
            sent_at = EXCLUDED.sent_at,
            summary = EXCLUDED.summary,
            embedding = EXCLUDED.embedding
        """
    ).format(table=table)
 
    attachments = email.get("attachments") or []
    att_table = sql.Identifier(ATTACHMENT_TABLE_NAME)
    att_upsert_stmt = sql.SQL(
        """
        INSERT INTO {att_table} (
            email_id, filename, content_type, size_bytes, sha256, path
        )
        VALUES (%s, %s, %s, %s, %s, %s)
        ON CONFLICT (email_id, sha256, filename) DO UPDATE SET
            content_type = EXCLUDED.content_type,
            size_bytes = EXCLUDED.size_bytes,
            path = EXCLUDED.path
        """
    ).format(att_table=att_table)
 
    with _connect() as conn:
        ensure_schema(conn, len(msg_vectors[0]))
        with conn.cursor() as cur:
            for msg, vec in zip(messages, msg_vectors):
                sender = msg.get("from") or {}
                cur.execute(
                    upsert_stmt,
                    (
                        email_id,
                        msg["sequence"],
                        msg.get("subject") or email.get("subject"),
                        sender.get("name"),
                        sender.get("email"),
                        msg.get("sent_at"),
                        msg["summary"],
                        vec,
                    ),
                )
            for att in attachments:
                cur.execute(
                    att_upsert_stmt,
                    (
                        email_id,
                        att["filename"],
                        att["content_type"],
                        att["size_bytes"],
                        att["sha256"],
                        att["path"],
                    ),
                )
        conn.commit()
 
 
def store_message_vectors(
    email_result: dict,
    embed_fn: Callable[[list[str]], list[list[float]]] = embed_texts,
) -> int:
    """Vectorize per-sequence and consolidated email summaries and upsert into ChromaDB (and Postgres if configured)."""
    email = email_result.get("email") or {}
    email_id = email_result.get("uuid") or email.get("id")
    messages = [m for m in email.get("messages", []) if (m.get("summary") or "").strip()]
    consolidated_summary = (email.get("consolidated_summary") or "").strip()
    if not email_id or (not messages and not consolidated_summary):
        return 0
 
    texts_to_embed = [m["summary"] for m in messages]
    if consolidated_summary:
        texts_to_embed.append(consolidated_summary)
 
    vectors = embed_fn(texts_to_embed)
    if not vectors:
        return 0
 
    msg_vectors = vectors[: len(messages)]
    attachments = email.get("attachments") or []
    has_attachments = len(attachments) > 0
    attachment_count = len(attachments)
    attachment_sha256s = ",".join(
        a["sha256"] for a in attachments if a.get("sha256")
    )
    attachment_filenames = ",".join(
        a["filename"] for a in attachments if a.get("filename")
    )
 
    ids: list[str] = []
    documents: list[str] = []
    metadatas: list[dict] = []
 
    for msg in messages:
        sender = msg.get("from") or {}
        ids.append(f"{email_id}__seq_{msg['sequence']}")
        documents.append(msg["summary"])
        metadatas.append(
            {
                "email_id": str(email_id),
                "doc_type": "message_summary",
                "sequence": int(msg["sequence"]),
                "subject": str(msg.get("subject") or email.get("subject") or ""),
                "sender_name": str(sender.get("name") or ""),
                "sender_email": str(sender.get("email") or ""),
                "sent_at": str(msg.get("sent_at") or ""),
                "has_attachments": has_attachments,
                "attachment_count": attachment_count,
                "attachment_sha256s": attachment_sha256s,
                "attachment_filenames": attachment_filenames,
            }
        )
 
    if consolidated_summary:
        ids.append(f"{email_id}__consolidated")
        documents.append(consolidated_summary)
        metadatas.append(
            {
                "email_id": str(email_id),
                "doc_type": "consolidated_summary",
                "sequence": 0,
                "subject": str(email.get("subject") or ""),
                "message_count": int(email.get("message_count") or len(messages)),
                "has_attachments": has_attachments,
                "attachment_count": attachment_count,
                "attachment_sha256s": attachment_sha256s,
                "attachment_filenames": attachment_filenames,
            }
        )
 
    collection = _get_email_collection()
    collection.upsert(
        ids=ids,
        embeddings=vectors,
        documents=documents,
        metadatas=metadatas,
    )
    log.info(
        "[chroma] upserted %d message vectors (consolidated=%s) for email_id=%s",
        len(messages),
        bool(consolidated_summary),
        email_id,
    )
 
    if get_database_url():
        try:
            _store_in_postgres(email_id, email, messages, msg_vectors)
            log.info(
                "[postgres] stored %d sequence vectors and %d attachments for email_id=%s",
                len(messages),
                len(attachments),
                email_id,
            )
        except Exception as exc:
            log.warning("[postgres] failed to store relational metadata: %s", exc)
 
    return len(messages)
 
 
def _fetch_attachments_from_postgres(email_ids: list[str]) -> dict[str, list[dict]]:
    if not email_ids or not get_database_url():
        return {}
    att_table = sql.Identifier(ATTACHMENT_TABLE_NAME)
    att_stmt = sql.SQL(
        """
        SELECT email_id, filename, content_type, size_bytes, sha256, path
        FROM {att_table}
        WHERE email_id = ANY(%s)
        ORDER BY id
        """
    ).format(att_table=att_table)
    by_email: dict[str, list[dict]] = {}
    try:
        with _connect() as conn:
            with conn.cursor() as cur:
                cur.execute(att_stmt, (email_ids,))
                for eid, fname, ctype, size, digest, path in cur.fetchall():
                    by_email.setdefault(eid, []).append(
                        {
                            "filename": fname,
                            "content_type": ctype,
                            "size_bytes": size,
                            "sha256": digest,
                            "path": path,
                        }
                    )
    except Exception as exc:
        log.warning("[postgres] failed to fetch attachments: %s", exc)
    return by_email
 
 
def _fetch_attachments_from_disk(email_ids: list[str]) -> dict[str, list[dict]]:
    by_email: dict[str, list[dict]] = {}
    for eid in email_ids:
        meta_path = STORAGE_EMAILS_DIR / eid / "email_metadata.json"
        if not meta_path.exists():
            continue
        try:
            data = json.loads(meta_path.read_text(encoding="utf-8"))
            by_email[eid] = (data.get("email") or {}).get("attachments") or []
        except Exception:
            continue
    return by_email
 
 
def search_similar(
    query: str,
    limit: int = 5,
    email_id: Optional[str] = None,
    embed_fn: Callable[[list[str]], list[list[float]]] = embed_texts,
) -> list[dict]:
    """Return the top matching per-sequence email summaries from ChromaDB ordered by cosine similarity."""
    vectors = embed_fn([query])
    if not vectors:
        return []
 
    collection = _get_email_collection()
    total = collection.count()
    if total == 0:
        return []
 
    where_filter: dict = {"doc_type": "message_summary"}
    if email_id:
        where_filter = {
            "$and": [
                {"doc_type": "message_summary"},
                {"email_id": email_id},
            ]
        }
 
    res = collection.query(
        query_embeddings=[vectors[0]],
        n_results=min(limit, total),
        where=where_filter,
        include=["documents", "metadatas", "distances", "embeddings"],
    )
 
    docs = (res.get("documents") or [[]])[0]
    metas = (res.get("metadatas") or [[]])[0]
    dists = (res.get("distances") or [[]])[0]
    embedding_data = res.get("embeddings")
    embeddings = embedding_data[0] if embedding_data is not None else []
    if not docs:
        return []
 
    results = []
    for doc, meta, dist, embedding in zip(docs, metas, dists, embeddings):
        results.append(
            {
                "email_id": meta.get("email_id"),
                "sequence": meta.get("sequence"),
                "subject": meta.get("subject") or None,
                "sender_name": meta.get("sender_name") or None,
                "sender_email": meta.get("sender_email") or None,
                "sent_at": meta.get("sent_at") or None,
                "summary": doc,
                "similarity": float(1.0 - dist),
                "embedding": embedding.tolist() if hasattr(embedding, "tolist") else list(embedding),
            }
        )
 
    email_ids = list({r["email_id"] for r in results if r.get("email_id")})
    att_map = _fetch_attachments_from_postgres(email_ids)
    missing_ids = [eid for eid in email_ids if eid not in att_map]
    if missing_ids:
        att_map.update(_fetch_attachments_from_disk(missing_ids))
 
    for item in results:
        item["attachments"] = att_map.get(item["email_id"], [])
 
    return results
