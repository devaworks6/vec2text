from __future__ import annotations
 
import os
from pathlib import Path
from typing import Any
 
from dotenv import load_dotenv
 
load_dotenv(Path(__file__).resolve().parent.parent / ".env")
 
 
class DatabaseError(RuntimeError):
    """Raised when PostgreSQL persistence fails."""
 
 
def save_parsed_document(
    email_uuid: str,
    pdf_uuid: str,
    attachment_sha256: str,
    filename: str,
    parsed_json: dict[str, Any],
) -> None:
    """Store parser output as JSONB, separately from chunk output."""
    _save_document(
        table_name="email_parsed_documents",
        document_column="parsed_json",
        email_uuid=email_uuid,
        pdf_uuid=pdf_uuid,
        attachment_sha256=attachment_sha256,
        filename=filename,
        document=parsed_json,
    )
 
 
def save_chunk_document(
    email_uuid: str,
    pdf_uuid: str,
    attachment_sha256: str,
    filename: str,
    chunk_json: dict[str, Any],
) -> None:
    """Store chunk output as JSONB, separately from parser output."""
    _save_document(
        table_name="email_chunk_documents",
        document_column="chunks_json",
        email_uuid=email_uuid,
        pdf_uuid=pdf_uuid,
        attachment_sha256=attachment_sha256,
        filename=filename,
        document=chunk_json,
    )
 
 
def _save_document(
    table_name: str,
    document_column: str,
    email_uuid: str,
    pdf_uuid: str,
    attachment_sha256: str,
    filename: str,
    document: dict[str, Any],
) -> None:
    try:
        import psycopg2
        from psycopg2.extras import Json
    except ImportError as error:
        raise DatabaseError("psycopg2-binary is required for PostgreSQL storage") from error
 
    # Names are internal constants passed only by the two wrappers above.
    try:
        with psycopg2.connect(_database_url()) as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    f"""
                    CREATE TABLE IF NOT EXISTS {table_name} (
                        email_uuid UUID NOT NULL,
                        pdf_uuid UUID NOT NULL,
                        attachment_sha256 CHAR(64) NOT NULL,
                        filename TEXT NOT NULL,
                        {document_column} JSONB NOT NULL,
                        updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
                        PRIMARY KEY (email_uuid, attachment_sha256)
                    )
                    """
                )
                cursor.execute(
                    f"""
                    INSERT INTO {table_name} (
                        email_uuid, pdf_uuid, attachment_sha256, filename,
                        {document_column}, updated_at
                    ) VALUES (%s, %s, %s, %s, %s, CURRENT_TIMESTAMP)
                    ON CONFLICT (email_uuid, attachment_sha256) DO UPDATE SET
                        pdf_uuid = EXCLUDED.pdf_uuid,
                        filename = EXCLUDED.filename,
                        {document_column} = EXCLUDED.{document_column},
                        updated_at = CURRENT_TIMESTAMP
                    """,
                    (
                        email_uuid,
                        pdf_uuid,
                        attachment_sha256,
                        filename,
                        Json(document),
                    ),
                )
    except DatabaseError:
        raise
    except Exception as error:
        raise DatabaseError(f"Failed to store {document_column}: {error}") from error
 
 
def save_attachment_artifacts(
    email_uuid: str,
    pdf_uuid: str,
    attachment_sha256: str,
    filename: str,
    parsed: dict[str, Any],
    chunks: list[dict[str, Any]],
    summary: dict[str, Any],
    embeddings: list[tuple[dict[str, Any], list[float]]],
) -> None:
    """Store attachment JSON artifacts and per-chunk summary vectors."""
    try:
        import psycopg2
        from psycopg2.extras import Json
    except ImportError as error:
        raise DatabaseError("psycopg2-binary is required for PostgreSQL storage") from error
 
    try:
        with psycopg2.connect(_database_url()) as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    CREATE TABLE IF NOT EXISTS email_attachment_artifacts (
                        email_uuid UUID NOT NULL,
                        pdf_uuid UUID,
                        attachment_sha256 TEXT NOT NULL,
                        filename TEXT NOT NULL,
                        parsed_json JSONB NOT NULL,
                        chunks_json JSONB NOT NULL,
                        summary_json JSONB NOT NULL,
                        updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
                        PRIMARY KEY (email_uuid, attachment_sha256)
                    )
                    """
                )
                cursor.execute(
                    """
                    CREATE TABLE IF NOT EXISTS email_attachment_chunk_embeddings (
                        email_uuid UUID NOT NULL,
                        pdf_uuid UUID,
                        attachment_sha256 TEXT NOT NULL,
                        chunk_id TEXT NOT NULL,
                        filename TEXT NOT NULL,
                        chunk_index INTEGER NOT NULL,
                        page_number INTEGER,
                        chunk_summary TEXT NOT NULL,
                        embedding DOUBLE PRECISION[] NOT NULL,
                        updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
                        PRIMARY KEY (email_uuid, attachment_sha256, chunk_id),
                        FOREIGN KEY (email_uuid, attachment_sha256)
                            REFERENCES email_attachment_artifacts (email_uuid, attachment_sha256)
                            ON DELETE CASCADE
                    )
                    """
                )
                cursor.execute(
                    "ALTER TABLE email_attachment_artifacts ADD COLUMN IF NOT EXISTS pdf_uuid UUID"
                )
                cursor.execute(
                    "ALTER TABLE email_attachment_chunk_embeddings ADD COLUMN IF NOT EXISTS pdf_uuid UUID"
                )
                cursor.execute(
                    """
                    CREATE UNIQUE INDEX IF NOT EXISTS email_attachment_artifacts_pdf_uuid_idx
                    ON email_attachment_artifacts (pdf_uuid)
                    WHERE pdf_uuid IS NOT NULL
                    """
                )
                cursor.execute(
                    """
                    INSERT INTO email_attachment_artifacts (
                        email_uuid, pdf_uuid, attachment_sha256, filename,
                        parsed_json, chunks_json, summary_json, updated_at
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, CURRENT_TIMESTAMP)
                    ON CONFLICT (email_uuid, attachment_sha256) DO UPDATE SET
                        pdf_uuid = EXCLUDED.pdf_uuid,
                        filename = EXCLUDED.filename,
                        parsed_json = EXCLUDED.parsed_json,
                        chunks_json = EXCLUDED.chunks_json,
                        summary_json = EXCLUDED.summary_json,
                        updated_at = CURRENT_TIMESTAMP
                    """,
                    (
                        email_uuid,
                        pdf_uuid,
                        attachment_sha256,
                        filename,
                        Json(parsed),
                        Json({"email_uuid": email_uuid, "pdf_uuid": pdf_uuid, "chunks": chunks}),
                        Json(summary),
                    ),
                )
                cursor.execute(
                    """
                    DELETE FROM email_attachment_chunk_embeddings
                    WHERE email_uuid = %s AND attachment_sha256 = %s
                    """,
                    (email_uuid, attachment_sha256),
                )
                for chunk, vector in embeddings:
                    cursor.execute(
                        """
                        INSERT INTO email_attachment_chunk_embeddings (
                            email_uuid, pdf_uuid, attachment_sha256, chunk_id, filename,
                            chunk_index, page_number, chunk_summary, embedding
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                        """,
                        (
                            email_uuid,
                            pdf_uuid,
                            attachment_sha256,
                            str(chunk["chunk_id"]),
                            filename,
                            int(chunk["chunk_index"]),
                            chunk.get("page_number"),
                            chunk["chunk_summary"],
                            vector,
                        ),
                    )
    except DatabaseError:
        raise
    except Exception as error:
        raise DatabaseError(f"Failed to store attachment artifacts: {error}") from error
 
 
def get_attachment_artifacts(
    email_uuid: str,
    attachment_sha256: str | None = None,
) -> list[dict[str, Any]]:
    """Retrieve saved attachment JSON artifacts for one email thread UUID."""
    try:
        import psycopg2
    except ImportError as error:
        raise DatabaseError("psycopg2-binary is required for PostgreSQL storage") from error
 
    try:
        with psycopg2.connect(_database_url()) as connection:
            with connection.cursor() as cursor:
                cursor.execute("SELECT to_regclass('email_attachment_artifacts')")
                if cursor.fetchone()[0] is None:
                    return []
                cursor.execute(
                    "ALTER TABLE email_attachment_artifacts ADD COLUMN IF NOT EXISTS pdf_uuid UUID"
                )
                if attachment_sha256:
                    cursor.execute(
                        """
                        SELECT email_uuid, pdf_uuid, attachment_sha256, filename,
                               parsed_json, chunks_json, summary_json
                        FROM email_attachment_artifacts
                        WHERE email_uuid = %s AND attachment_sha256 = %s
                        ORDER BY filename
                        """,
                        (email_uuid, attachment_sha256),
                    )
                else:
                    cursor.execute(
                        """
                        SELECT email_uuid, pdf_uuid, attachment_sha256, filename,
                               parsed_json, chunks_json, summary_json
                        FROM email_attachment_artifacts
                        WHERE email_uuid = %s
                        ORDER BY filename
                        """,
                        (email_uuid,),
                    )
                return [
                    {
                        "email_uuid": str(row[0]),
                        "pdf_uuid": str(row[1]) if row[1] else None,
                        "attachment_sha256": row[2],
                        "filename": row[3],
                        "parsed": row[4],
                        "chunking": row[5],
                        "chunk_summary": row[6],
                    }
                    for row in cursor.fetchall()
                ]
    except DatabaseError:
        raise
    except Exception as error:
        raise DatabaseError(f"Failed to retrieve attachment artifacts: {error}") from error
 
 
def _database_url() -> str:
    url = os.getenv("DATABASE_URL", "").strip()
    if not url:
        raise DatabaseError("DATABASE_URL is not configured")
    return url
 
 
def save_attachment_summary(
    processing_uuid: str,
    email_metadata: dict[str, Any],
    attachment_summary: dict[str, Any],
) -> None:
    try:
        import psycopg2
        from psycopg2.extras import Json
    except ImportError as error:
        raise DatabaseError("psycopg2-binary is required for PostgreSQL storage") from error
 
    try:
        with psycopg2.connect(_database_url()) as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    CREATE TABLE IF NOT EXISTS email_processing_results (
                        processing_uuid UUID PRIMARY KEY,
                        email_metadata JSONB NOT NULL,
                        attachment_summary JSONB NOT NULL,
                        updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
                    )
                    """
                )
                cursor.execute(
                    """
                    INSERT INTO email_processing_results (
                        processing_uuid,
                        email_metadata,
                        attachment_summary,
                        updated_at
                    )
                    VALUES (%s, %s, %s, CURRENT_TIMESTAMP)
                    ON CONFLICT (processing_uuid) DO UPDATE
                    SET email_metadata = EXCLUDED.email_metadata,
                        attachment_summary = EXCLUDED.attachment_summary,
                        updated_at = CURRENT_TIMESTAMP
                    """,
                    (
                        processing_uuid,
                        Json(email_metadata),
                        Json(attachment_summary),
                    ),
                )
    except DatabaseError:
        raise
    except Exception as error:
        raise DatabaseError(f"Failed to store attachment summary: {error}") from error
 
 