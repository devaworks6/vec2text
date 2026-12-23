import json
import re
import mimetypes
import hashlib
import logging
import shutil
import subprocess
import tempfile
from functools import lru_cache
import sys
from io import BytesIO
from pathlib import Path
from typing import Optional , List , Union
from urllib.parse import quote
from uuid import UUID, uuid4
import numpy as np
from sentence_transformers import SentenceTransformer
from pypdf import PdfReader, PdfWriter

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, Body
from fastapi.responses import Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field , field_validator

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from src.email_processor import STORAGE_ROOT, create_email_folders, process_eml
from src.llm import llm
from prompts.prompt import PDF_CHUNK_QA_PROMPT, QA_PROMPT
from src.vector_store import search_similar
from src.vector_store import (
    persist_attachment_outputs,
    search_email_attachment_chunks,
)
from src.chunk import chunk_parsed_json
from src.db import (
    DatabaseError,
    get_attachment_artifacts,
    save_chunk_document,
    save_parsed_document,
    save_attachment_summary,
)
 

app = FastAPI(title="Email Document Intelligence System")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:8060",
    ],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

LINES_PER_PAGE = 50


TEXT_TYPES = {
    ".txt",
    ".md",
    ".csv",
    ".log",
    ".json",
}

OFFICE_TYPES = {
    ".doc",
    ".docx",
    ".odt",
    ".rtf",
    ".ppt",
    ".pptx",
    ".xls",
    ".xlsx",
}


# ---- Response schema: same keys, same order as the reference JSON ----------
class Person(BaseModel):
    name: Optional[str] = None
    email: Optional[str] = None


class Message(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    cc: list[Person]
    to: list[Person]
    bcc: list[Person]
    body: str
    from_: Optional[Person] = Field(None, alias="from")
    source: str
    sent_at: Optional[str] = None
    subject: Optional[str] = None
    summary: Optional[str] = None
    sent_raw: str
    sequence: int
    in_reply_to: Optional[Person] = None


class Attachment(BaseModel):
    path: str
    sha256: str
    filename: str
    size_bytes: int
    content_type: str


class Email(BaseModel):
    id: str
    subject: str
    messages: list[Message]
    message_id: Optional[str] = None
    attachments: list[Attachment]
    in_reply_to: Optional[str] = None
    message_count: int
    consolidated_summary: Optional[str] = None


class EmailResult(BaseModel):
    uuid: str
    email: Email


class QueryRequest(BaseModel):
    query: str
    eml_uuid: Optional[str] = None


class QuestionRequest(BaseModel):
    uuid: UUID


SEARCH_LIMIT = 5


# ---- Routes ----------------------------------------------------------------
MODEL_NAME = "BAAI/bge-small-en-v1.5"
EMBED_DIM = 384
 
 
class Chunk(BaseModel):
    model_config = ConfigDict(extra="allow")  # ignore filename, updated_at, etc.
 
    chunk_id: Optional[str] = None
    chunk_summary: str
    embedding: List[float]
 
    @field_validator("embedding")
    @classmethod
    def check_dim(cls, v):
        if len(v) != EMBED_DIM:
            raise ValueError(f"embedding must have {EMBED_DIM} dimensions, got {len(v)}")
        return v
 
@lru_cache(maxsize=None)
def get_model(name: str):
    return SentenceTransformer(name)

def pdf_page(source, page_no: int) -> bytes:
    """
    Extract a single page from a PDF and return its bytes.
    Page numbering starts from 1.
    """

    try:
        reader = PdfReader(source)
        total = len(reader.pages)

    except Exception as error:

        raise HTTPException(
            status_code=400,
            detail=(
                "Could not read the PDF. "
                "It may be damaged or protected."
            ),
        ) from error

    if not 1 <= page_no <= total:

        raise HTTPException(
            status_code=400,
            detail=f"Page must be between 1 and {total}"
        )

    writer = PdfWriter()

    writer.add_page(
        reader.pages[page_no - 1]
    )

    output = BytesIO()

    writer.write(output)

    return output.getvalue()

def office_page(path: Path, page_no: int) -> bytes:
    """
    Convert an Office document into PDF using LibreOffice
    and extract the requested PDF page.
    """

    soffice = (
        shutil.which("soffice")
        or r"C:\Program Files\LibreOffice\program\soffice.exe"
    )

    with tempfile.TemporaryDirectory() as tmp:

        try:

            subprocess.run(
                [
                    soffice,
                    "--headless",
                    "--convert-to",
                    "pdf",
                    "--outdir",
                    tmp,
                    str(path.resolve()),
                ],
                check=True,
                capture_output=True,
                timeout=120,
            )

        except (OSError, subprocess.SubprocessError) as error:

            raise HTTPException(
                status_code=500,
                detail=(
                    "Conversion failed. "
                    "Check that LibreOffice is installed."
                ),
            ) from error

        pdf = Path(tmp) / f"{path.stem}.pdf"

        if not pdf.is_file():

            raise HTTPException(
                status_code=500,
                detail="Conversion produced no PDF"
            )

        return pdf_page(
            BytesIO(pdf.read_bytes()),
            page_no
        )
 
def normalize(m: np.ndarray) -> np.ndarray:
    return m / np.linalg.norm(m, axis=1, keepdims=True) 
 
def _validate_eml(raw_data: bytes) -> None:

    from email import policy
    from email.parser import BytesParser

    message = BytesParser(
        policy=policy.default
    ).parsebytes(
        raw_data,
        headersonly=True,
    )

    if not message["From"]:
        raise HTTPException(
            status_code=422,
            detail="Not a valid .eml file (no From header)",
        )

 
def verify(data: Union[List[Chunk], Chunk]):
    chunks = data if isinstance(data, list) else [data]  # accept one object or an array
    if not chunks:
        raise HTTPException(400, "Empty list")
 
    stored = normalize(np.array([c.embedding for c in chunks], dtype=np.float32))
    summaries = [c.chunk_summary for c in chunks]
 
    fresh = get_model(MODEL_NAME).encode(summaries)
    scores = stored @ normalize(np.asarray(fresh)).T
    
    diag = np.diag(scores)
 
    return {
        "model": MODEL_NAME,
        "average_score": round(float(diag.mean()), 4),
        "verdict": "PASS" if diag.min() >= 0.999 else "NOT CONFIRMED",
        "results": [
            {
                "chunk_id": c.chunk_id,
                "score_with_own_summary": round(float(scores[i, i]), 4),
                "score_percentage_with_own_summary": round(float((scores[i, i] + 1) / 2 * 100), 2),
                "closest_summary": summaries[int(scores[i].argmax())],
            }
            for i, c in enumerate(chunks)
        ],
    }

@app.get("/emails", response_model=List[str])
def list_emails():
    """Return the UUID folder names stored under the email storage directory."""
    return sorted(path.name for path in STORAGE_ROOT.iterdir() if path.is_dir())


@app.get("/emails/{email_id}", response_model=EmailResult, response_model_by_alias=True)
def get_email(email_id: str):
    """Return a previously processed email's saved JSON."""
    if not re.fullmatch(r"[A-Za-z0-9-]+", email_id):
        raise HTTPException(status_code=400, detail="Invalid email id")

    path = STORAGE_ROOT / email_id / "email_metadata.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Email not found")

    return json.loads(path.read_text(encoding="utf-8"))


@app.get("/emails/{email_id}/attachments")
def get_email_attachments(email_id: str, attachment_sha256: Optional[str] = None):
    """Retrieve processed attachment JSON artifacts by email thread UUID."""
    if not re.fullmatch(r"[A-Za-z0-9-]+", email_id):
        raise HTTPException(status_code=400, detail="Invalid email id")
    try:
        artifacts = get_attachment_artifacts(email_id, attachment_sha256)
    except DatabaseError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    if not artifacts:
        raise HTTPException(status_code=404, detail="No attachment artifacts found for this email")
    return {"email_uuid": email_id, "attachments": artifacts}


@app.get("/search")
def search_emails(query: str, email_id: Optional[str] = None):
    """Search vectorized per-sequence email summaries in ChromaDB."""
    if not query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")
    eid = email_id.strip() if email_id else None
    return {"query": query, "results": search_similar(query, limit=SEARCH_LIMIT, email_id=eid)}


def _format_context(matches: list[dict]) -> str:
    blocks = []
    for i, m in enumerate(matches, start=1):
        att_names = ", ".join(
            a["filename"]
            for a in m.get("attachments") or []
            if a.get("filename")
        )
        blocks.append(
            f"[Match {i}]\n"
            f"Email ID: {m.get('email_id')}\n"
            f"Sequence: {m.get('sequence')}\n"
            f"Subject: {m.get('subject') or 'N/A'}\n"
            f"From: {m.get('sender_name') or ''} <{m.get('sender_email') or ''}>\n"
            f"Sent At: {m.get('sent_at') or 'N/A'}\n"
            f"Attachments: {att_names or 'None'}\n"
            f"Summary: {m.get('summary') or ''}"
        )
    return "\n\n".join(blocks)


def query_emails(payload: QueryRequest) -> dict:
    question = payload.query.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    eid = payload.eml_uuid.strip() if payload.eml_uuid else None
    matches = search_similar(question, limit=SEARCH_LIMIT, email_id=eid)

    if matches:
        prompt = QA_PROMPT.format(
            context=_format_context(matches),
            question=question,
        )
        email_answer = llm(prompt)
    else:
        email_answer = "No relevant emails found in the vector database."

    attachment_matches = []
    attachment_answer = (
        "No summarized attachment chunks were found for this email UUID."
    )
    if eid:
        try:
            attachment_matches = search_email_attachment_chunks(
                question,
                eid,
                limit=SEARCH_LIMIT,
            )
        except Exception as error:
            log.exception(
                "Attachment chunk search failed for eml_uuid=%s",
                eid,
            )
            raise HTTPException(
                status_code=503,
                detail=f"Could not search attachment chunks: {error}",
            ) from error

        if attachment_matches:
            attachment_context = "\n\n".join(
                f"Chunk ID: {match.get('chunk_id')}\n"
                f"File: {match.get('filename') or 'unknown'}\n"
                f"Page: {match.get('page_number') or 'unknown'}\n"
                f"Summary: {match.get('chunk_summary', '')}"
                for match in attachment_matches
            )
            attachment_prompt = PDF_CHUNK_QA_PROMPT.format(
                context=attachment_context,
                question=question,
            )
            attachment_answer = llm(attachment_prompt)
            if attachment_answer is None:
                raise HTTPException(
                    status_code=503,
                    detail="LLM did not return an attachment answer",
                )

    return {
        "query": question,
        "eml_uuid": eid,
        "main_summary": {
            "answer": email_answer,
            "sources": matches,
        },
        "attachment_summary": {
            "answer": attachment_answer,
            "chunks": attachment_matches,
        },
    }

def _process_logger(processing_uuid: str) -> logging.Logger:
    """Create a request-local logger for this UUID."""

    log_path = STORAGE_ROOT / processing_uuid / "process.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    process_log = logging.Logger(
        f"process.{processing_uuid}.{id(log_path)}"
    )

    process_log.setLevel(logging.INFO)

    handler = logging.FileHandler(
        log_path,
        encoding="utf-8"
    )

    handler.setFormatter(
        logging.Formatter(
            "%(asctime)s %(levelname)s %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S%z",
        )
    )

    process_log.addHandler(handler)

    return process_log


def _close_process_logger(process_log: logging.Logger) -> None:

    for handler in process_log.handlers[:]:
        handler.flush()
        handler.close()
        process_log.removeHandler(handler)


# ---- PDF and attachment processing routes --------------------------------
PIPELINE_STORAGE_ROOT = STORAGE_ROOT
MAX_UPLOAD_BYTES = 75 * 1024 * 1024
log = logging.getLogger(__name__)


class AttachmentProcessIn(BaseModel):
    model_config = ConfigDict(extra="ignore")
    uuid: UUID
    email: dict = Field(default_factory=dict)
    attachments: list[dict] = Field(default_factory=list)


class AnswerOptions(BaseModel):
    model_config = ConfigDict(extra="ignore")
    strict_source_matching: bool = False
    retrieval_limit: int = Field(default=6, ge=1, le=20)


class AnswerQuestionsIn(BaseModel):
    model_config = ConfigDict(extra="ignore")
    uuid: UUID | None = None
    email: dict | None = None
    chunks: list[dict] = Field(default_factory=list)
    attachments: list[dict] = Field(default_factory=list)
    options: AnswerOptions = Field(default_factory=AnswerOptions)


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def _read_upload(file: UploadFile) -> bytes:
    raw_data = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(raw_data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File too large")
    return raw_data


# def _attachment_summary(processing_uuid: str, attachment: dict) -> dict:
#     try:
#         from src.parser import process_pdf
#         from src.scan import ScanError, scan_file
#         from src.summarizer import summarize_chunks
#     except ImportError as error:
#         raise HTTPException(
#             status_code=503,
#             detail=f"Attachment-processing dependency is missing: {error.name}. Install requirements.txt.",
#         ) from error

#     filename = attachment["filename"]
#     attachment_path = (
#         PIPELINE_STORAGE_ROOT / processing_uuid / "attachments"
#         / f"{attachment['sha256']}_{Path(filename).name}"
#     )
#     if not attachment_path.is_file():
#         raise HTTPException(status_code=404, detail=f"Attachment not found: {filename}")
#     data = attachment_path.read_bytes()
#     try:
#         verdict, scan_detail = scan_file(filename, data)
#     except ScanError as error:
#         raise HTTPException(status_code=503, detail=f"{error}, file was not scanned") from error

#     result = {
#         "email_uuid": processing_uuid,
#         "pdf_uuid": str(uuid4()),
#         "filename": filename,
#         "content_type": attachment["content_type"],
#         "size_bytes": attachment.get("size_bytes"),
#         "sha256": attachment["sha256"],
#         "scan": {"verdict": verdict, "detail": scan_detail},
#     }
#     if verdict != "clean":
#         result.update(
#             status="skipped",
#             chunks=[],
#             summary={
#                 "email_uuid": processing_uuid,
#                 "pdf_uuid": result["pdf_uuid"],
#                 "filename": filename,
#                 "attachment_sha256": attachment["sha256"],
#                 "total_chunks": 0,
#                 "chunks": [],
#             },
#         )
#         return result

#     try:
#         parsed = process_pdf(str(attachment_path))
#         parsed["source_name"] = filename
#         parsed["email_uuid"] = processing_uuid
#         parsed["pdf_uuid"] = result["pdf_uuid"]
#         parsed["chunk_metadata"] = {
#             "email_uuid": processing_uuid,
#             "pdf_uuid": result["pdf_uuid"],
#             "attachment_sha256": attachment["sha256"],
#             "filename": filename,
#         }
#         chunk_result = chunk_parsed_json(parsed, parsed["chunk_metadata"])
#         chunks = chunk_result["chunks"]
#         summarize_chunks(chunks)
#     except Exception as error:
#         raise HTTPException(status_code=500, detail=f"Failed to process PDF attachment {filename}: {error}") from error

#     summary = {
#         "email_uuid": processing_uuid,
#         "pdf_uuid": result["pdf_uuid"],
#         "filename": filename,
#         "attachment_sha256": attachment["sha256"],
#         "total_chunks": len(chunks),
#         "chunks": [
#             {
#                 "email_uuid": processing_uuid,
#                 "pdf_uuid": result["pdf_uuid"],
#                 "attachment_sha256": attachment["sha256"],
#                 "filename": filename,
#                 "chunk_id": chunk.get("chunk_id"),
#                 "chunk_index": chunk.get("chunk_index"),
#                 "page_number": chunk.get("page_number"),
#                 "chunk_type": chunk.get("chunk_type"),
#                 "section_heading": chunk.get("section_heading"),
#                 "token_count": chunk.get("token_count"),
#                 "chunk_summary": chunk.get("chunk_summary"),
#                 "chunk_summary_status": chunk.get("chunk_summary_status"),
#                 "chunk_summary_error": chunk.get("chunk_summary_error"),
#             }
#             for chunk in chunks
#         ],
#     }
#     result.update(status="processed", parsed=parsed, chunks=chunks, summary=summary)
#     folder = PIPELINE_STORAGE_ROOT / processing_uuid
#     artifact_id = attachment["sha256"]
#     _write_json(folder / f"parsed_{artifact_id}.json", parsed)
#     _write_json(folder / f"chunks_{artifact_id}.json", {
#         "email_uuid": processing_uuid,
#         "pdf_uuid": result["pdf_uuid"],
#         "attachment_sha256": attachment["sha256"],
#         "filename": filename,
#         "total_chunks": len(chunks),
#         "chunks": chunks,
#     })
#     _write_json(folder / f"summary_{artifact_id}.json", summary)
#     try:
#         persist_attachment_outputs(
#             email_uuid=processing_uuid,
#             pdf_uuid=result["pdf_uuid"],
#             filename=filename,
#             attachment_sha256=attachment["sha256"],
#             parsed=parsed,
#             chunks=chunks,
#             summary=summary,
#         )
#     except Exception as error:
#         log.exception("Failed to persist attachment artifacts for %s", filename)
#         raise HTTPException(
#             status_code=503,
#             detail=f"Failed to store attachment artifacts for {filename}: {error}",
#         ) from error
#     return result

@app.post(
    "/parse-chunk",
    summary="Retrieve parsed JSON and chunked results"
)
def show_page_chunk(
    uuid: UUID,
    sha_256: str,
    page_no: Optional[int] = None,
):
    """
    Retrieve parsed JSON using UUID and SHA-256.

    If page_no is omitted:
        Return complete parsed JSON and complete chunked JSON.

    If page_no is provided:
        Filter parsed JSON to the requested page,
        then generate chunks for that page.

    Both parsed_data and chunked_data are returned.
    """

    # --------------------------------------------------------
    # VALIDATE SHA-256
    # --------------------------------------------------------

    if not re.fullmatch(r"[a-fA-F0-9]{64}", sha_256):

        raise HTTPException(
            status_code=400,
            detail="Invalid SHA-256 hash"
        )

    processing_uuid = str(uuid)

    # --------------------------------------------------------
    # FIND PARSED JSON FILE
    # --------------------------------------------------------

    file_path = (
        STORAGE_ROOT
        / processing_uuid
        / f"parsed_{sha_256}.json"
    )

    summary_file_path = (
        STORAGE_ROOT
        / processing_uuid
        / f"summary_{sha_256}.json"
    )

    if not file_path.is_file():

        raise HTTPException(
            status_code=404,
            detail="Parsed JSON file not found"
        )

    # --------------------------------------------------------
    # READ PARSED JSON
    # --------------------------------------------------------

    try:

        with open(
            file_path,
            "r",
            encoding="utf-8"
        ) as file:

            result = json.load(file)

    except json.JSONDecodeError as error:

        raise HTTPException(
            status_code=500,
            detail="Invalid parsed JSON file"
        ) from error

    except OSError as error:

        raise HTTPException(
            status_code=500,
            detail="Could not read parsed JSON file"
        ) from error

    parsed_data = result

    # --------------------------------------------------------
    # READ SUMMARY JSON
    # --------------------------------------------------------

    if not summary_file_path.is_file():

        raise HTTPException(
            status_code=404,
            detail="Summary JSON file not found"
        )

    try:

        with open(
            summary_file_path,
            "r",
            encoding="utf-8"
        ) as file:

            summary_data = json.load(file)

    except json.JSONDecodeError as error:

        raise HTTPException(
            status_code=500,
            detail="Invalid summary JSON file"
        ) from error

    except OSError as error:

        raise HTTPException(
            status_code=500,
            detail="Could not read summary JSON file"
        ) from error

    # --------------------------------------------------------
    # OPTIONAL PAGE FILTERING
    # --------------------------------------------------------

    if page_no is not None:

        total_pages = result.get("total_pages")

        if (
            not isinstance(total_pages, int)
            or page_no < 1
            or page_no > total_pages
        ):

            raise HTTPException(
                status_code=400,
                detail=(
                    f"Invalid page number. "
                    f"PDF contains {total_pages} pages."
                )
            )

        selected_page = [
            page
            for page in result.get("pages", [])
            if page.get("page_number") == page_no
        ]

        if not selected_page:

            raise HTTPException(
                status_code=404,
                detail="Page not found"
            )

        parsed_data = {
            **result,
            "pages": selected_page
        }

    # --------------------------------------------------------
    # GENERATE CHUNKS
    # --------------------------------------------------------

    try:

        chunked_result = chunk_parsed_json(
            parsed_data
        )

        # Return BOTH original parsed data and chunks.
        return {
            "parsed_data": parsed_data,
            "chunked_data": chunked_result,
            "summary_data": summary_data
        }

    except ValueError as error:

        raise HTTPException(
            status_code=422,
            detail=str(error)
        ) from error

@app.post(
    "/extract-binary",
    summary="Extract complete file or a specific page"
)
def extract_binary(
    file_path: str = Form(...),
    page_no: Optional[int] = Form(None),
):
    """
    If page_no is omitted:
        Return the original file bytes.

    If page_no is provided:
        PDF     -> Extract requested PDF page.
        TEXT    -> Extract requested 50-line section.
        OFFICE  -> Convert to PDF and extract requested page.
    """

    # Remove quotes added by Windows Copy as path.
    path = Path(
        file_path.strip().strip("\"'")
    )

    if not path.is_file():

        raise HTTPException(
            status_code=404,
            detail="File not found"
        )

    ext = path.suffix.lower()

    out_ext = path.suffix

    # --------------------------------------------------------
    # FULL FILE EXTRACTION
    # --------------------------------------------------------

    if page_no is None:

        data = path.read_bytes()

    # --------------------------------------------------------
    # PDF PAGE EXTRACTION
    # --------------------------------------------------------

    elif ext == ".pdf":

        data = pdf_page(
            path,
            page_no
        )

    # --------------------------------------------------------
    # TEXT FILE EXTRACTION
    # --------------------------------------------------------

    elif ext in TEXT_TYPES:

        lines = path.read_bytes().splitlines(
            keepends=True
        )

        total = max(
            1,
            -(-len(lines) // LINES_PER_PAGE)
        )

        if not 1 <= page_no <= total:

            raise HTTPException(
                status_code=400,
                detail=f"Page must be between 1 and {total}"
            )

        start = (
            (page_no - 1) * LINES_PER_PAGE
        )

        data = b"".join(
            lines[start:start + LINES_PER_PAGE]
        )

    # --------------------------------------------------------
    # OFFICE FILE EXTRACTION
    # --------------------------------------------------------

    elif ext in OFFICE_TYPES:

        data = office_page(
            path,
            page_no
        )

        out_ext = ".pdf"

    else:

        raise HTTPException(
            status_code=400,
            detail=f"page_no is not supported for {ext} files"
        )

    # --------------------------------------------------------
    # RESPONSE FILE NAME
    # --------------------------------------------------------

    if page_no is None:

        file_name = path.name

    else:

        file_name = (
            f"{path.stem}_page{page_no}{out_ext}"
        )

    media_type = (
        mimetypes.guess_type(file_name)[0]
        or "application/octet-stream"
    )

    return Response(
        content=data,
        media_type=media_type,
        headers={
            "Content-Disposition": (
                f"attachment; filename*=UTF-8''{quote(file_name)}"
            )
        },
    )

@app.post(
    "/eml-process",
    summary="Parse an .eml and return the processing UUID"
)
def eml_process(
    file: UploadFile = File(...)
):

    raw_data = _read_upload(file)

    _validate_eml(raw_data)

    processing_uuid = str(uuid4())

    process_log = _process_logger(
        processing_uuid
    )

    process_log.info(
        "Started email processing"
    )

    try:

        folders = create_email_folders(
            raw_data,
            processing_uuid
        )

        email_metadata = process_eml(
            raw_data,
            *folders,
            llm=llm
        )

        email_metadata["id"] = processing_uuid

        process_log.info(
            "Email processing completed"
        )

    except Exception:

        process_log.exception(
            "Email processing failed"
        )

        raise

    finally:

        _close_process_logger(
            process_log
        )

    return {
        "uuid": processing_uuid,
        "email": email_metadata,
        "attachments": email_metadata.get("email", {}).get("attachments", [])

    }

@app.post("/parse-pdf", summary="Parse a PDF belonging to an email UUID")
def parse_pdf(file: UploadFile = File(...), email_uuid: UUID = Form(...)):
    filename = Path(file.filename or "upload.pdf").name
    if Path(filename).suffix.lower() != ".pdf":
        raise HTTPException(status_code=400, detail="Only PDF files are supported")
    raw_data = _read_upload(file)
    if not raw_data.startswith(b"%PDF-"):
        raise HTTPException(status_code=400, detail="Invalid PDF file")
 
    try:
        from src.scan import ScanError, scan_file
    except ImportError as error:
        raise HTTPException(
            status_code=503,
            detail=f"PDF scanner dependency is missing: {error.name}. Install requirements.txt.",
        ) from error

    try:
        verdict, scan_detail = scan_file(filename, raw_data)
    except ScanError as error:
        raise HTTPException(status_code=503, detail=f"{error}, file was not scanned") from error

    scan_result = {"verdict": verdict, "detail": scan_detail}
    if verdict != "clean":
        return {
            "status": "skipped",
            "scan": scan_result,
        }

    try:
        from src.parser import process_pdf
    except ImportError as error:
        raise HTTPException(
            status_code=503,
            detail=f"PDF parser dependency is missing: {error.name}. Install requirements.txt.",
        ) from error
 
    try:
        with tempfile.TemporaryDirectory() as temp_dir:
            pdf_path = Path(temp_dir) / filename
            pdf_path.write_bytes(raw_data)
            parsed = process_pdf(str(pdf_path))
        parsed["source_name"] = filename
        email_uuid = str(email_uuid)
        parse_uuid = str(uuid4())
        attachment_sha256 = hashlib.sha256(raw_data).hexdigest()
        parsed["email_uuid"] = email_uuid
        parsed["scan"] = scan_result
        parsed["attachment_sha256"] = attachment_sha256
        parsed["parse_uuid"] = parse_uuid
        parsed["pdf_uuid"] = parse_uuid
        parsed["chunk_metadata"] = {
            "email_uuid": email_uuid,
            "pdf_uuid": parse_uuid,
            "filename": filename,
            "attachment_sha256": attachment_sha256,
        }
        output_path = STORAGE_ROOT / email_uuid / f"parsed_{attachment_sha256}.json"
        parsed["saved_path"] = output_path.as_posix()
        _write_json(output_path, parsed)
        save_parsed_document(
            email_uuid=email_uuid,
            pdf_uuid=parse_uuid,
            attachment_sha256=attachment_sha256,
            filename=filename,
            parsed_json=parsed,
        )
        return parsed
    except DatabaseError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except Exception as error:
        raise HTTPException(status_code=500, detail=f"Failed to parse PDF: {error}") from error

@app.post("/chunk", summary="Chunk parser output JSON")
def chunk(parsed: dict = Body(..., description="The parser output JSON.")):
    email_uuid_value = parsed.get("email_uuid")
    if not email_uuid_value:
        raise HTTPException(status_code=422, detail="Parsed PDF JSON must include email_uuid")
    try:
        email_uuid = str(UUID(str(email_uuid_value)))
    except (TypeError, ValueError, AttributeError) as error:
        raise HTTPException(status_code=422, detail="email_uuid must be a valid UUID") from error
    parsed["email_uuid"] = email_uuid
    try:
        result = chunk_parsed_json(parsed)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    result["email_uuid"] = email_uuid
    for chunk_item in result["chunks"]:
        chunk_item["email_uuid"] = email_uuid
    attachment_sha256 = result.get("attachment_sha256") or parsed.get("attachment_sha256")
    result["attachment_sha256"] = attachment_sha256
    filename = result.get("filename") or parsed.get("source_name") or "unknown.pdf"
    result["filename"] = filename
    output_id = attachment_sha256 or result.get("pdf_uuid") or uuid4().hex
    output_path = STORAGE_ROOT / email_uuid / f"chunks_{output_id}.json"
    result["saved_path"] = output_path.as_posix()
    _write_json(output_path, result)
    try:
        save_chunk_document(
            email_uuid=email_uuid,
            pdf_uuid=str(result.get("pdf_uuid") or uuid4()),
            attachment_sha256=str(attachment_sha256 or output_id),
            filename=filename,
            chunk_json=result,
        )
    except DatabaseError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    return result
 

@app.post("/summarize-chunks", summary="Summarize and store chunked attachment JSON")
def summarize_chunked_json(payload: dict = Body(..., description="Chunked parser JSON.")):
    email_uuid_value = payload.get("email_uuid") or payload.get("uuid") or payload.get("email_id")
    if email_uuid_value:
        try:
            email_uuid = str(UUID(str(email_uuid_value)))
        except (TypeError, ValueError, AttributeError) as error:
            raise HTTPException(status_code=422, detail="email_uuid must be a valid UUID") from error
        generated_email_uuid = False
    else:
        email_uuid = str(uuid4())
        generated_email_uuid = True
 
    chunks = payload.get("chunks")
    if not isinstance(chunks, list) or not chunks:
        raise HTTPException(status_code=422, detail="chunks must be a non-empty array")
 
    first_chunk = chunks[0] if isinstance(chunks[0], dict) else {}
    pdf_uuid_value = payload.get("pdf_uuid") or payload.get("parse_uuid") or first_chunk.get("pdf_uuid")
    if pdf_uuid_value:
        try:
            pdf_uuid = str(UUID(str(pdf_uuid_value)))
        except (TypeError, ValueError, AttributeError) as error:
            raise HTTPException(status_code=422, detail="pdf_uuid must be a valid UUID") from error
        generated_pdf_uuid = False
    else:
        pdf_uuid = str(uuid4())
        generated_pdf_uuid = True
 
    attachment_sha256 = payload.get("attachment_sha256") or first_chunk.get("attachment_sha256")
    filename = payload.get("filename") or first_chunk.get("filename") or "unknown.pdf"
    if not attachment_sha256:
        filename_hash = re.match(r"^([A-Fa-f0-9]{64})_", Path(str(filename)).name)
        if filename_hash:
            attachment_sha256 = filename_hash.group(1)
    if not attachment_sha256:
        raise HTTPException(
            status_code=422,
            detail="attachment_sha256 is required; provide it at the top level or use a filename prefixed with its 64-character SHA-256.",
        )
    attachment_sha256 = str(attachment_sha256)
    if not re.fullmatch(r"[A-Fa-f0-9]{64}", attachment_sha256):
        raise HTTPException(status_code=422, detail="attachment_sha256 must be a 64-character SHA-256 hex digest")
    for index, chunk_item in enumerate(chunks):
        if not isinstance(chunk_item, dict) or not isinstance(chunk_item.get("text"), str):
            raise HTTPException(status_code=422, detail=f"chunks[{index}] must be an object with text")
        chunk_item["email_uuid"] = email_uuid
        chunk_item["pdf_uuid"] = pdf_uuid
        chunk_item["attachment_sha256"] = attachment_sha256
        chunk_item["filename"] = str(filename)
        chunk_item.setdefault("chunk_index", index)
        chunk_item.setdefault(
            "chunk_id",
            hashlib.sha256(
                f"{email_uuid}:{attachment_sha256}:{index}:{chunk_item['text']}".encode()
            ).hexdigest()[:16],
        )
 
    try:
        from src.summarizer import summarize_chunks
    except ImportError as error:
        raise HTTPException(
            status_code=503,
            detail=f"Chunk summarization dependency is missing: {error.name}.",
        ) from error
 
    summarize_chunks(chunks)
    summary = {
        "email_uuid": email_uuid,
        "email_uuid_generated": generated_email_uuid,
        "pdf_uuid": pdf_uuid,
        "pdf_uuid_generated": generated_pdf_uuid,
        "filename": str(filename),
        "attachment_sha256": str(attachment_sha256),
        "total_chunks": len(chunks),
        "chunks": [
            {
                "email_uuid": email_uuid,
                "pdf_uuid": pdf_uuid,
                "filename": str(filename),
                "attachment_sha256": str(attachment_sha256),
                "chunk_id": item.get("chunk_id"),
                "chunk_index": item.get("chunk_index"),
                "page_number": item.get("page_number"),
                "chunk_type": item.get("chunk_type"),
                "section_heading": item.get("section_heading"),
                "token_count": item.get("token_count"),
                "chunk_summary": item.get("chunk_summary"),
                "chunk_summary_status": item.get("chunk_summary_status"),
                "chunk_summary_error": item.get("chunk_summary_error"),
            }
            for item in chunks
        ],
    }
 
    try:
        existing = get_attachment_artifacts(email_uuid, attachment_sha256)
        output_folder = PIPELINE_STORAGE_ROOT / email_uuid
        parsed_path = output_folder / f"parsed_{attachment_sha256}.json"
        parsed = existing[0].get("parsed", {}) if existing else {}
        if not parsed and parsed_path.is_file():
            parsed = json.loads(parsed_path.read_text(encoding="utf-8"))
        parsed["email_uuid"] = email_uuid
        _write_json(parsed_path, parsed)
        chunk_document = {
            "email_uuid": email_uuid,
            "pdf_uuid": pdf_uuid,
            "filename": str(filename),
            "attachment_sha256": str(attachment_sha256),
            "total_chunks": len(chunks),
            "chunks": chunks,
        }
        _write_json(output_folder / f"chunks_{attachment_sha256}.json", chunk_document)
        _write_json(output_folder / f"summary_{attachment_sha256}.json", summary)
        save_chunk_document(
            email_uuid=email_uuid,
            pdf_uuid=pdf_uuid,
            attachment_sha256=attachment_sha256,
            filename=str(filename),
            chunk_json=chunk_document,
        )
        persist_attachment_outputs(
            email_uuid=email_uuid,
            pdf_uuid=pdf_uuid,
            filename=str(filename),
            attachment_sha256=attachment_sha256,
            parsed=parsed,
            chunks=chunks,
            summary=summary,
        )
    except Exception as error:
        log.exception("Failed to store summaries for email UUID %s", email_uuid)
        raise HTTPException(
            status_code=503,
            detail=f"Could not store chunk summaries: {error}",
        ) from error
 
    return summary
 

@app.post("/question-answer")
def question_answer(payload: QuestionRequest):
    """Answer every numbered question stored for an email UUID."""
    email_uuid = str(payload.uuid)
    questions_path = STORAGE_ROOT / email_uuid / "questions.txt"
    if not questions_path.is_file():
        raise HTTPException(
            status_code=404,
            detail=f"Questions file not found for UUID {email_uuid}",
        )

    responses = []
    for line in questions_path.read_text(encoding="utf-8").splitlines():
        match = re.fullmatch(r"(\d+)\.\s*(.+)", line.strip())
        if not match:
            continue

        q_no = int(match.group(1))
        question = match.group(2).strip()
        query_result = query_emails(
            QueryRequest(query=question, eml_uuid=email_uuid)
        )
        attachment_chunks = query_result["attachment_summary"]["chunks"]
        if attachment_chunks:
            verify_result = verify(
                [Chunk.model_validate(chunk) for chunk in attachment_chunks]
            )
        else:
            verify_result = {
                "model": MODEL_NAME,
                "average_score": None,
                "verdict": "NOT RUN",
                "results": [],
                "detail": "No attachment chunks were found to verify.",
            }

        responses.append(
            {
                "q_no": q_no,
                "question": question,
                "query_result": query_result,
                "verify_result": verify_result,
            }
        )

    return {"uuid": email_uuid, "responses": responses}
 