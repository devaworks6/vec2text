from __future__ import annotations
 
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI
from prompts.prompt import SUMMARY_PROMPT
 
load_dotenv(Path(__file__).resolve().parent.parent / ".env")
 
log = logging.getLogger(__name__)
MODEL = os.getenv("LLM_MODEL_NAME", "qwen")
WORKERS = int(os.getenv("SUMMARY_WORKERS", "4"))
RETRIES = 3
client = OpenAI(
    base_url=os.getenv("LLM_BASE_URL", "http://localhost:8000/v1/"),
    api_key=os.getenv("LLM_API_KEY", "")
)
 
def build_user_prompt(c: dict) -> str:
    text = c["text"].replace("</DOCUMENT_CHUNK>", "")
    return (
        f"Document: {c.get('filename') or 'unknown'}\n"
        f"Section: {c.get('section_heading') or 'none'}\n"
        f"Page: {c.get('page_number', c.get('page', 'unknown'))}\n"
        f"Type: {c.get('chunk_type', 'text')}\n\n"
        f"<DOCUMENT_CHUNK>\n{text}\n</DOCUMENT_CHUNK>"
    )
 
def _summarize(c: dict) -> None:
    for attempt in range(RETRIES):
        try:
            response = client.chat.completions.create(
                model=MODEL,
                temperature=0,
                timeout=60,
                messages=[
                    {"role": "system", "content": SUMMARY_PROMPT},
                    {"role": "user", "content": build_user_prompt(c)}
                ],
                extra_body={
                    "chat_template_kwargs": {
                        "enable_thinking": False
                    }
                },
            )
            text = (
                response.choices[0].message.content or ""
            ).split("</think>")[-1].strip()
            if not text:
                raise ValueError("LLM returned an empty summary")
            c["chunk_summary"] = text
            c["chunk_summary_status"] = "ok"
            c["chunk_summary_error"] = None
            return
        except Exception as e:
            status = getattr(e, "status_code", None)
            retryable = status is None or status == 429 or status >= 500
            if attempt == RETRIES - 1 or not retryable:
                c["chunk_summary"] = None
                c["chunk_summary_status"] = "failed"
                c["chunk_summary_error"] = str(e)
                log.error("Chunk %d failed: %s", c["chunk_index"], e)
                return
            time.sleep(2 ** attempt)
 
 
def summarize_chunks(chunks: list[dict]) -> list[dict]:
    """
    Fills chunk_summary / chunk_summary_status /chunk_summary_error on every chunk.
    """
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        list(pool.map(_summarize, chunks))
    failed_count = sum(
        c.get("chunk_summary_status") == "failed"
        for c in chunks
    )
    log.info(
        "Summarised %d chunks, %d failed",
        len(chunks),
        failed_count
    )
    return chunks
