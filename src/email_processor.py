import hashlib
import json
import logging
import os
import re
from email import policy
from email.message import EmailMessage
from email.parser import BytesParser
from email.utils import getaddresses, parseaddr, parsedate_to_datetime
from html import unescape
from pathlib import Path
from typing import Callable, Optional

from dateutil import parser as date_parser
from dateutil import tz
from dotenv import load_dotenv

from prompts.prompt import MESSAGE_SUMMARY_PROMPT, RULE, THREAD_SUMMARY_PROMPT
from vector_store import store_message_vectors

_DEFAULT_BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(_DEFAULT_BASE_DIR / ".env")

BASE_DIR = Path(os.getenv("BASE_DIR") or _DEFAULT_BASE_DIR).resolve()
STORAGE_ROOT = Path(os.getenv("STORAGE_ROOT") or (BASE_DIR / "storage" / "emails")).resolve()

log = logging.getLogger("uvicorn.error")

SPLIT = re.compile(
    r"(?:"
    # --- Original Message --- / --- Forwarded message --- / localized equivalents
    r"^[ \t>]*-{3,}\s*(?:Original Message|Forwarded [Mm]essage|原始邮件|转发的邮件|Message d'origine|Ursprüngliche Nachricht)\s*-{3,}[ \t]*$"
    # Apple Mail forwarded marker
    r"|^[ \t>]*Begin forwarded message:[ \t]*$"
    # Outlook / Exchange underscore divider line
    r"|^[ \t>]*_{10,}[ \t]*$"
    # Bare Outlook header block (From + Sent/Date) without a divider line
    r"|(?<!\n)(?=^[ \t>]*(?:From|发件人|De|Von):\s*.+\n[ \t>]*(?:Sent|Date|发送时间|日期|Envoyé|Gesendet):\s*.+$)"
    # Gmail / Apple Mail / Thunderbird "On <date>, <sender> wrote:" (1 or 2 lines)
    r"|(?=^[ \t>]*On\s+.+?(?:\n[ \t>]*.+?)?\s+wrote:[ \t]*$)"
    r")",
    re.M | re.I,
)

FIELD_MAP = {
    "from": "from",
    "发件人": "from",
    "sent": "sent",
    "date": "date",
    "发送时间": "sent",
    "日期": "date",
    "to": "to",
    "收件人": "to",
    "cc": "cc",
    "抄送": "cc",
    "bcc": "bcc",
    "密送": "bcc",
    "subject": "subject",
    "主题": "subject",
}

FIELD = re.compile(
    r"^(" + "|".join(re.escape(k) for k in FIELD_MAP) + r")[:：]\s*(.*)$",
    re.I,
)

ON_WROTE = re.compile(r"^On\s+(.+?),\s+(.+?)\s+wrote:\s*$", re.I | re.S)

_TZINFOS = {
    "IST": tz.tzoffset("IST", 5 * 3600 + 30 * 60),
    "UTC": tz.UTC,
    "GMT": tz.UTC,
}


def create_email_folders(
    raw_data: bytes,
    email_id: str | None = None,
) -> tuple[str, Path, Path, Path]:
    email_id = email_id or hashlib.sha256(raw_data).hexdigest()

    email_folder = STORAGE_ROOT / email_id
    text_folder = email_folder / "text"
    attachment_folder = email_folder / "attachments"

    text_folder.mkdir(parents=True, exist_ok=True)
    attachment_folder.mkdir(parents=True, exist_ok=True)

    return email_id, email_folder, text_folder, attachment_folder


def extract_body(msg: EmailMessage) -> tuple[str, str]:
    body_text = ""
    body_html = ""

    for part in msg.walk():
        if part.is_multipart():
            continue
        if part.get_content_disposition() == "attachment":
            continue
        if part.get_filename():
            continue

        content_type = part.get_content_type()

        if content_type == "text/plain" and not body_text:
            body_text = part.get_content()
        elif content_type == "text/html" and not body_html:
            body_html = part.get_content()

    return body_text, body_html


def save_body(body_text: str, body_html: str, text_folder: Path) -> Path:
    body_path = text_folder / "email_body.txt"
    body_path.write_text(body_text or "", encoding="utf-8")

    if body_html:
        (text_folder / "email_body.html").write_text(body_html, encoding="utf-8")

    return body_path


def save_attachments(msg: EmailMessage, attachment_folder: Path) -> list[dict]:
    attachments = []

    for part in msg.walk():
        if part.is_multipart():
            continue

        filename = part.get_filename()
        disposition = part.get_content_disposition()

        if disposition == "inline" or (disposition != "attachment" and part.get("Content-ID")):
            continue
        if not filename and disposition != "attachment":
            continue

        payload = part.get_payload(decode=True)
        if payload is None:
            continue

        safe_filename = Path(filename or "attachment").name
        digest = hashlib.sha256(payload).hexdigest()

        attachment_path = attachment_folder / f"{digest}_{safe_filename}"
        attachment_path.write_bytes(payload)

        try:
            rel_path = attachment_path.relative_to(BASE_DIR).as_posix()
        except ValueError:
            rel_path = attachment_path.as_posix()

        attachment = {
            "path": rel_path,
            "sha256": digest,
            "filename": safe_filename,
            "size_bytes": len(payload),
            "content_type": part.get_content_type(),
        }
        attachments.append(attachment)
        log.info(
            "[attachment] saved filename=%s content_type=%s size_bytes=%s sha256=%s path=%s",
            safe_filename,
            attachment["content_type"],
            attachment["size_bytes"],
            digest,
            attachment_path,
        )

    return attachments


def people(value) -> list[dict]:
    if not value:
        return []

    value = str(value)

    if ";" in value or re.match(r'[^<>@"]+,[^<>@"]+<', value):  # Outlook style
        pairs = []
        for item in value.split(";"):
            found = re.match(r"(.*?)<([^<>]*)>", item.strip())
            if found:
                pairs.append((found[1].strip(' "'), found[2].strip()))
            else:
                pairs.append(parseaddr(item.strip()))
    else:
        pairs = getaddresses([value])

    return [{"name": n, "email": a} for n, a in pairs if n or a]


def quoted_date(raw: str) -> Optional[str]:
    raw = raw.strip()
    if not raw:
        return None

    try:
        dt = parsedate_to_datetime(raw)
        if dt.tzinfo is not None:
            return dt.isoformat()
    except (TypeError, ValueError):
        pass

    normalized = re.sub(r"(\d+)年(\d+)月(\d+)日", r"\1-\2-\3", raw)
    try:
        return date_parser.parse(normalized, tzinfos=_TZINFOS).isoformat()
    except (ValueError, OverflowError):
        return None


def quoted_message(block: str) -> dict:
    # CHANGED: strip leading quote markers so "> From:" lines parse
    lines = [re.sub(r"^[ \t>]+", "", l) for l in block.strip().splitlines()]
    fields = {}
    i = 0

    # Handle "On <date>, <sender> wrote:" (possibly wrapped across 2 lines)
    if lines and lines[0].lower().startswith("on "):
        header_candidate = lines[0]
        consumed = 1
        if not header_candidate.rstrip().lower().endswith("wrote:") and len(lines) > 1:
            header_candidate = f"{lines[0]} {lines[1]}"
            consumed = 2
        if m := ON_WROTE.match(header_candidate):
            fields["sent"] = m[1].strip()
            fields["from"] = m[2].strip()
            i = consumed

    while i < len(lines) and (m := FIELD.match(lines[i])):
        key = FIELD_MAP.get(m[1].lower())
        if key:
            fields[key] = m[2].strip()
        i += 1

    raw = fields.get("sent") or fields.get("date") or ""
    sender = people(fields.get("from"))

    return {
        "from": sender[0] if sender else None,
        "to": people(fields.get("to")),
        "cc": people(fields.get("cc")),
        "bcc": people(fields.get("bcc")),
        "sent_at": quoted_date(raw),
        "sent_raw": raw,
        "subject": fields.get("subject"),
        "body": "\n".join(lines[i:]).strip(),
        "source": "quoted_body",
    }


def split_thread(msg: EmailMessage, body_text: str, body_html: str) -> list[dict]:
    text = body_text

    if not text and body_html:  # HTML-only mail
        text = re.sub(r"(?i)<br\s*/?>|</(p|div|tr)>", "\n", body_html)
        text = unescape(re.sub(r"<[^>]+>", "", text))

    latest, *older = SPLIT.split(text.replace("\r\n", "\n"))

    sender = people(msg.get("From"))
    date = msg.get("Date")
    sent = getattr(date, "datetime", None)

    top = {
        "from": sender[0] if sender else None,
        "to": people(msg.get("To")),
        "cc": people(msg.get("Cc")),
        "bcc": people(msg.get("Bcc")),
        "sent_at": sent.isoformat() if sent else None,
        "sent_raw": str(date or ""),
        "subject": str(msg.get("Subject", "")),
        "body": latest.strip(),
        "source": "headers",
    }

    # oldest first
    thread = [quoted_message(b) for b in reversed(older)] + [top]

    messages = []
    for sequence, message in enumerate(thread, 1):
        reply_to = thread[sequence - 2].get("from") if sequence > 1 else None
        messages.append(
            {
                "cc": message["cc"],
                "to": message["to"],
                "bcc": message["bcc"],
                "body": message["body"],
                "from": message["from"],
                "source": message["source"],
                "sent_at": message["sent_at"],
                "subject": message["subject"],
                "summary": None,
                "sent_raw": message["sent_raw"],
                "sequence": sequence,
                "in_reply_to": reply_to,
            }
        )

    return messages

# ---------------------------------------------------------------------------
# Question extraction (NEW)
# ---------------------------------------------------------------------------

URL = re.compile(r"https?://\S+|www\.\S+", re.I)

SIGNATURE = re.compile(
    r"^(--\s*$|sent from my |get outlook for |regards,?$|best regards,?$|"
    r"kind regards,?$|thanks,?$|thank you,?$|cheers,?$|sincerely,?$|此致|祝好)",
    re.I,
)

# splits on: normal sentence ends, newlines, and glued ".Capital" / ",.Capital" text

SENTENCE_END = re.compile(

    r"(?<=[.!?])\s+|(?<=[？。！])\s*|\n+|(?<=[a-z,])\.(?=[A-Z])"

)

_MARK = r"(?:\d{1,2}|[a-z]|[ivx]{2,4})"
 
# Explicit question labels: Q1., Q2), Question 1.
EXPLICIT_QUESTION = re.compile(
    r"^[ \t]*(?:Q[ \t]*\d{1,3}|Question[ \t]+\d{1,3})[.)][ \t]*",
    re.I | re.M,
)

# General numbered items: 1., 2), (1), a., (a), i.
NUMBERED_ITEM = re.compile(
    r"^[ \t]*(?:"
    r"\(\s*(?:\d{1,3}|[a-z]|[ivxlcdm]+)\s*\)"
    r"|(?:\d{1,3}|[a-z]|[ivxlcdm]+)[.)]"
    r")[ \t]+",
    re.I | re.M,
)
 
# the same marker (or a bullet) at the very start of a sentence
LEADING_MARKER = re.compile(
    r"^(?:(?:\(" + _MARK + r"\)|" + _MARK + r"[.)])\s*|[-*•]\s+)",
    re.I,
)
 
# <mailto:...> / <http...> leftovers from Outlook

ANGLE_LINK = re.compile(r"<(?:mailto:|https?:)[^>]*>", re.I)
 
# "Hi @Name," / "Hello John," / "Dear Team," at the start of a sentence

GREETING = re.compile(r"^(?:hi|hello|hey|dear)\b[^,?]{0,80},\s*", re.I)
 


def _clean_body_for_questions(body: str) -> list[str]:
    """Return paragraphs with quoted lines, URLs and the signature removed."""
    paragraphs, current = [], []

    for line in body.splitlines():
        stripped = line.strip()

        if SIGNATURE.match(stripped):  # everything after the sign-off is noise
            break
        if stripped.startswith(">"):  # leftover quoted lines
            continue

        stripped = URL.sub("", stripped)

        if stripped:
            current.append(stripped)
        elif current:
            paragraphs.append("\n".join(current))  # unwrap hard-wrapped lines
            current = []

    if current:
        paragraphs.append("\n".join(current))

    return paragraphs



def extract_question(messages: list[dict]) -> list[dict]:
    """Extract structured and unstructured questions from email messages."""

    questions = []
    seen = set()

    for m in messages:

        body = m.get("body") or ""

        if not body.strip():
            continue

        for paragraph in _clean_body_for_questions(body):

            paragraph = ANGLE_LINK.sub("", paragraph).strip()

            # CASE 1: Explicit question labels (Q1, Q2, Question 1)
            markers = list(EXPLICIT_QUESTION.finditer(paragraph))

            # CASE 2: General numbered items (1., 2), etc.)
            if not markers:
                markers = list(NUMBERED_ITEM.finditer(paragraph))

            extracted = []

            if markers:

                for index, marker in enumerate(markers):

                    start = marker.end()

                    end = (
                        markers[index + 1].start()
                        if index + 1 < len(markers)
                        else len(paragraph)
                    )

                    question = paragraph[start:end]

                    question = re.sub(
                        r"\s+", " ", question
                    ).strip()

                    question = GREETING.sub("", question)

                    if question:
                        extracted.append(question)

            else:
                # CASE 3: Unnumbered questions
                for sentence in SENTENCE_END.split(paragraph):

                    sentence = re.sub(
                        r"\s+", " ", sentence
                    ).strip()

                    sentence = GREETING.sub("", sentence)

                    if sentence.endswith(("?", "？")):
                        extracted.append(sentence)

            # Deduplication
            for question in extracted:

                if not question:
                    continue

                key = question.casefold()

                if key in seen:
                    continue

                seen.add(key)

                questions.append({
                    "sequence": m["sequence"],
                    "from": m.get("from"),
                    "question": question,
                })

    return questions

 
def save_questions(questions: list[dict], email_folder: Path) -> Path:

    """Append numbered questions ("1. question") to <email_folder>/questions.txt."""

    path = email_folder / "questions.txt"

    path.touch(exist_ok=True)  # the file always exists, even with no questions
 
    lines = [l for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]

    existing = {re.sub(r"^\d+\.\s*", "", l).strip().lower() for l in lines}

    number = len(lines)  # continue numbering from the last entry
 
    with path.open("a", encoding="utf-8") as f:

        for q in questions:

            if q["question"].lower() in existing:

                continue

            number += 1

            f.write(f"{number}. {q['question']}\n")
 
    return path
 

def _person_text(person: Optional[dict], fallback: str) -> str:
    if not person:
        return fallback
    name, email = person.get("name"), person.get("email")
    if name and email:
        return f"{name} ({email})"
    return email or name or fallback


def add_summaries(metadata: dict, llm: Optional[Callable[[str], str]]) -> None:
    if llm is None:
        log.warning("[summaries] no llm function was passed - summaries left null")
        return

    history = []

    for m in metadata["messages"]:
        sender_text = _person_text(m["from"], "Unknown sender")
        recipients = [_person_text(p, "Unknown recipient") for p in m["to"]]
        cc = [_person_text(p, "Unknown recipient") for p in m["cc"]]
        bcc = [_person_text(p, "Unknown recipient") for p in m["bcc"]]

        message_context = (
            f"From: {sender_text}\n"
            f"To: {', '.join(recipients) or 'None'}\n"
            f"Cc: {', '.join(cc) or 'None'}\n"
            f"Bcc: {', '.join(bcc) or 'None'}\n"
            f"Sent: {m['sent_raw'] or m['sent_at'] or 'Unknown'}\n"
            f"Subject: {m['subject'] or 'No subject'}\n"
            f"Body:\n{m['body']}"
        )

        if m["body"].strip():
            try:
                m["summary"] = llm(MESSAGE_SUMMARY_PROMPT + RULE + message_context)
            except Exception as exc:
                log.warning("[summaries] message %s failed: %s", m["sequence"], exc)

        history.append(f"[Message {m['sequence']}]\n{message_context}")

    try:
        metadata["consolidated_summary"] = llm(
            THREAD_SUMMARY_PROMPT + RULE + "\n\n".join(history)
        )
    except Exception as exc:
        log.warning("[summaries] consolidated summary failed: %s", exc)

    done = sum(m["summary"] is not None for m in metadata["messages"])
    log.info(
        "[summaries] %d/%d message summaries, consolidated=%s",
        done,
        len(metadata["messages"]),
        metadata["consolidated_summary"] is not None,
    )


def save_metadata(
    msg: EmailMessage,
    email_id: str,
    email_folder: Path,
    messages: list[dict],
    attachments: list[dict],
    llm: Optional[Callable[[str], str]] = None,
) -> dict:
    """Write the email metadata JSON and return it."""

    in_reply_to = str(msg.get("In-Reply-To", "")).strip() or None

    if in_reply_to is None:
        references = str(msg.get("References", "")).strip()
        if references:
            in_reply_to = references.split()[-1]

    if in_reply_to is None and len(messages) > 1:
        previous_sender = messages[-2].get("from")
        if previous_sender:
            name = previous_sender.get("name")
            email = previous_sender.get("email")
            if name and email:
                in_reply_to = f"{name} <{email}>"
            elif email:
                in_reply_to = email
            elif name:
                in_reply_to = name

    # CHANGED: key order mirrors the attached JSON
    metadata = {
        "id": email_id,
        "subject": str(msg.get("Subject", "")),
        "messages": messages,
        "message_id": str(msg.get("Message-ID", "")) or None,
        "attachments": attachments,
        "in_reply_to": in_reply_to,
        "message_count": len(messages),
        "consolidated_summary": None,
    }

    add_summaries(metadata, llm)

    # CHANGED: wrap as {"uuid": ..., "email": {...}}
    output = {"uuid": email_id, "email": metadata}

    (email_folder / "email_metadata.json").write_text(
        json.dumps(output, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    try:
        store_message_vectors(output)
    except Exception as exc:
        log.warning("[vectors] failed to store embeddings: %s", exc)

    return output


def process_eml(
    raw_data: bytes,
    email_id: str,
    email_folder: Path,
    text_folder: Path,
    attachment_folder: Path,
    llm: Optional[Callable[[str], str]] = None,
) -> dict:
    """Run the full pipeline and return the result."""

    # Preserve original EML
    (email_folder / "original_email.eml").write_bytes(raw_data)

    msg = BytesParser(policy=policy.default).parsebytes(raw_data)

    body_text, body_html = extract_body(msg)
    save_body(body_text, body_html, text_folder)

    attachments = save_attachments(msg, attachment_folder)
    log.info(
        "[email] saved email_id=%s body_text=%s body_html=%s attachment_count=%d",
        email_id,
        (text_folder / "email_body.txt").exists(),
        (text_folder / "email_body.html").exists(),
        len(attachments),
    )
    messages = split_thread(msg, body_text, body_html)

     # ---- NEW: extract questions -> <email_folder>/questions.txt ----
    try:
        questions = extract_question(messages)
        save_questions(questions, email_folder)
        log.info("[questions] email_id=%s extracted=%d", email_id, len(questions))
    except Exception as exc:
        log.warning("[questions] extraction failed: %s", exc)
    # ---------------------------------------------------------------


    return save_metadata(msg, email_id, email_folder, messages, attachments, llm)
