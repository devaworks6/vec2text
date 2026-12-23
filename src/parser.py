import base64
import io
import os
import json
import sys
import threading
import time   
import logging
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from docling.backend.pypdfium2_backend import PyPdfiumDocumentBackend
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.datamodel.progress import ConversionProgressKind

from dotenv import load_dotenv
from openai import APITimeoutError, OpenAI   
from PIL import Image, ImageFile

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from prompts.prompt import VISION_PROMPT, CONTEXT_NOTE


logger = logging.getLogger(__name__)

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

ImageFile.LOAD_TRUNCATED_IMAGES = True
pil_lock = threading.Lock()

def env_bool(name, default=False):
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in ("1", "true", "yes", "on")

VISION_LABELS = sorted(x.strip().upper() for x in os.getenv("VISION_LABELS", "PICTURE,CHART,FORMULA").split(","))
IMAGE_SCALE = float(os.getenv("IMAGE_SCALE", "1.0"))
OVERLAP = float(os.getenv("OVERLAP_THRESHOLD", "0.8"))
WORKERS = int(os.getenv("VISION_WORKERS", "4"))
OCR_ENABLED = env_bool("OCR_ENABLED")
FORCE_OCR = env_bool("FORCE_FULL_PAGE_OCR")
FULL_PAGE_CONTEXT = env_bool("FULL_PAGE_CONTEXT")
THINKING = env_bool("VISION_THINKING")
VISION_MAX_RETRIES = int(os.getenv("VISION_TIMEOUT_RETRIES", "2"))   
VISION_RETRY_BACKOFF = float(os.getenv("VISION_RETRY_BACKOFF", "1.5"))   
VISION_TIMEOUT_RETRY_PROMPT = (   
    "\n\nRetry note: The previous attempt timed out. Provide a direct, "   
    "concise, and complete extraction for the requested {type} region without delay."   
)   
MODEL = os.getenv("LLM_MODEL_NAME", "qwen")
PROMPT = VISION_PROMPT
CONTEXT_NOTE = CONTEXT_NOTE

client = OpenAI(
    base_url=os.getenv("LLM_BASE_URL", "http://localhost:8000/v1/"),
    api_key=os.getenv("LLM_API_KEY", ""),
)


def log_docling_progress(event):
    if event.kind == ConversionProgressKind.PHASE_STARTED:
        logger.info("Docling phase started: %s", event.phase.value)
    elif event.kind == ConversionProgressKind.PAGE_COMPLETED:
        logger.info(
            "Docling page completed: page=%d progress=%d/%d status=%s",
            event.page_no,
            event.completed_pages,
            event.total_pages,
            "success" if event.success else "failed",
        )


def detect_regions(pdf_path):
    options = PdfPipelineOptions(
        generate_page_images = True,
        images_scale = IMAGE_SCALE,
        do_ocr = OCR_ENABLED,
        do_table_structure = False,
    )
    options.ocr_options.force_full_page_ocr = FORCE_OCR
    convertor = DocumentConverter(
        format_options = {
            InputFormat.PDF : PdfFormatOption(
                pipeline_options = options,
                backend = PyPdfiumDocumentBackend
            )
        }
    )
    doc = convertor.convert(pdf_path,progress_callback=log_docling_progress).document
    regions = []
    for item , level in doc.iterate_items():
        prov = getattr(item, "prov" , None)
        if not prov:
            continue
        page_no = prov[0].page_no
        label = item.label.name
        regions.append({
            "region_id" : item.self_ref,
            "page" : page_no,
            "type" : label,
            "route" : "vision" if label in VISION_LABELS else "native",
            "hierarchy" : level,
            "bbox" : prov[0].bbox.to_top_left_origin(doc.pages[page_no].size.height),
            "item" : item
        })
    return doc , regions

def drop_duplicates(regions):
    vision = [r for r in regions if r["route"] == "vision"]
    return [
        r for r in regions
        if r["route"] == "vision"
        or not any(
            v["page"] == r["page"] and r["bbox"].intersection_over_self(v["bbox"]) >= OVERLAP
            for v in vision                            
        )
    ]

def sanitize_image(image):
    if image is None:
        raise ValueError("Image object is None")
    with pil_lock:
        raw = io.BytesIO()
        image.save(raw, format="PNG")
        raw.seek(0)
        with Image.open(raw) as probe:
            probe.verify()
        raw.seek(0)
        with Image.open(raw) as reopened:
            clean = reopened.copy()
    if clean.width <= 0 or clean.height <= 0:
        raise ValueError(f"Invalid image dimensions: {clean.width}x{clean.height}")
    if clean.mode not in ("RGB", "RGBA", "L"):
        clean = clean.convert("RGB")
    return clean

def data_url(image):
    clean = sanitize_image(image)
    buffer = io.BytesIO()
    clean.save(buffer, format="PNG", optimize=False)
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")

def extract_native(region, doc):
    return " ".join(getattr(region["item"], "text", "").split())

def extract_vision(region, doc):
    with pil_lock:
        raw_crop = region["item"].get_image(doc)
    crop = sanitize_image(raw_crop)
    os.makedirs("debug_crops", exist_ok = True)
    filename = f"page_{region['page']}_region_{region['region_id'].replace('/', '_')}.png"
    with pil_lock:
        crop.save(os.path.join("debug_crops", filename), format="PNG")
    images = [crop]
    base_prompt = PROMPT.replace("{type}", region["type"])   
    if FULL_PAGE_CONTEXT:
        with pil_lock:
            raw_page = getattr(doc.pages[region["page"]].image, "pil_image", None)
        page_img = sanitize_image(raw_page)
        images.insert(0, page_img)
        base_prompt += "" + CONTEXT_NOTE.replace("{type}",region["type"])   

    image_parts = [{"type" : "image_url" , "image_url" : {"url": data_url(i)}} for i in images]   
    for attempt in range(VISION_MAX_RETRIES + 1):   
        active_prompt = base_prompt   
        if attempt > 0:   
            active_prompt += VISION_TIMEOUT_RETRY_PROMPT.replace("{type}", region["type"])   
        content = [{"type": "text", "text": active_prompt}] + image_parts   
        try:   
            response = client.chat.completions.create(   
                model = MODEL,   
                temperature = 0,   
                messages = [{"role": "user", "content": content}],   
                extra_body = {"chat_template_kwargs" : {"enable_thinking" : THINKING}}   
            )   
            break   
        except APITimeoutError:   
            if attempt >= VISION_MAX_RETRIES:   
                raise   
            time.sleep(VISION_RETRY_BACKOFF * (attempt + 1))   
    text = response.choices[0].message.content or ""
    return text.split("</think>")[-1].strip()

def extract(region,doc):
    try:
        read = extract_vision if region["route"] == "vision" else extract_native
        region["content"] = read(region,doc)
        region["status"], region["error"] = ("success" if region["content"] else "empty"), None
    except Exception as e:
        err_msg = str(e).strip()
        region["content"], region["status"] , region["error"] = "" , "failed" , f"{type(e).__name__}: {err_msg}" if err_msg else type(e).__name__

def process_pdf(pdf_path):
    doc , regions = detect_regions(pdf_path)
    regions = drop_duplicates(regions)
    for order , region in enumerate(regions):
        region["reading_order"] = order
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        list(pool.map(lambda r: extract(r,doc), regions))
    pages = []
    for page_no , page in sorted(doc.pages.items()):
        pages.append({
            "page_number" : page_no,
            "page_size" : {"width" : page.size.width , "height" : page.size.height},
            "regions" : [
                {
                    "region_id" : r["region_id"],
                    "type" : r["type"],
                    "reading_order" : r["reading_order"],
                    "hierarchy" : r["hierarchy"],
                    "bbox":{
                        "left" : round(r["bbox"].l,2),
                        "top" : round(r["bbox"].t,2),
                        "right" : round(r["bbox"].r,2),
                        "bottom" : round(r["bbox"].b,2),
                        "coordinate_origin" : "top_left"
                    },
                    "content" : r["content"],
                    "status" : r["status"],
                    "error" : r["error"]
                }
                for r in regions if r["page"] == page_no
            ],
        })
    return{
        "source_name" : os.path.basename(pdf_path),
        "processed_at" : datetime.now(timezone.utc).isoformat(),
        "total_pages" : len(doc.pages),
        "total_regions" : len(regions),
        "status_counts" : dict(Counter(r["status"] for r in regions)),
        "pages" : pages
    }

if __name__ == "__main__":
    pdf = sys.argv[1]
    result = process_pdf(pdf)

    with open(f"parsed_doc{range(1,)}.json", 'w' , encoding='utf-8') as f:
        json.dump(result,f,ensure_ascii=False,indent = 4)

    print(json.dumps(result,ensure_ascii=False,indent=4))
