import os
import re
import pymupdf
from google import genai
from google.genai import types
from dotenv import load_dotenv
from tenacity import retry, stop_after_attempt, wait_random_exponential
from custom_types import ChunkMetadata

load_dotenv()

EMBED_MODEL = "gemini-embedding-001" # Valid Google GenAI embedding model
EMBED_DIM = 3072 # Output dimension for gemini-embedding-001
EMBED_BATCH_SIZE = 64

def get_genai_client():
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY is missing. Please create a .env file with GEMINI_API_KEY=your_key_here."
        )
    return genai.Client(api_key=api_key)

def split_into_sentences(text: str) -> list[str]:
    raw_sentences = re.split(r'(?<=[.!?])\s+', text)
    sentences = [s.strip() for s in raw_sentences if s.strip()]
    return sentences if sentences else [text]

import time
import logging

logger = logging.getLogger("uvicorn")

def cleanup_old_uploads(upload_dir: str = "uploads", max_age_seconds: int = 3600):
    """Deletes files in upload_dir that are older than max_age_seconds."""
    if not os.path.exists(upload_dir):
        return
    now = time.time()
    for filename in os.listdir(upload_dir):
        file_path = os.path.join(upload_dir, filename)
        if os.path.isfile(file_path):
            try:
                if now - os.path.getmtime(file_path) > max_age_seconds:
                    os.remove(file_path)
            except Exception as e:
                logger.warning(f"Failed to cleanup upload file '{file_path}': {e}")

NO_TEXT_SENTINELS = {
    "no_text_found",
    "there is no text visible in the image.",
    "no text visible in the image.",
    "no text visible.",
    "no text found",
    "no text found.",
    "blank page",
    "[blank page]",
    "this image is blank."
}

def _is_no_text_response(text: str) -> bool:
    clean = text.strip().lower()
    if not clean or clean == "no_text_found" or "no_text_found" in clean or clean in NO_TEXT_SENTINELS:
        return True
    if "no text visible" in clean or "no text is visible" in clean or "no text found" in clean:
        return True
    return False

@retry(stop=stop_after_attempt(5), wait=wait_random_exponential(min=2, max=20), reraise=True)
def _ocr_single_page_image(client, img_bytes: bytes) -> str:
    """Performs Gemini 3.6 Flash OCR on a single rendered page image with exponential backoff."""
    model_name = os.getenv("GEMINI_MODEL", "gemini-3.6-flash")
    response = client.models.generate_content(
        model=model_name,
        contents=[
            types.Part.from_bytes(data=img_bytes, mime_type="image/png"),
            "Extract all text verbatim from this scanned page image. If the image contains no legible text or is blank, respond with exactly NO_TEXT_FOUND and nothing else. Do not describe the image or explain that it is blank."
        ]
    )
    raw_text = response.text or ""
    return raw_text

def extract_pdf_with_page_offsets(pdf_path: str) -> tuple[str, list[tuple[int, int, int]]]:
    doc = pymupdf.open(pdf_path)
    full_text_chunks = []
    page_bounds = []
    current_char = 0
    client = None

    for i, page in enumerate(doc):
        page_num = i + 1
        text = page.get_text("text") or ""
        
        # Per-page text density check: if page text is fewer than 30 characters, attempt Gemini OCR fallback
        if len(text.strip()) < 30:
            try:
                if client is None:
                    client = get_genai_client()
                pix = page.get_pixmap(dpi=150)
                img_bytes = pix.tobytes("png")
                ocr_text = _ocr_single_page_image(client, img_bytes)
                if _is_no_text_response(ocr_text):
                    logger.info(f"[PDF Text Extraction] Page {page_num} low text density ({len(text.strip())} chars). OCR determined page has no legible text.")
                    text = ""
                elif ocr_text.strip():
                    logger.info(f"[PDF Text Extraction] Page {page_num} low text density ({len(text.strip())} chars). Successfully extracted {len(ocr_text.strip())} chars via Gemini OCR.")
                    text = ocr_text
            except Exception as exc:
                logger.warning(f"[PDF Text Extraction] Gemini OCR fallback failed for page {page_num}: {exc}")

        if not text.strip():
            continue
        start_char = current_char
        full_text_chunks.append(text)
        current_char += len(text)
        end_char = current_char
        page_bounds.append((page_num, start_char, end_char))

    full_text = "".join(full_text_chunks)
    doc.close()
    return full_text, page_bounds

def get_page_numbers_for_range(start_char: int, end_char: int, page_bounds: list[tuple[int, int, int]]) -> list[int]:
    pages = []
    for page_num, p_start, p_end in page_bounds:
        if max(start_char, p_start) < min(end_char, p_end):
            pages.append(page_num)
    return pages if pages else [1]

def build_parent_chunks(full_text: str, target_size: int = 3000) -> list[tuple[str, int, int]]:
    paragraphs = re.split(r'\n\s*\n', full_text)
    parent_chunks = []
    current_text = ""
    current_start = 0

    for para in paragraphs:
        para_text = para.strip() + "\n\n"
        if not para_text.strip():
            continue

        if len(current_text) + len(para_text) > target_size and len(current_text) > 500:
            end_offset = current_start + len(current_text.strip())
            parent_chunks.append((current_text.strip(), current_start, end_offset))
            current_start += len(current_text)
            current_text = para_text
        else:
            current_text += para_text

    if current_text.strip():
        end_offset = current_start + len(current_text.strip())
        parent_chunks.append((current_text.strip(), current_start, end_offset))

    return parent_chunks

def build_child_chunks_for_parent(
    parent_text: str,
    parent_offset: int,
    target_size: int = 600
) -> list[tuple[str, int, int]]:
    sentences = split_into_sentences(parent_text)
    child_chunks = []
    current_child = ""
    current_child_start = parent_offset

    for sent in sentences:
        sent_text = sent + " "
        if len(current_child) + len(sent_text) > target_size and len(current_child) > 200:
            child_end = current_child_start + len(current_child.strip())
            child_chunks.append((current_child.strip(), current_child_start, child_end))
            current_child_start = current_child_start + len(current_child)
            current_child = sent_text
        else:
            current_child += sent_text

    if current_child.strip():
        child_end = current_child_start + len(current_child.strip())
        child_chunks.append((current_child.strip(), current_child_start, child_end))

    return child_chunks

def load_and_chunk_pdf(path: str, source_id: str | None = None, version: int = 1) -> list[ChunkMetadata]:
    effective_source_id = source_id or os.path.basename(path)
    document_id = f"doc_{effective_source_id}"

    full_text, page_bounds = extract_pdf_with_page_offsets(path)
    if not full_text.strip():
        return []

    parent_blocks = build_parent_chunks(full_text, target_size=3000)
    all_chunks: list[ChunkMetadata] = []

    for parent_idx, (parent_text, p_start, p_end) in enumerate(parent_blocks):
        parent_id = f"parent_{parent_idx:03d}"
        children = build_child_chunks_for_parent(parent_text, p_start, target_size=600)

        for child_idx, (child_text, c_start, c_end) in enumerate(children):
            child_id = f"child_{parent_idx:03d}_{child_idx:02d}"
            pages = get_page_numbers_for_range(c_start, c_end, page_bounds)

            chunk_meta = ChunkMetadata(
                document_id=document_id,
                version=version,
                parent_id=parent_id,
                child_id=child_id,
                parent_index=parent_idx,
                child_index=child_idx,
                page_numbers=pages,
                source_id=effective_source_id,
                parent_text=parent_text,
                child_text=child_text,
            )
            all_chunks.append(chunk_meta)

    return all_chunks

# ---------------------------------------------------------------------------
# Embedding with quota-aware pacing
#
# The Gemini free tier counts every text as one request: 100 per minute and
# 1,000 per day for gemini-embedding-001. Requests are paced to stay under the
# per-minute limit; if Google still answers 429 for the per-minute limit, the
# SAME batch is retried after the delay Google asks for (no work is lost). A
# per-day 429 is raised immediately, because waiting minutes cannot fix it.
# ---------------------------------------------------------------------------

EMBED_TEXTS_PER_MINUTE = int(os.getenv("EMBED_TEXTS_PER_MINUTE", "90"))
_EMBED_WINDOW: list[tuple[float, int]] = []  # (timestamp, texts sent) in the last 60 s
_MAX_RATE_LIMIT_WAITS = 6
_MAX_TRANSIENT_RETRIES = 4


class DailyQuotaExceeded(RuntimeError):
    """The daily embedding quota is used up; retrying today will not help."""


def _is_rate_limit(err: Exception) -> bool:
    text = str(err)
    return "429" in text or "RESOURCE_EXHAUSTED" in text


def _is_daily_limit(err: Exception) -> bool:
    text = str(err)
    return "PerDay" in text or "per day" in text.lower()


def _retry_delay_seconds(err: Exception, default: float = 60.0) -> float:
    text = str(err)
    m = re.search(r"retry in ([0-9.]+)s", text) or re.search(r"retryDelay'?\"?:\s*'?\"?([0-9.]+)s", text)
    return float(m.group(1)) if m else default


def _wait_for_budget(n_texts: int, now=None, sleep=None) -> None:
    """Block until sending n_texts keeps the last-60-seconds total under the limit."""
    now = now or time.monotonic
    sleep = sleep or time.sleep
    limit = max(1, EMBED_TEXTS_PER_MINUTE)
    while True:
        t = now()
        _EMBED_WINDOW[:] = [(ts, n) for ts, n in _EMBED_WINDOW if t - ts < 60.0]
        used = sum(n for _, n in _EMBED_WINDOW)
        if used + n_texts <= limit or not _EMBED_WINDOW:
            _EMBED_WINDOW.append((t, n_texts))
            return
        oldest = _EMBED_WINDOW[0][0]
        sleep(max(0.5, 60.0 - (t - oldest) + 0.5))


def _embed_sub_batch(client, texts_batch: list[str], task_type: str) -> list[list[float]]:
    response = client.models.embed_content(
        model=EMBED_MODEL,
        contents=texts_batch,
        config=types.EmbedContentConfig(task_type=task_type),
    )
    return [item.values for item in response.embeddings]


def _embed_with_retries(client, texts_batch: list[str], task_type: str, sleep=None) -> list[list[float]]:
    sleep = sleep or time.sleep
    rate_waits = transient = 0
    while True:
        try:
            return _embed_sub_batch(client, texts_batch, task_type)
        except Exception as err:  # noqa: BLE001 - classify and decide
            if _is_rate_limit(err):
                if _is_daily_limit(err):
                    raise DailyQuotaExceeded(str(err)) from err
                rate_waits += 1
                if rate_waits > _MAX_RATE_LIMIT_WAITS:
                    raise
                delay = _retry_delay_seconds(err) + 2.0
                logging.getLogger("uvicorn").warning(
                    f"[Embedding] Per-minute limit hit; waiting {delay:.0f}s and retrying the same batch "
                    f"({rate_waits}/{_MAX_RATE_LIMIT_WAITS})"
                )
                print(f"    [embedding] per-minute limit: waiting {delay:.0f}s, then retrying this batch")
                sleep(delay)
                continue
            transient += 1
            if transient > _MAX_TRANSIENT_RETRIES:
                raise
            sleep(min(30.0, 2.0 ** transient))


def embed_texts(texts: list[str], task_type: str = "RETRIEVAL_DOCUMENT", batch_size: int = EMBED_BATCH_SIZE) -> list[list[float]]:
    if not texts:
        return []
    client = get_genai_client()
    batch_size = max(1, min(batch_size, EMBED_TEXTS_PER_MINUTE))
    all_embeddings = []
    for i in range(0, len(texts), batch_size):
        sub_batch = texts[i:i + batch_size]
        _wait_for_budget(len(sub_batch))
        all_embeddings.extend(_embed_with_retries(client, sub_batch, task_type))
    return all_embeddings
