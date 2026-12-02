"""Shared helpers for the BlockRAG evaluation experiments.

Every experiment script imports from here so that settings, retrieval, fact
matching and result writing behave identically across experiments.

Settings (override with environment variables if needed):
    EVAL_COLLECTION     Qdrant collection with the evaluation corpus (default "eval_corpus")
    EVAL_MANIFEST_DIR   integrity manifests for that corpus (default experiments/manifests)
    EVAL_RESULTS_DIR    where results are written (default results/)
    EVAL_CACHE_DIR      query-embedding and LLM-answer caches (default experiments/cache)
    EVAL_TEXT_ONLY_DIR  text-only baseline manifests (default experiments/manifests_text_only)
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import random
import re
import statistics
import sys
import time
import unicodedata
import uuid
from pathlib import Path
from typing import Iterable

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

COLLECTION = os.getenv("EVAL_COLLECTION", "eval_corpus")
MANIFEST_DIR = Path(os.getenv("EVAL_MANIFEST_DIR", str(ROOT / "experiments" / "manifests")))
QUESTIONS_PATH = ROOT / "experiments" / "corpus" / "questions.jsonl"
CACHE_DIR = Path(os.getenv("EVAL_CACHE_DIR", str(ROOT / "experiments" / "cache")))
RESULTS_DIR = Path(os.getenv("EVAL_RESULTS_DIR", str(ROOT / "results")))
TEXT_ONLY_DIR = Path(os.getenv("EVAL_TEXT_ONLY_DIR", str(ROOT / "experiments" / "manifests_text_only")))
SEED = 1234

# Must match what the app uses: run_query_pdf_ai calls store.search(query_vec, top_k=5, ...).
SEARCH_TOP_K = 5


# ---------------------------------------------------------------------------
# Questions and caches
# ---------------------------------------------------------------------------

def load_questions(path: Path = QUESTIONS_PATH, limit: int | None = None) -> list[dict]:
    questions = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                questions.append(json.loads(line))
    return questions[:limit] if limit else questions


class JsonCache:
    """A small dict persisted to a JSON file (written atomically after each change)."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.data: dict = {}
        if self.path.exists():
            try:
                self.data = json.loads(self.path.read_text(encoding="utf-8"))
            except Exception:
                self.data = {}

    def get(self, key: str):
        return self.data.get(key)

    def set(self, key: str, value) -> None:
        self.data[key] = value
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(self.data), encoding="utf-8")
        tmp.replace(self.path)


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def get_query_embeddings(questions: list[dict], cache_path: Path = CACHE_DIR / "query_embeddings.json") -> dict[str, list[float]]:
    """Query embeddings keyed by question id. Each question is embedded once, ever.

    The cache is keyed by the question text, so editing a question re-embeds it.
    This keeps the experiments within the free-tier embedding quota.
    """
    cache = JsonCache(cache_path)
    missing = [q for q in questions if cache.get(_sha(q["question"])) is None]
    if missing:
        from data_loader import embed_texts  # lazy: needs the Gemini client

        print(f"[embeddings] embedding {len(missing)} new question(s); {len(questions) - len(missing)} cached")
        for i in range(0, len(missing), 20):
            batch = missing[i:i + 20]
            vecs = embed_texts([q["question"] for q in batch], task_type="RETRIEVAL_QUERY")
            for q, v in zip(batch, vecs):
                cache.set(_sha(q["question"]), [float(x) for x in v])
    return {q["id"]: cache.get(_sha(q["question"])) for q in questions}


# ---------------------------------------------------------------------------
# Fact matching
# ---------------------------------------------------------------------------

_DASHES = dict.fromkeys(map(ord, "‐‑‒–—―−"), "-")


def normalize_text(text: str) -> str:
    """Lower-case, unify dashes and spacing, drop thousands separators (1,800 -> 1800)."""
    t = unicodedata.normalize("NFKC", text or "").translate(_DASHES).lower()
    t = re.sub(r"(?<=\d),(?=\d{3}\b)", "", t)
    t = re.sub(r"\s+", " ", t)
    return t.strip()


def contains_fact(text: str, fact: str) -> bool:
    return bool(fact) and normalize_text(fact) in normalize_text(text)


def fact_pattern(fact: str) -> re.Pattern:
    """Regex that finds `fact` in raw text, tolerant of case, spacing and dash variants."""
    parts = [re.escape(p) for p in normalize_text(fact).split(" ")]
    dash = "[-‐‑‒–—―−]"
    parts = [p.replace("\\-", dash) for p in parts]
    return re.compile(r"\s+".join(parts), re.IGNORECASE)


# ---------------------------------------------------------------------------
# Qdrant helpers
# ---------------------------------------------------------------------------

def get_store():
    from vector_db import QdrantStorage

    return QdrantStorage(collection=COLLECTION)


def point_id_for(source_id: str, child_id: str) -> str:
    """Point ID used at ingestion (see run_ingest_pdf)."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source_id}:{child_id}"))


def point_to_candidate(point) -> dict:
    """Build the same candidate dict QdrantStorage.search returns, from a retrieved/scrolled point."""
    payload = getattr(point, "payload", None) or {}
    child_text = payload.get("child_text", "") or payload.get("text", "")
    source_id = payload.get("source_id", "") or payload.get("source", "")
    vector = getattr(point, "vector", None)
    if isinstance(vector, dict):  # named vectors
        vector = next(iter(vector.values()), None)
    return {
        "point_id": str(getattr(point, "id", "")),
        "dense_score": 0.0,
        "score": 0.0,
        "lexical_boost": 0.0,
        "parent_text": payload.get("parent_text", "") or child_text,
        "child_text": child_text,
        "source_id": source_id,
        "document_id": payload.get("document_id") or f"doc_{source_id}",
        "version": payload.get("version", 1),
        "child_id": payload.get("child_id", ""),
        "parent_index": payload.get("parent_index", 0),
        "child_index": payload.get("child_index", 0),
        "page_numbers": payload.get("page_numbers", [1]),
        "parent_id": payload.get("parent_id", ""),
        "vector": list(vector) if vector is not None else [],
    }


def scroll_points(store, source_id: str | None = None, with_vectors: bool = False, limit: int = 256):
    """Yield every point in the collection (optionally only one source_id)."""
    from qdrant_client.models import FieldCondition, Filter, MatchAny

    flt = None
    if source_id is not None:
        flt = Filter(should=[
            FieldCondition(key="source_id", match=MatchAny(any=[source_id])),
            FieldCondition(key="source", match=MatchAny(any=[source_id])),
        ])
    offset = None
    while True:
        points, offset = store.client.scroll(
            collection_name=store.collection,
            scroll_filter=flt,
            limit=limit,
            offset=offset,
            with_payload=True,
            with_vectors=with_vectors,
        )
        yield from points
        if offset is None:
            break


def list_sources(store) -> list[str]:
    seen = set()
    for p in scroll_points(store):
        payload = p.payload or {}
        src = payload.get("source_id") or payload.get("source")
        if src:
            seen.add(src)
    return sorted(seen)


# ---------------------------------------------------------------------------
# Retrieval: search once, then verify/select under different modes
# ---------------------------------------------------------------------------

def clear_integrity_caches() -> None:
    """Clear the cross-query manifest/tree LRU and the chain commitment cache."""
    from integrity import contract, verifier

    verifier._MANIFEST_TREE_LRU.clear()
    contract._COMMITMENT_CACHE.clear()


def search_candidates(store, question: str, query_vec: list[float]) -> tuple[list[dict], float]:
    """Raw candidate pool exactly as run_query_pdf_ai gets it. Returns (candidates, ms)."""
    t0 = time.perf_counter()
    raw = store.search(query_vec, SEARCH_TOP_K, query_string=question, return_raw_candidates=True)
    return raw, (time.perf_counter() - t0) * 1000


def verify_and_select(
    raw: list[dict],
    mode: str = "dual",
    *,
    fail_closed: bool = True,
    require_latest: bool = True,
    manifest_dir: Path | None = None,
    text_only_verifier=None,
) -> dict:
    """Apply one verification mode to a raw candidate pool, then adaptive-K selection.

    mode: "off" (no verification), "dual" (BlockRAG), "text_only" (baseline),
          "dual_after" (ablation: BlockRAG verification applied after selection).
    The raw list is not modified, so the same pool can be reused for every mode.
    """
    from integrity.verifier import verify_and_filter_candidates
    from vector_db import apply_adaptive_k_and_dedup

    pool = [dict(c) for c in raw]
    t0 = time.perf_counter()
    summary = None
    if mode == "off":
        verified = pool
    elif mode == "dual":
        verified, summary = verify_and_filter_candidates(
            pool, fail_closed=fail_closed, require_latest=require_latest, base_dir=manifest_dir or MANIFEST_DIR
        )
    elif mode == "dual_after":
        # Ablation: select first on the unverified pool, then verify only the selected
        # candidates and drop failures (no re-selection). Violates the ordering condition.
        pre = apply_adaptive_k_and_dedup([dict(c) for c in pool], raw_candidates_count=len(raw))
        sel = set(pre.get("selected_point_ids", []))
        chosen = [c for c in pool if c.get("point_id") in sel]
        survivors, summary = verify_and_filter_candidates(
            chosen, fail_closed=fail_closed, require_latest=require_latest, base_dir=manifest_dir or MANIFEST_DIR
        )
        t_verify = (time.perf_counter() - t0) * 1000
        t1 = time.perf_counter()
        # Keep every survivor: no gap cut, no minimum, same max K.
        found = apply_adaptive_k_and_dedup([dict(c) for c in survivors], min_k=1,
                                           abs_gap_threshold=float("inf"), raw_candidates_count=len(raw))
        t_select = (time.perf_counter() - t1) * 1000
        return {"mode": mode, "verified": survivors, "summary": summary, "found": found,
                "t_verify_ms": t_verify, "t_select_ms": t_select,
                "generation_skipped": generation_skipped(found), "verified_input": chosen}
    elif mode == "text_only":
        if text_only_verifier is None:
            raise ValueError("text_only mode needs a TextOnlyVerifier")
        verified, summary = text_only_verifier.filter(pool)
    else:
        raise ValueError(f"unknown mode {mode!r}")
    t_verify = (time.perf_counter() - t0) * 1000

    t1 = time.perf_counter()
    found = apply_adaptive_k_and_dedup([dict(c) for c in verified], raw_candidates_count=len(raw))
    t_select = (time.perf_counter() - t1) * 1000
    return {
        "mode": mode,
        "verified": verified,
        "summary": summary,
        "found": found,
        "t_verify_ms": t_verify,
        "t_select_ms": t_select,
        "generation_skipped": generation_skipped(found),
    }


def generation_skipped(found: dict) -> bool:
    """Mirrors run_query_pdf_ai: no LLM call when evidence is insufficient."""
    return found["confidence_label"] == "Insufficient" or found["confidence"] < 0.45 or not found["contexts"]


def status_counts(summary: dict | None) -> dict[str, int]:
    if not summary:
        return {}
    counts: dict[str, int] = {}
    for s in summary.get("integrity_statuses", []):
        key = getattr(s.status, "value", str(s.status))
        counts[key] = counts.get(key, 0) + 1
    return counts


# ---------------------------------------------------------------------------
# LLM answers (optional, cached)
# ---------------------------------------------------------------------------

def answer_question(found: dict, question: str, cache: JsonCache) -> str | None:
    """Answer with the app's own prompt and model. None when the app would skip generation."""
    if generation_skipped(found):
        return None
    import main

    prompt = main.build_answer_prompt(found["contexts"], question, found["confidence_label"])
    model = os.getenv("GEMINI_MODEL", "gemini-3.6-flash")
    key = _sha(model + "\n" + prompt)
    cached = cache.get(key)
    if cached is not None:
        return cached
    answer = _paced_generate(main, prompt)
    cache.set(key, answer)
    return answer


# Free tier allows 5 generate requests per minute; stay under it and wait out any 429.
_LLM_MIN_INTERVAL_S = float(os.getenv("LLM_MIN_INTERVAL_S", "13"))
_last_llm_call = [0.0]


def _paced_generate(main_mod, prompt: str) -> str:
    for attempt in range(8):
        wait = _LLM_MIN_INTERVAL_S - (time.monotonic() - _last_llm_call[0])
        if wait > 0:
            time.sleep(wait)
        _last_llm_call[0] = time.monotonic()
        try:
            return main_mod.generate_gemini_answer(prompt)
        except Exception as exc:  # google.genai ClientError, possibly wrapped by tenacity
            msg = str(exc)
            if "429" not in msg and "RESOURCE_EXHAUSTED" not in msg:
                raise
            if "PerDay" in msg or "per day" in msg.lower():
                raise RuntimeError("Gemini daily quota exhausted; rerun tomorrow (answers so far are cached).") from exc
            m = re.search(r"retry in ([0-9.]+)s", msg)
            delay = float(m.group(1)) + 2 if m else 60.0
            print(f"  [llm] rate limited, waiting {delay:.0f}s (attempt {attempt + 1}/8)", flush=True)
            time.sleep(delay)
    raise RuntimeError("Gemini still rate limited after 8 attempts; rerun later (answers so far are cached).")


# ---------------------------------------------------------------------------
# Results and statistics
# ---------------------------------------------------------------------------

def write_csv(path: Path, rows: list[dict], fieldnames: Iterable[str] | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = []
        for r in rows:
            for k in r:
                if k not in fieldnames:
                    fieldnames.append(k)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(fieldnames), extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def write_json(path: Path, data) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")


def bootstrap_mean_ci(values: list[float], n_boot: int = 10000, seed: int = SEED, alpha: float = 0.05) -> tuple[float, float, float]:
    """(mean, lower, upper) with a percentile bootstrap confidence interval."""
    if not values:
        return float("nan"), float("nan"), float("nan")
    rng = random.Random(seed)
    n = len(values)
    means = sorted(statistics.fmean(rng.choices(values, k=n)) for _ in range(n_boot))
    lo = means[int((alpha / 2) * n_boot)]
    hi = means[min(n_boot - 1, int((1 - alpha / 2) * n_boot))]
    return statistics.fmean(values), lo, hi


def rate(flags: list[bool]) -> float | None:
    return (sum(flags) / len(flags)) if flags else None


def fmt_rate(flags: list[bool]) -> str:
    if not flags:
        return "n/a"
    return f"{sum(flags)}/{len(flags)} ({100 * sum(flags) / len(flags):.0f}%)"


# ---------------------------------------------------------------------------
# Service checks
# ---------------------------------------------------------------------------

def check_services(need_chain: bool = True, collection: str = COLLECTION) -> None:
    """Fail early with a clear message if Qdrant, the collection or Ganache is unavailable.

    Call this BEFORE get_store(): building a QdrantStorage creates a missing
    collection, which would hide the fact that the corpus was never ingested.
    """
    from vector_db import get_qdrant_client

    try:
        exists = get_qdrant_client().collection_exists(collection)
    except Exception as e:
        sys.exit(f"[setup] Qdrant is not reachable: {e}\nStart it with: docker start qdrant")
    if not exists:
        sys.exit(f"[setup] Qdrant collection '{collection}' does not exist. "
                 "Run experiments/ingest_corpus.py --apply first.")
    if need_chain:
        from integrity.ganache import GanacheUnavailableError, get_web3

        try:
            get_web3()
        except GanacheUnavailableError as e:
            sys.exit(f"[setup] Ganache is not reachable: {e}\n"
                     "Start it with: ganache --deterministic --db ./ganache_data --host 127.0.0.1 --port 8545")
