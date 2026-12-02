import logging
import os
import uuid
from fastapi import FastAPI
import inngest
import inngest.fast_api
from dotenv import load_dotenv
from tenacity import retry, stop_after_attempt, wait_random_exponential

from data_loader import load_and_chunk_pdf, embed_texts
from vector_db import QdrantStorage, apply_adaptive_k_and_dedup
from custom_types import ChunkMetadata, RAGChunkANDSrc, RAGQueryResult, RAGSearchResult, RAGUpsertResult
from integrity import commit_and_persist, get_next_document_version, verify_and_filter_candidates
from integrity.config import INTEGRITY_STRICT_MODE

load_dotenv()

logging.getLogger("uvicorn").info(
    f"[BlockRAG Configuration] Active verification mode: "
    f"{'FAIL-CLOSED (Strict)' if INTEGRITY_STRICT_MODE else 'FAIL-OPEN (Permissive)'}"
)

inngest_client = inngest.Inngest(
    app_id="RAG_app",
    logger=logging.getLogger("uvicorn"),
    is_production=False,
    serializer=inngest.PydanticSerializer()
)

import time
from pathlib import Path

INGEST_BATCH_SIZE = 50

# Core Reusable Ingestion Logic
def run_ingest_pdf(
    pdf_path: str,
    source_id: str | None = None,
    collection: str | None = None,
    manifest_dir: str | Path | None = None
) -> RAGUpsertResult:
    effective_source_id = source_id or os.path.basename(pdf_path)
    document_id = f"doc_{effective_source_id}"
    effective_manifest_dir = manifest_dir or os.getenv("INTEGRITY_MANIFEST_DIR", "integrity_manifests")
    version = get_next_document_version(document_id, base_dir=effective_manifest_dir)
    start_time = time.time()
    
    chunks = load_and_chunk_pdf(pdf_path, source_id=effective_source_id, version=version)
    if not chunks:
        logging.getLogger("uvicorn").warning(f"[Ingestion] Document '{effective_source_id}' produced 0 chunks (empty or unreadable PDF). Ingestion aborted early.")
        return RAGUpsertResult(ingested=0)
    
    unique_pages = set()
    unique_parents = set()
    for c in chunks:
        unique_pages.update(c.page_numbers)
        unique_parents.add(c.parent_id)

    effective_collection = collection or os.getenv("QDRANT_COLLECTION", "docs")
    store = QdrantStorage(collection=effective_collection)

    total_chunks = len(chunks)
    embed_time_total = 0.0
    upsert_time_total = 0.0
    all_vectors: list[list[float]] = []

    # Phase 1: embed every chunk before touching Qdrant. If embedding fails
    # (e.g. a 429 rate limit), the exception propagates and the document's
    # existing points are left exactly as they were.
    for i in range(0, total_chunks, INGEST_BATCH_SIZE):
        batch = chunks[i:i + INGEST_BATCH_SIZE]
        child_texts = [c.child_text for c in batch]

        t0 = time.time()
        vecs = embed_texts(child_texts, task_type="RETRIEVAL_DOCUMENT")
        embed_time_total += (time.time() - t0)
        all_vectors.extend(vecs)

    # Phase 2: upsert the new version. Point IDs are deterministic per
    # (source_id, child_id), so this overwrites matching points in place.
    all_ids = [str(uuid.uuid5(uuid.NAMESPACE_URL, f"{effective_source_id}:{c.child_id}")) for c in chunks]
    for i in range(0, total_chunks, INGEST_BATCH_SIZE):
        batch = chunks[i:i + INGEST_BATCH_SIZE]
        ids = all_ids[i:i + INGEST_BATCH_SIZE]
        vecs = all_vectors[i:i + INGEST_BATCH_SIZE]
        payloads = [c.model_dump() for c in batch]

        t1 = time.time()
        store.upsert(ids, vecs, payloads)
        upsert_time_total += (time.time() - t1)

    # Phase 3: only now remove points from an older version that the new
    # version no longer contains (e.g. a shorter document).
    try:
        store.delete_stale_points(source_id=effective_source_id, keep_ids=all_ids, document_id=document_id)
    except Exception as del_err:
        logging.getLogger("uvicorn").warning(f"[Ingestion] Failed to delete stale points for '{document_id}': {del_err}")

    total_time = time.time() - start_time
    throughput = total_chunks / total_time if total_time > 0 else 0.0
    qdrant_batches = (total_chunks + INGEST_BATCH_SIZE - 1) // INGEST_BATCH_SIZE
    embed_batches = (total_chunks + 64 - 1) // 64

    logger = logging.getLogger("uvicorn")
    logger.info(
        f"[Ingestion Benchmark] Document: '{effective_source_id}', Version: {version}, Pages: {len(unique_pages)}, "
        f"Parents: {len(unique_parents)}, Children: {total_chunks}, "
        f"Embedding Batches: {embed_batches}, Qdrant Batches: {qdrant_batches}, "
        f"Embedding Time: {embed_time_total:.2f}s, Upsert Time: {upsert_time_total:.2f}s, "
        f"Total Time: {total_time:.2f}s, Throughput: {throughput:.1f} chunks/sec"
    )

    try:
        integrity_res = commit_and_persist(chunks, all_vectors, document_id, base_dir=effective_manifest_dir)
        logger.info(
            f"[Integrity Ingestion] Document: '{document_id}', Version: {integrity_res.version}, "
            f"Merkle Root: '{integrity_res.merkle_root}', Committed: {integrity_res.committed}, "
            f"TxHash: {integrity_res.tx_hash}, Manifest: '{integrity_res.manifest_path}'"
        )
    except Exception as exc:
        logger.warning(f"[Integrity Ingestion] Ingestion integrity handling encountered fallback: {exc}")

    return RAGUpsertResult(ingested=total_chunks)

def build_answer_prompt(contexts: list[str], question: str, confidence_label: str) -> str:
    """Prompt sent to the LLM. Shared by the app and the experiments so both use identical wording."""
    context_block = "\n\n".join(f"- {c}" for c in contexts)
    caution_prefix = ""
    if confidence_label == "Low":
        caution_prefix = "Note: The retrieved document context has low similarity confidence. Answer strictly based only on the provided context, and explicitly state any limitations.\n\n"
    return (
        f"{caution_prefix}"
        "Answer the question strictly based only on the provided context.\n\n"
        f"Context:\n{context_block}\n\n"
        f"Question: {question}\n"
    )


# Core Reusable Query Logic
@retry(stop=stop_after_attempt(3), wait=wait_random_exponential(min=1, max=10), reraise=True)
def generate_gemini_answer(prompt: str) -> str:
    from google import genai
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY is missing. Please set GEMINI_API_KEY in your environment or .env file.")
    client = genai.Client(api_key=api_key)
    model_name = os.getenv("GEMINI_MODEL", "gemini-3.6-flash")
    res = client.models.generate_content(
        model=model_name,
        contents=prompt,
    )
    return res.text

def run_query_pdf_ai(
    question: str,
    top_k: int = 5,
    source_filter: list[str] | None = None,
    collection: str | None = None,
    manifest_dir: str | Path | None = None
) -> RAGQueryResult:
    query_vec = embed_texts([question], task_type="RETRIEVAL_QUERY")[0]
    effective_collection = collection or os.getenv("QDRANT_COLLECTION", "docs")
    effective_manifest_dir = manifest_dir or os.getenv("INTEGRITY_MANIFEST_DIR", "integrity_manifests")
    store = QdrantStorage(collection=effective_collection)
    
    # Step 1: Over-fetch raw candidate pool (top 30 points) with vectors
    raw_candidates = store.search(query_vec, top_k, sources=source_filter, query_string=question, return_raw_candidates=True)
    
    # Step 2: Perform blockchain integrity verification on the full candidate pool
    verified_candidates, integrity_summary = verify_and_filter_candidates(
        raw_candidates,
        fail_closed=INTEGRITY_STRICT_MODE,
        base_dir=effective_manifest_dir
    )
    
    # Step 3: Perform ranking, score gap cutoff, and deduplication on verified candidates
    found = apply_adaptive_k_and_dedup(verified_candidates, raw_candidates_count=len(raw_candidates))
    
    contexts = found["contexts"]
    sources = found["sources"]
    scores = found["scores"]
    confidence = found["confidence"]
    confidence_label = found["confidence_label"]
    selected_k = found["selected_k"]

    integrity_verified = integrity_summary["integrity_verified"]
    excluded_tampered_count = integrity_summary["excluded_tampered_count"]
    excluded_unverifiable_count = integrity_summary["excluded_unverifiable_count"]
    integrity_statuses = integrity_summary["integrity_statuses"]

    is_unverified = any(c.get("is_unverified", False) for c in verified_candidates)
    integrity_badge = "UNVERIFIED_INFRASTRUCTURE_FAILURE" if is_unverified else None

    if confidence_label == "Insufficient" or confidence < 0.45 or not contexts:
        return RAGQueryResult(
            answer=f"I couldn't find sufficiently relevant information in the uploaded documents to answer this question reliably (Retrieval Confidence Score: Insufficient, {confidence * 100:.1f}%).",
            sources=sources,
            num_contexts=0,
            scores=scores,
            confidence=confidence,
            confidence_label=confidence_label,
            selected_k=selected_k,
            integrity_verified=integrity_verified,
            is_unverified=is_unverified,
            integrity_badge=integrity_badge,
            excluded_tampered_count=excluded_tampered_count,
            excluded_unverifiable_count=excluded_unverifiable_count,
            integrity_statuses=integrity_statuses
        )

    user_content = build_answer_prompt(contexts, question, confidence_label)

    answer = generate_gemini_answer(user_content)
    return RAGQueryResult(
        answer=answer,
        sources=sources,
        num_contexts=len(contexts),
        scores=scores,
        confidence=confidence,
        confidence_label=confidence_label,
        selected_k=selected_k,
        integrity_verified=integrity_verified,
        is_unverified=is_unverified,
        integrity_badge=integrity_badge,
        excluded_tampered_count=excluded_tampered_count,
        excluded_unverifiable_count=excluded_unverifiable_count,
        integrity_statuses=integrity_statuses
    )


@inngest_client.create_function(
    fn_id="RAG_ingest PDF",
    trigger=inngest.TriggerEvent(event="rag/ingest_pdf")
)
async def rag_ingest_pdf(ctx: inngest.Context):
    def _load(ctx: inngest.Context) -> RAGChunkANDSrc:
        pdf_path = ctx.event.data["pdf_path"]
        source_id = ctx.event.data.get("source_id") or os.path.basename(pdf_path)
        document_id = f"doc_{source_id}"
        version = get_next_document_version(document_id, base_dir="integrity_manifests")
        chunks = load_and_chunk_pdf(pdf_path, source_id=source_id, version=version)
        return RAGChunkANDSrc(chunks=chunks, source_id=source_id)

    def _upsert_batch(batch_chunks: list[ChunkMetadata], source_id: str) -> list[list[float]]:
        if not batch_chunks:
            return []
        child_texts = [c.child_text for c in batch_chunks]
        vecs = embed_texts(child_texts, task_type="RETRIEVAL_DOCUMENT")
        ids = [str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source_id}:{c.child_id}")) for c in batch_chunks]
        payloads = [c.model_dump() for c in batch_chunks]
        QdrantStorage().upsert(ids, vecs, payloads)
        return vecs

    chunks_and_src = await ctx.step.run("load-and-chunk", lambda: _load(ctx), output_type=RAGChunkANDSrc)
    all_chunks = chunks_and_src.chunks
    source_id = chunks_and_src.source_id or (all_chunks[0].source_id if all_chunks else "doc")
    document_id = f"doc_{source_id}"
    
    if not all_chunks:
        logging.getLogger("uvicorn").warning(f"[Ingestion (Inngest)] Document '{source_id}' produced 0 chunks. Ingestion aborted early.")
        return RAGUpsertResult(ingested=0).model_dump()
    
    # Stale points are removed only after every batch has been upserted (see
    # "delete-stale-points" below), so a failed run never leaves the document
    # with zero points.
    def _delete_stale_points(src: str, doc_id: str, chunk_list: list[ChunkMetadata]):
        keep_ids = [str(uuid.uuid5(uuid.NAMESPACE_URL, f"{src}:{c.child_id}")) for c in chunk_list]
        store = QdrantStorage()
        try:
            store.delete_stale_points(source_id=src, keep_ids=keep_ids, document_id=doc_id)
        except Exception as e:
            logging.getLogger("uvicorn").warning(f"[Ingestion (Inngest)] Deleting stale points failed: {e}")
        return True

    total_ingested = 0
    num_batches = (len(all_chunks) + INGEST_BATCH_SIZE - 1) // INGEST_BATCH_SIZE
    all_vectors: list[list[float]] = []
    
    for b_idx in range(num_batches):
        b_chunks = all_chunks[b_idx * INGEST_BATCH_SIZE : (b_idx + 1) * INGEST_BATCH_SIZE]
        batch_vecs = await ctx.step.run(
            f"embed-and-upsert-batch-{b_idx + 1}",
            lambda: _upsert_batch(b_chunks, source_id),
            output_type=list
        )
        all_vectors.extend(batch_vecs)
        total_ingested += len(b_chunks)

    await ctx.step.run(
        "delete-stale-points",
        lambda: _delete_stale_points(source_id, document_id, all_chunks),
        output_type=bool,
    )

    if all_chunks and all_vectors:
        try:
            document_id = f"doc_{source_id}"
            integrity_res = commit_and_persist(all_chunks, all_vectors, document_id)
            logging.getLogger("uvicorn").info(
                f"[Integrity Ingestion (Inngest)] Document: '{document_id}', Version: {integrity_res.version}, "
                f"Merkle Root: '{integrity_res.merkle_root}', Committed: {integrity_res.committed}"
            )
        except Exception as exc:
            logging.getLogger("uvicorn").warning(f"[Integrity Ingestion (Inngest)] Fallback: {exc}")

    return RAGUpsertResult(ingested=total_ingested).model_dump()


@inngest_client.create_function(
    fn_id="RAG: Query PDF",
    trigger=inngest.TriggerEvent(event="rag/query_pdf_ai")
)
async def rag_query_pdf_ai(ctx: inngest.Context):
    def _search(question: str, top_k: int = 5, sources: list[str] | None = None):
        query_vec = embed_texts([question], task_type="RETRIEVAL_QUERY")[0]
        store = QdrantStorage()
        raw_candidates = store.search(query_vec, top_k, sources=sources, query_string=question, return_raw_candidates=True)
        return raw_candidates

    question = ctx.event.data["question"]
    top_k = int(ctx.event.data.get("top_k", 5))
    source_filter = ctx.event.data.get("source_filter")

    raw_candidates = await ctx.step.run("raw-search", lambda: _search(question, top_k, source_filter), output_type=list)
    
    def _verify_integrity(candidates: list):
        verified_candidates, summary = verify_and_filter_candidates(
            candidates,
            fail_closed=INTEGRITY_STRICT_MODE
        )
        return {"verified_candidates": verified_candidates, "summary": summary}

    verification_result = await ctx.step.run("verify-integrity", lambda: _verify_integrity(raw_candidates), output_type=dict)
    verified_candidates = verification_result["verified_candidates"]
    integrity_summary = verification_result["summary"]

    def _adaptive_cutoff(candidates: list):
        found = apply_adaptive_k_and_dedup(candidates, raw_candidates_count=len(raw_candidates))
        is_unverified = any(c.get("is_unverified", False) for c in candidates)
        integrity_badge = "UNVERIFIED_INFRASTRUCTURE_FAILURE" if is_unverified else None
        return RAGSearchResult(
            contexts=found["contexts"],
            sources=found["sources"],
            child_texts=found["child_texts"],
            page_numbers=found["page_numbers"],
            scores=found["scores"],
            confidence=found["confidence"],
            confidence_label=found["confidence_label"],
            selected_k=found["selected_k"],
            integrity_verified=integrity_summary["integrity_verified"],
            is_unverified=is_unverified,
            integrity_badge=integrity_badge,
            excluded_tampered_count=integrity_summary["excluded_tampered_count"],
            excluded_unverifiable_count=integrity_summary["excluded_unverifiable_count"],
            integrity_statuses=integrity_summary["integrity_statuses"]
        )

    found = await ctx.step.run("adaptive-cutoff", lambda: _adaptive_cutoff(verified_candidates), output_type=RAGSearchResult)

    if found.confidence_label == "Insufficient" or found.confidence < 0.45 or not found.contexts:
        return RAGQueryResult(
            answer=f"I couldn't find sufficiently relevant information in the uploaded documents to answer this question reliably (Retrieval Confidence Score: Insufficient, {found.confidence * 100:.1f}%).",
            sources=found.sources,
            num_contexts=0,
            scores=found.scores,
            confidence=found.confidence,
            confidence_label=found.confidence_label,
            selected_k=found.selected_k,
            integrity_verified=found.integrity_verified,
            is_unverified=found.is_unverified,
            integrity_badge=found.integrity_badge,
            excluded_tampered_count=found.excluded_tampered_count,
            excluded_unverifiable_count=found.excluded_unverifiable_count,
            integrity_statuses=found.integrity_statuses
        ).model_dump()

    user_content = build_answer_prompt(found.contexts, question, found.confidence_label)

    answer = await ctx.step.run("generate-answer", lambda: generate_gemini_answer(user_content), output_type=str)

    return RAGQueryResult(
        answer=answer,
        sources=found.sources,
        num_contexts=len(found.contexts),
        scores=found.scores,
        confidence=found.confidence,
        confidence_label=found.confidence_label,
        selected_k=found.selected_k,
        integrity_verified=found.integrity_verified,
        is_unverified=found.is_unverified,
        integrity_badge=found.integrity_badge,
        excluded_tampered_count=found.excluded_tampered_count,
        excluded_unverifiable_count=found.excluded_unverifiable_count,
        integrity_statuses=found.integrity_statuses
    ).model_dump()


app = FastAPI()

inngest.fast_api.serve(app, inngest_client, [rag_ingest_pdf, rag_query_pdf_ai])