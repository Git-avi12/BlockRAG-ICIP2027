import os
import re
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct, Filter, FieldCondition, MatchAny, PayloadSchemaType, HasIdCondition
from tenacity import retry, stop_after_attempt, wait_random_exponential
from data_loader import EMBED_DIM

_client_instance: QdrantClient | None = None
_verified_collections: set[str] = set()

def get_qdrant_client(url: str | None = None) -> QdrantClient:
    global _client_instance
    if _client_instance is None:
        target_url = url or os.getenv("QDRANT_URL", "http://localhost:6333")
        _client_instance = QdrantClient(url=target_url, timeout=30)
    return _client_instance

import logging

# Global Configurable Search & Retrieval Constants
CANDIDATE_K = 30
MIN_DENSE_SCORE = 0.45
MIN_K = 2
MAX_K = 10
ABS_GAP_THRESHOLD = 0.12
TERM_BOOST = 0.03
MAX_TERM_BOOST = 0.15
HIGH_CONFIDENCE_THRESHOLD = 0.75
MEDIUM_CONFIDENCE_THRESHOLD = 0.50

# Backward compatibility alias
MIN_SCORE_THRESHOLD = MIN_DENSE_SCORE

STOPWORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and", "any", "are", "aren't",
    "as", "at", "be", "because", "been", "before", "being", "below", "between", "both", "but", "by", "can",
    "cannot", "could", "couldn't", "did", "didn't", "do", "does", "doesn't", "doing", "don't", "down",
    "during", "each", "few", "for", "from", "further", "had", "hadn't", "has", "hasn't", "have", "haven't",
    "having", "he", "he'd", "he'll", "he's", "her", "here", "here's", "hers", "herself", "him", "himself",
    "his", "how", "how's", "i", "i'd", "i'll", "i'm", "i've", "if", "in", "into", "is", "isn't", "it",
    "it's", "its", "itself", "let's", "me", "more", "most", "mustn't", "my", "myself", "no", "nor", "not",
    "of", "off", "on", "once", "only", "or", "other", "ought", "our", "ours", "ourselves", "out", "over",
    "own", "same", "shan't", "she", "she'd", "she'll", "she's", "should", "shouldn't", "so", "some", "such",
    "than", "that", "that's", "the", "their", "theirs", "them", "themselves", "then", "there", "there's",
    "these", "they", "they'd", "they'll", "they're", "they've", "this", "those", "through", "to", "too",
    "under", "until", "up", "very", "was", "wasn't", "we", "we'd", "we'll", "we're", "we've", "were",
    "weren't", "what", "what's", "when", "when's", "where", "where's", "which", "while", "who", "who's",
    "whom", "why", "why's", "with", "won't", "would", "wouldn't", "you", "you'd", "you'll", "you're",
    "you've", "your", "yours", "yourself", "yourselves"
}

def extract_query_terms_and_phrases(query: str) -> list[str]:
    cleaned = re.sub(r'[^\w\s-]', '', query).strip()
    words = [w.lower() for w in cleaned.split() if w.strip()]
    non_stopwords = [w for w in words if w not in STOPWORDS and len(w) >= 2]
    
    # Extract multi-word phrases (bigrams/trigrams of consecutive non-stopwords)
    phrases = []
    for i in range(len(words) - 1):
        if words[i] not in STOPWORDS and words[i+1] not in STOPWORDS:
            phrases.append(f"{words[i]} {words[i+1]}")
    
    # Combine distinct phrases and non-stopword tokens
    terms = list(dict.fromkeys(phrases + non_stopwords))
    return terms

class QdrantStorage:
    def __init__(self, url: str | None = None, collection: str | None = None, dim: int = EMBED_DIM):
        self.client = get_qdrant_client(url)
        self.collection = collection or os.getenv("QDRANT_COLLECTION", "docs")
        if self.collection not in _verified_collections:
            try:
                if not self.client.collection_exists(self.collection):
                    self.client.create_collection(
                        collection_name=self.collection,
                        vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
                    )
                    self.client.create_payload_index(
                        collection_name=self.collection,
                        field_name="source",
                        field_schema=PayloadSchemaType.KEYWORD,
                    )
                _verified_collections.add(self.collection)
            except Exception:
                pass

    @retry(stop=stop_after_attempt(3), wait=wait_random_exponential(min=1, max=10), reraise=True)
    def upsert(self, ids, vectors, payloads):
        points = [PointStruct(id=ids[i], vector=vectors[i], payload=payloads[i]) for i in range(len(ids))]
        self.client.upsert(self.collection, points=points)

    @retry(stop=stop_after_attempt(3), wait=wait_random_exponential(min=1, max=10), reraise=True)
    def delete_by_document(self, source_id: str, document_id: str | None = None):
        """Delete existing points for a document using a filter on source_id / document_id."""
        conditions = [
            FieldCondition(key="source_id", match=MatchAny(any=[source_id])),
            FieldCondition(key="source", match=MatchAny(any=[source_id])),
        ]
        if document_id:
            conditions.append(FieldCondition(key="document_id", match=MatchAny(any=[document_id])))
        delete_filter = Filter(should=conditions)
        self.client.delete(collection_name=self.collection, points_selector=delete_filter)

    def delete_stale_points(self, source_id: str, keep_ids: list[str], document_id: str | None = None):
        """Delete this document's points whose IDs are NOT in keep_ids.

        Used after a new version has been fully embedded and upserted, so the
        document is never left with zero points if ingestion fails midway.
        """
        conditions = [
            FieldCondition(key="source_id", match=MatchAny(any=[source_id])),
            FieldCondition(key="source", match=MatchAny(any=[source_id])),
        ]
        if document_id:
            conditions.append(FieldCondition(key="document_id", match=MatchAny(any=[document_id])))
        stale_filter = Filter(
            should=conditions,
            must_not=[HasIdCondition(has_id=list(keep_ids))],
        )
        self.client.delete(collection_name=self.collection, points_selector=stale_filter)

    @retry(stop=stop_after_attempt(3), wait=wait_random_exponential(min=1, max=10), reraise=True)
    def search(
        self,
        query_vector,
        top_k: int = 5,
        sources: list[str] | None = None,
        min_score_threshold: float = MIN_DENSE_SCORE,
        min_k: int = MIN_K,
        max_k: int = MAX_K,
        abs_gap_threshold: float = ABS_GAP_THRESHOLD,
        candidate_k: int = CANDIDATE_K,
        term_boost: float = TERM_BOOST,
        max_term_boost: float = MAX_TERM_BOOST,
        query_string: str | None = None,
        return_raw_candidates: bool = False
    ):
        query_filter = None
        if sources:
            query_filter = Filter(
                should=[
                    FieldCondition(key="source_id", match=MatchAny(any=sources)),
                    FieldCondition(key="source", match=MatchAny(any=sources))
                ]
            )

        # Over-fetch candidate pool of CANDIDATE_K (30) points with vector embeddings
        response = self.client.query_points(
            collection_name=self.collection,
            query=query_vector,
            query_filter=query_filter,
            limit=candidate_k,
            with_vectors=True
        )

        query_terms = extract_query_terms_and_phrases(query_string) if query_string else []
        candidates = []
        candidates_with_boost = 0
        max_boost_applied = 0.0

        for r in response.points:
            dense_score = float(getattr(r, "score", 0.0))
            if dense_score < min_score_threshold:
                continue

            payload = getattr(r, "payload", None) or {}
            child_text = payload.get("child_text", "") or payload.get("text", "")
            parent_text = payload.get("parent_text", "") or child_text
            source_id = payload.get("source_id", "") or payload.get("source", "")
            page_numbers = payload.get("page_numbers", [1])
            parent_id = payload.get("parent_id", "")
            doc_id = payload.get("document_id") or f"doc_{source_id}"
            version = payload.get("version", 1)
            child_id = payload.get("child_id", "")
            vector_val = list(r.vector) if hasattr(r, "vector") and r.vector is not None else []

            # Evaluate child-only lexical matches
            matched_count = 0
            if child_text and query_terms:
                child_text_lower = child_text.lower()
                for term in query_terms:
                    if term in child_text_lower:
                        matched_count += 1

            lexical_boost = min(max_term_boost, term_boost * matched_count)
            boosted_score = dense_score + lexical_boost

            if lexical_boost > 0:
                candidates_with_boost += 1
                if lexical_boost > max_boost_applied:
                    max_boost_applied = lexical_boost

            if parent_text:
                candidates.append({
                    "point_id": str(getattr(r, "id", "")),
                    "dense_score": dense_score,
                    "score": boosted_score,
                    "lexical_boost": lexical_boost,
                    "parent_text": parent_text,
                    "child_text": child_text,
                    "source_id": source_id,
                    "document_id": doc_id,
                    "version": version,
                    "child_id": child_id,
                    "parent_index": payload.get("parent_index", 0),
                    "child_index": payload.get("child_index", 0),
                    "page_numbers": page_numbers,
                    "parent_id": parent_id,
                    "vector": vector_val
                })

        if return_raw_candidates:
            return candidates

        return apply_adaptive_k_and_dedup(
            candidates,
            min_k=min_k,
            max_k=max_k,
            abs_gap_threshold=abs_gap_threshold,
            query_terms_count=len(query_terms),
            candidates_with_boost=candidates_with_boost,
            max_boost_applied=max_boost_applied,
            raw_candidates_count=len(response.points)
        )

    @retry(stop=stop_after_attempt(3), wait=wait_random_exponential(min=1, max=10), reraise=True)
    def list_sources(self) -> list[str]:
        try:
            records, _ = self.client.scroll(
                collection_name=self.collection,
                limit=10000,
                with_payload=["source_id", "source"],
                with_vectors=False
            )
            sources = set()
            for r in records:
                payload = getattr(r, "payload", None) or {}
                src = payload.get("source_id") or payload.get("source")
                if src:
                    sources.add(src)
            return sorted(list(sources))
        except Exception:
            return []


def apply_adaptive_k_and_dedup(
    candidates: list[dict],
    min_k: int = MIN_K,
    max_k: int = MAX_K,
    abs_gap_threshold: float = ABS_GAP_THRESHOLD,
    query_terms_count: int = 0,
    candidates_with_boost: int = 0,
    max_boost_applied: float = 0.0,
    raw_candidates_count: int = 0
) -> dict:
    """Performs candidate ranking, score gap cutoff, text deduplication, and confidence scoring."""
    if not candidates:
        return {
            "contexts": [],
            "sources": [],
            "child_texts": [],
            "page_numbers": [],
            "scores": [],
            "confidence": 0.0,
            "confidence_label": "Insufficient",
            "selected_k": 0,
            "selected_keys": [],
            "selected_point_ids": [],
        }

    # Sort candidates descending by boosted score
    candidates.sort(key=lambda x: x["score"], reverse=True)
    scores = [c["score"] for c in candidates]

    # Conservative Gap Analysis: look for significant score drop (gap >= abs_gap_threshold) AFTER min_k
    cutoff_index = len(candidates)
    if len(candidates) > min_k:
        for i in range(min_k - 1, len(candidates) - 1):
            gap = scores[i] - scores[i + 1]
            if gap >= abs_gap_threshold:
                cutoff_index = i + 1
                break

    # Bound cutoff between min_k and max_k
    selected_k = max(min_k, min(cutoff_index, max_k, len(candidates)))
    kept_candidates = candidates[:selected_k]

    # Deduplicate parent texts while preserving rank order and sources
    seen_parents = set()
    selected_keys: list[tuple[str, str, int]] = []
    selected_point_ids: list[str | None] = []
    deduped_contexts = []
    deduped_child_texts = []
    deduped_page_numbers = []
    retrieved_sources = set()

    for c in kept_candidates:
        p_text = c["parent_text"]
        p_id = c["parent_id"] or p_text
        if p_id not in seen_parents:
            seen_parents.add(p_id)
            # (source_id, child_id, version) of each chunk whose parent text is sent to the LLM
            selected_keys.append((c.get("source_id", ""), c.get("child_id", ""), c.get("version", 1)))
            selected_point_ids.append(c.get("point_id"))
            deduped_contexts.append(p_text)
            deduped_child_texts.append(c["child_text"])
            deduped_page_numbers.append(c["page_numbers"])

        src_id = c["source_id"]
        p_nums = c["page_numbers"]
        if len(p_nums) > 1:
            p_str = f"Pages {p_nums[0]}–{p_nums[-1]}"
        elif len(p_nums) == 1:
            p_str = f"Page {p_nums[0]}"
        else:
            p_str = "Page 1"
        retrieved_sources.add(f"{src_id} ({p_str})" if src_id else f"Document ({p_str})")

    # Derive Retrieval Confidence Score
    kept_scores = [c["score"] for c in kept_candidates]
    top_score = kept_scores[0]
    mean_score = sum(kept_scores) / len(kept_scores)
    confidence = round((top_score * 0.6) + (mean_score * 0.4), 4)

    if confidence >= HIGH_CONFIDENCE_THRESHOLD:
        confidence_label = "High"
    elif confidence >= MEDIUM_CONFIDENCE_THRESHOLD:
        confidence_label = "Medium"
    elif confidence >= MIN_SCORE_THRESHOLD:
        confidence_label = "Low"
    else:
        confidence_label = "Insufficient"

    # Log score distribution, lexical effects, and selected K
    try:
        logger = logging.getLogger("uvicorn")
        logger.info(
            f"[RAG Adaptive Retrieval] Candidates: {raw_candidates_count}, Dense Filtered: {len(candidates)}, "
            f"Query Terms: {query_terms_count}, Boosted Candidates: {candidates_with_boost}, Max Boost: {max_boost_applied:.4f}, "
            f"Selected K: {selected_k}, Deduped Parents: {len(deduped_contexts)}, "
            f"Top Score: {top_score:.4f}, Mean Score: {mean_score:.4f}, Confidence: {confidence:.4f} ({confidence_label})"
        )
    except Exception:
        pass

    return {
        "contexts": deduped_contexts,
        "sources": list(retrieved_sources),
        "child_texts": deduped_child_texts,
        "page_numbers": deduped_page_numbers,
        "scores": kept_scores,
        "confidence": confidence,
        "confidence_label": confidence_label,
        "selected_k": selected_k,
        "selected_keys": selected_keys,
        "selected_point_ids": selected_point_ids,
    }
    

