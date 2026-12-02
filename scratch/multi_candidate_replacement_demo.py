from unittest.mock import patch
import os
import sys
sys.path.insert(0, os.path.abspath("."))
import pymupdf
from main import run_ingest_pdf, run_query_pdf_ai
from vector_db import QdrantStorage, apply_adaptive_k_and_dedup
from integrity.verifier import verify_and_filter_candidates
from qdrant_client.http import models as rest_models

def main():
    pdf_path = "scratch/multi_candidate_demo.pdf"
    os.makedirs("scratch", exist_ok=True)

    # Create document with 3 paragraphs so it chunks into 3 child chunks
    doc = pymupdf.open()
    for i in range(3):
        page = doc.new_page()
        text_block = (
            f"BlockRAG Paragraph {i+1} Core Technical Specifications: Blockchain-based Merkle tree storage guarantees cryptographic integrity for RAG systems. "
            f"Dual hashing binds dense float32 vector embeddings and text metadata onto smart contracts. "
            f"Fail-open and fail-closed policies gracefully isolate tampered context candidate points. "
            f"This is detailed text section {i+1} for verifying multi-candidate replacement logic in BlockRAG retrieval. "
            f"Detailed sentence continuation {i+1}. Additional explanatory notes for section {i+1}. "
            f"Cryptographic proof verification guarantees that tampered candidates are discarded before adaptive-k cutoff."
        ) * 6
        page.insert_text((50, 50), text_block)
    doc.save(pdf_path)
    doc.close()

    source_id = "multi_candidate_demo.pdf"
    print("==========================================================================")
    print("STEP 1: INGESTING MULTI-PARAGRAPH DOCUMENT")
    print("==========================================================================")
    upsert_res = run_ingest_pdf(pdf_path, source_id=source_id)
    print(f"Ingested {upsert_res.ingested} chunk(s).\n")

    store = QdrantStorage()
    points, _ = store.client.scroll(
        collection_name=store.collection,
        scroll_filter=rest_models.Filter(
            should=[rest_models.FieldCondition(key="source_id", match=rest_models.MatchValue(value=source_id))]
        ),
        limit=10,
        with_payload=True
    )
    print(f"Total Points in Qdrant for '{source_id}': {len(points)}")
    for p in points:
        payload = p.payload
        print(f"  - Point ID: {p.id} | Child ID: {payload.get('child_id')} | Text snippet: '{payload.get('child_text')[:60]}...'")

    print("\n==========================================================================")
    print("STEP 2: RETRIEVAL BEFORE TAMPERING (ALL CANDIDATES LEGITIMATE)")
    print("==========================================================================")
    with patch("main.generate_gemini_answer", return_value="Mocked LLM Synthesis"):
        res_before = run_query_pdf_ai("How does BlockRAG work?", source_filter=[source_id])
    print(f"Integrity Verified: {res_before.integrity_verified}")
    print(f"Excluded Tampered Count: {res_before.excluded_tampered_count}")
    print(f"Selected K: {res_before.selected_k}")
    print(f"Contexts Retained ({len(res_before.sources)} sources):")
    for src in res_before.sources:
        print(f"  - {src}")

    print("\n==========================================================================")
    print("STEP 3: TAMPERING WITH HIGHEST-RANKED CHUNK PAYLOAD IN QDRANT DIRECTLY")
    print("==========================================================================")
    # Pick top candidate point in Qdrant and poison its payload text
    top_point = points[0]
    top_payload = dict(top_point.payload)
    poisoned_child_id = top_payload.get("child_id")
    print(f"Targeting Top Point ID: {top_point.id} (Child ID: {poisoned_child_id})")
    print(f"Original Text: '{top_payload.get('child_text')}'")
    
    top_payload["child_text"] = "POISONED DATA INJECTED BY ATTACKER: BlockRAG security compromised."
    store.client.set_payload(
        collection_name=store.collection,
        payload=top_payload,
        points=[top_point.id]
    )
    print("Direct Qdrant payload mutation COMPLETE.\n")

    print("==========================================================================")
    print("STEP 4: RETRIEVAL AFTER TAMPERING (PRE-CUTOFF FILTERING & REPLACEMENT)")
    print("==========================================================================")
    with patch("main.generate_gemini_answer", return_value="Mocked LLM Synthesis"):
        res_after = run_query_pdf_ai("How does BlockRAG work?", source_filter=[source_id])

    print("VERIFICATION RESULTS:")
    print(f"  - Integrity Verified: {res_after.integrity_verified}")
    print(f"  - Excluded Tampered Count: {res_after.excluded_tampered_count}")
    print(f"  - Excluded Unverifiable Count: {res_after.excluded_unverifiable_count}")
    print(f"  - Final Selected K: {res_after.selected_k}")

    print("\nDETAILED CANDIDATE AUDIT LOG (ALL candidate points examined before cutoff):")
    for st in res_after.integrity_statuses:
        print(f"  - Child ID: {st.child_id} | Status: {st.status} | Is Valid: {st.is_valid} | Details: {st.details}")

    print("\nRETAINED CONTEXTS IN FINAL PROMPT (Tampered chunk excluded, lower-ranked legitimate candidates retained):")
    for i, ans_src in enumerate(res_after.sources, 1):
        print(f"  [{i}] Source: {ans_src}")

    exc_tampered = res_after.excluded_tampered_count
    exc_unverifiable = res_after.excluded_unverifiable_count
    integrity_verified = res_after.integrity_verified

    if exc_tampered > 0:
        badge = f"[ALERT] Security Alert: Excluded {exc_tampered} tampered chunk(s) (Text/Vector Hash Mismatch)"
    elif exc_unverifiable > 0:
        badge = f"[NOTICE] Integrity Notice: Excluded {exc_unverifiable} unverifiable chunk(s) (Ganache Unreachable)"
    elif integrity_verified:
        badge = "[VERIFIED] On-Chain Integrity: Verified on Ganache blockchain (0 tampered chunks)"
    else:
        badge = "[UNVERIFIED] On-Chain Integrity: Unverified"

    print(f"\nRENDERED STREAMLIT UI BADGE:\n  -> {badge}\n")

if __name__ == "__main__":
    main()
