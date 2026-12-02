import os
import sys
sys.path.insert(0, os.path.abspath("."))
import pymupdf
from main import run_ingest_pdf, run_query_pdf_ai
from vector_db import QdrantStorage
from qdrant_client.http import models as rest_models

def main():
    pdf_path = "scratch/security_demo.pdf"
    os.makedirs("scratch", exist_ok=True)

    # 1. Create test PDF
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((50, 100), "BlockRAG Security Verification System test document. The blockchain guarantees cryptographic integrity for RAG context retrieval.")
    doc.save(pdf_path)
    doc.close()

    source_id = "security_demo.pdf"
    print("\n--- STEP 1: INGESTING DOCUMENT ---")
    upsert_res = run_ingest_pdf(pdf_path, source_id=source_id)
    print(f"Ingested {upsert_res.ingested} chunk(s).")

    # 2. Query BEFORE tampering
    print("\n--- STEP 2: QUERY BEFORE TAMPERING ---")
    res_before = run_query_pdf_ai("What is BlockRAG?", source_filter=[source_id])
    print(f"Integrity Verified: {res_before.integrity_verified}")
    print(f"Excluded Tampered Count: {res_before.excluded_tampered_count}")
    print(f"Excluded Unverifiable Count: {res_before.excluded_unverifiable_count}")
    print(f"Number of Contexts: {res_before.num_contexts}")

    # 3. Tamper with point payload in Qdrant directly
    print("\n--- STEP 3: TAMPERING WITH QDRANT PAYLOAD DIRECTLY ---")
    store = QdrantStorage()
    points, _ = store.client.scroll(
        collection_name=store.collection,
        scroll_filter=rest_models.Filter(
            should=[rest_models.FieldCondition(key="source_id", match=rest_models.MatchValue(value=source_id))]
        ),
        limit=5,
        with_payload=True
    )

    if not points:
        print("ERROR: No points found in Qdrant for source_id!")
        return

    target_point = points[0]
    point_id = target_point.id
    old_payload = dict(target_point.payload)
    print(f"Target Point ID: {point_id}")
    print(f"Original child_id: {old_payload.get('child_id')}")
    print(f"Original child_text: '{old_payload.get('child_text')}'")

    # Poison payload text directly in vector database
    old_payload["child_text"] = "POISONED ATTACKER INJECTED DATA: BlockRAG security has been breached."
    store.client.set_payload(
        collection_name=store.collection,
        payload=old_payload,
        points=[point_id]
    )
    print("Direct Qdrant payload mutation COMPLETE.")

    # 4. Query AFTER tampering
    print("\n--- STEP 4: QUERY AFTER TAMPERING ---")
    res_after = run_query_pdf_ai("What is BlockRAG?", source_filter=[source_id])

    print("\n=== VERIFICATION AUDIT TRAIL OUTPUT ===")
    print(f"Integrity Verified: {res_after.integrity_verified}")
    print(f"Excluded Tampered Count: {res_after.excluded_tampered_count}")
    print(f"Excluded Unverifiable Count: {res_after.excluded_unverifiable_count}")
    print(f"Number of Contexts Retained: {res_after.num_contexts}")

    print("\nPer-Chunk Status Audit Log:")
    for status_item in res_after.integrity_statuses:
        print(f"  - Child ID: {status_item.child_id} | Status: {status_item.status} | Is Valid: {status_item.is_valid} | Details: {status_item.details}")

    # Simulated Streamlit Badge Logic
    exc_tampered = res_after.excluded_tampered_count
    exc_unverifiable = res_after.excluded_unverifiable_count
    integrity_verified = res_after.integrity_verified

    if exc_tampered > 0:
        rendered_badge = f"[ALERT] Security Alert: Excluded {exc_tampered} tampered chunk(s) (Text/Vector Hash Mismatch)"
    elif exc_unverifiable > 0:
        rendered_badge = f"[NOTICE] Integrity Notice: Excluded {exc_unverifiable} unverifiable chunk(s) (Ganache Unreachable)"
    elif integrity_verified:
        rendered_badge = "[VERIFIED] On-Chain Integrity: Verified on Ganache blockchain (0 tampered chunks)"
    else:
        rendered_badge = "[UNVERIFIED] On-Chain Integrity: Unverified"

    print(f"\nRendered Streamlit UI Badge:\n  -> {rendered_badge}\n")

if __name__ == "__main__":
    main()
