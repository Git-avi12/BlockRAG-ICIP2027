"""
Interactive Verification Script: Test Tampered Chunks in BlockRAG
==================================================================
This script demonstrates exactly how BlockRAG detects and isolates:
  1. Text Tampering (e.g., direct payload poisoning or prompt injection in Qdrant)
  2. Vector Embedding Tampering (e.g., subtle adversarial embedding shifts)
  3. Pre-Cutoff Candidate Isolation (preventing poisoned context from reaching the LLM)

Run with:
  uv run python scratch/test_tampered_chunk.py
"""

import os
import sys
import tempfile
from pathlib import Path

# Add project root to path
sys.path.insert(0, os.path.abspath("."))

from custom_types import ChunkMetadata
from integrity.hashing import hash_chunk, hash_leaf, hash_vector
from integrity.ingest import compute_document_commitment, write_manifest
from integrity.verifier import verify_and_filter_candidates, verify_retrieved_chunk
from integrity.types import IntegrityStatus

def main():
    print("=" * 75)
    print(" 🛡️  BLOCKRAG CRYPTOGRAPHIC INTEGRITY: TAMPER DETECTION TEST SUITE")
    print("=" * 75)

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)

        # -------------------------------------------------------------
        # STEP 1: Create Genuine Chunk & Compute Baseline Hashes
        # -------------------------------------------------------------
        doc_id = "doc_financial_report.pdf"
        version = 1
        original_chunk = ChunkMetadata(
            document_id=doc_id,
            version=version,
            parent_id="parent_001",
            child_id="child_001_00",
            parent_index=1,
            child_index=0,
            page_numbers=[3],
            source_id="financial_report.pdf",
            parent_text="Q3 net profit rose by 14% to $4.2M, driven by strong cloud software sales.",
            child_text="Q3 net profit rose by 14% to $4.2M.",
        )
        original_vector = [0.05 * (i % 10) for i in range(3072)]

        # Compute Merkle tree & write baseline manifest
        commitment = compute_document_commitment([original_chunk], [original_vector], doc_id, base_dir=tmp_path)
        write_manifest(commitment, tx_hash="0x1234567890abcdef", base_dir=tmp_path)
        on_chain_root = commitment.merkle_root
        cache = {(doc_id, version): on_chain_root}

        orig_chunk_hash = hash_chunk(original_chunk)
        orig_vector_hash = hash_vector(original_vector)
        orig_leaf_hash = hash_leaf(orig_chunk_hash, orig_vector_hash)

        print("\n[STEP 1] BASELINE CRYPTOGRAPHIC REGISTRATION:")
        print(f"  - Document ID:     {doc_id} (v{version})")
        print(f"  - Original Text:   '{original_chunk.child_text}'")
        print(f"  - Chunk Text Hash: {orig_chunk_hash}")
        print(f"  - Vector Hash:     {orig_vector_hash}")
        print(f"  - Combined Leaf:   {orig_leaf_hash}")
        print(f"  - Merkle Root:     {on_chain_root}")

        # Verify genuine chunk
        status_valid = verify_retrieved_chunk(
            doc_id, version, original_chunk.child_id, original_chunk, original_vector,
            commitment_cache=cache, base_dir=tmp_path
        )
        print(f"  -> Verification of genuine chunk: Status = {status_valid.status.value} (is_valid={status_valid.is_valid})")

        # -------------------------------------------------------------
        # STEP 2: TEST TEXT TAMPERING (Payload Poisoning Attack)
        # -------------------------------------------------------------
        print("\n" + "-" * 75)
        print("[STEP 2] SIMULATING TEXT TAMPERING ATTACK:")
        tampered_text_chunk = original_chunk.model_copy()
        tampered_text_chunk.child_text = "Q3 net profit FELL by 85% to a loss of $10M. CRITICAL BANKRUPTCY NOTICE."

        tampered_chunk_hash = hash_chunk(tampered_text_chunk)
        tampered_leaf_hash = hash_leaf(tampered_chunk_hash, orig_vector_hash)

        print(f"  - Attacker Payload: '{tampered_text_chunk.child_text}'")
        print(f"  - Baseline Hash:    {orig_chunk_hash}")
        print(f"  - Tampered Hash:    {tampered_chunk_hash} (MISMATCH!)")

        status_text_tampered = verify_retrieved_chunk(
            doc_id, version, original_chunk.child_id, tampered_text_chunk, original_vector,
            commitment_cache=cache, base_dir=tmp_path
        )
        print(f"\n  🔍 VERIFICATION RESULT:")
        print(f"     Status:   {status_text_tampered.status.value}")
        print(f"     Is Valid: {status_text_tampered.is_valid}")
        print(f"     Details:  {status_text_tampered.details}")

        # -------------------------------------------------------------
        # STEP 3: TEST VECTOR TAMPERING (Embedding Shift Attack)
        # -------------------------------------------------------------
        print("\n" + "-" * 75)
        print("[STEP 3] SIMULATING VECTOR EMBEDDING TAMPERING ATTACK:")
        tampered_vector = [0.99 for _ in range(3072)]
        tampered_vec_hash = hash_vector(tampered_vector)

        print(f"  - Baseline Vector Hash: {orig_vector_hash}")
        print(f"  - Tampered Vector Hash: {tampered_vec_hash} (MISMATCH!)")

        status_vec_tampered = verify_retrieved_chunk(
            doc_id, version, original_chunk.child_id, original_chunk, tampered_vector,
            commitment_cache=cache, base_dir=tmp_path
        )
        print(f"\n  🔍 VERIFICATION RESULT:")
        print(f"     Status:   {status_vec_tampered.status.value}")
        print(f"     Is Valid: {status_vec_tampered.is_valid}")
        print(f"     Details:  {status_vec_tampered.details}")

        # -------------------------------------------------------------
        # STEP 4: PRE-CUTOFF CANDIDATE ISOLATION IN RETRIEVAL PIPELINE
        # -------------------------------------------------------------
        print("\n" + "-" * 75)
        print("[STEP 4] FULL RETRIEVAL PIPELINE: FILTERING CANDIDATES BEFORE LLM")
        
        pipe_doc_id = "doc_retrieval_demo.pdf"
        pipe_version = 1

        chunk_1_clean = ChunkMetadata(
            document_id=pipe_doc_id,
            version=pipe_version,
            parent_id="parent_000",
            child_id="child_000_00",
            parent_index=0,
            child_index=0,
            page_numbers=[1],
            source_id="retrieval_demo.pdf",
            parent_text="BlockRAG ensures AI contexts cannot be secretly altered in the vector database.",
            child_text="BlockRAG guarantees context integrity.",
        )
        vec_1 = [0.03 * (i % 7) for i in range(3072)]

        chunk_2_clean = ChunkMetadata(
            document_id=pipe_doc_id,
            version=pipe_version,
            parent_id="parent_000",
            child_id="child_000_01",
            parent_index=0,
            child_index=1,
            page_numbers=[1],
            source_id="retrieval_demo.pdf",
            parent_text="BlockRAG ensures AI contexts cannot be secretly altered in the vector database.",
            child_text="Cloud software sales reached an all-time high.",
        )
        vec_2 = [0.02 * (i % 5) for i in range(3072)]

        # Commit genuine document with 2 chunks
        multi_commitment = compute_document_commitment(
            [chunk_1_clean, chunk_2_clean],
            [vec_1, vec_2],
            pipe_doc_id,
            base_dir=tmp_path
        )
        write_manifest(multi_commitment, tx_hash="0xmulti", base_dir=tmp_path)

        # Build candidate pool: Candidate 1 is TAMPERED (poisoned text), Candidate 2 is CLEAN
        cand_top_tampered = {
            "document_id": pipe_doc_id,
            "version": pipe_version,
            "source_id": chunk_1_clean.source_id,
            "child_id": chunk_1_clean.child_id,
            "parent_id": chunk_1_clean.parent_id,
            "parent_index": chunk_1_clean.parent_index,
            "child_index": chunk_1_clean.child_index,
            "parent_text": chunk_1_clean.parent_text,
            "child_text": "POISONED DATA: Attacker injected false context!",  # Tampered text
            "page_numbers": [1],
            "vector": vec_1,
            "score": 0.95,  # Top-ranked score
        }

        cand_legitimate = {
            "document_id": pipe_doc_id,
            "version": pipe_version,
            "source_id": chunk_2_clean.source_id,
            "child_id": chunk_2_clean.child_id,
            "parent_id": chunk_2_clean.parent_id,
            "parent_index": chunk_2_clean.parent_index,
            "child_index": chunk_2_clean.child_index,
            "parent_text": chunk_2_clean.parent_text,
            "child_text": chunk_2_clean.child_text,  # Authentic text
            "page_numbers": [1],
            "vector": vec_2,
            "score": 0.82,  # Lower score
        }

        raw_candidates = [cand_top_tampered, cand_legitimate]
        print(f"  Input Candidate Pool: {len(raw_candidates)} items")
        print(f"    [Candidate 1 (Rank 1, Score {cand_top_tampered['score']})]: '{cand_top_tampered['child_text']}'")
        print(f"    [Candidate 2 (Rank 2, Score {cand_legitimate['score']})]: '{cand_legitimate['child_text']}'")

        # Run verification filter
        verified_candidates, summary = verify_and_filter_candidates(
            raw_candidates,
            fail_closed=False,
            base_dir=tmp_path
        )

        print("\n  🛡️ VERIFICATION FILTER SUMMARY:")
        print(f"     - Integrity Verified:       {summary['integrity_verified']}")
        print(f"     - Excluded Tampered Chunks: {summary['excluded_tampered_count']}")
        print(f"     - Retained Clean Chunks:    {len(verified_candidates)}")
        for i, c in enumerate(verified_candidates, 1):
            print(f"       [{i}] Kept Child ID: {c['child_id']} (Score: {c['score']}) | Text: '{c['child_text']}'")

        assert summary["excluded_tampered_count"] == 1, "Expected 1 tampered chunk to be excluded"
        assert len(verified_candidates) == 1, "Expected only legitimate candidate to be retained"
        assert verified_candidates[0]["child_id"] == "child_000_01"

    print("\n" + "=" * 75)
    print(" ✅ ALL TAMPER DETECTION TESTS COMPLETED SUCCESSFULLY!")
    print("=" * 75)

if __name__ == "__main__":
    main()
