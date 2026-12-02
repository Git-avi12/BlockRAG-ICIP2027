import hashlib
import json
from pathlib import Path
import random
import numpy as np
import pytest

from custom_types import ChunkMetadata
from integrity.contract import get_commitment
from integrity.ganache import GanacheUnavailableError, get_web3
from integrity.hashing import hash_chunk, hash_leaf, hash_vector
from integrity.ingest import (
    commit_and_persist,
    compute_document_commitment,
    write_manifest,
)
from integrity.types import DocumentCommitment, IntegrityIngestResult


@pytest.fixture
def tmp_manifest_dir(tmp_path):
    d = tmp_path / "test_manifests"
    d.mkdir(parents=True, exist_ok=True)
    return d


@pytest.fixture
def sample_chunks_and_vectors():
    chunks = [
        ChunkMetadata(
            document_id="doc_ingest_test.pdf",
            parent_id=f"parent_{i // 2}",
            child_id=f"child_00{i}",
            parent_index=i // 2,
            child_index=i,
            page_numbers=[i + 1],
            source_id="doc_ingest_test.pdf",
            parent_text=f"Parent text content block {i // 2}",
            child_text=f"Child chunk text snippet {i}",
        )
        for i in range(5)
    ]
    np.random.seed(123)
    vectors = [np.random.uniform(-1.0, 1.0, 768).astype(np.float32).tolist() for _ in range(5)]
    return chunks, vectors


def test_1_deterministic_leaf_ordering(sample_chunks_and_vectors, tmp_manifest_dir):
    """Test 1: Deterministic leaf ordering.

    Given a fixed list of chunks + vectors, calling compute_document_commitment twice
    produces identical merkle_root and ordered leaf hashes.
    """
    chunks, vectors = sample_chunks_and_vectors
    doc_id = "doc_test_1"

    c1 = compute_document_commitment(chunks, vectors, doc_id, base_dir=tmp_manifest_dir)
    c2 = compute_document_commitment(chunks, vectors, doc_id, base_dir=tmp_manifest_dir)

    assert c1.merkle_root == c2.merkle_root
    assert len(c1.leaves) == len(c2.leaves) == 5
    for l1, l2 in zip(c1.leaves, c2.leaves):
        assert l1.child_id == l2.child_id
        assert l1.leaf_index == l2.leaf_index
        assert l1.leaf_hash == l2.leaf_hash


def test_2_versioning_increments(sample_chunks_and_vectors, tmp_manifest_dir):
    """Test 2: Versioning increments.

    Ingest the same document_id twice -> second call produces version 2, and both
    manifest files exist with correct version numbers.
    """
    import uuid
    chunks, vectors = sample_chunks_and_vectors
    doc_id = f"doc_test_versioning_{uuid.uuid4().hex[:8]}"

    res1 = commit_and_persist(chunks, vectors, doc_id, base_dir=tmp_manifest_dir)
    assert res1.version == 1
    assert Path(res1.manifest_path).exists()

    res2 = commit_and_persist(chunks, vectors, doc_id, base_dir=tmp_manifest_dir)
    assert res2.version == 2
    assert Path(res2.manifest_path).exists()

    v1_file = tmp_manifest_dir / f"{doc_id}__v1.json"
    v2_file = tmp_manifest_dir / f"{doc_id}__v2.json"
    assert v1_file.exists()
    assert v2_file.exists()


def test_3_manifest_round_trip(sample_chunks_and_vectors, tmp_manifest_dir):
    """Test 3: Manifest round-trip.

    After commit_and_persist, load the written manifest JSON back and confirm
    every leaf_hash matches recomputing hash_leaf(hash_chunk(chunk), hash_vector(vector))
    independently for that chunk.
    """
    import uuid
    chunks, vectors = sample_chunks_and_vectors
    doc_id = f"doc_test_roundtrip_{uuid.uuid4().hex[:8]}"

    res = commit_and_persist(chunks, vectors, doc_id, base_dir=tmp_manifest_dir)
    manifest_path = Path(res.manifest_path)

    with open(manifest_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    assert data["document_id"] == doc_id
    assert data["version"] == 1
    assert data["merkle_root"] == res.merkle_root
    assert len(data["leaves"]) == len(chunks)

    for idx, (chunk, vector) in enumerate(zip(chunks, vectors)):
        leaf_data = data["leaves"][idx]
        assert leaf_data["child_id"] == chunk.child_id
        assert leaf_data["leaf_index"] == idx

        expected_ch = hash_chunk(chunk)
        expected_vh = hash_vector(vector)
        expected_lh = hash_leaf(expected_ch, expected_vh)

        assert leaf_data["leaf_hash"] == expected_lh


def test_4_fail_open_on_ganache_down(sample_chunks_and_vectors, tmp_manifest_dir, monkeypatch):
    """Test 4: Fail-open on Ganache down.

    Point at an unreachable RPC URL, call commit_and_persist, confirm it does NOT raise,
    committed=False, tx_hash=None in result, and manifest is written to disk.
    """
    monkeypatch.setattr("integrity.config.GANACHE_RPC_URL", "http://127.0.0.1:59999")
    chunks, vectors = sample_chunks_and_vectors
    doc_id = "doc_test_failopen"

    res = commit_and_persist(chunks, vectors, doc_id, base_dir=tmp_manifest_dir)

    assert res.committed is False
    assert res.tx_hash is None
    assert Path(res.manifest_path).exists()


import uuid

@pytest.mark.integration
def test_5_integration_live_ganache(sample_chunks_and_vectors, tmp_manifest_dir):
    """Test 5: Live Ganache integration round-trip.

    Commit via commit_and_persist, then read back via integrity.contract.get_commitment(doc_id, version)
    and confirm the on-chain Merkle root matches what is in the local manifest.
    """
    try:
        w3 = get_web3()
    except GanacheUnavailableError:
        pytest.skip("Ganache is not running. Skipping live integration test.")

    chunks, vectors = sample_chunks_and_vectors
    unique_id = uuid.uuid4().hex[:8]
    doc_id = f"doc_test_live_ganache_{unique_id}"

    res = commit_and_persist(chunks, vectors, doc_id, base_dir=tmp_manifest_dir)
    assert res.committed is True
    assert res.tx_hash is not None

    onchain = get_commitment(doc_id, res.version)
    assert onchain is not None
    assert onchain.merkle_root.lower() == res.merkle_root.lower()


def test_6_batched_ingestion_ordering(tmp_manifest_dir):
    """Test 6: Batched ingestion ordering with out-of-order shuffled batches.

    Simulate a 9-chunk document split into 3 batches. The batches are processed out-of-order
    (Batch 2, then Batch 0, then Batch 1). Verify that sorting by chunk_index restores exact
    0..N-1 document order before computing the commitment and saving the manifest.
    """
    total_chunks = 9
    chunks = [
        ChunkMetadata(
            document_id="doc_batched_shuffle.pdf",
            parent_id=f"p_{i // 3}",
            child_id=f"c_00{i}",
            parent_index=i // 3,
            child_index=i,
            page_numbers=[1],
            source_id="doc_batched_shuffle.pdf",
            parent_text=f"Parent text {i // 3}",
            child_text=f"Child chunk text {i}",
        )
        for i in range(total_chunks)
    ]
    np.random.seed(999)
    vectors = [np.random.uniform(-1.0, 1.0, 768).astype(np.float32).tolist() for i in range(total_chunks)]

    # Group into 3 batches of 3 chunks: [(index, chunk, vector), ...]
    all_items = list(zip(range(total_chunks), chunks, vectors))
    batch_0 = all_items[0:3]
    batch_1 = all_items[3:6]
    batch_2 = all_items[6:9]

    # Explicitly shuffle the batch arrival sequence: Batch 2 -> Batch 0 -> Batch 1
    shuffled_batches = [batch_2, batch_0, batch_1]

    # Flatten the shuffled arrival queue
    arrival_queue = []
    for b in shuffled_batches:
        arrival_queue.extend(b)

    # Confirm arrival queue is genuinely out-of-order
    arrival_indices = [item[0] for item in arrival_queue]
    assert arrival_indices != list(range(total_chunks)), "Arrival queue must be out-of-order"
    assert arrival_indices == [6, 7, 8, 0, 1, 2, 3, 4, 5]

    # Re-sort by original chunk_index
    sorted_items = sorted(arrival_queue, key=lambda x: x[0])
    ordered_chunks = [x[1] for x in sorted_items]
    ordered_vectors = [x[2] for x in sorted_items]

    # Ingest and persist
    res = commit_and_persist(ordered_chunks, ordered_vectors, "doc_batched_shuffle.pdf", base_dir=tmp_manifest_dir)

    with open(res.manifest_path, "r", encoding="utf-8") as f:
        manifest_data = json.load(f)

    # Verify manifest preserves exact 0..N-1 index order and accurate leaf hashes
    for idx, leaf in enumerate(manifest_data["leaves"]):
        assert leaf["leaf_index"] == idx
        assert leaf["child_id"] == f"c_00{idx}"
        expected_lh = hash_leaf(hash_chunk(chunks[idx]), hash_vector(vectors[idx]))
        assert leaf["leaf_hash"] == expected_lh


def test_7_deleting_local_manifests_does_not_cause_reused_version(sample_chunks_and_vectors, tmp_manifest_dir):
    """Unit test: deleting local manifests does not cause a reused version number."""
    from unittest.mock import patch, MagicMock
    from integrity.ingest import get_next_document_version

    chunks, vectors = sample_chunks_and_vectors
    doc_id = "doc_test_deleted_manifests"

    # Simulate on-chain contract reporting latestVersion = 3
    mock_contract = MagicMock()
    mock_contract.functions.latestVersion(doc_id).call.return_value = 3

    # Local manifest directory is empty (tmp_manifest_dir has no files for doc_id)
    with patch("integrity.ganache.get_web3"), \
         patch("integrity.contract.get_contract", return_value=mock_contract):
        next_ver = get_next_document_version(doc_id, base_dir=tmp_manifest_dir)
        # Chain has version 3, local has 0 -> next version must be max(0, 3) + 1 = 4
        assert next_ver == 4


@pytest.mark.integration
def test_8_reingest_shorter_document_leaves_no_old_points(tmp_path):
    """Integration test: ingest a document, re-ingest a shorter version, confirm no points from old version remain."""
    import uuid
    import pymupdf
    from vector_db import QdrantStorage
    from main import run_ingest_pdf

    # Create dummy pdf 1 with 15 pages using PyMuPDF (producing multiple chunks)
    test_pdf = tmp_path / "reingest_test.pdf"
    doc1 = pymupdf.open()
    for i in range(15):
        p = doc1.new_page()
        p.insert_text((50, 72), f"Section {i+1}\n\n" + ("Detailed content for evaluation of chunking behavior across multiple pages. " * 50))
    doc1.save(str(test_pdf))
    doc1.close()

    unique_source = f"reingest_{uuid.uuid4().hex[:8]}.pdf"
    store = QdrantStorage()

    from qdrant_client.models import Filter, FieldCondition, MatchAny

    # Ingest multi-chunk document
    res1 = run_ingest_pdf(str(test_pdf), source_id=unique_source)
    assert res1.ingested >= 3
    points_v1 = store.client.scroll(
        collection_name=store.collection,
        scroll_filter=Filter(
            should=[
                FieldCondition(
                    key="source_id", match=MatchAny(any=[unique_source])
                )
            ]
        ),
        limit=100,
        with_payload=True
    )[0]
    count_v1 = len(points_v1)
    assert count_v1 == res1.ingested
    assert all(p.payload.get("version") == 1 for p in points_v1)

    # Create shorter dummy pdf with 1 short page (producing 1 chunk)
    test_pdf_short = tmp_path / "reingest_test_short.pdf"
    doc2 = pymupdf.open()
    p2 = doc2.new_page()
    p2.insert_text((50, 72), "Single page: Short updated version with minimal content.")
    doc2.save(str(test_pdf_short))
    doc2.close()

    # Re-ingest shorter version with same source_id
    res2 = run_ingest_pdf(str(test_pdf_short), source_id=unique_source)
    assert res2.ingested == 1
    assert res2.ingested < count_v1

    # Check Qdrant points remaining for unique_source
    points_v2 = store.client.scroll(
        collection_name=store.collection,
        scroll_filter=Filter(
            should=[
                FieldCondition(
                    key="source_id", match=MatchAny(any=[unique_source])
                )
            ]
        ),
        limit=100,
        with_payload=True
    )[0]

    # Confirm only version 2 points exist and no stale points from version 1 remain
    assert len(points_v2) == res2.ingested
    assert len(points_v2) < count_v1
    assert all(p.payload.get("version") == 2 for p in points_v2)


def test_9_get_next_document_version_chain_down_fallback(sample_chunks_and_vectors, tmp_manifest_dir):
    """Test: get_next_document_version with chain down falls back to local manifests and does not crash."""
    from integrity.ganache import GanacheUnavailableError
    from integrity.ingest import get_next_document_version
    from unittest.mock import patch

    doc_id = "doc_chain_down_version_fallback"

    # Write a local manifest for v1 and v2
    (tmp_manifest_dir / f"{doc_id}__v1.json").write_text("{}", encoding="utf-8")
    (tmp_manifest_dir / f"{doc_id}__v2.json").write_text("{}", encoding="utf-8")

    # Mock chain unreachable
    with patch("integrity.contract.get_contract", side_effect=GanacheUnavailableError("RPC down")):
        next_ver = get_next_document_version(doc_id, base_dir=tmp_manifest_dir)
        # Should gracefully fall back to local max (2) + 1 = 3
        assert next_ver == 3


@pytest.mark.integration
def test_10_recommit_pending_commits_uncommitted_manifest(sample_chunks_and_vectors, tmp_manifest_dir):
    """Integration test: recommit_pending commits a pending manifest on Ganache."""
    import uuid
    from scripts.recommit_pending import recommit_pending_manifests
    from integrity.contract import get_commitment

    chunks, vectors = sample_chunks_and_vectors
    unique_id = uuid.uuid4().hex[:8]
    doc_id = f"doc_test_recommit_{unique_id}"

    # Ingest document with a dummy unreachable contract to produce committed=False (tx_hash=None)
    res = commit_and_persist(chunks, vectors, doc_id, base_dir=tmp_manifest_dir)
    # Clear tx_hash in manifest to simulate pending commit
    m_path = Path(res.manifest_path)
    with open(m_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    data["committed_tx_hash"] = None
    with open(m_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

    # Run recommit_pending_manifests
    recommitted = recommit_pending_manifests(manifest_dir=tmp_manifest_dir)
    assert len(recommitted) >= 1
    rec_entry = next((r for r in recommitted if r["document_id"] == doc_id), None)
    assert rec_entry is not None
    assert rec_entry["tx_hash"] is not None

    # Check manifest updated
    with open(m_path, "r", encoding="utf-8") as f:
        updated_data = json.load(f)
    assert updated_data["committed_tx_hash"] is not None

    # Verify on-chain commitment exists
    on_chain = get_commitment(doc_id, version=1)
    assert on_chain is not None
    assert on_chain.merkle_root.lower() == res.merkle_root.lower()


def test_11_recommit_pending_version_collision_does_not_overwrite(tmp_manifest_dir):
    """Test: recommit_pending reports a version collision and does not overwrite."""
    from scripts.recommit_pending import recommit_pending_manifests
    from integrity.contract import CommitmentResult
    from unittest.mock import patch

    doc_id = "doc_collision_test"
    version = 1
    manifest_root = "aa" * 32
    chain_root = "bb" * 32  # Different root!

    # Create pending manifest
    m_path = tmp_manifest_dir / f"{doc_id}__v{version}.json"
    with open(m_path, "w", encoding="utf-8") as f:
        json.dump({
            "document_id": doc_id,
            "version": version,
            "merkle_root": manifest_root,
            "committed_tx_hash": None,
            "leaves": []
        }, f, indent=2)

    from datetime import datetime, timezone
    mock_existing = CommitmentResult(
        document_id=doc_id,
        version=version,
        merkle_root=chain_root,
        timestamp=datetime.now(timezone.utc)
    )

    with patch("scripts.recommit_pending.get_web3"), \
         patch("scripts.recommit_pending.get_commitment", return_value=mock_existing), \
         patch("scripts.recommit_pending.commit_document") as mock_commit_doc:

        recommitted = recommit_pending_manifests(manifest_dir=tmp_manifest_dir)
        # Must NOT call commit_document or update manifest
        assert mock_commit_doc.call_count == 0
        assert len(recommitted) == 0

        # Manifest committed_tx_hash remains None
        with open(m_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        assert data["committed_tx_hash"] is None


def test_12_recommit_pending_marks_committed_when_same_root(tmp_manifest_dir):
    """Test: recommit_pending marks a manifest committed when the chain already has the same root."""
    from scripts.recommit_pending import recommit_pending_manifests
    from integrity.contract import CommitmentResult
    from unittest.mock import patch
    from datetime import datetime, timezone

    doc_id = "doc_same_root_test"
    version = 1
    shared_root = "cc" * 32

    # Create pending manifest
    m_path = tmp_manifest_dir / f"{doc_id}__v{version}.json"
    with open(m_path, "w", encoding="utf-8") as f:
        json.dump({
            "document_id": doc_id,
            "version": version,
            "merkle_root": shared_root,
            "committed_tx_hash": None,
            "leaves": []
        }, f, indent=2)

    mock_existing = CommitmentResult(
        document_id=doc_id,
        version=version,
        merkle_root=shared_root,
        timestamp=datetime.now(timezone.utc)
    )

    with patch("scripts.recommit_pending.get_web3"), \
         patch("scripts.recommit_pending.get_commitment", return_value=mock_existing), \
         patch("scripts.recommit_pending.commit_document") as mock_commit_doc:

        recommitted = recommit_pending_manifests(manifest_dir=tmp_manifest_dir)
        # Does not send a new commit transaction since root is identical
        assert mock_commit_doc.call_count == 0
        assert len(recommitted) == 1
        assert recommitted[0]["tx_hash"] == "existing_on_chain"

        with open(m_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        assert data["committed_tx_hash"] == "existing_on_chain"
