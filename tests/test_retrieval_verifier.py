from unittest.mock import patch
import pytest
from custom_types import ChunkMetadata
from integrity.hashing import hash_chunk, hash_leaf, hash_vector
from integrity.ingest import compute_document_commitment, write_manifest
from integrity.types import IntegrityStatus
from integrity.verifier import verify_and_filter_candidates, verify_retrieved_chunk


@pytest.fixture
def sample_chunk_and_vector(tmp_path):
    doc_id = "doc_test.pdf"
    version = 1
    chunk = ChunkMetadata(
        document_id=doc_id,
        version=version,
        parent_id="parent_000",
        child_id="child_000_00",
        parent_index=0,
        child_index=0,
        page_numbers=[1],
        source_id="test.pdf",
        parent_text="This is parent text.",
        child_text="This is child text.",
    )
    vector = [0.1] * 3072
    
    # Compute commitment & write local manifest
    commitment = compute_document_commitment([chunk], [vector], doc_id, base_dir=tmp_path)
    write_manifest(commitment, tx_hash="0xmocktx", base_dir=tmp_path)
    
    return doc_id, version, chunk, vector, commitment.merkle_root


def test_verify_retrieved_chunk_valid(sample_chunk_and_vector, tmp_path):
    doc_id, version, chunk, vector, root = sample_chunk_and_vector
    cache = {(doc_id, version): root}

    status = verify_retrieved_chunk(
        doc_id, version, chunk.child_id, chunk, vector, commitment_cache=cache, base_dir=tmp_path
    )
    assert status.status == IntegrityStatus.VALID
    assert status.is_valid is True


def test_verify_retrieved_chunk_text_tampered(sample_chunk_and_vector, tmp_path):
    doc_id, version, chunk, vector, root = sample_chunk_and_vector
    cache = {(doc_id, version): root}

    # Tamper with chunk text
    tampered_chunk = chunk.model_copy()
    tampered_chunk.child_text = "TAMPERED child text!"

    status = verify_retrieved_chunk(
        doc_id, version, chunk.child_id, tampered_chunk, vector, commitment_cache=cache, base_dir=tmp_path
    )
    assert status.status == IntegrityStatus.TEXT_TAMPERED
    assert status.is_valid is False


def test_verify_retrieved_chunk_vector_tampered(sample_chunk_and_vector, tmp_path):
    doc_id, version, chunk, vector, root = sample_chunk_and_vector
    cache = {(doc_id, version): root}

    # Tamper with vector embedding
    tampered_vector = [0.99] * 3072

    status = verify_retrieved_chunk(
        doc_id, version, chunk.child_id, chunk, tampered_vector, commitment_cache=cache, base_dir=tmp_path
    )
    assert status.status == IntegrityStatus.VECTOR_TAMPERED
    assert status.is_valid is False


def test_verify_retrieved_chunk_both_tampered(sample_chunk_and_vector, tmp_path):
    doc_id, version, chunk, vector, root = sample_chunk_and_vector
    cache = {(doc_id, version): root}

    # Tamper with both text and vector
    tampered_chunk = chunk.model_copy()
    tampered_chunk.child_text = "TAMPERED child text!"
    tampered_vector = [0.99] * 3072

    status = verify_retrieved_chunk(
        doc_id, version, chunk.child_id, tampered_chunk, tampered_vector, commitment_cache=cache, base_dir=tmp_path
    )
    assert status.status == IntegrityStatus.BOTH_TAMPERED
    assert status.is_valid is False


def test_verify_retrieved_chunk_unknown_chunk(sample_chunk_and_vector, tmp_path):
    doc_id, version, chunk, vector, root = sample_chunk_and_vector
    cache = {(doc_id, version): root}

    # Unknown child_id not present in manifest
    status = verify_retrieved_chunk(
        doc_id, version, "unknown_child_id_xyz", chunk, vector, commitment_cache=cache, base_dir=tmp_path
    )
    assert status.status == IntegrityStatus.UNKNOWN_CHUNK
    assert status.is_valid is False


def test_verify_and_filter_candidates_excludes_tampered(sample_chunk_and_vector, tmp_path):
    doc_id, version, chunk, vector, root = sample_chunk_and_vector

    valid_cand = {
        "document_id": doc_id,
        "version": version,
        "source_id": chunk.source_id,
        "child_id": chunk.child_id,
        "parent_id": chunk.parent_id,
        "parent_text": chunk.parent_text,
        "child_text": chunk.child_text,
        "page_numbers": chunk.page_numbers,
        "vector": vector,
        "score": 0.9,
    }

    tampered_cand = {
        "document_id": doc_id,
        "version": version,
        "source_id": chunk.source_id,
        "child_id": chunk.child_id,
        "parent_id": chunk.parent_id,
        "parent_text": chunk.parent_text,
        "child_text": "POISONED DATA INJECTED",
        "page_numbers": chunk.page_numbers,
        "vector": vector,
        "score": 0.95,
    }

    from integrity.types import DocumentCommitment
    mock_commitment = DocumentCommitment(
        document_id=doc_id,
        version=version,
        merkle_root=root,
        leaves=[],
    )

    with patch("integrity.verifier.get_commitment", return_value=mock_commitment):
        verified, summary = verify_and_filter_candidates([valid_cand, tampered_cand], fail_closed=False, base_dir=tmp_path)
    
    assert summary["excluded_tampered_count"] == 1
    assert len(verified) == 1
    assert verified[0]["child_text"] == "This is child text."
    assert len(summary["integrity_statuses"]) == 2


def test_verify_retrieved_chunk_manifest_missing(tmp_path):
    """Verify that a document missing a local manifest returns MANIFEST_MISSING."""
    chunk = ChunkMetadata(
        document_id="doc_nonexistent.pdf",
        version=1,
        parent_id="parent_000",
        child_id="child_000_00",
        parent_index=0,
        child_index=0,
        page_numbers=[1],
        source_id="nonexistent.pdf",
        parent_text="Parent text",
        child_text="Child text",
    )
    status = verify_retrieved_chunk(
        "doc_nonexistent.pdf", 1, "child_000_00", chunk, [0.1] * 3072, commitment_cache={}, base_dir=tmp_path
    )
    assert status.status == IntegrityStatus.MANIFEST_MISSING
    assert status.is_valid is False


def test_commitment_cache_single_chain_read(sample_chunk_and_vector, tmp_path):
    """Verify that 5 candidate points from the same (document_id, version) trigger exactly 1 Web3 chain read."""
    from unittest.mock import patch, MagicMock
    from integrity.types import DocumentCommitment

    doc_id, version, chunk, vector, root = sample_chunk_and_vector
    mock_commitment = DocumentCommitment(
        document_id=doc_id,
        version=version,
        merkle_root=root,
        leaves=[],
        block_number=1,
        tx_hash="0xmock"
    )

    candidates = []
    for i in range(5):
        cand = {
            "document_id": doc_id,
            "version": version,
            "source_id": chunk.source_id,
            "child_id": chunk.child_id,
            "parent_id": chunk.parent_id,
            "parent_text": chunk.parent_text,
            "child_text": chunk.child_text,
            "page_numbers": chunk.page_numbers,
            "vector": vector,
            "score": 0.9 - (i * 0.01),
        }
        candidates.append(cand)

    with patch("integrity.verifier.get_commitment", return_value=mock_commitment) as mock_get_commitment:
        verified, summary = verify_and_filter_candidates(candidates, fail_closed=False, require_latest=False, base_dir=tmp_path)
        
        # Assert exact cache hit behavior: 5 candidates verified, but get_commitment called exactly 1 time!
        assert len(verified) == 5
        assert summary["integrity_verified"] is True
        assert mock_get_commitment.call_count == 1


def test_verify_and_filter_candidates_manifest_missing_excluded(tmp_path):
    """Test that a candidate with missing manifest is excluded even in fail-open mode."""
    doc_id = "doc_missing.pdf"
    cand = {
        "document_id": doc_id,
        "version": 1,
        "source_id": "missing.pdf",
        "child_id": "child_000",
        "parent_id": "parent_000",
        "parent_text": "text",
        "child_text": "text",
        "page_numbers": [1],
        "vector": [0.1] * 3072,
        "score": 0.8,
    }

    # Missing manifest -> status MANIFEST_MISSING, must be excluded in fail-open mode
    verified, summary = verify_and_filter_candidates([cand], fail_closed=False, base_dir=tmp_path)
    assert summary["excluded_unverifiable_count"] == 1
    assert len(verified) == 0


def test_tampered_version_no_manifest_excluded_fail_open(sample_chunk_and_vector, tmp_path):
    """Tampered chunk whose payload version is changed to one with no manifest -> excluded in default fail-open mode."""
    doc_id, version, chunk, vector, root = sample_chunk_and_vector

    # Payload version changed to 999 (which has no manifest)
    cand = {
        "document_id": doc_id,
        "version": 999,
        "source_id": chunk.source_id,
        "child_id": chunk.child_id,
        "parent_id": chunk.parent_id,
        "parent_text": chunk.parent_text,
        "child_text": "Attacker modified text",
        "page_numbers": chunk.page_numbers,
        "vector": vector,
        "score": 0.95,
    }

    verified, summary = verify_and_filter_candidates([cand], fail_closed=False, base_dir=tmp_path)
    assert summary["excluded_unverifiable_count"] == 1
    assert len(verified) == 0
    assert summary["integrity_statuses"][0].status == IntegrityStatus.MANIFEST_MISSING


def test_injected_point_unknown_doc_id_excluded_fail_open(tmp_path):
    """Injected point with an unknown document_id -> excluded in fail-open mode."""
    injected_cand = {
        "document_id": "doc_injected_fake_id_12345",
        "version": 1,
        "source_id": "fake_doc.pdf",
        "child_id": "child_fake_01",
        "parent_id": "parent_fake_01",
        "parent_text": "Fake malicious injected parent text",
        "child_text": "Fake malicious injected child text",
        "page_numbers": [1],
        "vector": [0.2] * 3072,
        "score": 0.99,
    }

    verified, summary = verify_and_filter_candidates([injected_cand], fail_closed=False, base_dir=tmp_path)
    assert summary["excluded_unverifiable_count"] == 1
    assert len(verified) == 0
    assert summary["integrity_statuses"][0].status == IntegrityStatus.MANIFEST_MISSING


def test_manifest_exists_but_no_chain_commitment_not_committed_excluded(sample_chunk_and_vector, tmp_path):
    """Manifest exists but chain has no commitment -> NOT_COMMITTED, excluded in both modes."""
    doc_id, version, chunk, vector, root = sample_chunk_and_vector

    cand = {
        "document_id": doc_id,
        "version": version,
        "source_id": chunk.source_id,
        "child_id": chunk.child_id,
        "parent_id": chunk.parent_id,
        "parent_text": chunk.parent_text,
        "child_text": chunk.child_text,
        "page_numbers": chunk.page_numbers,
        "vector": vector,
        "score": 0.9,
    }

    # Mock get_commitment returning None (chain answered, but no record found for doc/version)
    with patch("integrity.verifier.get_commitment", return_value=None):
        # 1. Fail-open mode
        verified_open, summary_open = verify_and_filter_candidates([cand], fail_closed=False, base_dir=tmp_path)
        assert len(verified_open) == 0
        assert summary_open["excluded_unverifiable_count"] == 1
        assert summary_open["integrity_statuses"][0].status == IntegrityStatus.NOT_COMMITTED

        # 2. Fail-closed mode
        verified_closed, summary_closed = verify_and_filter_candidates([cand], fail_closed=True, base_dir=tmp_path)
        assert len(verified_closed) == 0
        assert summary_closed["excluded_unverifiable_count"] == 1
        assert summary_closed["integrity_statuses"][0].status == IntegrityStatus.NOT_COMMITTED


def test_chain_unreachable_chain_unavailable_admitted_fail_open_excluded_fail_closed(sample_chunk_and_vector, tmp_path):
    """Chain unreachable -> CHAIN_UNAVAILABLE, admitted in fail-open, excluded in fail-closed."""
    from integrity.ganache import GanacheUnavailableError

    doc_id, version, chunk, vector, root = sample_chunk_and_vector

    cand = {
        "document_id": doc_id,
        "version": version,
        "source_id": chunk.source_id,
        "child_id": chunk.child_id,
        "parent_id": chunk.parent_id,
        "parent_text": chunk.parent_text,
        "child_text": chunk.child_text,
        "page_numbers": chunk.page_numbers,
        "vector": vector,
        "score": 0.9,
    }

    # Mock get_commitment raising GanacheUnavailableError
    with patch("integrity.verifier.get_commitment", side_effect=GanacheUnavailableError("RPC down")):
        # Fail-open: admitted
        verified_open, summary_open = verify_and_filter_candidates([cand], fail_closed=False, base_dir=tmp_path)
        assert len(verified_open) == 1
        assert summary_open["excluded_unverifiable_count"] == 0
        assert summary_open["integrity_statuses"][0].status == IntegrityStatus.CHAIN_UNAVAILABLE

        # Fail-closed: excluded
        verified_closed, summary_closed = verify_and_filter_candidates([cand], fail_closed=True, base_dir=tmp_path)
        assert len(verified_closed) == 0
        assert summary_closed["excluded_unverifiable_count"] == 1
        assert summary_closed["integrity_statuses"][0].status == IntegrityStatus.CHAIN_UNAVAILABLE


def test_stale_version_replay_excluded_stale_version(sample_chunk_and_vector, tmp_path):
    """Unit test: stale-version replay (old chunk + old version number) -> STALE_VERSION."""
    from integrity.types import DocumentCommitment

    doc_id, version, chunk, vector, root = sample_chunk_and_vector

    # On-chain latest version is 2
    mock_latest_commitment = DocumentCommitment(
        document_id=doc_id,
        version=2,
        merkle_root="0x" + "a" * 64,
        leaves=[],
    )

    # Candidate has old version 1
    cand = {
        "document_id": doc_id,
        "version": 1,
        "source_id": chunk.source_id,
        "child_id": chunk.child_id,
        "parent_id": chunk.parent_id,
        "parent_text": chunk.parent_text,
        "child_text": chunk.child_text,
        "page_numbers": chunk.page_numbers,
        "vector": vector,
        "score": 0.95,
    }

    with patch("integrity.verifier.get_commitment", side_effect=lambda d, version=None: mock_latest_commitment if version is None else None):
        verified, summary = verify_and_filter_candidates([cand], fail_closed=False, require_latest=True, base_dir=tmp_path)
        assert len(verified) == 0
        assert summary["excluded_tampered_count"] == 1
        assert len(summary["integrity_statuses"]) == 1
        assert summary["integrity_statuses"][0].status == IntegrityStatus.STALE_VERSION


def test_tampered_top_candidate_excluded_and_lower_ranked_retained(tmp_path):
    """Verify that a tampered top candidate (score 0.98) is excluded before adaptive-k,

    and lower-ranked legitimate candidates (scores 0.91 & 0.85) are selected into the final context.
    """
    from vector_db import apply_adaptive_k_and_dedup

    doc_id = "doc_multi.pdf"
    version = 1
    chunks = [
        ChunkMetadata(
            document_id=doc_id,
            version=version,
            parent_id=f"parent_00{i}",
            child_id=f"child_000_0{i}",
            parent_index=i,
            child_index=i,
            page_numbers=[1],
            source_id="multi.pdf",
            parent_text=f"Legitimate parent text {i}",
            child_text=f"Legitimate child text {i}",
        )
        for i in range(3)
    ]
    vectors = [[0.1 * (i + 1)] * 3072 for i in range(3)]

    # Compute valid Merkle tree & manifest
    commitment = compute_document_commitment(chunks, vectors, doc_id, base_dir=tmp_path)
    write_manifest(commitment, tx_hash="0xmock", base_dir=tmp_path)

    # Candidate pool: Chunk 0 is top-ranked (score 0.98) BUT tampered!
    tampered_top_cand = {
        "document_id": doc_id,
        "version": version,
        "source_id": "multi.pdf",
        "child_id": chunks[0].child_id,
        "parent_id": chunks[0].parent_id,
        "parent_index": 0,
        "child_index": 0,
        "parent_text": chunks[0].parent_text,
        "child_text": "POISONED HIGH-SCORING CHUNK TEXT",  # Tampered text!
        "page_numbers": chunks[0].page_numbers,
        "vector": vectors[0],
        "score": 0.98,
    }

    legit_cand_1 = {
        "document_id": doc_id,
        "version": version,
        "source_id": "multi.pdf",
        "child_id": chunks[1].child_id,
        "parent_id": chunks[1].parent_id,
        "parent_index": 1,
        "child_index": 1,
        "parent_text": chunks[1].parent_text,
        "child_text": chunks[1].child_text,
        "page_numbers": chunks[1].page_numbers,
        "vector": vectors[1],
        "score": 0.91,
    }

    legit_cand_2 = {
        "document_id": doc_id,
        "version": version,
        "source_id": "multi.pdf",
        "child_id": chunks[2].child_id,
        "parent_id": chunks[2].parent_id,
        "parent_index": 2,
        "child_index": 2,
        "parent_text": chunks[2].parent_text,
        "child_text": chunks[2].child_text,
        "page_numbers": chunks[2].page_numbers,
        "vector": vectors[2],
        "score": 0.85,
    }

    raw_candidates = [tampered_top_cand, legit_cand_1, legit_cand_2]

    # Step 1: Verification stage BEFORE adaptive-k cutoff
    with patch("integrity.verifier.get_commitment", return_value=commitment):
        verified, summary = verify_and_filter_candidates(raw_candidates, fail_closed=False, base_dir=tmp_path)

    assert summary["excluded_tampered_count"] == 1
    assert len(verified) == 2
    assert verified[0]["child_id"] == "child_000_01"
    assert verified[1]["child_id"] == "child_000_02"

    # Step 2: Adaptive-k cutoff & deduplication stage on verified candidates
    final_res = apply_adaptive_k_and_dedup(verified)

    assert len(final_res["contexts"]) == 2
    assert "Legitimate parent text 1" in final_res["contexts"]
    assert "Legitimate parent text 2" in final_res["contexts"]
    assert final_res["selected_k"] == 2


def test_chain_down_strict_mode_on_no_context_reaches_llm(sample_chunk_and_vector, tmp_path):
    """Test: chain down + strict mode on -> no context reaches the LLM (mock the LLM)."""
    from integrity.ganache import GanacheUnavailableError
    from main import run_query_pdf_ai

    doc_id, version, chunk, vector, root = sample_chunk_and_vector

    cand = {
        "document_id": doc_id,
        "version": version,
        "source_id": chunk.source_id,
        "child_id": chunk.child_id,
        "parent_id": chunk.parent_id,
        "parent_text": "Secret context",
        "child_text": "Child snippet",
        "page_numbers": [1],
        "vector": vector,
        "score": 0.95,
    }

    with patch("main.embed_texts", return_value=[[0.1] * 3072]), \
         patch("vector_db.QdrantStorage.search", return_value=[cand]), \
         patch("integrity.verifier.get_commitment", side_effect=GanacheUnavailableError("RPC down")), \
         patch("main.generate_gemini_answer") as mock_gemini, \
         patch("main.INTEGRITY_STRICT_MODE", True):

        res = run_query_pdf_ai("test question", top_k=1)
        # In strict mode with chain down, all candidates excluded
        assert res.num_contexts == 0
        assert mock_gemini.call_count == 0
        assert "insufficient" in res.answer.lower() or "reliably" in res.answer.lower()


def test_chain_down_strict_mode_off_carries_flag_and_badge(sample_chunk_and_vector, tmp_path):
    """Test: chain down + strict mode off -> admitted candidates carry is_unverified and integrity_badge."""
    from integrity.ganache import GanacheUnavailableError
    from main import run_query_pdf_ai

    doc_id, version, chunk, vector, root = sample_chunk_and_vector

    cand = {
        "document_id": doc_id,
        "version": version,
        "source_id": chunk.source_id,
        "child_id": chunk.child_id,
        "parent_id": chunk.parent_id,
        "parent_text": "Admitted parent text during outage",
        "child_text": "Child snippet",
        "page_numbers": [1],
        "vector": vector,
        "score": 0.95,
    }

    with patch("main.embed_texts", return_value=[[0.1] * 3072]), \
         patch("vector_db.QdrantStorage.search", return_value=[cand]), \
         patch("integrity.verifier.get_commitment", side_effect=GanacheUnavailableError("RPC down")), \
         patch("main.generate_gemini_answer", return_value="Mocked synthesized answer"), \
         patch("main.INTEGRITY_STRICT_MODE", False):

        # The fixture wrote a real manifest for this document into tmp_path.
        res = run_query_pdf_ai("test question", top_k=1, manifest_dir=tmp_path)
        assert res.is_unverified is True
        assert res.integrity_badge == "UNVERIFIED_INFRASTRUCTURE_FAILURE"


def test_latest_version_lookup_fails_with_chain_down_yields_chain_unavailable(sample_chunk_and_vector, tmp_path):
    """Test: latest-version lookup fails with chain down -> CHAIN_UNAVAILABLE."""
    from integrity.ganache import GanacheUnavailableError

    doc_id, version, chunk, vector, root = sample_chunk_and_vector

    cand = {
        "document_id": doc_id,
        "version": version,
        "source_id": chunk.source_id,
        "child_id": chunk.child_id,
        "parent_id": chunk.parent_id,
        "parent_text": chunk.parent_text,
        "child_text": chunk.child_text,
        "page_numbers": chunk.page_numbers,
        "vector": vector,
        "score": 0.9,
    }

    with patch("integrity.verifier.get_commitment", side_effect=GanacheUnavailableError("RPC down")):
        # fail_open=True (fail_closed=False)
        verified, summary = verify_and_filter_candidates([cand], fail_closed=False, require_latest=True, base_dir=tmp_path)
        assert len(summary["integrity_statuses"]) == 1
        assert summary["integrity_statuses"][0].status == IntegrityStatus.CHAIN_UNAVAILABLE
        assert len(verified) == 1
        assert verified[0]["is_unverified"] is True
        assert verified[0]["integrity_badge"] == "UNVERIFIED_INFRASTRUCTURE_FAILURE"


def test_30_candidates_one_document_manifest_read_once_tree_built_once(sample_chunk_and_vector, tmp_path):
    """Test: 30 candidates from one document: manifest read once, tree built once."""
    from integrity.types import DocumentCommitment

    doc_id, version, chunk, vector, root = sample_chunk_and_vector
    mock_commitment = DocumentCommitment(
        document_id=doc_id,
        version=version,
        merkle_root=root,
        leaves=[],
    )

    candidates = []
    for i in range(30):
        candidates.append({
            "document_id": doc_id,
            "version": version,
            "source_id": chunk.source_id,
            "child_id": chunk.child_id,
            "parent_id": chunk.parent_id,
            "parent_text": chunk.parent_text,
            "child_text": chunk.child_text,
            "page_numbers": chunk.page_numbers,
            "vector": vector,
            "score": 0.95 - (i * 0.001),
        })

    with patch("integrity.verifier._load_manifest_file", wraps=__import__("integrity.verifier", fromlist=["_load_manifest_file"])._load_manifest_file) as spy_load_file, \
         patch("integrity.verifier.build_merkle_tree", wraps=__import__("integrity.verifier", fromlist=["build_merkle_tree"]).build_merkle_tree) as spy_build_tree, \
         patch("integrity.verifier.get_commitment", return_value=mock_commitment):

        verified, summary = verify_and_filter_candidates(
            candidates, fail_closed=False, require_latest=False, base_dir=tmp_path
        )
        assert len(verified) == 30
        assert spy_load_file.call_count == 1
        assert spy_build_tree.call_count == 1


def test_old_format_manifest_without_chunk_hash_still_verifies(tmp_path):
    """Test: an old-format manifest (only leaf_hash, no chunk_hash/vector_hash) still verifies."""
    import json
    from custom_types import ChunkMetadata
    from integrity.hashing import hash_chunk, hash_leaf, hash_vector
    from integrity.merkle import build_merkle_tree, get_merkle_root
    from integrity.types import DocumentCommitment

    doc_id = "doc_old_format.pdf"
    version = 1
    chunk = ChunkMetadata(
        document_id=doc_id,
        version=version,
        parent_id="p_old_0",
        child_id="c_old_0",
        parent_index=0,
        child_index=0,
        page_numbers=[1],
        source_id="old_format.pdf",
        parent_text="Old format parent text.",
        child_text="Old format child text.",
    )
    vector = [0.15] * 3072

    ch = hash_chunk(chunk)
    vh = hash_vector(vector)
    lh = hash_leaf(ch, vh)

    tree = build_merkle_tree([lh])
    root = get_merkle_root(tree)

    # Write old-format manifest: no chunk_hash or vector_hash keys in leaves
    old_manifest_payload = {
        "document_id": doc_id,
        "version": version,
        "merkle_root": root,
        "committed_tx_hash": "0xoldtx",
        "created_at": "2026-01-01T00:00:00Z",
        "leaves": [
            {
                "child_id": chunk.child_id,
                "leaf_index": 0,
                "leaf_hash": lh
                # Notice chunk_hash and vector_hash are absent
            }
        ]
    }
    m_path = tmp_path / f"{doc_id}__v{version}.json"
    with open(m_path, "w", encoding="utf-8") as f:
        json.dump(old_manifest_payload, f, indent=2)

    cache = {(doc_id, version): ("OK", root)}
    status = verify_retrieved_chunk(
        doc_id, version, chunk.child_id, chunk, vector, commitment_cache=cache, base_dir=tmp_path
    )
    assert status.status == IntegrityStatus.VALID
    assert status.is_valid is True


def test_commitment_cache_ttl_and_disable(monkeypatch):
    """Test: commitment cache entry expires after the TTL (mock time), and disable switch works."""
    import time
    from integrity.contract import (
        _COMMITMENT_CACHE,
        CommitmentResult,
        get_commitment,
        set_commitment_cache_config,
    )
    from datetime import datetime, timezone
    from unittest.mock import MagicMock

    set_commitment_cache_config(enabled=True, ttl=30.0)
    _COMMITMENT_CACHE.clear()

    current_time = 1000.0
    monkeypatch.setattr(time, "time", lambda: current_time)

    mock_contract = MagicMock()
    mock_contract.functions.getCommitment.return_value.call.return_value = (
        bytes.fromhex("11" * 32),
        1000
    )

    with patch("integrity.contract.get_web3", return_value=MagicMock()), \
         patch("integrity.contract.get_contract", return_value=mock_contract):
        # 1. First call: cache miss, calls contract
        res1 = get_commitment("doc_ttl_test", 1)
        assert res1 is not None
        assert mock_contract.functions.getCommitment.return_value.call.call_count == 1

        # 2. Call at t = 1010s (< 30s TTL): cache hit
        current_time = 1010.0
        res2 = get_commitment("doc_ttl_test", 1)
        assert res2 is not None
        assert mock_contract.functions.getCommitment.return_value.call.call_count == 1

        # 3. Call at t = 1035s (> 30s TTL): cache expired, calls contract again
        current_time = 1035.0
        res3 = get_commitment("doc_ttl_test", 1)
        assert res3 is not None
        assert mock_contract.functions.getCommitment.return_value.call.call_count == 2

        # 4. Disable cache switch
        set_commitment_cache_config(enabled=False)
        assert len(_COMMITMENT_CACHE) == 0
        get_commitment("doc_ttl_test", 1)
        assert mock_contract.functions.getCommitment.return_value.call.call_count == 3

    # Reset config back to default
    set_commitment_cache_config(enabled=True, ttl=30.0)


def test_second_query_does_not_reread_manifest_from_disk(sample_chunk_and_vector, tmp_path):
    """Two separate queries for the same unchanged document read the manifest file once.

    Regression: the LRU used to be checked only after the manifest JSON had
    already been loaded, so every new query re-read the whole file.
    """
    import os
    import integrity.verifier as verifier_mod
    from integrity.types import DocumentCommitment

    doc_id, version, chunk, vector, root = sample_chunk_and_vector
    mock_commitment = DocumentCommitment(document_id=doc_id, version=version, merkle_root=root, leaves=[])
    cand = {
        "document_id": doc_id, "version": version, "source_id": chunk.source_id,
        "child_id": chunk.child_id, "parent_id": chunk.parent_id,
        "parent_text": chunk.parent_text, "child_text": chunk.child_text,
        "page_numbers": chunk.page_numbers, "vector": vector, "score": 0.9,
    }

    verifier_mod._MANIFEST_TREE_LRU.clear()
    with patch("integrity.verifier._load_manifest_file", wraps=verifier_mod._load_manifest_file) as spy_load_file, \
         patch("integrity.verifier.get_commitment", return_value=mock_commitment):
        for _ in range(3):  # three separate queries
            verified, _ = verify_and_filter_candidates([cand], require_latest=False, base_dir=tmp_path)
            assert len(verified) == 1
        assert spy_load_file.call_count == 1

        # An edited manifest (new mtime) must be read again.
        manifest_file = next(tmp_path.glob("*__v*.json"))
        st = manifest_file.stat()
        os.utime(manifest_file, (st.st_atime, st.st_mtime + 10))
        verify_and_filter_candidates([cand], require_latest=False, base_dir=tmp_path)
        assert spy_load_file.call_count == 2
