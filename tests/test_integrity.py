import hashlib
import numpy as np
import pytest
from custom_types import ChunkMetadata
from integrity import (
    IntegrityMetadata,
    IntegrityStatus,
    build_merkle_tree,
    canonicalize_chunk,
    generate_proof,
    get_merkle_root,
    hash_chunk,
    hash_leaf,
    hash_vector,
    verify_proof,
)


@pytest.fixture
def sample_chunk():
    return ChunkMetadata(
        document_id="doc_test_101",
        parent_id="parent_001",
        child_id="child_001_a",
        parent_index=0,
        child_index=0,
        page_numbers=[7, 8],
        source_id="research_paper.pdf",
        parent_text="This is the full parent section text describing RAG architecture.",
        child_text="This is the specific child chunk extracted from page 7 and 8.",
    )


@pytest.fixture
def sample_vector():
    # 768-dim floating point vector
    np.random.seed(42)
    return np.random.uniform(-1.0, 1.0, 768).astype(np.float32).tolist()


def test_1_determinism(sample_chunk, sample_vector):
    """Test 1: Determinism.

    Same ChunkMetadata + same vector -> identical chunk_hash, vector_hash, leaf_hash across repeated calls.
    """
    ch1 = hash_chunk(sample_chunk)
    ch2 = hash_chunk(sample_chunk)
    vh1 = hash_vector(sample_vector)
    vh2 = hash_vector(sample_vector)
    lh1 = hash_leaf(ch1, vh1)
    lh2 = hash_leaf(ch2, vh2)

    assert ch1 == ch2
    assert vh1 == vh2
    assert lh1 == lh2


def test_2_text_tamper(sample_chunk, sample_vector):
    """Test 2: Text tamper.

    Modify child_text -> chunk_hash changes, vector_hash unchanged, leaf_hash changes.
    """
    ch_orig = hash_chunk(sample_chunk)
    vh_orig = hash_vector(sample_vector)
    lh_orig = hash_leaf(ch_orig, vh_orig)

    tampered_chunk = sample_chunk.model_copy(update={"child_text": "TAMPERED child text content."})
    ch_tamp = hash_chunk(tampered_chunk)
    vh_tamp = hash_vector(sample_vector)
    lh_tamp = hash_leaf(ch_tamp, vh_tamp)

    assert ch_orig != ch_tamp
    assert vh_orig == vh_tamp
    assert lh_orig != lh_tamp


def test_3_metadata_tamper(sample_chunk, sample_vector):
    """Test 3: Metadata tamper.

    Modify page_numbers ([7,8] -> [7,9]) -> chunk_hash changes, vector_hash unchanged, leaf_hash changes.
    """
    ch_orig = hash_chunk(sample_chunk)
    vh_orig = hash_vector(sample_vector)
    lh_orig = hash_leaf(ch_orig, vh_orig)

    tampered_chunk = sample_chunk.model_copy(update={"page_numbers": [7, 9]})
    ch_tamp = hash_chunk(tampered_chunk)
    vh_tamp = hash_vector(sample_vector)
    lh_tamp = hash_leaf(ch_tamp, vh_tamp)

    assert ch_orig != ch_tamp
    assert vh_orig == vh_tamp
    assert lh_orig != lh_tamp


def test_4_page_order_invariance(sample_chunk):
    """Test 4: Page-order invariance.

    page_numbers = [8, 7] vs [7, 8] on an otherwise identical chunk -> same chunk_hash.
    """
    chunk_ordered = sample_chunk.model_copy(update={"page_numbers": [7, 8]})
    chunk_unordered = sample_chunk.model_copy(update={"page_numbers": [8, 7]})

    assert hash_chunk(chunk_ordered) == hash_chunk(chunk_unordered)


def test_5_vector_tamper(sample_chunk, sample_vector):
    """Test 5: Vector tamper.

    Modify one float in the embedding -> chunk_hash unchanged, vector_hash changes, leaf_hash changes.
    """
    ch_orig = hash_chunk(sample_chunk)
    vh_orig = hash_vector(sample_vector)
    lh_orig = hash_leaf(ch_orig, vh_orig)

    tampered_vector = list(sample_vector)
    tampered_vector[0] += 0.05
    ch_tamp = hash_chunk(sample_chunk)
    vh_tamp = hash_vector(tampered_vector)
    lh_tamp = hash_leaf(ch_tamp, vh_tamp)

    assert ch_orig == ch_tamp
    assert vh_orig != vh_tamp
    assert lh_orig != lh_tamp


def test_6_both_tampered(sample_chunk, sample_vector):
    """Test 6: Both tampered.

    Modify text and vector -> both hashes change.
    """
    ch_orig = hash_chunk(sample_chunk)
    vh_orig = hash_vector(sample_vector)

    tampered_chunk = sample_chunk.model_copy(update={"child_text": "Tampered text."})
    tampered_vector = list(sample_vector)
    tampered_vector[10] += 0.1

    ch_tamp = hash_chunk(tampered_chunk)
    vh_tamp = hash_vector(tampered_vector)

    assert ch_orig != ch_tamp
    assert vh_orig != vh_tamp


def test_7_float32_precision(sample_chunk):
    """Test 7: Float32 precision.

    Two vectors differing only beyond float32 precision -> same vector_hash.
    """
    v1 = [1.00000001, 2.00000001, 3.00000001]
    v2 = [1.00000002, 2.00000002, 3.00000002]

    # Verify numpy float32 truncates them to identical binary bytes
    assert np.asarray(v1, dtype="<f4").tobytes() == np.asarray(v2, dtype="<f4").tobytes()
    assert hash_vector(v1) == hash_vector(v2)


def test_8_merkle_round_trip():
    """Test 8: Merkle round-trip.

    Test 4-leaf (balanced), 5-leaf (odd), and 7-leaf (odd) Merkle trees.
    Generates and verifies proofs for EVERY leaf in each tree, specifically
    including promoted leaves in odd-count trees.
    """
    # 1. Single leaf tree edge case
    tree1 = build_merkle_tree(["a" * 64])
    root1 = get_merkle_root(tree1)
    proof1 = generate_proof(tree1, 0)
    assert proof1 == []
    assert verify_proof("a" * 64, proof1, root1) is True

    # 2. 4-leaf balanced tree (power of two regression anchor)
    leaves4 = [hashlib.sha256(f"leaf_{i}".encode()).hexdigest() for i in range(4)]
    tree4 = build_merkle_tree(leaves4)
    root4 = get_merkle_root(tree4)
    for idx in range(len(leaves4)):
        proof = generate_proof(tree4, idx)
        assert verify_proof(leaves4[idx], proof, root4) is True

    # 3. 5-leaf odd tree (promotes unpaired leaf)
    leaves5 = [hashlib.sha256(f"leaf_{i}".encode()).hexdigest() for i in range(5)]
    tree5 = build_merkle_tree(leaves5)
    root5 = get_merkle_root(tree5)
    for idx in range(len(leaves5)):
        proof = generate_proof(tree5, idx)
        assert verify_proof(leaves5[idx], proof, root5) is True

    # 4. 7-leaf odd tree (multi-level promotion)
    leaves7 = [hashlib.sha256(f"leaf_{i}".encode()).hexdigest() for i in range(7)]
    tree7 = build_merkle_tree(leaves7)
    root7 = get_merkle_root(tree7)
    for idx in range(len(leaves7)):
        proof = generate_proof(tree7, idx)
        assert verify_proof(leaves7[idx], proof, root7) is True


def test_9_merkle_tamper_detection():
    """Test 9: Merkle tamper detection.

    Same tree, flip one bit of one leaf hash before verifying its proof -> False.
    Also test flipping sibling hash in proof -> False.
    """
    leaves = [hashlib.sha256(f"leaf_{i}".encode()).hexdigest() for i in range(5)]
    tree = build_merkle_tree(leaves)
    root = get_merkle_root(tree)

    # Proof for leaf 0
    proof0 = generate_proof(tree, 0)

    # 1. Flip a character in leaf hash
    tampered_leaf = list(leaves[0])
    tampered_leaf[0] = "0" if tampered_leaf[0] != "0" else "1"
    tampered_leaf_str = "".join(tampered_leaf)
    assert verify_proof(tampered_leaf_str, proof0, root) is False

    # 2. Tamper with sibling in proof
    if proof0:
        sibling, side = proof0[0]
        tampered_sibling = list(sibling)
        tampered_sibling[0] = "0" if tampered_sibling[0] != "0" else "1"
        tampered_proof = [("".join(tampered_sibling), side)] + proof0[1:]
        assert verify_proof(leaves[0], tampered_proof, root) is False


def test_10_domain_separation_sanity_check():
    """Test 10: Domain separation sanity check.

    Confirm leaf hash prefix b'\\x00' actually alters output compared to raw concatenation without prefix.
    """
    ch = "a" * 64
    vh = "b" * 64

    # Domain-separated leaf hash (starts with b'\x00')
    actual_leaf_hash = hash_leaf(ch, vh)

    # Naive concatenation without domain separator prefix
    naive_raw = bytes.fromhex(ch) + bytes.fromhex(vh)
    naive_hash = hashlib.sha256(naive_raw).hexdigest()

    # Confirm domain separator prefix b'\x00' produces a distinctly different hash
    assert actual_leaf_hash != naive_hash
