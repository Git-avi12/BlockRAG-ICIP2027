import hashlib
import numpy as np
from custom_types import ChunkMetadata
from integrity.canonical import canonicalize_chunk


def hash_chunk(chunk: ChunkMetadata) -> str:
    """SHA-256 hex digest of canonicalize_chunk(chunk)."""
    return hashlib.sha256(canonicalize_chunk(chunk)).hexdigest()


def hash_vector(vector: list[float] | np.ndarray) -> str:
    """SHA-256 hex digest of the vector's exact stored representation.

    Convert to float32 (not float64), little-endian byte order, via numpy:
    np.asarray(vector, dtype='<f4').tobytes()

    Do NOT go through JSON, str(), or repr() at any point.

    IMPORTANT NOTE ON USAGE:
    The vector passed to hash_vector must be the exact vector as stored in Qdrant
    — same dtype, same values, no intermediate rounding — so a caller integrating
    this later must fetch the vector from Qdrant (or hold the exact array used at
    embed time), not recompute an embedding.
    """
    raw_bytes = np.asarray(vector, dtype="<f4").tobytes()
    return hashlib.sha256(raw_bytes).hexdigest()


def hash_leaf(chunk_hash: str, vector_hash: str) -> str:
    """SHA-256 hex digest of the RAW BYTES of chunk_hash and vector_hash concatenated.

    Converts chunk_hash and vector_hash from hex strings to raw bytes, prefixes
    with b'\\x00' (leaf domain separator), and computes SHA-256 hex digest.

    Input format: b'\\x00' + bytes.fromhex(chunk_hash) + bytes.fromhex(vector_hash)
    """
    leaf_bytes = b"\x00" + bytes.fromhex(chunk_hash) + bytes.fromhex(vector_hash)
    return hashlib.sha256(leaf_bytes).hexdigest()
