import json
from custom_types import ChunkMetadata


def canonicalize_chunk(chunk: ChunkMetadata) -> bytes:
    """Produce deterministic bytes for hashing a ChunkMetadata instance.

    Requirements:
    - Keys sorted alphabetically.
    - ASCII-escaped strings.
    - Compact representation with no whitespace (fixed separators (',', ':')).
    - page_numbers explicitly sorted in ascending order before serialization.
    - Integers remain integers (not stringified).
    - Pure and side-effect-free function.
    """
    payload = {
        "document_id": chunk.document_id,
        "parent_id": chunk.parent_id,
        "child_id": chunk.child_id,
        "parent_index": chunk.parent_index,
        "child_index": chunk.child_index,
        "page_numbers": sorted(chunk.page_numbers),
        "source_id": chunk.source_id,
        "parent_text": chunk.parent_text,
        "child_text": chunk.child_text,
    }
    return json.dumps(
        payload,
        sort_keys=True,
        ensure_ascii=True,
        separators=(",", ":"),
    ).encode("utf-8")
