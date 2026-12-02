from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import re
from typing import Sequence

import numpy as np
from custom_types import ChunkMetadata
from integrity.contract import commit_document
from integrity.ganache import GanacheUnavailableError
from integrity.hashing import hash_chunk, hash_leaf, hash_vector
from integrity.merkle import build_merkle_tree, get_merkle_root
from integrity.types import DocumentCommitment, DocumentLeaf, IntegrityIngestResult

logger = logging.getLogger("uvicorn")


def get_next_document_version(
    document_id: str,
    base_dir: Path | str = "integrity_manifests",
    contract_address: str | None = None
) -> int:
    """Find max version across both local manifest files and on-chain latestVersion, and return max_version + 1."""
    local_max_ver = 0
    manifest_dir = Path(base_dir)
    if manifest_dir.exists():
        pattern = re.compile(rf"^{re.escape(document_id)}__v(\d+)\.json$")
        for item in manifest_dir.iterdir():
            if item.is_file():
                match = pattern.match(item.name)
                if match:
                    ver = int(match.group(1))
                    if ver > local_max_ver:
                        local_max_ver = ver

    chain_max_ver = 0
    chain_available = True
    try:
        from integrity.contract import get_contract
        from integrity.ganache import get_web3
        w3 = get_web3()
        contract = get_contract(w3, address=contract_address)
        chain_max_ver = contract.functions.latestVersion(document_id).call()
    except (GanacheUnavailableError, Exception) as exc:
        chain_available = False
        logger.warning(
            f"[Integrity Ingestion] Could not reach chain to check latestVersion for '{document_id}': {exc}. "
            "Falling back to local manifests and marking for pending recommit."
        )

    return max(local_max_ver, chain_max_ver) + 1


def compute_document_commitment(
    chunks: list[ChunkMetadata],
    vectors: Sequence[list[float] | np.ndarray],
    document_id: str,
    base_dir: Path | str = "integrity_manifests",
    contract_address: str | None = None,
) -> DocumentCommitment:
    """Compute deterministic hashes, ordered leaves, Merkle root, and next version for a document.

    Order of chunks and vectors passed in MUST match the order used to build the tree.
    """
    if not chunks:
        raise ValueError(f"Cannot compute document commitment for document '{document_id}': chunk list is empty.")
    if len(chunks) != len(vectors):
        raise ValueError(
            f"Chunk count ({len(chunks)}) and vector count ({len(vectors)}) must be equal."
        )

    manifest_dir = Path(base_dir)
    version = get_next_document_version(document_id, manifest_dir, contract_address=contract_address)

    leaves: list[DocumentLeaf] = []
    leaf_hashes: list[str] = []

    for idx, (chunk, vec) in enumerate(zip(chunks, vectors)):
        ch = hash_chunk(chunk)
        vh = hash_vector(vec)
        lh = hash_leaf(ch, vh)

        leaves.append(
            DocumentLeaf(
                child_id=chunk.child_id,
                leaf_index=idx,
                leaf_hash=lh,
                chunk_hash=ch,
                vector_hash=vh,
            )
        )
        leaf_hashes.append(lh)

    tree = build_merkle_tree(leaf_hashes)
    root_hash = get_merkle_root(tree)

    return DocumentCommitment(
        document_id=document_id,
        version=version,
        merkle_root=root_hash,
        leaves=leaves,
    )


def write_manifest(
    commitment: DocumentCommitment,
    tx_hash: str | None,
    base_dir: Path | str = "integrity_manifests",
) -> Path:
    """Write document commitment manifest to integrity_manifests/<document_id>__v<version>.json."""
    manifest_dir = Path(base_dir)
    manifest_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = manifest_dir / f"{commitment.document_id}__v{commitment.version}.json"

    payload = {
        "document_id": commitment.document_id,
        "version": commitment.version,
        "merkle_root": commitment.merkle_root,
        "committed_tx_hash": tx_hash,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "leaves": [leaf.model_dump() for leaf in commitment.leaves],
    }

    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    return manifest_path


def commit_and_persist(
    chunks: list[ChunkMetadata],
    vectors: Sequence[list[float] | np.ndarray],
    document_id: str,
    contract_address: str | None = None,
    base_dir: Path | str = "integrity_manifests",
) -> IntegrityIngestResult:
    """Full orchestration for integrity ingestion.

    Computes Merkle root, attempts on-chain commitment to Ganache, and persists local manifest.
    Fail-open: If Ganache is offline or on-chain commitment fails, logs warning/error,
    persists manifest with tx_hash=None, and returns committed=False without raising.
    """
    commitment = compute_document_commitment(
        chunks, vectors, document_id, base_dir=base_dir, contract_address=contract_address
    )

    tx_hash: str | None = None
    committed = False

    try:
        tx_hash = commit_document(
            document_id=commitment.document_id,
            version=commitment.version,
            merkle_root=commitment.merkle_root,
            contract_address=contract_address,
        )
        committed = True
    except GanacheUnavailableError as g_err:
        logger.warning(
            f"[Integrity Ingestion] Ganache unavailable ({g_err}). Proceeding in fail-open mode."
        )
    except Exception as exc:
        logger.error(
            f"[Integrity Ingestion] On-chain commitment failed for document '{document_id}' v{commitment.version}: {exc}. "
            "Proceeding in fail-open mode."
        )

    manifest_path = write_manifest(commitment, tx_hash, base_dir=base_dir)

    return IntegrityIngestResult(
        document_id=commitment.document_id,
        version=commitment.version,
        merkle_root=commitment.merkle_root,
        tx_hash=tx_hash,
        manifest_path=str(manifest_path),
        committed=committed,
    )
