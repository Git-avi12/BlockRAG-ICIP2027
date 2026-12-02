from collections import OrderedDict
import json
import logging
from pathlib import Path
from custom_types import ChunkMetadata
from integrity.contract import get_commitment
from integrity.ganache import GanacheUnavailableError
from integrity.hashing import hash_chunk, hash_leaf, hash_vector
from integrity.merkle import build_merkle_tree, generate_proof, verify_proof
from integrity.types import IntegrityChunkStatus, IntegrityStatus

logger = logging.getLogger("uvicorn")

# Global bounded LRU cache across queries for (manifest, merkle_tree, leaf_map)
# Key: (document_id, version, manifest_mtime)
_LRU_CACHE_CAPACITY = 128
_MANIFEST_TREE_LRU: OrderedDict[tuple[str, int, float], tuple[dict, list, dict]] = OrderedDict()


def _get_manifest_mtime(manifest_path: Path) -> float:
    try:
        return manifest_path.stat().st_mtime
    except Exception:
        return 0.0


def get_cached_manifest_and_tree(
    document_id: str,
    version: int,
    base_dir: Path | str = "integrity_manifests",
    query_cache: dict | None = None,
) -> tuple[dict, list, dict] | None:
    """Loads manifest once, builds Merkle tree once, and indexes leaves by child_id.

    Utilizes query_cache (per-query) and _MANIFEST_TREE_LRU (bounded in-process LRU).
    Returns (manifest_dict, tree, leaf_index_and_data_map) or None if missing.
    """
    cache_key = (document_id, version)
    if query_cache is not None and cache_key in query_cache:
        return query_cache[cache_key]

    base = Path(base_dir)
    candidates_paths = [
        base / f"{document_id}__v{version}.json",
        base / f"doc_{document_id}__v{version}.json",
    ]
    if document_id.startswith("doc_"):
        candidates_paths.append(base / f"{document_id[4:]}__v{version}.json")

    manifest_path = next((p for p in candidates_paths if p.exists()), None)
    if manifest_path is None:
        if query_cache is not None:
            query_cache[cache_key] = None
        return None

    # Check the cross-query LRU BEFORE reading the file: the key includes the
    # file's mtime, so an edited manifest is still reloaded, but an unchanged
    # one is never re-read from disk (it can be tens of MB for large documents).
    mtime = _get_manifest_mtime(manifest_path)
    lru_key = (document_id, version, mtime)

    if lru_key in _MANIFEST_TREE_LRU:
        _MANIFEST_TREE_LRU.move_to_end(lru_key)
        res = _MANIFEST_TREE_LRU[lru_key]
        if query_cache is not None:
            query_cache[cache_key] = res
        return res

    manifest = _load_manifest_file(manifest_path)
    if not manifest:
        if query_cache is not None:
            query_cache[cache_key] = None
        return None

    leaves_data = manifest.get("leaves", [])
    leaf_hashes = [l.get("leaf_hash") for l in leaves_data]
    tree = build_merkle_tree(leaf_hashes)

    leaf_map = {}
    for idx, l in enumerate(leaves_data):
        cid = l.get("child_id")
        if cid:
            leaf_map[cid] = (idx, l)

    res = (manifest, tree, leaf_map)

    # Store in LRU
    if len(_MANIFEST_TREE_LRU) >= _LRU_CACHE_CAPACITY:
        _MANIFEST_TREE_LRU.popitem(last=False)
    _MANIFEST_TREE_LRU[lru_key] = res

    if query_cache is not None:
        query_cache[cache_key] = res

    return res


def _load_manifest_file(manifest_path: Path) -> dict | None:
    try:
        with open(manifest_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        logger.warning(f"[Verifier] Failed to read manifest {manifest_path}: {e}")
        return None


def load_manifest(document_id: str, version: int, base_dir: Path | str = "integrity_manifests") -> dict | None:
    base = Path(base_dir)
    candidates_paths = [
        base / f"{document_id}__v{version}.json",
        base / f"doc_{document_id}__v{version}.json",
    ]
    if document_id.startswith("doc_"):
        candidates_paths.append(base / f"{document_id[4:]}__v{version}.json")

    manifest_path = next((p for p in candidates_paths if p.exists()), None)
    if not manifest_path:
        return None
    return _load_manifest_file(manifest_path)


def verify_retrieved_chunk(
    document_id: str,
    version: int,
    child_id: str,
    chunk_metadata: ChunkMetadata,
    vector: list[float],
    commitment_cache: dict | None = None,
    query_manifest_cache: dict | None = None,
    base_dir: Path | str = "integrity_manifests"
) -> IntegrityChunkStatus:
    """Verifies a retrieved chunk + vector against local Merkle manifest and on-chain root.

    Uses query_manifest_cache and bounded LRU to build Merkle tree once per (document_id, version).
    Uses commitment_cache to ensure max 1 Web3 chain read per (document_id, version).
    """
    cached_data = get_cached_manifest_and_tree(
        document_id, version, base_dir=base_dir, query_cache=query_manifest_cache
    )
    if not cached_data:
        return IntegrityChunkStatus(
            document_id=document_id,
            version=version,
            child_id=child_id,
            status=IntegrityStatus.MANIFEST_MISSING,
            is_valid=False,
            details=f"Local manifest for document '{document_id}' v{version} not found."
        )

    manifest, tree, leaf_map = cached_data

    # Recompute dual hashes
    calc_chunk_hash = hash_chunk(chunk_metadata)
    calc_vector_hash = hash_vector(vector)
    calc_leaf_hash = hash_leaf(calc_chunk_hash, calc_vector_hash)

    # Find matching leaf in manifest via leaf_map
    matched_entry = leaf_map.get(child_id)
    if not matched_entry:
        return IntegrityChunkStatus(
            document_id=document_id,
            version=version,
            child_id=child_id,
            status=IntegrityStatus.UNKNOWN_CHUNK,
            is_valid=False,
            details=f"Child ID '{child_id}' not found in manifest leaves."
        )

    leaf_index, matched_leaf = matched_entry
    manifest_leaf_hash = matched_leaf.get("leaf_hash")
    stored_chunk_hash = matched_leaf.get("chunk_hash")
    stored_vector_hash = matched_leaf.get("vector_hash")

    # Generate Merkle proof from pre-built tree in O(log n)
    try:
        proof = generate_proof(tree, leaf_index)
    except Exception as exc:
        return IntegrityChunkStatus(
            document_id=document_id,
            version=version,
            child_id=child_id,
            status=IntegrityStatus.PROOF_INVALID,
            is_valid=False,
            details=f"Failed to generate Merkle proof: {exc}"
        )

    # Check on-chain commitment (with caching)
    cache_key = (document_id, version)
    on_chain_root = None
    chain_unavailable = False
    not_committed = False

    if commitment_cache is not None and cache_key in commitment_cache:
        cached_entry = commitment_cache[cache_key]
        if isinstance(cached_entry, tuple):
            cached_status, cached_val = cached_entry
            if cached_status == "OK":
                on_chain_root = cached_val
            elif cached_status == "NOT_COMMITTED":
                not_committed = True
            elif cached_status == "UNAVAILABLE":
                chain_unavailable = True
        else:
            # Backwards compatibility if cached_entry is direct root string or None
            on_chain_root = cached_entry
            if on_chain_root is None:
                chain_unavailable = True
    else:
        try:
            commitment = get_commitment(document_id, version)
            if commitment:
                on_chain_root = commitment.merkle_root
                if commitment_cache is not None:
                    commitment_cache[cache_key] = ("OK", on_chain_root)
            else:
                not_committed = True
                if commitment_cache is not None:
                    commitment_cache[cache_key] = ("NOT_COMMITTED", None)
        except GanacheUnavailableError:
            chain_unavailable = True
            if commitment_cache is not None:
                commitment_cache[cache_key] = ("UNAVAILABLE", None)
        except Exception as exc:
            # Connection or network errors to RPC treat as chain unavailable
            err_name = type(exc).__name__.lower()
            err_str = str(exc).lower()
            if "connection" in err_name or "connection" in err_str or "timeout" in err_str or "unreachable" in err_str:
                logger.warning(f"[Verifier] RPC connection error for '{document_id}' v{version}: {exc}")
                chain_unavailable = True
            else:
                logger.warning(f"[Verifier] Failed to retrieve on-chain commitment for '{document_id}' v{version}: {exc}")
                chain_unavailable = True
            if commitment_cache is not None:
                commitment_cache[cache_key] = ("UNAVAILABLE", None)

    if on_chain_root is None:
        if not_committed:
            return IntegrityChunkStatus(
                document_id=document_id,
                version=version,
                child_id=child_id,
                status=IntegrityStatus.NOT_COMMITTED,
                is_valid=False,
                details=f"Document '{document_id}' v{version} has no commitment record on-chain."
            )

        # Check local leaf hash match for fail-open fallback status when chain is unreachable
        if calc_leaf_hash != manifest_leaf_hash:
            # Classify specific tampering if stored hashes are present
            if stored_chunk_hash is not None and stored_vector_hash is not None:
                text_tampered = (calc_chunk_hash != stored_chunk_hash)
                vec_tampered = (calc_vector_hash != stored_vector_hash)
                if text_tampered and vec_tampered:
                    tamper_status = IntegrityStatus.BOTH_TAMPERED
                elif text_tampered:
                    tamper_status = IntegrityStatus.TEXT_TAMPERED
                elif vec_tampered:
                    tamper_status = IntegrityStatus.VECTOR_TAMPERED
                else:
                    tamper_status = IntegrityStatus.BOTH_TAMPERED
            else:
                tamper_status = IntegrityStatus.BOTH_TAMPERED

            return IntegrityChunkStatus(
                document_id=document_id,
                version=version,
                child_id=child_id,
                status=tamper_status,
                is_valid=False,
                details="Dual leaf hash mismatch with local manifest while chain is unreachable."
            )
        return IntegrityChunkStatus(
            document_id=document_id,
            version=version,
            child_id=child_id,
            status=IntegrityStatus.CHAIN_UNAVAILABLE,
            is_valid=False,  # is_valid=False for CHAIN_UNAVAILABLE, filtering decision decides inclusion
            details="Ganache on-chain commitment unreachable."
        )

    # Verify Merkle proof against on-chain root
    is_proof_valid = verify_proof(calc_leaf_hash, proof, on_chain_root)
    if is_proof_valid:
        return IntegrityChunkStatus(
            document_id=document_id,
            version=version,
            child_id=child_id,
            status=IntegrityStatus.VALID,
            is_valid=True,
            details="Verified valid against on-chain Merkle root."
        )

    # Determine specific tampering type if proof fails
    if calc_leaf_hash != manifest_leaf_hash:
        if stored_chunk_hash is not None and stored_vector_hash is not None:
            text_tampered = (calc_chunk_hash != stored_chunk_hash)
            vec_tampered = (calc_vector_hash != stored_vector_hash)
            if text_tampered and vec_tampered:
                tamper_status = IntegrityStatus.BOTH_TAMPERED
            elif text_tampered:
                tamper_status = IntegrityStatus.TEXT_TAMPERED
            elif vec_tampered:
                tamper_status = IntegrityStatus.VECTOR_TAMPERED
            else:
                tamper_status = IntegrityStatus.BOTH_TAMPERED
        else:
            tamper_status = IntegrityStatus.BOTH_TAMPERED

        return IntegrityChunkStatus(
            document_id=document_id,
            version=version,
            child_id=child_id,
            status=tamper_status,
            is_valid=False,
            details="Calculated leaf hash does not match manifest leaf hash."
        )
    else:
        return IntegrityChunkStatus(
            document_id=document_id,
            version=version,
            child_id=child_id,
            status=IntegrityStatus.PROOF_INVALID,
            is_valid=False,
            details="Leaf hash matches manifest, but Merkle proof failed against on-chain root."
        )


def verify_and_filter_candidates(
    candidates: list[dict],
    fail_closed: bool = False,
    require_latest: bool = True,
    base_dir: Path | str | None = None
) -> tuple[list[dict], dict]:
    """Verifies all raw candidate points (top 30 pool) before adaptive-k cutoff.

    Returns (verified_candidates, verification_summary).
    """
    effective_base_dir = base_dir or os.getenv("INTEGRITY_MANIFEST_DIR", "integrity_manifests")
    commitment_cache: dict[tuple[str, int], str | None] = {}
    query_manifest_cache: dict[tuple[str, int], tuple[dict, list, dict] | None] = {}
    latest_versions: dict[str, tuple[str, int | None]] = {}
    verified_candidates: list[dict] = []
    integrity_statuses: list[IntegrityChunkStatus] = []
    excluded_tampered_count = 0
    excluded_unverifiable_count = 0

    for cand in candidates:
        source_id = cand.get("source_id", "")
        document_id = cand.get("document_id") or f"doc_{source_id}"
        version = cand.get("version", 1)
        child_id = cand.get("child_id", "")
        vector = cand.get("vector", [])

        # Retrieve or cache local manifest and Merkle tree
        cached_data = get_cached_manifest_and_tree(
            document_id, version, base_dir=effective_base_dir, query_cache=query_manifest_cache
        )
        if not cached_data:
            manifest_missing_status = IntegrityChunkStatus(
                document_id=document_id,
                version=version,
                child_id=child_id,
                status=IntegrityStatus.MANIFEST_MISSING,
                is_valid=False,
                details=f"Local manifest for document '{document_id}' v{version} not found."
            )
            integrity_statuses.append(manifest_missing_status)
            excluded_unverifiable_count += 1
            logger.warning(
                f"[BlockRAG Notice] Excluded missing manifest chunk '{child_id}' in doc '{document_id}' v{version}."
            )
            continue

        # Check latest version if require_latest is enabled
        if require_latest:
            if document_id not in latest_versions:
                try:
                    latest_commit = get_commitment(document_id, version=None)
                    latest_versions[document_id] = ("OK", latest_commit.version if latest_commit else None)
                except GanacheUnavailableError:
                    latest_versions[document_id] = ("UNAVAILABLE", None)
                except Exception as exc:
                    err_str = str(exc).lower()
                    if "connection" in err_str or "timeout" in err_str or "unreachable" in err_str:
                        latest_versions[document_id] = ("UNAVAILABLE", None)
                    else:
                        latest_versions[document_id] = ("OK", None)

            lv_status, latest_ver = latest_versions.get(document_id, ("OK", None))
            if lv_status == "UNAVAILABLE":
                chain_unavail_status = IntegrityChunkStatus(
                    document_id=document_id,
                    version=version,
                    child_id=child_id,
                    status=IntegrityStatus.CHAIN_UNAVAILABLE,
                    is_valid=False,
                    details=f"Ganache latest-version lookup unreachable for '{document_id}'."
                )
                integrity_statuses.append(chain_unavail_status)
                if not fail_closed:
                    cand_copy = dict(cand)
                    cand_copy["is_unverified"] = True
                    cand_copy["integrity_badge"] = "UNVERIFIED_INFRASTRUCTURE_FAILURE"
                    verified_candidates.append(cand_copy)
                else:
                    excluded_unverifiable_count += 1
                continue

            if latest_ver is not None and version < latest_ver:
                stale_status = IntegrityChunkStatus(
                    document_id=document_id,
                    version=version,
                    child_id=child_id,
                    status=IntegrityStatus.STALE_VERSION,
                    is_valid=False,
                    details=f"Payload version v{version} is older than on-chain latest version v{latest_ver}."
                )
                integrity_statuses.append(stale_status)
                excluded_tampered_count += 1
                logger.warning(
                    f"[BlockRAG Security Alert] Excluded stale version chunk '{child_id}' in doc '{document_id}' v{version} (latest on-chain: v{latest_ver}). Status: {stale_status.status}"
                )
                continue

        # Reconstruct ChunkMetadata from payload candidate dict
        chunk_meta = ChunkMetadata(
            document_id=document_id,
            version=version,
            parent_id=cand.get("parent_id", ""),
            child_id=child_id,
            parent_index=cand.get("parent_index", 0),
            child_index=cand.get("child_index", 0),
            page_numbers=cand.get("page_numbers", [1]),
            source_id=source_id,
            parent_text=cand.get("parent_text", ""),
            child_text=cand.get("child_text", ""),
        )

        status = verify_retrieved_chunk(
            document_id=document_id,
            version=version,
            child_id=child_id,
            chunk_metadata=chunk_meta,
            vector=vector,
            commitment_cache=commitment_cache,
            query_manifest_cache=query_manifest_cache,
            base_dir=effective_base_dir
        )

        integrity_statuses.append(status)

        # Inclusion filtering decision
        if status.is_valid:
            verified_candidates.append(cand)
        elif status.status == IntegrityStatus.CHAIN_UNAVAILABLE and not fail_closed:
            # Fail-open mode: only CHAIN_UNAVAILABLE is admitted
            cand_copy = dict(cand)
            cand_copy["is_unverified"] = True
            cand_copy["integrity_badge"] = "UNVERIFIED_INFRASTRUCTURE_FAILURE"
            verified_candidates.append(cand_copy)
        else:
            if status.status in (
                IntegrityStatus.TEXT_TAMPERED,
                IntegrityStatus.VECTOR_TAMPERED,
                IntegrityStatus.BOTH_TAMPERED,
                IntegrityStatus.PROOF_INVALID,
                IntegrityStatus.STALE_VERSION,
                IntegrityStatus.UNKNOWN_CHUNK
            ):
                excluded_tampered_count += 1
                logger.warning(
                    f"[BlockRAG Security Alert] Excluded tampered chunk '{child_id}' in doc '{document_id}' v{version}. Status: {status.status}"
                )
            else:
                excluded_unverifiable_count += 1
                logger.warning(
                    f"[BlockRAG Notice] Excluded unverifiable chunk '{child_id}' in doc '{document_id}' v{version}. Status: {status.status}"
                )

    integrity_verified = (
        excluded_tampered_count == 0
        and excluded_unverifiable_count == 0
        and all(s.status == IntegrityStatus.VALID for s in integrity_statuses)
    )

    summary = {
        "integrity_verified": integrity_verified,
        "excluded_tampered_count": excluded_tampered_count,
        "excluded_unverifiable_count": excluded_unverifiable_count,
        "integrity_statuses": integrity_statuses,
    }

    return verified_candidates, summary
