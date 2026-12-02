"""Text-only integrity baseline (Step 10).

Identical rules to BlockRAG's verifier (manifest must exist, version must be the
latest, child must be a known leaf, Merkle proof must match the root), except
that each leaf commits ONLY the canonical chunk (text + metadata):

    leaf = SHA256(0x00 || chunk_hash)        instead of  SHA256(0x00 || chunk_hash || vector_hash)

So any difference between this baseline and BlockRAG in the attack experiment
comes from hashing the embedding, nothing else. Roots are kept locally: the
attacker in these experiments never touches manifests or the chain, so
anchoring them would not change any outcome.

The baseline is built from the CURRENT Qdrant state, and only after every point
has passed BlockRAG's own verification, so it commits exactly the clean corpus.
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from custom_types import ChunkMetadata  # noqa: E402
from integrity.hashing import hash_chunk  # noqa: E402
from integrity.merkle import build_merkle_tree, generate_proof, verify_proof  # noqa: E402
from integrity.types import IntegrityChunkStatus, IntegrityStatus  # noqa: E402

from experiments.common import (  # noqa: E402
    MANIFEST_DIR,
    TEXT_ONLY_DIR,
    list_sources,
    point_to_candidate,
    scroll_points,
)

def candidate_to_chunk(cand: dict) -> ChunkMetadata:
    """Same reconstruction verify_and_filter_candidates uses."""
    source_id = cand.get("source_id", "")
    return ChunkMetadata(
        document_id=cand.get("document_id") or f"doc_{source_id}",
        version=cand.get("version", 1),
        parent_id=cand.get("parent_id", ""),
        child_id=cand.get("child_id", ""),
        parent_index=cand.get("parent_index", 0),
        child_index=cand.get("child_index", 0),
        page_numbers=cand.get("page_numbers", [1]),
        source_id=source_id,
        parent_text=cand.get("parent_text", ""),
        child_text=cand.get("child_text", ""),
    )


def text_only_leaf(chunk_hash: str) -> str:
    return hashlib.sha256(b"\x00" + bytes.fromhex(chunk_hash)).hexdigest()


class TextOnlyVerifier:
    def __init__(self, manifest_dir: Path = TEXT_ONLY_DIR):
        self.manifest_dir = Path(manifest_dir)
        self.docs: dict[str, dict] = {}

    # -- building ------------------------------------------------------------

    def build_from_store(self, store, require_clean: bool = True) -> dict:
        """Write one text-only manifest per document from the current (clean) Qdrant state."""
        from integrity.verifier import verify_and_filter_candidates

        self.manifest_dir.mkdir(parents=True, exist_ok=True)
        for old in self.manifest_dir.glob("*.json"):
            old.unlink()

        stats = {"documents": 0, "chunks": 0}
        for source in list_sources(store):
            cands = [point_to_candidate(p) for p in scroll_points(store, source, with_vectors=require_clean)]
            if require_clean:
                verified, summary = verify_and_filter_candidates(
                    [dict(c) for c in cands], fail_closed=True, require_latest=True, base_dir=MANIFEST_DIR
                )
                if len(verified) != len(cands):
                    bad = [(s.child_id, getattr(s.status, "value", s.status))
                           for s in summary["integrity_statuses"] if not s.is_valid][:10]
                    raise RuntimeError(
                        f"'{source}' is not clean ({len(cands) - len(verified)} of {len(cands)} points fail "
                        f"BlockRAG verification, e.g. {bad}). Restore or re-ingest it before running attacks."
                    )

            groups: dict[tuple[str, int], list[dict]] = defaultdict(list)
            for c in cands:
                groups[(c["document_id"], c["version"])].append(c)
            for (doc_id, version), items in groups.items():
                items.sort(key=lambda c: (c["parent_index"], c["child_index"]))
                leaves = [{"child_id": c["child_id"], "leaf_hash": text_only_leaf(hash_chunk(candidate_to_chunk(c)))}
                          for c in items]
                tree = build_merkle_tree([leaf["leaf_hash"] for leaf in leaves])
                (self.manifest_dir / f"{doc_id}__v{version}.json").write_text(json.dumps({
                    "document_id": doc_id, "version": version, "merkle_root": tree.root, "leaves": leaves,
                }), encoding="utf-8")
                stats["documents"] += 1
                stats["chunks"] += len(leaves)
        self.load()
        return stats

    def load(self) -> None:
        self.docs = {}
        for path in sorted(self.manifest_dir.glob("*__v*.json")):
            data = json.loads(path.read_text(encoding="utf-8"))
            doc_id, version = data["document_id"], data["version"]
            current = self.docs.get(doc_id)
            if current and current["version"] >= version:
                continue
            leaves = data["leaves"]
            self.docs[doc_id] = {
                "version": version,
                "root": data["merkle_root"],
                "tree": build_merkle_tree([leaf["leaf_hash"] for leaf in leaves]),
                "index": {leaf["child_id"]: (i, leaf["leaf_hash"]) for i, leaf in enumerate(leaves)},
            }

    # -- verification --------------------------------------------------------

    def check(self, cand: dict) -> IntegrityChunkStatus:
        doc_id = cand.get("document_id") or f"doc_{cand.get('source_id', '')}"
        version = cand.get("version", 1)
        child_id = cand.get("child_id", "")

        def status(st: IntegrityStatus, ok: bool = False) -> IntegrityChunkStatus:
            return IntegrityChunkStatus(document_id=doc_id, version=version, child_id=child_id,
                                        status=st, is_valid=ok, details="text-only baseline")

        doc = self.docs.get(doc_id)
        if doc is None:
            return status(IntegrityStatus.MANIFEST_MISSING)
        if version != doc["version"]:
            return status(IntegrityStatus.STALE_VERSION if version < doc["version"]
                          else IntegrityStatus.MANIFEST_MISSING)
        entry = doc["index"].get(child_id)
        if entry is None:
            return status(IntegrityStatus.UNKNOWN_CHUNK)
        idx, stored_leaf = entry
        leaf = text_only_leaf(hash_chunk(candidate_to_chunk(cand)))
        if leaf != stored_leaf or not verify_proof(leaf, generate_proof(doc["tree"], idx), doc["root"]):
            return status(IntegrityStatus.TEXT_TAMPERED)
        return status(IntegrityStatus.VALID, ok=True)

    def filter(self, candidates: list[dict]) -> tuple[list[dict], dict]:
        """Same return shape as verify_and_filter_candidates (always fail-closed)."""
        verified, statuses = [], []
        for cand in candidates:
            st = self.check(cand)
            statuses.append(st)
            if st.is_valid:
                verified.append(cand)
        excluded = len(candidates) - len(verified)
        return verified, {
            "integrity_verified": excluded == 0,
            "excluded_tampered_count": excluded,
            "excluded_unverifiable_count": 0,
            "integrity_statuses": statuses,
        }
