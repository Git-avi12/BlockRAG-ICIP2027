"""
experiments/scale.py
====================
Synthetic scaling benchmark for BlockRAG integrity pipeline.

Measures (no embedding API, no Qdrant):
  - manifest_build_s : time to hash all chunks+vectors into leaf entries
  - tree_build_s     : time to build the Merkle tree from leaf hashes
  - manifest_load_s  : time to load manifest JSON from disk (cold read)
  - file_size_kb     : manifest JSON file size on disk
  - proof_len        : number of sibling steps for a Merkle proof (= ceil(log2 n))
  - cold30_ms        : one 30-candidate query through verify_and_filter_candidates
                       (the real query path) with all caches cleared: manifest JSON
                       loaded from disk, Merkle tree built, two chain reads
                       (root for the version + latest version). Median of 5.
  - warm30_ms        : the next query for the same document (tree from the LRU,
                       chain reads from the commitment cache). Median of 5.
  - hash_ms_per_cand : chunk hash + float32 vector hash + leaf hash, per candidate
  - proof_ms_per_cand: inclusion proof generation + check, per candidate
  - chain_reads_ms   : the two uncached chain reads of a cold query

Ganache (10 commits per size, 1 for 100k):
  - gas_med          : median gasUsed for commitDocument
  - conf_s_med       : median confirmation time (seconds from send to receipt)

Document sizes: 100, 1000, 10000, 100000
Manifest folder: experiments/manifests_scale/
Document ids:    scale_<size>
"""

import json
import os
import sys
import time
import random
import statistics
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)

from dotenv import load_dotenv
load_dotenv()

from custom_types import ChunkMetadata
from integrity.hashing import hash_chunk, hash_leaf, hash_vector
from integrity.merkle import build_merkle_tree, generate_proof, verify_proof, get_merkle_root
from integrity.ingest import write_manifest
from integrity.types import DocumentCommitment, DocumentLeaf
from integrity.contract import (
    commit_document, get_commitment,
    _COMMITMENT_CACHE, set_commitment_cache_config,
)
from integrity.verifier import (
    _MANIFEST_TREE_LRU,
    verify_and_filter_candidates,
)

SEED = 42
EMBED_DIM = 3072
DOC_SIZES = [100, 1_000, 10_000, 100_000]
N_CANDIDATES = 30
N_GANACHE_COMMITS = 10
MANIFEST_DIR = PROJECT_ROOT / "experiments" / "manifests_scale"
RESULTS_DIR = PROJECT_ROOT / "results" / "scale"

MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Synthetic data
# ---------------------------------------------------------------------------

def make_synthetic_chunks(
    n: int, doc_id: str, seed: int = SEED
) -> tuple[list[ChunkMetadata], list[np.ndarray]]:
    """Generate n synthetic ChunkMetadata + float32 vectors deterministically."""
    rng = np.random.default_rng(seed)
    chunks = []
    vectors = []
    for i in range(n):
        chunk = ChunkMetadata(
            document_id=doc_id,
            version=1,
            parent_id=f"parent_{i // 10:06d}",
            child_id=f"child_{i:08d}",
            parent_index=i // 10,
            child_index=i,
            page_numbers=[i % 100 + 1],
            source_id=f"{doc_id}.pdf",
            parent_text=f"Synthetic parent block {i // 10} for scaling benchmark.",
            child_text=(
                f"Synthetic child chunk {i}: Lorem ipsum dolor sit amet, "
                "consectetur adipiscing elit, sed do eiusmod tempor incididunt "
                "ut labore et dolore magna aliqua."
            ),
        )
        vec = rng.standard_normal(EMBED_DIM).astype(np.float32)
        chunks.append(chunk)
        vectors.append(vec)
    return chunks, vectors


# ---------------------------------------------------------------------------
# Build commitment (hashing + tree)
# ---------------------------------------------------------------------------

def build_commitment(
    chunks: list[ChunkMetadata],
    vectors: list[np.ndarray],
    doc_id: str,
) -> tuple[DocumentCommitment, object, float, float]:
    """
    Returns (commitment, tree, manifest_build_secs, tree_build_secs).
    manifest_build_secs = time to hash every chunk+vector into a leaf entry.
    tree_build_secs = time to build the Merkle tree from the leaf hashes.
    """
    # --- manifest build (hashing) ---
    t0 = time.perf_counter()
    leaves = []
    leaf_hashes = []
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
    manifest_build_time = time.perf_counter() - t0

    # --- Merkle tree build ---
    t1 = time.perf_counter()
    tree = build_merkle_tree(leaf_hashes)
    tree_build_time = time.perf_counter() - t1

    root = get_merkle_root(tree)
    commitment = DocumentCommitment(
        document_id=doc_id,
        version=1,
        merkle_root=root,
        leaves=leaves,
    )
    return commitment, tree, manifest_build_time, tree_build_time


# ---------------------------------------------------------------------------
# Measure manifest load from disk
# ---------------------------------------------------------------------------

def measure_manifest_load(doc_id: str, version: int) -> float:
    """Return the time (seconds) to load and parse the manifest JSON from disk."""
    manifest_path = MANIFEST_DIR / f"{doc_id}__v{version}.json"
    t0 = time.perf_counter()
    with open(manifest_path, "r", encoding="utf-8") as f:
        json.load(f)
    return time.perf_counter() - t0


# ---------------------------------------------------------------------------
# Build candidate dicts for verify_and_filter_candidates
# ---------------------------------------------------------------------------

def build_candidates(
    chunks: list[ChunkMetadata],
    vectors: list[np.ndarray],
    doc_id: str,
    version: int,
    indices: list[int],
) -> list[dict]:
    """Build the candidate-dict format returned by QdrantStorage.search (raw candidates)."""
    cands = []
    for idx in indices:
        chunk = chunks[idx]
        vec = vectors[idx]
        cands.append({
            "document_id": doc_id,
            "version": version,
            "source_id": chunk.source_id,
            "child_id": chunk.child_id,
            "parent_id": chunk.parent_id,
            "parent_index": chunk.parent_index,
            "child_index": chunk.child_index,
            "page_numbers": chunk.page_numbers,
            "parent_text": chunk.parent_text,
            "child_text": chunk.child_text,
            "vector": vec.tolist(),
        })
    return cands


# ---------------------------------------------------------------------------
# Query-level verification timing (real query path)
# ---------------------------------------------------------------------------

N_REPEATS = 5


def _clear_all_caches():
    """Clear the cross-query manifest/tree LRU and the chain commitment cache."""
    _MANIFEST_TREE_LRU.clear()
    _COMMITMENT_CACHE.clear()


def _run_query_verification(cands: list[dict]) -> float:
    """Verify one query's candidates exactly as run_query_pdf_ai does; return ms.

    verify_and_filter_candidates creates fresh per-query caches on every call,
    so a repeated call measures a new query that only benefits from the
    cross-query LRU and the commitment cache.
    """
    t0 = time.perf_counter()
    verified, summary = verify_and_filter_candidates(
        cands, fail_closed=True, require_latest=True, base_dir=MANIFEST_DIR
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000
    if len(verified) != len(cands) or not summary["integrity_verified"]:
        statuses = {s.status for s in summary["integrity_statuses"]}
        raise RuntimeError(
            f"Benchmark candidates did not all verify ({len(verified)}/{len(cands)}; "
            f"statuses={statuses}). Timings would be meaningless; is Ganache reachable?"
        )
    return elapsed_ms


def measure_query_verification(cands: list[dict]) -> dict:
    """Cold and warm verification time for one 30-candidate query (median of N_REPEATS).

    cold: all caches cleared, so the query loads the manifest JSON from disk,
          builds the Merkle tree, and makes two chain reads (root for the
          version, latest version for the freshness check).
    warm: the next query for the same document; manifest/tree come from the
          LRU and both chain reads come from the commitment cache.
    """
    cold, warm = [], []
    for _ in range(N_REPEATS):
        _clear_all_caches()
        cold.append(_run_query_verification(cands))
        warm.append(_run_query_verification(cands))
    return {
        "cold30_ms": statistics.median(cold),
        "warm30_ms": statistics.median(warm),
        "cold30_ms_all": [round(x, 4) for x in cold],
        "warm30_ms_all": [round(x, 4) for x in warm],
    }


def measure_breakdown(
    chunks: list[ChunkMetadata],
    vectors: list[np.ndarray],
    tree,
    root: str,
    doc_id: str,
    version: int,
    indices: list[int],
) -> dict:
    """Median per-part costs, so the cold/warm totals can be explained.

    hash_ms_per_cand : recompute chunk hash + float32 vector hash + leaf hash
                       (vector passed as a Python list, as Qdrant returns it)
    proof_ms_per_cand: generate the inclusion proof and check it against the root
    chain_reads_ms   : the two uncached chain reads a cold query makes
    """
    hash_runs, proof_runs, chain_runs = [], [], []
    vec_lists = [vectors[i].tolist() for i in indices]
    for _ in range(N_REPEATS):
        t0 = time.perf_counter()
        for i, vec in zip(indices, vec_lists):
            hash_leaf(hash_chunk(chunks[i]), hash_vector(vec))
        hash_runs.append((time.perf_counter() - t0) * 1000 / len(indices))

        leaf_hashes = tree.levels[0]
        t0 = time.perf_counter()
        for i in indices:
            proof = generate_proof(tree, i)
            assert verify_proof(leaf_hashes[i], proof, root)
        proof_runs.append((time.perf_counter() - t0) * 1000 / len(indices))

        _COMMITMENT_CACHE.clear()
        t0 = time.perf_counter()
        get_commitment(doc_id, version)
        get_commitment(doc_id, None)
        chain_runs.append((time.perf_counter() - t0) * 1000)

    return {
        "hash_ms_per_cand": statistics.median(hash_runs),
        "proof_ms_per_cand": statistics.median(proof_runs),
        "chain_reads_ms": statistics.median(chain_runs),
    }


# ---------------------------------------------------------------------------
# Ganache commits
# ---------------------------------------------------------------------------

def measure_ganache_commits(
    doc_id: str,
    root: str,
    n: int = N_GANACHE_COMMITS,
) -> list[dict]:
    """Commit doc_id with n unique sub-ids and record gasUsed + confirmation time.
    Uses a uuid suffix so IDs are always fresh even on re-runs.
    """
    import uuid
    from integrity.ganache import get_web3
    w3 = get_web3()
    run_id = uuid.uuid4().hex[:8]
    results = []
    for v in range(1, n + 1):
        vid = f"{doc_id}_gas_{run_id}_{v}"
        t0 = time.perf_counter()
        try:
            tx_hash = commit_document(document_id=vid, version=1, merkle_root=root)
            elapsed = time.perf_counter() - t0
            receipt = w3.eth.get_transaction_receipt(tx_hash)
            gas_used = receipt.gasUsed
            results.append({
                "version": v,
                "gasUsed": gas_used,
                "confirmation_time_secs": round(elapsed, 4),
            })
        except Exception as e:
            results.append({
                "version": v,
                "gasUsed": None,
                "confirmation_time_secs": None,
                "error": str(e),
            })
    return results


# ---------------------------------------------------------------------------
# Main benchmark for one document size
# ---------------------------------------------------------------------------

def run_benchmark(size: int) -> dict:
    import uuid
    run_tag = uuid.uuid4().hex[:8]
    doc_id = f"scale_{size}_{run_tag}"
    print(f"\n{'=' * 60}")
    print(f"Benchmarking {size:,} chunks (doc_id={doc_id}) ...")

    # 1. Generate synthetic data
    t_gen = time.perf_counter()
    chunks, vectors = make_synthetic_chunks(size, doc_id)
    gen_time = time.perf_counter() - t_gen
    print(f"  Generated {size:,} chunks in {gen_time:.2f}s")

    # 2. Build commitment (hash + tree)
    commitment, tree, manifest_build_time, tree_build_time = build_commitment(
        chunks, vectors, doc_id
    )
    print(f"  Manifest build (hashing): {manifest_build_time:.4f}s")
    print(f"  Merkle tree build:        {tree_build_time:.4f}s")

    # 3. Write manifest to disk
    manifest_path = write_manifest(commitment, tx_hash=None, base_dir=MANIFEST_DIR)
    file_size_bytes = manifest_path.stat().st_size
    file_size_kb = file_size_bytes / 1024
    print(f"  Manifest size:            {file_size_kb:.1f} KB")

    # 4. Measure manifest load from disk (cold file read)
    manifest_load_s = measure_manifest_load(doc_id, commitment.version)
    print(f"  Manifest load from disk:  {manifest_load_s * 1000:.2f} ms")

    # 5. Commit to Ganache so verification can read the on-chain root
    print("  Committing to Ganache for verification ...")
    t_commit = time.perf_counter()
    tx_hash = commit_document(
        document_id=doc_id,
        version=commitment.version,
        merkle_root=commitment.merkle_root,
    )
    commit_time = time.perf_counter() - t_commit
    print(f"  Committed in {commit_time:.3f}s (tx={tx_hash[:12]}...)")

    # Overwrite manifest with tx_hash so it's fully committed on disk
    manifest_path = write_manifest(commitment, tx_hash=tx_hash, base_dir=MANIFEST_DIR)

    # 6. Pick 30 candidates (fixed seed) and get the proof length from the tree
    rng = random.Random(SEED + 1)
    indices = [rng.randrange(size) for _ in range(N_CANDIDATES)]
    proof_len = len(generate_proof(tree, indices[0]))
    print(f"  Proof length:             {proof_len} steps")

    # 7. Query-level verification, cold vs warm, through the real query path
    cands = build_candidates(chunks, vectors, doc_id, commitment.version, indices)
    qv = measure_query_verification(cands)
    print(f"  30-candidate query cold:  {qv['cold30_ms']:.3f} ms (median of {N_REPEATS})")
    print(f"  30-candidate query warm:  {qv['warm30_ms']:.3f} ms (median of {N_REPEATS})")

    bd = measure_breakdown(chunks, vectors, tree, commitment.merkle_root, doc_id, commitment.version, indices)
    print(f"  Hashing per candidate:    {bd['hash_ms_per_cand']:.4f} ms")
    print(f"  Proof per candidate:      {bd['proof_ms_per_cand']:.4f} ms")
    print(f"  Two chain reads:          {bd['chain_reads_ms']:.3f} ms")

    # 8. Additional Ganache commit metrics (10 txs for small sizes, 1 for 100k)
    n_commits = N_GANACHE_COMMITS if size <= 10_000 else 1
    print(f"  Running {n_commits} extra Ganache commit(s) for gas stats ...")
    ganache_results = measure_ganache_commits(doc_id, commitment.merkle_root, n_commits)
    gas_values = [g["gasUsed"] for g in ganache_results if g.get("gasUsed") is not None]
    conf_times = [g["confirmation_time_secs"] for g in ganache_results if g.get("confirmation_time_secs") is not None]
    if gas_values and conf_times:
        print(f"  gasUsed (median):         {statistics.median(gas_values):,.0f}")
        print(f"  Confirmation (median):    {statistics.median(conf_times):.4f}s")

    result = {
        "size": size,
        "manifest_build_time_s": round(manifest_build_time, 6),
        "tree_build_time_s": round(tree_build_time, 6),
        "manifest_load_s": round(manifest_load_s, 6),
        "file_size_bytes": file_size_bytes,
        "file_size_kb": round(file_size_kb, 2),
        "proof_length": proof_len,
        "n_candidates": N_CANDIDATES,
        "n_repeats": N_REPEATS,
        "cold30_ms": round(qv["cold30_ms"], 4),
        "warm30_ms": round(qv["warm30_ms"], 4),
        "cold30_ms_all": qv["cold30_ms_all"],
        "warm30_ms_all": qv["warm30_ms_all"],
        "hash_ms_per_cand": round(bd["hash_ms_per_cand"], 5),
        "proof_ms_per_cand": round(bd["proof_ms_per_cand"], 5),
        "chain_reads_ms": round(bd["chain_reads_ms"], 4),
        "ganache_commits": ganache_results,
    }

    raw_path = RESULTS_DIR / f"scale_{size}.json"
    with open(raw_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"  Raw results -> {raw_path}")

    return result


# ---------------------------------------------------------------------------
# Table printer
# ---------------------------------------------------------------------------

def print_table(results: list[dict]):
    HDR = (
        f"{'Chunks':>9}  {'Mfst(s)':>8}  {'Tree(s)':>8}  {'Load(ms)':>9}  {'Size(KB)':>9}  "
        f"{'PrfLen':>6}  {'Hash/c(ms)':>10}  {'Prf/c(ms)':>9}  {'Chain(ms)':>9}  "
        f"{'Cold30(ms)':>10}  {'Warm30(ms)':>10}  {'Gas(med)':>9}  {'Conf(s)':>8}"
    )
    width = len(HDR)
    print("\n" + "=" * width)
    print("SCALING BENCHMARK (30-candidate query via verify_and_filter_candidates; medians)")
    print("=" * width)
    print(HDR)
    print("-" * width)
    for r in results:
        gc = r["ganache_commits"]
        gas_values = [g["gasUsed"] for g in gc if g.get("gasUsed") is not None]
        conf_times = [g["confirmation_time_secs"] for g in gc if g.get("confirmation_time_secs") is not None]
        gas_med = f"{statistics.median(gas_values):,.0f}" if gas_values else "N/A"
        conf_med = f"{statistics.median(conf_times):.4f}" if conf_times else "N/A"
        print(
            f"{r['size']:>9,}  {r['manifest_build_time_s']:>8.4f}  {r['tree_build_time_s']:>8.4f}  "
            f"{r['manifest_load_s'] * 1000:>9.2f}  {r['file_size_kb']:>9.1f}  "
            f"{r['proof_length']:>6}  {r['hash_ms_per_cand']:>10.4f}  {r['proof_ms_per_cand']:>9.4f}  "
            f"{r['chain_reads_ms']:>9.3f}  {r['cold30_ms']:>10.3f}  {r['warm30_ms']:>10.3f}  "
            f"{gas_med:>9}  {conf_med:>8}"
        )
    print("=" * width)
    print()
    print("Column notes:")
    print("  Mfst(s)    : hash all chunks+vectors into leaf entries (ingestion-time cost)")
    print("  Tree(s)    : build the Merkle tree from the leaf hashes")
    print("  Load(ms)   : load the manifest JSON from disk once")
    print("  Size(KB)   : manifest JSON size on disk")
    print("  PrfLen     : sibling steps in an inclusion proof (ceil(log2 n))")
    print("  Hash/c(ms) : recompute chunk + vector + leaf hash, per candidate")
    print("  Prf/c(ms)  : generate and check the inclusion proof, per candidate")
    print("  Chain(ms)  : the two uncached chain reads of a cold query")
    print("  Cold30(ms) : one 30-candidate query, all caches cleared (disk + tree + chain)")
    print("  Warm30(ms) : next query for the same document (LRU + commitment cache)")
    print("  Gas(med)   : median gasUsed for commitDocument on Ganache")
    print("  Conf(s)    : median send-to-receipt time on local Ganache")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("BlockRAG Scale Benchmark")
    print(f"Sizes: {DOC_SIZES}")
    print(f"Manifest dir: {MANIFEST_DIR}")
    print(f"Results dir:  {RESULTS_DIR}")

    set_commitment_cache_config(enabled=True, ttl=30.0)

    all_results = []
    for size in DOC_SIZES:
        r = run_benchmark(size)
        all_results.append(r)

    summary_path = RESULTS_DIR / "summary.json"
    with open(summary_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSummary saved to {summary_path}")

    print_table(all_results)
