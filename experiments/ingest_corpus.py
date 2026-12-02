"""Ingests evaluation corpus documents into Qdrant collection and commits roots to Ganache.

Uses collection 'eval_corpus' and manifest folder 'experiments/manifests/' by default.
1. Checks for already committed documents (both on-chain and in manifest_dir) and skips them.
   Exception: committed docs with 0 points in collection are queued for re-ingestion.
2. Audits the collection for points without a committed manifest and deletes leftover points.
   SAFETY RULE: Never deletes points for a source_id that has a committed manifest
   (any manifest in manifest_dir with a commit transaction, PDF present or not).
   Dry run is the default; pass --apply to ingest or delete anything.
   If the chain cannot be reached, the run aborts before changing anything.

Usage:
    PYTHONPATH=. uv run python experiments/ingest_corpus.py            # audit only
    PYTHONPATH=. uv run python experiments/ingest_corpus.py --apply    # ingest
3. Stops cleanly on rate-limit errors (429 / RESOURCE_EXHAUSTED) without retrying other docs into the limit.
4. Preserves and updates results/corpus/ingest.csv.
"""

import os
import sys
import time
import csv
import json
from pathlib import Path
from collections import Counter

# Add project root to path
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from vector_db import get_qdrant_client, QdrantStorage
from integrity.contract import get_commitment


class ChainCheckError(RuntimeError):
    """The chain could not be queried, so commitment status is unknown.

    Raised instead of returning "not committed": treating an unreachable chain
    as "not committed" previously caused committed documents to be re-ingested
    and lose their points when embedding then hit the rate limit.
    """


def _manifest_version(path: Path) -> int:
    try:
        return int(path.stem.rsplit("__v", 1)[1])
    except (IndexError, ValueError):
        return -1


def is_already_committed(doc_id: str, source_id: str, manifest_dir: Path) -> tuple[bool, int, int]:
    """Check if document has a manifest in manifest_dir and commitment on chain.
    Returns (committed, version, chunks).

    Raises ChainCheckError if the chain cannot be reached or returns an error,
    so callers never mistake "unknown" for "not committed".
    """
    manifest_candidates = (
        list(manifest_dir.glob(f"{doc_id}__v*.json"))
        + list(manifest_dir.glob(f"{source_id}__v*.json"))
    )
    if not manifest_candidates:
        return False, 0, 0

    # Pick the highest version numerically (string sort puts v10 before v2).
    latest_m = max(manifest_candidates, key=_manifest_version)
    with open(latest_m, "r", encoding="utf-8") as f:
        m_data = json.load(f)
    version = m_data.get("version", 1)
    root = m_data.get("merkle_root")
    tx = m_data.get("committed_tx_hash") or m_data.get("tx_hash")
    chunks = len(m_data.get("leaves", []))
    if not tx or not root:
        return False, 0, 0

    try:
        c = get_commitment(doc_id, version)
    except Exception as e:
        raise ChainCheckError(
            f"Could not check the on-chain commitment for '{doc_id}' v{version}: {e}"
        ) from e

    if c is not None and c.merkle_root.lower() == root.lower():
        return True, version, chunks
    return False, 0, 0


def committed_sources_from_manifests(manifest_dir: Path) -> set[str]:
    """source_ids of every manifest that records a commit transaction.

    Used as the protected set for clean-up, so a committed document's points
    are never deleted even if its PDF is no longer in the docs folder.
    """
    protected: set[str] = set()
    if not manifest_dir.exists():
        return protected
    for path in manifest_dir.glob("*__v*.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not (data.get("committed_tx_hash") or data.get("tx_hash")):
            continue
        doc_id = data.get("document_id") or path.stem.rsplit("__v", 1)[0]
        protected.add(doc_id[4:] if doc_id.startswith("doc_") else doc_id)
    return protected


def cleanup_leftover_points(
    collection: str,
    committed_sources: set[str],
    dry_run: bool = True,
) -> list[str]:
    """Find source_ids in collection that have points but NO committed manifest; optionally delete them.

    SAFETY: Never deletes points for any source_id in committed_sources (committed manifest exists).

    Args:
        collection: Qdrant collection name.
        committed_sources: Set of source_id strings that have committed manifests.
            Points for these source_ids are NEVER deleted.
        dry_run: If True (default), only print what would be deleted; never delete.

    Returns:
        List of source_ids that were (or would be) deleted.
    """
    client = get_qdrant_client()
    if not client.collection_exists(collection):
        return []

    counts: Counter = Counter()
    offset = None
    while True:
        points, next_offset = client.scroll(
            collection_name=collection,
            limit=200,
            offset=offset,
            with_payload=["source_id", "source"],
            with_vectors=False,
        )
        for p in points:
            src = p.payload.get("source_id") or p.payload.get("source")
            if src:
                counts[src] += 1
        if next_offset is None:
            break
        offset = next_offset

    mode_label = "[DRY-RUN]" if dry_run else "[DELETE]"
    print(f"\n--- Qdrant Collection Audit ('{collection}') {mode_label} ---")

    storage = QdrantStorage(collection=collection)
    leftover_found = False
    deleted_sources: list[str] = []

    for src, cnt in sorted(counts.items()):
        if src in committed_sources:
            # Safety guard: never touch committed sources
            print(f"[Audit] SAFE (committed manifest): '{src}' — {cnt} points. Not touched.")
        else:
            leftover_found = True
            if dry_run:
                print(
                    f"[Audit] {mode_label} Would delete {cnt} points for uncommitted source '{src}'."
                )
            else:
                print(
                    f"[Audit] {mode_label} Deleting {cnt} points for uncommitted source '{src}'..."
                )
                storage.delete_by_document(source_id=src, document_id=f"doc_{src}")
            deleted_sources.append(src)

    if not leftover_found:
        print("[Audit] No uncommitted leftover points found in collection.")
    print("--------------------------------------------------\n")
    return deleted_sources


def count_points_per_source(collection: str) -> Counter:
    """Count how many Qdrant points exist per source_id in the collection."""
    client = get_qdrant_client()
    if not client.collection_exists(collection):
        return Counter()
    counts: Counter = Counter()
    offset = None
    while True:
        points, next_offset = client.scroll(
            collection_name=collection,
            limit=200,
            offset=offset,
            with_payload=["source_id", "source"],
            with_vectors=False,
        )
        for p in points:
            src = p.payload.get("source_id") or p.payload.get("source")
            if src:
                counts[src] += 1
        if next_offset is None:
            break
        offset = next_offset
    return counts


def ingest_corpus(
    docs_dir: Path | str = "experiments/corpus/docs",
    collection: str = "eval_corpus",
    manifest_dir: Path | str = "experiments/manifests",
    output_csv: Path | str = "results/corpus/ingest.csv",
    dry_run: bool = True,
):
    """Main ingestion orchestration.

    Args:
        docs_dir: Folder containing PDF files to ingest.
        collection: Qdrant collection name.
        manifest_dir: Folder for integrity manifests.
        output_csv: Path to progress CSV.
        dry_run: If True, only audit and report; never delete or ingest.
    """
    docs_path = Path(docs_dir)
    manifest_path = Path(manifest_dir)
    csv_path = Path(output_csv)

    manifest_path.mkdir(parents=True, exist_ok=True)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    pdf_files = sorted(
        [f for f in docs_path.iterdir() if f.is_file() and f.suffix.lower() == ".pdf"]
    ) if docs_path.exists() else []

    if not pdf_files:
        print(f"No PDF files found in {docs_path}")
        return

    print(f"Found {len(pdf_files)} PDF files in corpus.")

    # 1. Check existing committed documents + count current Qdrant points
    point_counts = count_points_per_source(collection)

    committed_sources: set[str] = set()
    skipped_docs: list[dict] = []
    pending_files: list[Path] = []
    reingest_sources: set[str] = set()

    # Every source with a committed manifest is protected from clean-up,
    # whether or not its PDF is still in the docs folder.
    committed_sources |= committed_sources_from_manifests(manifest_path)

    for pdf_file in pdf_files:
        source_id = pdf_file.name
        doc_id = f"doc_{source_id}"
        try:
            committed, version, chunks = is_already_committed(doc_id, source_id, manifest_path)
        except ChainCheckError as err:
            print(f"\n[ABORT] {err}")
            print("[ABORT] Chain status is unknown, so nothing was ingested or deleted. "
                  "Check that Ganache is running and reachable, then rerun.")
            return

        if committed:
            committed_sources.add(source_id)
            pts = point_counts.get(source_id, 0)

            if pts == 0:
                # Committed manifest but no points in collection → queue for re-ingestion
                reingest_sources.add(source_id)
                pending_files.append(pdf_file)
                print(
                    f"[Re-ingest] {source_id}: committed (v{version}, {chunks} chunks) "
                    f"but 0 points in '{collection}' — queued for re-ingestion."
                )
            else:
                skipped_docs.append(
                    {
                        "file_name": source_id,
                        "chunks": chunks,
                        "version": version,
                        "committed": "yes",
                        "ingestion_time": 0.0,
                    }
                )
                print(
                    f"[Skip] {source_id}: already committed (v{version}, {chunks} chunks, "
                    f"{pts} points in collection)."
                )
        else:
            pending_files.append(pdf_file)

    # 2. Audit and clean leftover points for uncommitted documents
    #    SAFETY: committed_sources is passed so they are never touched.
    deleted_sources = cleanup_leftover_points(collection, committed_sources, dry_run=dry_run)

    print(f"Pending documents to ingest: {len(pending_files)} / {len(pdf_files)}")
    if dry_run:
        print(
            "[DRY-RUN] Would ingest:"
        )
        for f in pending_files:
            label = " (re-ingest, 0 points)" if f.name in reingest_sources else " (never ingested)"
            print(f"  {f.name}{label}")
        print(f"[DRY-RUN] Would delete points for {len(deleted_sources)} uncommitted source(s): "
              f"{deleted_sources or 'none'}")
        print("[DRY-RUN] No changes made.")
        return

    # Lazy import to avoid circular issues when only auditing
    from main import run_ingest_pdf  # noqa: PLC0415

    # Load existing CSV records if any, or start with skipped docs
    records_dict: dict[str, dict] = {r["file_name"]: r for r in skipped_docs}
    if csv_path.exists():
        try:
            with open(csv_path, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    fn = row.get("file_name")
                    if fn not in records_dict:
                        records_dict[fn] = {
                            "file_name": fn,
                            "chunks": int(row.get("chunks", 0)),
                            "version": int(row.get("version", 0)),
                            "committed": row.get("committed", "failed"),
                            "ingestion_time": float(row.get("ingestion_time", 0.0)),
                        }
        except Exception as e:
            print(f"Warning: could not read existing CSV: {e}")

    rate_limit_encountered = False

    for idx, pdf_file in enumerate(pending_files, start=1):
        file_name = pdf_file.name
        source_id = file_name
        doc_id = f"doc_{source_id}"

        print(f"\n[{idx}/{len(pending_files)}] Ingesting {file_name}...")
        t0 = time.time()

        try:
            res = run_ingest_pdf(
                str(pdf_file),
                source_id=source_id,
                collection=collection,
                manifest_dir=manifest_path,
            )
            elapsed = time.time() - t0
            chunks_count = res.ingested

            # Verify manifest
            committed, version, chunks_m = is_already_committed(doc_id, source_id, manifest_path)
            committed_str = "yes" if committed else "no"

            records_dict[file_name] = {
                "file_name": file_name,
                "chunks": chunks_count,
                "version": version,
                "committed": committed_str,
                "ingestion_time": round(elapsed, 3),
            }
            print(
                f"    -> Done in {elapsed:.2f}s | Chunks: {chunks_count} | "
                f"Version: {version} | Committed: {committed_str}"
            )

            # Sleep slightly between docs
            time.sleep(2.0)

        except Exception as exc:
            elapsed = time.time() - t0
            err_str = str(exc)
            print(f"    -> FAILED in {elapsed:.2f}s: {err_str}")

            records_dict[file_name] = {
                "file_name": file_name,
                "chunks": 0,
                "version": 0,
                "committed": "failed",
                "ingestion_time": round(elapsed, 3),
            }

            # Check if rate-limit error
            if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str or "quota" in err_str.lower():
                print("\n[Rate Limit Detected] Hit Gemini API rate/quota limit. Halting execution cleanly.")
                rate_limit_encountered = True
                remaining = len(pending_files) - idx
                print(f"{remaining} documents remain pending.")
                break

    # Save all updated records sorted by file_name
    fieldnames = ["file_name", "chunks", "version", "committed", "ingestion_time"]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for fn in sorted(records_dict.keys()):
            writer.writerow(records_dict[fn])

    print(f"\nProgress saved to {csv_path}")

    # Summary
    all_committed = [r for r in records_dict.values() if r["committed"] == "yes"]
    failed_docs = [r for r in records_dict.values() if r["committed"] != "yes"]
    print(f"Summary: {len(all_committed)} committed, {len(failed_docs)} uncommitted / pending.")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Ingest evaluation corpus.")
    parser.add_argument(
        "--apply",
        action="store_true",
        default=False,
        help="Actually ingest and delete. Without this flag the script only audits (dry run).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Audit only (the default; kept for backwards compatibility).",
    )
    parser.add_argument("--docs-dir", default="experiments/corpus/docs")
    parser.add_argument("--collection", default="eval_corpus")
    parser.add_argument("--manifest-dir", default="experiments/manifests")
    parser.add_argument("--output-csv", default="results/corpus/ingest.csv")
    args = parser.parse_args()

    ingest_corpus(
        docs_dir=args.docs_dir,
        collection=args.collection,
        manifest_dir=args.manifest_dir,
        output_csv=args.output_csv,
        dry_run=not args.apply or args.dry_run,
    )
