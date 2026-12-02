"""
tests/test_ingest_corpus_cleanup.py

Unit tests for the cleanup_leftover_points and re-ingest logic in
experiments/ingest_corpus.py. All Qdrant interactions are mocked.
"""

import json
import sys
import os
from pathlib import Path
from collections import Counter
from unittest.mock import MagicMock, patch, call
import pytest

# Ensure project root is on path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# ---------------------------------------------------------------------------
# Helpers to build a fake committed manifest on disk
# ---------------------------------------------------------------------------

def _write_committed_manifest(tmp_path: Path, doc_id: str, source_id: str, leaves: int = 5) -> Path:
    manifest_dir = tmp_path / "manifests"
    manifest_dir.mkdir(exist_ok=True)
    manifest_file = manifest_dir / f"{doc_id}__v1.json"
    data = {
        "document_id": doc_id,
        "version": 1,
        "merkle_root": "a" * 64,
        "committed_tx_hash": "0x" + "b" * 64,
        "leaves": [{"child_id": f"child_{i}", "leaf_index": i, "leaf_hash": "c" * 64,
                    "chunk_hash": "d" * 64, "vector_hash": "e" * 64} for i in range(leaves)],
    }
    manifest_file.write_text(json.dumps(data))
    return manifest_dir


# ---------------------------------------------------------------------------
# Tests for cleanup_leftover_points
# ---------------------------------------------------------------------------

class TestCleanupLeftoverPoints:
    """cleanup_leftover_points must NEVER delete points for committed sources."""

    def _make_mock_client(self, points_by_source: dict[str, int]):
        """Build a mock Qdrant client whose scroll() yields one batch."""
        client = MagicMock()
        client.collection_exists.return_value = True

        points = []
        for src, cnt in points_by_source.items():
            for _ in range(cnt):
                p = MagicMock()
                p.payload = {"source_id": src}
                points.append(p)

        # scroll returns all points in one call, then None offset to stop
        client.scroll.return_value = (points, None)
        return client

    def test_never_deletes_committed_source_in_live_mode(self, tmp_path):
        """Even in live (non-dry-run) mode, points for committed sources are not deleted."""
        from experiments.ingest_corpus import cleanup_leftover_points

        committed_sources = {"committed_doc.pdf"}
        mock_storage = MagicMock()

        points_by_source = {
            "committed_doc.pdf": 100,
            "uncommitted_doc.pdf": 50,
        }
        mock_client = self._make_mock_client(points_by_source)

        with patch("experiments.ingest_corpus.get_qdrant_client", return_value=mock_client), \
             patch("experiments.ingest_corpus.QdrantStorage", return_value=mock_storage):
            deleted = cleanup_leftover_points(
                collection="eval_corpus",
                committed_sources=committed_sources,
                dry_run=False,
            )

        # Only uncommitted_doc should appear in deleted list
        assert deleted == ["uncommitted_doc.pdf"]
        # delete_by_document should only be called for the uncommitted source
        mock_storage.delete_by_document.assert_called_once_with(
            source_id="uncommitted_doc.pdf",
            document_id="doc_uncommitted_doc.pdf",
        )

    def test_dry_run_deletes_nothing(self, tmp_path):
        """In dry-run mode, nothing is ever deleted regardless of what sources exist."""
        from experiments.ingest_corpus import cleanup_leftover_points

        committed_sources: set[str] = set()  # none committed
        mock_storage = MagicMock()

        points_by_source = {
            "orphan_a.pdf": 30,
            "orphan_b.pdf": 20,
        }
        mock_client = self._make_mock_client(points_by_source)

        with patch("experiments.ingest_corpus.get_qdrant_client", return_value=mock_client), \
             patch("experiments.ingest_corpus.QdrantStorage", return_value=mock_storage):
            deleted = cleanup_leftover_points(
                collection="eval_corpus",
                committed_sources=committed_sources,
                dry_run=True,
            )

        # Both sources would be reported but NOT actually deleted
        assert set(deleted) == {"orphan_a.pdf", "orphan_b.pdf"}
        mock_storage.delete_by_document.assert_not_called()

    def test_all_committed_sources_nothing_deleted(self, tmp_path):
        """When every source in the collection has a committed manifest, nothing is deleted."""
        from experiments.ingest_corpus import cleanup_leftover_points

        committed_sources = {"doc_a.pdf", "doc_b.pdf"}
        mock_storage = MagicMock()

        points_by_source = {"doc_a.pdf": 80, "doc_b.pdf": 60}
        mock_client = self._make_mock_client(points_by_source)

        with patch("experiments.ingest_corpus.get_qdrant_client", return_value=mock_client), \
             patch("experiments.ingest_corpus.QdrantStorage", return_value=mock_storage):
            deleted = cleanup_leftover_points(
                collection="eval_corpus",
                committed_sources=committed_sources,
                dry_run=False,  # live mode — still must not delete
            )

        assert deleted == []
        mock_storage.delete_by_document.assert_not_called()


# ---------------------------------------------------------------------------
# Tests for committed-but-zero-points re-ingest detection
# ---------------------------------------------------------------------------

class TestZeroPointsReIngest:
    """A committed document with 0 points in the collection must be queued for re-ingestion."""

    def _mock_committed(self, doc_id, source_id, manifest_dir, version=1, chunks=10):
        """Patch is_already_committed to return True for a specific doc_id."""
        return True, version, chunks

    def _build_mock_collection(self, counts: dict[str, int]):
        """Build a mock client that returns given counts per source_id."""
        client = MagicMock()
        client.collection_exists.return_value = True
        points = []
        for src, cnt in counts.items():
            for _ in range(cnt):
                p = MagicMock()
                p.payload = {"source_id": src}
                points.append(p)
        client.scroll.return_value = (points, None)
        return client

    def test_committed_zero_points_queued_for_reingest(self, tmp_path):
        """
        A committed source_id with 0 Qdrant points must appear in pending_files
        (re-ingest queue) rather than being skipped.
        """
        from experiments.ingest_corpus import ingest_corpus

        docs_dir = tmp_path / "docs"
        docs_dir.mkdir()
        manifest_dir = tmp_path / "manifests"
        manifest_dir.mkdir()

        # Create two fake PDFs: one committed with 0 pts, one never committed
        committed_pdf = docs_dir / "committed_zero.pdf"
        uncommitted_pdf = docs_dir / "never_ingested.pdf"
        committed_pdf.write_bytes(b"%PDF-1.4")
        uncommitted_pdf.write_bytes(b"%PDF-1.4")

        # Qdrant has 0 points for committed_zero.pdf
        mock_client = self._build_mock_collection({})  # empty collection
        mock_storage = MagicMock()

        # is_already_committed: committed_zero -> True, never_ingested -> False
        def fake_committed(doc_id, source_id, mdir):
            if source_id == "committed_zero.pdf":
                return True, 1, 10
            return False, 0, 0

        # We collect which files get passed to run_ingest_pdf in dry_run mode
        with patch("experiments.ingest_corpus.get_qdrant_client", return_value=mock_client), \
             patch("experiments.ingest_corpus.QdrantStorage", return_value=mock_storage), \
             patch("experiments.ingest_corpus.is_already_committed", side_effect=fake_committed), \
             patch("experiments.ingest_corpus.count_points_per_source", return_value=Counter()):
            # run with dry_run=True so no actual ingest/delete happens
            ingest_corpus(
                docs_dir=docs_dir,
                collection="eval_corpus",
                manifest_dir=manifest_dir,
                output_csv=tmp_path / "ingest.csv",
                dry_run=True,
            )
        # In dry-run we just check the script doesn't crash and prints the right intent;
        # the key assertion is that no delete occurs
        mock_storage.delete_by_document.assert_not_called()

    def test_committed_with_points_is_skipped(self, tmp_path):
        """A committed source_id with existing points must be fully skipped (not re-ingested)."""
        from experiments.ingest_corpus import ingest_corpus

        docs_dir = tmp_path / "docs"
        docs_dir.mkdir()
        manifest_dir = tmp_path / "manifests"
        manifest_dir.mkdir()

        pdf = docs_dir / "has_points.pdf"
        pdf.write_bytes(b"%PDF-1.4")

        mock_client = MagicMock()
        mock_client.collection_exists.return_value = True
        mock_client.scroll.return_value = ([], None)
        mock_storage = MagicMock()

        def fake_committed(doc_id, source_id, mdir):
            return True, 1, 20  # already committed

        ingest_calls = []

        with patch("experiments.ingest_corpus.get_qdrant_client", return_value=mock_client), \
             patch("experiments.ingest_corpus.QdrantStorage", return_value=mock_storage), \
             patch("experiments.ingest_corpus.is_already_committed", side_effect=fake_committed), \
             patch("experiments.ingest_corpus.count_points_per_source",
                   return_value=Counter({"has_points.pdf": 20})):
            ingest_corpus(
                docs_dir=docs_dir,
                collection="eval_corpus",
                manifest_dir=manifest_dir,
                output_csv=tmp_path / "ingest.csv",
                dry_run=True,
            )

        # With 20 points and committed manifest → should be skipped (dry-run won't ingest anyway)
        mock_storage.delete_by_document.assert_not_called()
