"""
tests/test_safe_reingest.py

Regression tests for the data-loss bug where committed documents ended up with
0 points in Qdrant:
  1. run_ingest_pdf used to delete a document's points before embedding, so an
     embedding failure (429 rate limit) left the document empty.
  2. experiments/ingest_corpus.py treated a chain error as "not committed",
     which queued committed documents for re-ingestion.

All Qdrant, Gemini and chain calls are mocked; no live services are needed.
"""

import json
import sys
from collections import Counter
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from custom_types import ChunkMetadata  # noqa: E402


def _make_chunks(source_id: str, n: int, version: int = 2) -> list[ChunkMetadata]:
    return [
        ChunkMetadata(
            document_id=f"doc_{source_id}",
            version=version,
            parent_id="parent_000",
            child_id=f"child_000_{i:02d}",
            parent_index=0,
            child_index=i,
            page_numbers=[1],
            source_id=source_id,
            parent_text="Parent text.",
            child_text=f"Child text {i}.",
        )
        for i in range(n)
    ]


def _write_manifest(manifest_dir: Path, source_id: str, version: int, committed: bool = True) -> Path:
    manifest_dir.mkdir(parents=True, exist_ok=True)
    path = manifest_dir / f"doc_{source_id}__v{version}.json"
    path.write_text(json.dumps({
        "document_id": f"doc_{source_id}",
        "version": version,
        "merkle_root": "a" * 64,
        "committed_tx_hash": ("0x" + "b" * 64) if committed else None,
        "leaves": [{"child_id": "child_000_00", "leaf_index": 0, "leaf_hash": "c" * 64}],
    }))
    return path


# ---------------------------------------------------------------------------
# run_ingest_pdf: never leave a document empty
# ---------------------------------------------------------------------------

class TestRunIngestPdfOrdering:

    def test_embedding_failure_leaves_existing_points_untouched(self):
        """A 429 during embedding must not delete or overwrite any existing points."""
        import main

        source_id = "warfarin.pdf"
        store = MagicMock()

        with patch.object(main, "get_next_document_version", return_value=2), \
             patch.object(main, "load_and_chunk_pdf", return_value=_make_chunks(source_id, 120)), \
             patch.object(main, "QdrantStorage", return_value=store), \
             patch.object(main, "embed_texts", side_effect=RuntimeError("429 RESOURCE_EXHAUSTED")), \
             patch.object(main, "commit_and_persist") as commit:
            with pytest.raises(RuntimeError, match="429"):
                main.run_ingest_pdf("ignored.pdf", source_id=source_id, collection="eval_corpus")

        store.upsert.assert_not_called()
        store.delete_stale_points.assert_not_called()
        store.delete_by_document.assert_not_called()
        commit.assert_not_called()

    def test_embedding_failure_on_later_batch_still_changes_nothing(self):
        """Even if the first batches embed fine, nothing is written until all are embedded."""
        import main

        source_id = "digoxin.pdf"
        store = MagicMock()
        calls = {"n": 0}

        def flaky_embed(texts, task_type="RETRIEVAL_DOCUMENT"):
            calls["n"] += 1
            if calls["n"] == 3:
                raise RuntimeError("429 RESOURCE_EXHAUSTED")
            return [[0.1] * 4 for _ in texts]

        with patch.object(main, "get_next_document_version", return_value=2), \
             patch.object(main, "load_and_chunk_pdf", return_value=_make_chunks(source_id, 150)), \
             patch.object(main, "QdrantStorage", return_value=store), \
             patch.object(main, "embed_texts", side_effect=flaky_embed), \
             patch.object(main, "commit_and_persist"):
            with pytest.raises(RuntimeError, match="429"):
                main.run_ingest_pdf("ignored.pdf", source_id=source_id, collection="eval_corpus")

        store.upsert.assert_not_called()
        store.delete_stale_points.assert_not_called()

    def test_success_upserts_everything_before_deleting_stale_points(self):
        """Stale-point deletion runs once, after every upsert, keeping exactly the new IDs."""
        import uuid
        import main

        source_id = "lithium_lithobid.pdf"
        chunks = _make_chunks(source_id, 120)
        store = MagicMock()
        order: list[str] = []
        store.upsert.side_effect = lambda *a, **k: order.append("upsert")
        store.delete_stale_points.side_effect = lambda *a, **k: order.append("delete_stale")

        commit_result = MagicMock(version=2, merkle_root="a" * 64, committed=True,
                                  tx_hash="0x1", manifest_path="m.json")

        with patch.object(main, "get_next_document_version", return_value=2), \
             patch.object(main, "load_and_chunk_pdf", return_value=chunks), \
             patch.object(main, "QdrantStorage", return_value=store), \
             patch.object(main, "embed_texts", side_effect=lambda t, task_type=None: [[0.1] * 4 for _ in t]), \
             patch.object(main, "commit_and_persist", return_value=commit_result):
            res = main.run_ingest_pdf("ignored.pdf", source_id=source_id, collection="eval_corpus")

        assert res.ingested == 120
        assert order[-1] == "delete_stale"
        assert order.count("delete_stale") == 1
        assert order.count("upsert") == 3  # 120 chunks / batch size 50
        store.delete_by_document.assert_not_called()

        expected_ids = [str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source_id}:{c.child_id}")) for c in chunks]
        kwargs = store.delete_stale_points.call_args.kwargs
        assert kwargs["source_id"] == source_id
        assert kwargs["keep_ids"] == expected_ids


# ---------------------------------------------------------------------------
# experiments/ingest_corpus.py: unknown chain state must abort
# ---------------------------------------------------------------------------

class TestIngestCorpusChainSafety:

    def test_chain_error_raises_instead_of_reporting_uncommitted(self, tmp_path):
        from experiments.ingest_corpus import ChainCheckError, is_already_committed

        manifest_dir = tmp_path / "manifests"
        _write_manifest(manifest_dir, "furosemide.pdf", 1)

        with patch("experiments.ingest_corpus.get_commitment",
                   side_effect=ConnectionError("connection refused")):
            with pytest.raises(ChainCheckError):
                is_already_committed("doc_furosemide.pdf", "furosemide.pdf", manifest_dir)

    def test_chain_unreachable_aborts_run_before_any_change(self, tmp_path):
        """With the chain down, the run stops: no clean-up, no ingestion."""
        from experiments.ingest_corpus import ingest_corpus

        docs_dir = tmp_path / "docs"
        docs_dir.mkdir()
        (docs_dir / "furosemide.pdf").write_bytes(b"%PDF-1.4 stub")
        manifest_dir = tmp_path / "manifests"
        _write_manifest(manifest_dir, "furosemide.pdf", 1)

        with patch("experiments.ingest_corpus.get_commitment",
                   side_effect=ConnectionError("connection refused")), \
             patch("experiments.ingest_corpus.count_points_per_source", return_value=Counter()), \
             patch("experiments.ingest_corpus.cleanup_leftover_points") as cleanup:
            ingest_corpus(
                docs_dir=docs_dir,
                collection="eval_corpus",
                manifest_dir=manifest_dir,
                output_csv=tmp_path / "ingest.csv",
                dry_run=False,
            )

        cleanup.assert_not_called()
        assert not (tmp_path / "ingest.csv").exists()

    def test_committed_manifest_without_pdf_is_still_protected(self, tmp_path):
        from experiments.ingest_corpus import committed_sources_from_manifests

        manifest_dir = tmp_path / "manifests"
        _write_manifest(manifest_dir, "alogliptin_metformin.pdf", 1, committed=True)
        _write_manifest(manifest_dir, "never_committed.pdf", 1, committed=False)

        protected = committed_sources_from_manifests(manifest_dir)
        assert "alogliptin_metformin.pdf" in protected
        assert "never_committed.pdf" not in protected

    def test_latest_manifest_chosen_numerically(self, tmp_path):
        """v10 must win over v2 (a plain string sort would pick v2)."""
        from experiments.ingest_corpus import is_already_committed

        manifest_dir = tmp_path / "manifests"
        _write_manifest(manifest_dir, "warfarin.pdf", 2)
        _write_manifest(manifest_dir, "warfarin.pdf", 10)

        seen = {}

        def fake_get_commitment(doc_id, version):
            seen["version"] = version
            return MagicMock(merkle_root="a" * 64)

        with patch("experiments.ingest_corpus.get_commitment", side_effect=fake_get_commitment):
            committed, version, _ = is_already_committed("doc_warfarin.pdf", "warfarin.pdf", manifest_dir)

        assert committed is True
        assert version == 10
        assert seen["version"] == 10

    def test_default_is_dry_run(self, tmp_path):
        """Calling ingest_corpus without dry_run must not delete or ingest anything."""
        from experiments.ingest_corpus import ingest_corpus

        docs_dir = tmp_path / "docs"
        docs_dir.mkdir()
        (docs_dir / "new_doc.pdf").write_bytes(b"%PDF-1.4 stub")
        manifest_dir = tmp_path / "manifests"

        with patch("experiments.ingest_corpus.count_points_per_source", return_value=Counter()), \
             patch("experiments.ingest_corpus.cleanup_leftover_points", return_value=[]) as cleanup:
            ingest_corpus(
                docs_dir=docs_dir,
                collection="eval_corpus",
                manifest_dir=manifest_dir,
                output_csv=tmp_path / "ingest.csv",
            )

        assert cleanup.call_args.kwargs["dry_run"] is True
        assert not (tmp_path / "ingest.csv").exists()
