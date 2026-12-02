import os
import pytest
import pymupdf
from data_loader import extract_pdf_with_page_offsets, load_and_chunk_pdf, cleanup_old_uploads
from integrity.ingest import compute_document_commitment, commit_and_persist
from main import run_ingest_pdf
from custom_types import RAGUpsertResult

def test_compute_document_commitment_empty_chunks_raises():
    """Verify compute_document_commitment raises ValueError on empty chunks."""
    with pytest.raises(ValueError, match="chunk list is empty"):
        compute_document_commitment([], [], "test_empty_doc")

def test_run_ingest_pdf_empty_path_returns_zero(tmp_path):
    """Verify run_ingest_pdf cleanly handles 0-chunk files."""
    empty_pdf = tmp_path / "empty.pdf"
    doc = pymupdf.open()
    doc.new_page() # Blank page with 0 text
    doc.save(str(empty_pdf))
    doc.close()

    result = run_ingest_pdf(str(empty_pdf), source_id="empty.pdf")
    assert isinstance(result, RAGUpsertResult)
    assert result.ingested == 0

def test_cleanup_old_uploads(tmp_path):
    """Verify cleanup_old_uploads removes files older than max_age_seconds."""
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()
    
    old_file = upload_dir / "old.pdf"
    old_file.write_text("dummy pdf content")
    
    # Artificially set mtime to 2 hours ago
    two_hours_ago = os.path.getmtime(str(old_file)) - 7200
    os.utime(str(old_file), (two_hours_ago, two_hours_ago))

    cleanup_old_uploads(str(upload_dir), max_age_seconds=3600)
    assert not old_file.exists()

def test_ocr_blank_page_yields_no_chunk(tmp_path, monkeypatch):
    """A page with no legible content should yield 0 chunks even after OCR fallback,
    not junk/descriptive text mistaken for real content."""
    # Mock Gemini OCR client to return empty result
    from unittest.mock import MagicMock
    mock_client = MagicMock()
    mock_response = MagicMock()
    mock_response.text = ''
    mock_client.models.generate_content.return_value = mock_response
    monkeypatch.setattr('data_loader.get_genai_client', lambda: mock_client)

    blank_pdf = tmp_path / "blank_page.pdf"
    doc = pymupdf.open()
    doc.new_page()  # Completely blank page
    doc.save(str(blank_pdf))
    doc.close()

    chunks = load_and_chunk_pdf(str(blank_pdf), source_id="blank_page.pdf")
    assert len(chunks) == 0
    for chunk in chunks:
        assert "no text visible" not in chunk.child_text.lower()
        assert "no_text_found" not in chunk.child_text.lower()
        assert "blank page" not in chunk.child_text.lower()

    """A page with no legible content should yield 0 chunks even after OCR fallback,
    not junk/descriptive text mistaken for real content."""
    blank_pdf = tmp_path / "blank_page.pdf"
    doc = pymupdf.open()
    doc.new_page()  # Completely blank page
    doc.save(str(blank_pdf))
    doc.close()

    chunks = load_and_chunk_pdf(str(blank_pdf), source_id="blank_page.pdf")
    assert len(chunks) == 0
    for chunk in chunks:
        assert "no text visible" not in chunk.child_text.lower()
        assert "no_text_found" not in chunk.child_text.lower()
        assert "blank page" not in chunk.child_text.lower()
