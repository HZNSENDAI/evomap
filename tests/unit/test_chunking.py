"""Unit tests for PDF chunking logic."""

import pytest
from evomap.ingestion.pdf import PDFIngestor


def test_basic_chunking():
    ingestor = PDFIngestor()
    text = "\n\n".join([f"Paragraph {i}. " + "word " * 50 for i in range(20)])
    chunks = list(ingestor._chunk(text))
    assert len(chunks) > 1
    # Each chunk should be below the target token ceiling
    for chunk in chunks:
        word_count = len(chunk.split())
        assert word_count <= 700  # generous upper bound with overlap


def test_short_text_single_chunk():
    ingestor = PDFIngestor()
    text = "Short text that fits in one chunk easily."
    chunks = list(ingestor._chunk(text))
    assert len(chunks) == 1


def test_empty_text():
    ingestor = PDFIngestor()
    chunks = list(ingestor._chunk(""))
    assert chunks == []
