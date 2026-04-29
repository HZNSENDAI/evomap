"""Unit tests for entity extraction and canonicalization."""

import pytest
from evomap.extraction.entities import _canonicalize


@pytest.mark.parametrize("raw,expected", [
    ("GraphRAG", "graphrag"),
    ("Knowledge Graph", "knowledge_graph"),
    ("GPT-4o", "gpt-4o"),
    ("  BERT (Bidirectional Encoder)  ", "bert_bidirectional_encoder"),
    ("Meta's LLaMA 3", "metas_llama_3"),
])
def test_canonicalize(raw, expected):
    assert _canonicalize(raw) == expected


def test_canonicalize_strips_special_chars():
    result = _canonicalize("RAG! (Retrieval-Augmented Generation)")
    assert "!" not in result
    assert "(" not in result
    assert ")" not in result
