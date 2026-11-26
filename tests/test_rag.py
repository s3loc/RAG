from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from ask import answer_question
from rag.answer import parse_citations
from rag.chunking import chunk_page


def test_citation_parsing_keeps_first_use_order():
    answer = "One claim [3]. Another [1]. The first source again [3]."
    assert parse_citations(answer, 5) == (answer, [3, 1])


def test_out_of_range_markers_are_removed(capsys):
    answer, cited = parse_citations("One claim [1] [6]. Another [0].", 5)
    assert answer == "One claim [1]. Another."
    assert cited == [1]
    warnings = capsys.readouterr().err
    assert "out-of-range citation [6]" in warnings
    assert "out-of-range citation [0]" in warnings


def test_below_threshold_does_not_call_chat():
    client = Mock()
    client.embeddings.create.return_value.data = [SimpleNamespace(index=0, embedding=[0, 1])]
    chunks = chunk_page("Delivery terms.", "terms.pdf", 1)
    result = answer_question(client, "What is the warranty?", np.array([[1, 0]]), chunks)
    assert result == "No relevant source found."
    client.embeddings.create.assert_called_once()
    client.chat.completions.create.assert_not_called()


def test_chunking_preserves_page_numbers():
    chunks = chunk_page("a" * 1250, "terms.pdf", 3)
    assert [chunk["page"] for chunk in chunks] == [3, 3]
    assert [chunk["chunk_id"] for chunk in chunks] == ["terms.pdf:3:1", "terms.pdf:3:2"]
    assert [len(chunk["text"]) for chunk in chunks] == [800, 550]


def test_answer_lists_only_the_cited_passage():
    client = Mock()
    client.embeddings.create.return_value.data = [SimpleNamespace(index=0, embedding=[1, 0])]
    client.chat.completions.create.return_value.choices = [
        SimpleNamespace(message=SimpleNamespace(content="Opened items have seven days [2]."))
    ]
    chunks = chunk_page("Opened items: seven days.", "returns.pdf", 2)
    chunks += chunk_page("Standard returns: fourteen days.", "terms.pdf", 3)
    result = answer_question(client, "What about opened items?", np.array([[0, 1], [1, 0]]), chunks)
    assert result == (
        'Answer: Opened items have seven days [2].\n\n'
        'Sources:\n[2] returns.pdf, p.2 - "Opened items: seven days."'
    )
