import pytest

from rag.document_loader import chunk_text, load_documents
from rag.prompts import build_user_prompt


def test_chunking_returns_multiple_chunks():
    text = " ".join(["banking"] * 2000)
    assert len(chunk_text(text, 100, 20)) > 1


@pytest.mark.parametrize(
    ("chunk_size", "overlap"),
    [(0, 0), (100, -1), (100, 100)],
)
def test_chunking_rejects_invalid_window(chunk_size, overlap):
    with pytest.raises(ValueError):
        chunk_text("banking policy", chunk_size, overlap)


def test_prompt_contains_question_and_source():
    prompt = build_user_prompt(
        "What is the limit?",
        [{"source": "policy.md", "chunk": 1, "text": "Limit is INR 50,000."}],
    )
    assert "What is the limit?" in prompt
    assert "policy.md" in prompt
    assert "Chunk: 1" in prompt


def test_loader_preserves_relative_source_paths(tmp_path):
    nested_directory = tmp_path / "nested"
    nested_directory.mkdir()
    (nested_directory / "policy.md").write_text("Synthetic policy text", encoding="utf-8")

    documents = load_documents(tmp_path)

    assert documents == [{"source": "nested/policy.md", "text": "Synthetic policy text"}]
