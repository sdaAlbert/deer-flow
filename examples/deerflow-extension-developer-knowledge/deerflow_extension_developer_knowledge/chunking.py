"""Token-aware LlamaIndex chunking for the selected embedding model."""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any


def split_sentences(text: str) -> list[str]:
    """Split paragraphs without downloading or reading NLTK data files."""
    parts = re.split(r"\n{2,}|(?<=[.!?。！？])\s+", text)
    return [part.strip() for part in parts if part.strip()]


def load_embedding_tokenizer(model_name: str, *, cache_dir: str | None = None, revision: str | None = None):
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("Install transformers to load the embedding model tokenizer") from exc

    kwargs: dict[str, Any] = {"trust_remote_code": False}
    if cache_dir:
        kwargs["cache_dir"] = cache_dir
    if revision:
        kwargs["revision"] = revision
    return AutoTokenizer.from_pretrained(model_name, **kwargs)


def create_sentence_splitter(
    *,
    chunk_size: int,
    chunk_overlap: int,
    embedding_max_length: int,
    tokenizer: Callable[[str], list[int]] | None,
):
    """Create a sentence-aware splitter that respects embedding token limits."""
    if chunk_size < 1 or chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_size and chunk_overlap are invalid")
    if embedding_max_length < 1 or chunk_size > embedding_max_length:
        raise ValueError("chunk_size must not exceed embedding_max_length")
    if tokenizer is None:
        raise ValueError("an embedding-model tokenizer is required")

    try:
        from llama_index.core.node_parser import SentenceSplitter
    except ImportError as exc:
        raise RuntimeError("Install llama-index-core to split the selected corpus") from exc

    return SentenceSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        tokenizer=tokenizer,
        chunking_tokenizer_fn=split_sentences,
    )
