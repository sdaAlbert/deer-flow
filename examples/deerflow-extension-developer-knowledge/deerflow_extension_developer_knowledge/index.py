"""Build or replace the selected local-code collection in Qdrant."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from deerflow.config import get_app_config

from .chunking import create_sentence_splitter, load_embedding_tokenizer
from .corpus import load_corpus_documents, validate_int
from .llamaindex_provider import _build_embedding_model, _build_qdrant

PLUGIN_NAME = "developer-knowledge"


def _load_plugin_config() -> dict[str, Any]:
    app_config = get_app_config()
    spec = next((item for item in app_config.plugins if item.name == PLUGIN_NAME and item.enabled), None)
    if spec is None:
        raise RuntimeError("Enable the developer-knowledge plugin in config.yaml before indexing")
    return dict(spec.config)


def build_index(*, recreate: bool = False) -> tuple[int, int]:
    try:
        from llama_index.core import Document, VectorStoreIndex
        from llama_index.core.ingestion import IngestionPipeline
        from llama_index.core.storage import StorageContext
    except ImportError as exc:
        raise RuntimeError("Install the LlamaIndex dependencies declared by this extension") from exc

    config = _load_plugin_config()
    documents = load_corpus_documents(config["corpus_path"], include_paths=config.get("include_paths"))
    if not documents:
        raise RuntimeError("The selected corpus paths contain no supported, non-empty text files")

    chunk_size = validate_int("chunk_size", config.get("chunk_size", 512), minimum=128, maximum=2048)
    chunk_overlap = validate_int("chunk_overlap", config.get("chunk_overlap", 64), minimum=0, maximum=chunk_size // 2)
    embedding_max_length = validate_int("embedding_max_length", config.get("embedding_max_length", 512), minimum=128, maximum=8192)
    if chunk_size > embedding_max_length:
        raise ValueError("chunk_size must not exceed embedding_max_length")
    tokenizer = load_embedding_tokenizer(
        config.get("embedding_model", "BAAI/bge-m3"),
        cache_dir=config.get("embedding_cache_dir"),
    )
    embed_model = _build_embedding_model(config)
    client, vector_store, collection_name = _build_qdrant(config)
    try:
        if client.collection_exists(collection_name):
            if not recreate:
                raise RuntimeError(f"Qdrant collection {collection_name!r} already exists; pass --recreate to replace this extension's index")
            client.delete_collection(collection_name)

        llama_documents = [
            Document(
                text=document.content,
                metadata={"relative_path": document.relative_path, "file_name": Path(document.relative_path).name},
            )
            for document in documents
        ]
        pipeline = IngestionPipeline(
            transformations=[
                create_sentence_splitter(
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                    embedding_max_length=embedding_max_length,
                    tokenizer=lambda text: tokenizer.encode(text, add_special_tokens=True),
                ),
                embed_model,
            ]
        )
        nodes = pipeline.run(documents=llama_documents, show_progress=True)
        if not nodes:
            raise RuntimeError("LlamaIndex produced no text chunks from the selected corpus")

        storage_context = StorageContext.from_defaults(vector_store=vector_store)
        VectorStoreIndex(nodes, storage_context=storage_context, embed_model=embed_model, show_progress=True)
        print(f"Indexed {len(documents)} files into {len(nodes)} chunks in Qdrant collection {collection_name!r}.")
        return len(documents), len(nodes)
    finally:
        client.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Index selected DeerFlow docs and source files with LlamaIndex into Qdrant")
    parser.add_argument("--recreate", action="store_true", help="Delete and rebuild only the configured extension collection")
    args = parser.parse_args()
    build_index(recreate=args.recreate)


if __name__ == "__main__":
    main()
