"""Embedding module - pluggable embedding backends."""
from mnemosyne.embedding.base import EmbeddingBackend
from mnemosyne.embedding.mock import MockEmbeddingBackend

__all__ = ["EmbeddingBackend", "MockEmbeddingBackend"]
