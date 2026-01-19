"""
Base Embedding Backend

The embedding layer is intentionally pluggable because:
1. Different use cases may need different embedding models
2. We want to support both local (sentence-transformers) and API-based (OpenAI)
3. Testing needs deterministic mock embeddings

The key architectural decision: embeddings are generated from the
COMPRESSED SUMMARY, not the raw input. This means the embedding
captures semantic intent, not surface-level text similarity.
"""

from abc import ABC, abstractmethod
from typing import List
import numpy as np


class EmbeddingBackend(ABC):
    """
    Abstract base class for embedding backends.
    
    Implementations must provide:
    - embed(): Generate embedding for a single text
    - embed_batch(): Generate embeddings for multiple texts
    - dimension: The dimensionality of output vectors
    """
    
    @property
    @abstractmethod
    def dimension(self) -> int:
        """Return the dimensionality of the embedding vectors."""
        pass
    
    @abstractmethod
    def embed(self, text: str) -> np.ndarray:
        """
        Generate embedding for a single text.
        
        Args:
            text: The text to embed (should be the compressed summary)
            
        Returns:
            A normalized numpy array of shape (dimension,)
        """
        pass
    
    def embed_batch(self, texts: List[str]) -> List[np.ndarray]:
        """
        Generate embeddings for multiple texts.
        
        Default implementation calls embed() in a loop.
        Override for backends that support batching.
        
        Args:
            texts: List of texts to embed
            
        Returns:
            List of normalized numpy arrays
        """
        return [self.embed(text) for text in texts]
    
    @staticmethod
    def normalize(vector: np.ndarray) -> np.ndarray:
        """
        L2 normalize a vector.
        
        Normalization is crucial for cosine similarity to work correctly
        as a simple dot product, which is more efficient.
        """
        norm = np.linalg.norm(vector)
        if norm == 0:
            return vector
        return vector / norm
