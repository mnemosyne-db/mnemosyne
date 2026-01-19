"""
Mock Embedding Backend

This provides deterministic embeddings for testing and development.
The mock generates embeddings based on a hash of the input text,
ensuring that:
1. Same text always produces same embedding (deterministic)
2. Similar texts produce similar embeddings (via n-gram overlap)
3. No external dependencies required

For production, swap this out with SentenceTransformerBackend or OpenAIBackend.
"""

import hashlib
from typing import List
import numpy as np

from mnemosyne.embedding.base import EmbeddingBackend


class MockEmbeddingBackend(EmbeddingBackend):
    """
    Deterministic mock embedding for testing.
    
    Uses character n-grams to create a sparse representation,
    then projects to dense space. This gives us semantically
    meaningful (ish) embeddings without any ML dependencies.
    """
    
    def __init__(self, dimension: int = 384):
        """
        Initialize mock backend.
        
        Args:
            dimension: Output vector dimension (default 384 matches
                      sentence-transformers all-MiniLM-L6-v2)
        """
        self._dimension = dimension
        
        # Fixed random projection matrix for consistency
        # Using a fixed seed means same backend instance = same projections
        rng = np.random.RandomState(42)
        self._projection = rng.randn(10000, dimension).astype(np.float32)
        self._projection /= np.linalg.norm(self._projection, axis=1, keepdims=True)
    
    @property
    def dimension(self) -> int:
        return self._dimension
    
    def _text_to_sparse(self, text: str) -> np.ndarray:
        """
        Convert text to sparse n-gram representation.
        
        This creates a bag-of-ngrams vector where similar texts
        will have overlapping non-zero entries.
        """
        text = text.lower().strip()
        sparse = np.zeros(10000, dtype=np.float32)
        
        # Character trigrams
        for i in range(len(text) - 2):
            trigram = text[i:i+3]
            # Hash to bucket
            idx = int(hashlib.md5(trigram.encode()).hexdigest()[:8], 16) % 10000
            sparse[idx] += 1.0
        
        # Word unigrams (weighted higher)
        for word in text.split():
            idx = int(hashlib.md5(word.encode()).hexdigest()[:8], 16) % 10000
            sparse[idx] += 2.0
        
        # Normalize sparse vector
        norm = np.linalg.norm(sparse)
        if norm > 0:
            sparse /= norm
        
        return sparse
    
    def embed(self, text: str) -> np.ndarray:
        """
        Generate deterministic embedding from text.
        
        Projects sparse n-gram representation to dense space.
        """
        sparse = self._text_to_sparse(text)
        
        # Project to dense space
        dense = sparse @ self._projection
        
        # Normalize
        return self.normalize(dense)
    
    def embed_batch(self, texts: List[str]) -> List[np.ndarray]:
        """Batch embedding - just loops for mock."""
        return [self.embed(text) for text in texts]


class SentenceTransformerBackend(EmbeddingBackend):
    """
    Real embedding backend using sentence-transformers.
    
    This is what you'd use in production. Requires:
        pip install sentence-transformers
    
    Recommended models:
    - all-MiniLM-L6-v2: Fast, 384 dims, good quality
    - all-mpnet-base-v2: Slower, 768 dims, best quality
    """
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """
        Initialize with a sentence-transformer model.
        
        Args:
            model_name: HuggingFace model name
        """
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            raise ImportError(
                "sentence-transformers required. Install with: "
                "pip install sentence-transformers"
            )
        
        self._model = SentenceTransformer(model_name)
        self._dimension = self._model.get_sentence_embedding_dimension()
    
    @property
    def dimension(self) -> int:
        return self._dimension
    
    def embed(self, text: str) -> np.ndarray:
        """Generate embedding using sentence-transformers."""
        embedding = self._model.encode(text, normalize_embeddings=True)
        return embedding.astype(np.float32)
    
    def embed_batch(self, texts: List[str]) -> List[np.ndarray]:
        """Batch embedding for efficiency."""
        embeddings = self._model.encode(texts, normalize_embeddings=True)
        return [e.astype(np.float32) for e in embeddings]
