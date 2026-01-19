"""
Vector Index

This is a simple but effective vector index implementation.
It's designed to be:
1. Easy to understand (unlike FAISS internals)
2. Sufficient for memory-scale data (thousands, not billions)
3. Pluggable (can swap in FAISS/Annoy/etc for scale)

The index stores vectors and their IDs, supporting:
- Add/remove vectors
- K-nearest neighbor search
- Cosine similarity (via dot product on normalized vectors)

IMPORTANT: This is NOT where the cognitive scoring happens.
The index just returns raw similarity scores. The MemoryStore
layer applies temporal weighting, confidence, and reinforcement.
"""

from typing import List, Tuple, Optional, Dict
import numpy as np
from dataclasses import dataclass, field


@dataclass
class VectorIndex:
    """
    Simple in-memory vector index with numpy.
    
    Uses brute-force cosine similarity which is actually quite fast
    for memory-scale data (up to ~100k vectors). For larger scale,
    swap this implementation with FAISS or Annoy.
    
    All vectors are assumed to be L2-normalized, so cosine similarity
    equals dot product.
    """
    
    dimension: int = 384
    
    # Storage: mapping from ID to vector
    _vectors: Dict[str, np.ndarray] = field(default_factory=dict)
    
    # Matrix form for fast batch operations (rebuilt on search)
    _matrix: Optional[np.ndarray] = None
    _id_list: List[str] = field(default_factory=list)
    _dirty: bool = True  # Signals matrix needs rebuild
    
    def add(self, id: str, vector: np.ndarray):
        """
        Add a vector to the index.
        
        Args:
            id: Unique identifier for this vector
            vector: L2-normalized embedding vector
        """
        if vector.shape[0] != self.dimension:
            raise ValueError(
                f"Vector dimension {vector.shape[0]} doesn't match "
                f"index dimension {self.dimension}"
            )
        
        self._vectors[id] = vector.astype(np.float32)
        self._dirty = True
    
    def remove(self, id: str) -> bool:
        """
        Remove a vector from the index.
        
        Args:
            id: ID of vector to remove
            
        Returns:
            True if removed, False if not found
        """
        if id in self._vectors:
            del self._vectors[id]
            self._dirty = True
            return True
        return False
    
    def update(self, id: str, vector: np.ndarray):
        """Update an existing vector (or add if not present)."""
        self.add(id, vector)
    
    def get(self, id: str) -> Optional[np.ndarray]:
        """Get a vector by ID."""
        return self._vectors.get(id)
    
    def _rebuild_matrix(self):
        """
        Rebuild the matrix representation for fast search.
        
        We keep vectors in a dict for O(1) add/remove,
        but search is faster with a contiguous matrix.
        """
        if not self._dirty:
            return
        
        self._id_list = list(self._vectors.keys())
        if self._id_list:
            self._matrix = np.stack(
                [self._vectors[id] for id in self._id_list]
            )
        else:
            self._matrix = np.zeros((0, self.dimension), dtype=np.float32)
        
        self._dirty = False
    
    def search(
        self,
        query_vector: np.ndarray,
        k: int = 10,
        filter_ids: Optional[List[str]] = None
    ) -> List[Tuple[str, float]]:
        """
        Find k-nearest neighbors by cosine similarity.
        
        Args:
            query_vector: L2-normalized query embedding
            k: Number of results to return
            filter_ids: If provided, only search within these IDs
            
        Returns:
            List of (id, similarity_score) tuples, sorted by score descending
        """
        self._rebuild_matrix()
        
        if len(self._id_list) == 0:
            return []
        
        # If filtering, build a mask
        if filter_ids is not None:
            filter_set = set(filter_ids)
            mask = np.array([id in filter_set for id in self._id_list])
            if not mask.any():
                return []
            search_matrix = self._matrix[mask]
            search_ids = [id for id, m in zip(self._id_list, mask) if m]
        else:
            search_matrix = self._matrix
            search_ids = self._id_list
        
        # Cosine similarity via dot product (vectors are normalized)
        similarities = search_matrix @ query_vector
        
        # Get top-k indices
        k = min(k, len(search_ids))
        top_indices = np.argsort(similarities)[-k:][::-1]
        
        # Build results
        results = [
            (search_ids[i], float(similarities[i]))
            for i in top_indices
        ]
        
        return results
    
    def __len__(self) -> int:
        return len(self._vectors)
    
    def __contains__(self, id: str) -> bool:
        return id in self._vectors
    
    def all_ids(self) -> List[str]:
        """Return all vector IDs in the index."""
        return list(self._vectors.keys())
    
    def clear(self):
        """Remove all vectors from the index."""
        self._vectors.clear()
        self._id_list.clear()
        self._matrix = None
        self._dirty = True
