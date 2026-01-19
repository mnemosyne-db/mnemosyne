"""Tests for vector indexing."""

import pytest
import numpy as np
from mnemosyne.indexing import VectorIndex


class TestVectorIndex:
    """Tests for VectorIndex."""
    
    @pytest.fixture
    def index(self):
        return VectorIndex(dimension=384)
    
    def random_vector(self, dim=384):
        v = np.random.randn(dim).astype(np.float32)
        return v / np.linalg.norm(v)
    
    def test_add_and_search(self, index):
        v1, v2, v3 = self.random_vector(), self.random_vector(), self.random_vector()
        index.add("id1", v1)
        index.add("id2", v2)
        index.add("id3", v3)
        
        results = index.search(v1, k=3)
        assert results[0][0] == "id1"
        assert results[0][1] > 0.99
    
    def test_remove(self, index):
        index.add("id1", self.random_vector())
        assert index.remove("id1") is True
        assert len(index) == 0
    
    def test_search_empty(self, index):
        assert index.search(self.random_vector(), k=5) == []
