"""
Tests for the MemoryStore.
"""

import pytest
import os
import tempfile

from mnemosyne import MemoryStore, MemoryType


class TestMemoryStore:
    """Tests for MemoryStore."""
    
    @pytest.fixture
    def store(self):
        """Create an in-memory store for testing."""
        s = MemoryStore(
            db_path=":memory:",
            use_mock_embeddings=True,
            use_mock_cognition=True,
        )
        yield s
        s.close()
    
    def test_add_memory(self, store):
        """Test adding a memory."""
        mem = store.add_memory("Test content")
        
        assert mem.id is not None
        assert len(store) == 1
        assert store.get_memory(mem.id) == mem
    
    def test_add_memory_with_type_override(self, store):
        """Test adding memory with explicit type."""
        mem = store.add_memory(
            "Some content",
            memory_type=MemoryType.PREFERENCE,
        )
        
        assert mem.memory_type == MemoryType.PREFERENCE
    
    def test_query_memory_basic(self, store):
        """Test basic memory query."""
        store.add_memory("I prefer dark mode interfaces")
        store.add_memory("The database uses PostgreSQL")
        store.add_memory("Planning to refactor the auth module")
        
        results = store.query_memory("UI preferences", k=2)
        
        assert len(results) <= 2
        assert all(hasattr(r, 'similarity') for r in results)
        assert all(hasattr(r, 'final_score') for r in results)
    
    def test_query_with_type_filter(self, store):
        """Test filtering by memory type."""
        store.add_memory("Fact one", memory_type=MemoryType.FACT, skip_cognition=True)
        store.add_memory("Fact two", memory_type=MemoryType.FACT, skip_cognition=True)
        store.add_memory("User likes dark mode", memory_type=MemoryType.PREFERENCE, skip_cognition=True)
        
        results = store.query_memory(
            "content",
            k=10,
            memory_types=[MemoryType.FACT]
        )
        
        for r in results:
            assert r.memory.memory_type == MemoryType.FACT
    
    def test_reinforce_memory(self, store):
        """Test memory reinforcement."""
        mem = store.add_memory("Test content")
        initial_count = mem.reinforcement_count
        
        store.reinforce_memory(mem.id)
        store.reinforce_memory(mem.id)
        
        assert mem.reinforcement_count == initial_count + 2
    
    def test_delete_memory(self, store):
        """Test memory deletion."""
        mem = store.add_memory("To be deleted")
        assert len(store) == 1
        
        result = store.delete_memory(mem.id)
        
        assert result is True
        assert len(store) == 0
        assert store.get_memory(mem.id) is None
    
    def test_delete_nonexistent_memory(self, store):
        """Test deleting non-existent memory."""
        result = store.delete_memory("nonexistent-id")
        assert result is False
    
    def test_list_memories(self, store):
        """Test listing memories."""
        store.add_memory("Memory 1")
        store.add_memory("Memory 2")
        store.add_memory("Memory 3")
        
        all_memories = store.list_memories()
        
        assert len(all_memories) == 3
    
    def test_list_memories_with_type_filter(self, store):
        """Test listing with type filter."""
        store.add_memory("Fact", memory_type=MemoryType.FACT, skip_cognition=True)
        store.add_memory("Preference", memory_type=MemoryType.PREFERENCE, skip_cognition=True)
        
        facts = store.list_memories(memory_type=MemoryType.FACT)
        
        assert len(facts) == 1
        assert facts[0].memory_type == MemoryType.FACT
    
    def test_stats(self, store):
        """Test statistics generation."""
        store.add_memory("Test 1", memory_type=MemoryType.FACT, skip_cognition=True)
        store.add_memory("Test 2", memory_type=MemoryType.FACT, skip_cognition=True)
        store.add_memory("Test 3", memory_type=MemoryType.PREFERENCE, skip_cognition=True)
        
        stats = store.stats()
        
        assert stats['total_memories'] == 3
        assert stats['by_type']['fact'] == 2
        assert stats['by_type']['preference'] == 1
        assert 'avg_strength' in stats
    
    def test_clear(self, store):
        """Test clearing all memories."""
        store.add_memory("Memory 1")
        store.add_memory("Memory 2")
        assert len(store) == 2
        
        store.clear()
        
        assert len(store) == 0
    
    def test_decay_and_consolidate(self, store):
        """Test decay and consolidation cycle."""
        # Add some memories
        for i in range(5):
            store.add_memory(f"Memory {i}")
        
        # Run consolidation
        result = store.decay_and_consolidate()
        
        assert hasattr(result, 'deleted_count')
        assert hasattr(result, 'consolidated_count')
        assert hasattr(result, 'time_taken_ms')


class TestMemoryStorePersistence:
    """Tests for persistence functionality."""
    
    def test_persistence_roundtrip(self):
        """Test that memories persist across store instances."""
        with tempfile.NamedTemporaryFile(suffix='.db', delete=False) as f:
            db_path = f.name
        
        try:
            # Create store and add memories
            store1 = MemoryStore(
                db_path=db_path,
                use_mock_embeddings=True,
                use_mock_cognition=True,
            )
            
            mem = store1.add_memory(
                "Persistent memory",
                memory_type=MemoryType.FACT,
                skip_cognition=True,
            )
            mem_id = mem.id
            store1.close()
            
            # Create new store with same db
            store2 = MemoryStore(
                db_path=db_path,
                use_mock_embeddings=True,
                use_mock_cognition=True,
            )
            
            # Memory should be loaded
            loaded = store2.get_memory(mem_id)
            
            assert loaded is not None
            assert loaded.compressed_summary == "Persistent memory"
            assert loaded.memory_type == MemoryType.FACT
            
            store2.close()
            
        finally:
            os.unlink(db_path)
