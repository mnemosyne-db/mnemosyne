"""
Tests for core Memory class.
"""

import pytest
from datetime import datetime, timedelta
import numpy as np

from mnemosyne.core.memory import Memory, MemoryType, DEFAULT_DECAY_RATES


class TestMemory:
    """Tests for Memory dataclass."""
    
    def test_create_memory(self):
        """Test basic memory creation."""
        mem = Memory(
            compressed_summary="Test memory",
            raw_content="This is a test memory content",
            memory_type=MemoryType.FACT,
        )
        
        assert mem.id is not None
        assert len(mem.id) == 36  # UUID format
        assert mem.compressed_summary == "Test memory"
        assert mem.memory_type == MemoryType.FACT
        assert mem.confidence == 0.8  # default
        assert mem.reinforcement_count == 0
    
    def test_default_decay_rates(self):
        """Test that decay rates are set based on memory type."""
        belief = Memory(memory_type=MemoryType.BELIEF)
        action = Memory(memory_type=MemoryType.ACTION)
        preference = Memory(memory_type=MemoryType.PREFERENCE)
        
        # Preferences decay slowest, actions fastest
        assert preference.decay_rate < belief.decay_rate < action.decay_rate
        
        # Check against expected values
        assert belief.decay_rate == DEFAULT_DECAY_RATES[MemoryType.BELIEF]
        assert action.decay_rate == DEFAULT_DECAY_RATES[MemoryType.ACTION]
    
    def test_strength_calculation_fresh_memory(self):
        """Fresh memories should have high strength."""
        mem = Memory(
            compressed_summary="Fresh memory",
            memory_type=MemoryType.FACT,
            confidence=1.0,
        )
        
        strength = mem.compute_current_strength()
        
        # Fresh, confident memory should be near 1.0
        assert strength > 0.9
    
    def test_strength_decreases_with_age(self):
        """Older memories should have lower strength."""
        mem = Memory(
            compressed_summary="Old memory",
            memory_type=MemoryType.ACTION,  # Fast decay
            confidence=1.0,
        )
        
        # Manually age the memory
        mem.created_at = datetime.now() - timedelta(days=30)
        
        strength = mem.compute_current_strength()
        
        # Should be significantly weaker
        assert strength < 0.5
    
    def test_reinforcement_increases_strength(self):
        """Reinforced memories should be stronger."""
        mem = Memory(
            compressed_summary="Reinforced memory",
            memory_type=MemoryType.FACT,
        )
        
        strength_before = mem.compute_current_strength()
        
        # Reinforce multiple times
        for _ in range(5):
            mem.reinforce()
        
        strength_after = mem.compute_current_strength()
        
        assert mem.reinforcement_count == 5
        assert strength_after > strength_before
    
    def test_serialization_roundtrip(self):
        """Test to_dict and from_dict."""
        original = Memory(
            compressed_summary="Test serialization",
            raw_content="Original content",
            embedding=np.random.randn(384).astype(np.float32),
            memory_type=MemoryType.PREFERENCE,
            confidence=0.95,
            tags=["test", "serialization"],
            source_context_id="ctx-123",
        )
        
        # Serialize
        data = original.to_dict()
        
        # Deserialize
        restored = Memory.from_dict(data)
        
        assert restored.id == original.id
        assert restored.compressed_summary == original.compressed_summary
        assert restored.memory_type == original.memory_type
        assert restored.confidence == original.confidence
        assert restored.tags == original.tags
        assert np.allclose(restored.embedding, original.embedding)


class TestMemoryType:
    """Tests for MemoryType enum."""
    
    def test_all_types_have_decay_rates(self):
        """Every memory type should have a default decay rate."""
        for mtype in MemoryType:
            assert mtype in DEFAULT_DECAY_RATES, f"Missing decay rate for {mtype}"
    
    def test_summary_decays_slowest(self):
        """Summary type should have the slowest decay."""
        slowest_type = min(DEFAULT_DECAY_RATES, key=DEFAULT_DECAY_RATES.get)
        assert slowest_type == MemoryType.SUMMARY
    
    def test_action_decays_fastest(self):
        """Action type should have the fastest decay."""
        fastest_type = max(DEFAULT_DECAY_RATES, key=DEFAULT_DECAY_RATES.get)
        assert fastest_type == MemoryType.ACTION
