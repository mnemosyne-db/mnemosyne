"""
Memory Object Definition

A memory is NOT raw text. It's a structured cognitive artifact with:
- Semantic content (what it means, not what was said)
- Temporal context (when, and how it ages)
- Confidence and reinforcement (how certain and how often recalled)
- Type classification (what kind of cognitive weight it carries)

The key insight: we embed the COMPRESSED SUMMARY, not the raw input.
This mirrors how human memory works - we don't store verbatim transcripts,
we store the gist, colored by interpretation.
"""

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Optional, List
import uuid
import numpy as np


class MemoryType(Enum):
    """
    Memory types carry different cognitive weights and decay characteristics.
    
    This classification is crucial because different memory types should:
    - Decay at different rates (beliefs persist, actions fade)
    - Be retrieved in different contexts
    - Consolidate differently (facts merge, intents may conflict)
    """
    
    # Core beliefs about the world or user - slow decay, high consolidation
    BELIEF = "belief"
    
    # User intentions or goals - medium decay, context-dependent retrieval
    INTENT = "intent"
    
    # Unresolved questions or pending items - fast decay unless reinforced
    OPEN_LOOP = "open_loop"
    
    # Factual information - slow decay, high confidence required
    FACT = "fact"
    
    # User preferences - very slow decay, high reinforcement sensitivity
    PREFERENCE = "preference"
    
    # Consolidated memory from multiple sources - slowest decay
    SUMMARY = "summary"
    
    # Actions taken or events that occurred - fast decay
    ACTION = "action"


# Default decay rates per memory type (decay per day, 0-1 scale)
# Lower = slower decay = persists longer
DEFAULT_DECAY_RATES = {
    MemoryType.BELIEF: 0.01,      # Beliefs persist for months
    MemoryType.INTENT: 0.05,      # Intents fade over weeks
    MemoryType.OPEN_LOOP: 0.15,   # Open loops pressure for resolution
    MemoryType.FACT: 0.02,        # Facts persist, but can be updated
    MemoryType.PREFERENCE: 0.005, # Preferences are nearly permanent
    MemoryType.SUMMARY: 0.001,    # Summaries are the most stable
    MemoryType.ACTION: 0.20,      # Actions are quickly forgotten
}


@dataclass
class Memory:
    """
    A single memory record in the cognitive system.
    
    This is the atomic unit of storage. Note that we store both the
    original content AND a compressed summary - the summary is what
    gets embedded and searched, but the original is kept for
    potential re-interpretation or debugging.
    """
    
    # Unique identifier for this memory
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    
    # The LLM-generated semantic essence of this memory
    # This is what gets embedded, not the raw content
    compressed_summary: str = ""
    
    # The original raw content (kept for debugging/re-processing)
    raw_content: str = ""
    
    # The semantic embedding vector (generated from compressed_summary)
    # Using Optional[np.ndarray] with None default for serialization
    embedding: Optional[np.ndarray] = None
    
    # Classification of memory type - affects decay and retrieval
    memory_type: MemoryType = MemoryType.FACT
    
    # Confidence score (0-1) - how certain are we about this memory?
    # Lower confidence memories are deprioritized in retrieval
    confidence: float = 0.8
    
    # When this memory was created
    created_at: datetime = field(default_factory=datetime.now)
    
    # Last time this memory was accessed/reinforced
    last_accessed: datetime = field(default_factory=datetime.now)
    
    # Decay rate per day (0-1) - how quickly this memory fades
    # Computed from mnemosyne_type but can be overridden
    decay_rate: float = 0.05
    
    # Number of times this memory has been retrieved/reinforced
    # Higher = more important = stronger in retrieval scoring
    reinforcement_count: int = 0
    
    # Optional link to the context that created this memory
    # Useful for tracing memory provenance
    source_context_id: Optional[str] = None
    
    # Tags for additional filtering
    tags: List[str] = field(default_factory=list)
    
    # If this is a SUMMARY type, IDs of memories it consolidates
    consolidated_from: List[str] = field(default_factory=list)
    
    def __post_init__(self):
        """Set default decay rate based on memory type if not explicitly set."""
        if self.decay_rate == 0.05 and self.memory_type in DEFAULT_DECAY_RATES:
            self.decay_rate = DEFAULT_DECAY_RATES[self.memory_type]
    
    def compute_current_strength(self) -> float:
        """
        Compute the current 'strength' of this memory based on:
        - Time since creation (decay)
        - Time since last access (recency boost)
        - Reinforcement count
        - Base confidence
        
        Returns a value between 0 and 1, where 0 means
        the memory should be considered for deletion.
        """
        now = datetime.now()
        
        # Days since creation
        age_days = (now - self.created_at).total_seconds() / 86400
        
        # Days since last access (for recency boost)
        recency_days = (now - self.last_accessed).total_seconds() / 86400
        
        # Base decay: exponential decay over time
        # strength = e^(-decay_rate * age)
        base_strength = np.exp(-self.decay_rate * age_days)
        
        # Recency boost: recently accessed memories get a boost
        # This implements "use it or lose it" - accessed memories persist
        recency_boost = np.exp(-0.1 * recency_days)  # Gentle boost
        
        # Reinforcement multiplier: log scale to prevent runaway
        # A memory accessed 10 times is ~2.4x stronger than one accessed once
        reinforcement_mult = np.log1p(self.reinforcement_count) / np.log(10) + 1
        
        # Combine factors
        strength = base_strength * recency_boost * reinforcement_mult * self.confidence
        
        # Clamp to [0, 1]
        return float(np.clip(strength, 0, 1))
    
    def reinforce(self):
        """
        Mark this memory as accessed/reinforced.
        
        This is called when the memory is retrieved in a query,
        strengthening it against future decay. This is analogous
        to how recalling a memory in biological systems strengthens
        the neural pathways associated with it.
        """
        self.reinforcement_count += 1
        self.last_accessed = datetime.now()
    
    def to_dict(self) -> dict:
        """Serialize to dictionary for persistence."""
        return {
            "id": self.id,
            "compressed_summary": self.compressed_summary,
            "raw_content": self.raw_content,
            "embedding": self.embedding.tolist() if self.embedding is not None else None,
            "memory_type": self.memory_type.value,
            "confidence": self.confidence,
            "created_at": self.created_at.isoformat(),
            "last_accessed": self.last_accessed.isoformat(),
            "decay_rate": self.decay_rate,
            "reinforcement_count": self.reinforcement_count,
            "source_context_id": self.source_context_id,
            "tags": self.tags,
            "consolidated_from": self.consolidated_from,
        }
    
    @classmethod
    def from_dict(cls, data: dict) -> "Memory":
        """Deserialize from dictionary."""
        embedding = None
        if data.get("embedding") is not None:
            embedding = np.array(data["embedding"], dtype=np.float32)
        
        return cls(
            id=data["id"],
            compressed_summary=data["compressed_summary"],
            raw_content=data["raw_content"],
            embedding=embedding,
            memory_type=MemoryType(data["memory_type"]),
            confidence=data["confidence"],
            created_at=datetime.fromisoformat(data["created_at"]),
            last_accessed=datetime.fromisoformat(data["last_accessed"]),
            decay_rate=data["decay_rate"],
            reinforcement_count=data["reinforcement_count"],
            source_context_id=data.get("source_context_id"),
            tags=data.get("tags", []),
            consolidated_from=data.get("consolidated_from", []),
        )
    
    def __repr__(self):
        strength = self.compute_current_strength()
        return (
            f"Memory(id={self.id[:8]}..., "
            f"type={self.memory_type.value}, "
            f"strength={strength:.3f}, "
            f"summary='{self.compressed_summary[:50]}...')"
        )
