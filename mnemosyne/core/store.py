"""
Memory Store - The Central Orchestrator

This is the main API for the cognitive memory system. It coordinates:
- Cognition (LLM processing)
- Embedding (vector generation)  
- Indexing (similarity search)
- Persistence (SQLite storage)
- Consolidation (decay and abstraction)

Key architectural decisions:

1. WRITE PATH: Raw text → LLM cognition → Compressed summary → Embedding
   We don't embed raw text. We embed the LLM's interpretation.

2. READ PATH: Query → Embed → Vector search → Cognitive scoring
   Raw similarity is just the start. We apply temporal, confidence,
   and reinforcement weighting to compute final relevance.

3. FORGETTING: Memories decay. Low-strength memories are deleted.
   This is a feature, not a bug - it keeps the system focused.

4. CONSOLIDATION: Clusters of related memories become abstract summaries.
   Old details fade, but general knowledge persists.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any
from datetime import datetime
import numpy as np
import os

from mnemosyne.core.memory import Memory, MemoryType, DEFAULT_DECAY_RATES
from mnemosyne.embedding.base import EmbeddingBackend
from mnemosyne.embedding.mock import MockEmbeddingBackend
from mnemosyne.indexing.index import VectorIndex
from mnemosyne.cognition.processor import CognitionProcessor, MockCognitionProcessor
from mnemosyne.persistence.storage import MemoryStorage
from mnemosyne.consolidation.consolidator import MemoryConsolidator, ConsolidationResult


@dataclass
class QueryResult:
    """
    Result from a memory query.
    
    Contains the memory plus computed scores for transparency.
    """
    memory: Memory
    
    # Raw cosine similarity from vector search
    similarity: float
    
    # Time-based weight (recent > old)
    time_weight: float
    
    # Final combined score
    final_score: float


@dataclass
class MemoryStore:
    """
    Central memory store orchestrating all components.
    
    This is the main class users interact with.
    """
    
    # Persistence path
    db_path: str = "memories.db"
    
    # Components (initialized in __post_init__)
    _storage: Optional[MemoryStorage] = field(default=None, repr=False)
    _index: Optional[VectorIndex] = field(default=None, repr=False)
    _embedder: Optional[EmbeddingBackend] = field(default=None, repr=False)
    _consolidator: Optional[MemoryConsolidator] = field(default=None, repr=False)
    
    # Publicly accessible components
    cognition_processor: Optional[CognitionProcessor] = field(default=None)
    
    # In-memory cache of all memories (keyed by ID)
    _memories: Dict[str, Memory] = field(default_factory=dict, repr=False)
    
    # Configuration
    embedding_dimension: int = 384
    use_mock_embeddings: bool = True
    use_mock_cognition: bool = True
    
    def __post_init__(self):
        """Initialize components."""
        # Initialize embedder
        if self._embedder is None:
            if self.use_mock_embeddings:
                self._embedder = MockEmbeddingBackend(self.embedding_dimension)
            else:
                from mnemosyne.embedding.mock import SentenceTransformerBackend
                self._embedder = SentenceTransformerBackend()
                self.embedding_dimension = self._embedder.dimension
        
        # Initialize index
        if self._index is None:
            self._index = VectorIndex(dimension=self.embedding_dimension)
        
        # Initialize cognition
        if self.cognition_processor is None:
            if self.use_mock_cognition:
                self.cognition_processor = MockCognitionProcessor()
            else:
                from mnemosyne.cognition.processor import OpenAICognitionProcessor
                self.cognition_processor = OpenAICognitionProcessor()
        
        # Initialize storage
        if self._storage is None:
            self._storage = MemoryStorage(self.db_path)
        
        # Initialize consolidator
        if self._consolidator is None:
            self._consolidator = MemoryConsolidator()
        
        # Load existing memories
        self._load_from_storage()
    
    def _load_from_storage(self):
        """Load all memories from storage into index."""
        for memory in self._storage.load_all():
            self._memories[memory.id] = memory
            if memory.embedding is not None:
                self._index.add(memory.id, memory.embedding)
    
    # =========================================================================
    # WRITE PATH
    # =========================================================================
    
    def add_memory(
        self,
        content: str,
        memory_type: Optional[MemoryType] = None,
        confidence: Optional[float] = None,
        context: Optional[str] = None,
        source_context_id: Optional[str] = None,
        tags: Optional[List[str]] = None,
        skip_cognition: bool = False,
    ) -> Memory:
        """
        Add a new memory.
        
        This is the main write path. By default:
        1. Content is processed by LLM cognition
        2. Summary is embedded
        3. Memory is indexed and stored
        
        Args:
            content: Raw text content to remember
            memory_type: Override auto-detected type
            confidence: Override auto-detected confidence
            context: Additional context for LLM processing
            source_context_id: Optional link to source
            tags: Optional tags
            skip_cognition: If True, use content as-is (for pre-processed data)
            
        Returns:
            The created Memory object
        """
        # Step 1: Cognitive processing
        if skip_cognition:
            # Use content directly
            compressed = content
            detected_type = memory_type or MemoryType.FACT
            detected_confidence = confidence or 0.8
            detected_tags = tags or []
        else:
            # Process through LLM
            processed = self.cognition_processor.process(content, context)
            compressed = processed.compressed_summary
            detected_type = memory_type or processed.memory_type
            detected_confidence = confidence or processed.confidence
            detected_tags = (tags or []) + processed.tags
        
        # Step 2: Generate embedding from COMPRESSED SUMMARY
        embedding = self._embedder.embed(compressed)
        
        # Step 3: Create memory object
        memory = Memory(
            raw_content=content,
            compressed_summary=compressed,
            embedding=embedding,
            memory_type=detected_type,
            confidence=detected_confidence,
            decay_rate=DEFAULT_DECAY_RATES.get(detected_type, 0.05),
            source_context_id=source_context_id,
            tags=detected_tags,
        )
        
        # Step 4: Store and index
        self._memories[memory.id] = memory
        self._index.add(memory.id, embedding)
        self._storage.save(memory)
        
        return memory
    
    def add_memories_batch(
        self,
        contents: List[str],
        **kwargs
    ) -> List[Memory]:
        """Add multiple memories efficiently."""
        return [self.add_memory(content, **kwargs) for content in contents]
    
    # =========================================================================
    # READ PATH
    # =========================================================================
    
    def query_memory(
        self,
        query: str,
        k: int = 10,
        memory_types: Optional[List[MemoryType]] = None,
        min_confidence: float = 0.0,
        min_strength: float = 0.0,
        recency_bias: float = 0.5,
        include_reinforcement: bool = True,
        auto_reinforce: bool = True,
    ) -> List[QueryResult]:
        """
        Query memories by semantic similarity with cognitive weighting.
        
        This is the main read path. The final score combines:
        - Raw similarity (cosine distance)
        - Time weighting (recent memories score higher)
        - Confidence weighting
        - Reinforcement boosting
        
        Args:
            query: The query text (will be embedded)
            k: Maximum results to return
            memory_types: Filter to specific memory types
            min_confidence: Minimum confidence threshold
            min_strength: Minimum memory strength threshold
            recency_bias: How much to weight recency (0-1)
            include_reinforcement: Include reinforcement in scoring
            auto_reinforce: Automatically reinforce returned memories
            
        Returns:
            List of QueryResult objects sorted by final_score
        """
        if not self._memories:
            return []
        
        # Step 1: Embed query
        query_embedding = self._embedder.embed(query)
        
        # Step 2: Get candidate memories by type filter
        if memory_types:
            filter_ids = [
                m.id for m in self._memories.values()
                if m.memory_type in memory_types
            ]
        else:
            filter_ids = None
        
        # Step 3: Vector similarity search
        # Request more than k because we'll filter
        candidates = self._index.search(
            query_embedding,
            k=min(k * 3, len(self._memories)),
            filter_ids=filter_ids
        )
        
        # Step 4: Apply cognitive scoring
        results = []
        now = datetime.now()
        
        for memory_id, similarity in candidates:
            memory = self._memories.get(memory_id)
            if memory is None:
                continue
            
            # Filter by confidence
            if memory.confidence < min_confidence:
                continue
            
            # Filter by strength
            strength = memory.compute_current_strength()
            if strength < min_strength:
                continue
            
            # Compute time weight
            # More recent = higher weight
            days_old = (now - memory.created_at).total_seconds() / 86400
            time_weight = np.exp(-recency_bias * days_old / 30)  # Half-life ~30 days
            
            # Compute final score
            # score = similarity * time_weight * confidence * log(1 + reinforcement)
            final_score = similarity * time_weight * memory.confidence
            
            if include_reinforcement:
                reinforcement_mult = np.log1p(memory.reinforcement_count) + 1
                final_score *= reinforcement_mult
            
            results.append(QueryResult(
                memory=memory,
                similarity=similarity,
                time_weight=time_weight,
                final_score=final_score,
            ))
        
        # Sort by final score
        results.sort(key=lambda r: -r.final_score)
        
        # Take top k
        results = results[:k]
        
        # Auto-reinforce returned memories
        if auto_reinforce and results:
            for result in results:
                self.reinforce_memory(result.memory.id)
        
        return results
    
    def get_memory(self, memory_id: str) -> Optional[Memory]:
        """Get a specific memory by ID."""
        return self._memories.get(memory_id)
    
    def list_memories(
        self,
        memory_type: Optional[MemoryType] = None,
        min_strength: float = 0.0,
        sort_by: str = "created_at",  # created_at, strength, confidence
        limit: int = 100,
    ) -> List[Memory]:
        """List memories with optional filtering and sorting."""
        memories = list(self._memories.values())
        
        # Filter by type
        if memory_type:
            memories = [m for m in memories if m.memory_type == memory_type]
        
        # Filter by strength
        if min_strength > 0:
            memories = [m for m in memories if m.compute_current_strength() >= min_strength]
        
        # Sort
        if sort_by == "created_at":
            memories.sort(key=lambda m: m.created_at, reverse=True)
        elif sort_by == "strength":
            memories.sort(key=lambda m: m.compute_current_strength(), reverse=True)
        elif sort_by == "confidence":
            memories.sort(key=lambda m: m.confidence, reverse=True)
        
        return memories[:limit]
    
    # =========================================================================
    # REINFORCEMENT
    # =========================================================================
    
    def reinforce_memory(self, memory_id: str) -> bool:
        """
        Reinforce a memory (mark as accessed).
        
        This increases the memory's resistance to decay.
        Called automatically on query if auto_reinforce=True.
        
        Args:
            memory_id: ID of memory to reinforce
            
        Returns:
            True if reinforced, False if not found
        """
        memory = self._memories.get(memory_id)
        if memory is None:
            return False
        
        memory.reinforce()
        self._storage.save(memory)
        return True
    
    # =========================================================================
    # FORGETTING & CONSOLIDATION
    # =========================================================================
    
    def decay_and_consolidate(
        self,
        force_delete: bool = False,
    ) -> ConsolidationResult:
        """
        Run decay and consolidation cycle.
        
        This:
        1. Finds weak memories (below threshold)
        2. Deletes them
        3. Clusters remaining memories
        4. Creates summary memories from clusters
        5. Deletes source memories of clusters
        
        Should be run periodically (e.g., daily) as a maintenance task.
        
        Args:
            force_delete: If True, actually delete (default just marks)
            
        Returns:
            ConsolidationResult with statistics
        """
        memories = list(self._memories.values())
        
        def delete_fn(ids: List[str]):
            """Delete memories by ID."""
            for mid in ids:
                if mid in self._memories:
                    del self._memories[mid]
                    self._index.remove(mid)
            self._storage.delete_batch(ids)
        
        def save_fn(memory: Memory):
            """Save a new memory."""
            self._memories[memory.id] = memory
            if memory.embedding is not None:
                self._index.add(memory.id, memory.embedding)
            self._storage.save(memory)
        
        result = self._consolidator.run(
            memories=memories,
            index=self._index,
            embed_fn=self._embedder.embed,
            delete_fn=delete_fn,
            save_fn=save_fn,
        )
        
        return result
    
    # =========================================================================
    # UTILITY
    # =========================================================================
    
    def delete_memory(self, memory_id: str) -> bool:
        """
        Manually delete a memory.
        
        Args:
            memory_id: ID of memory to delete
            
        Returns:
            True if deleted, False if not found
        """
        if memory_id not in self._memories:
            return False
        
        del self._memories[memory_id]
        self._index.remove(memory_id)
        self._storage.delete(memory_id)
        return True
    
    def clear(self):
        """Delete all memories. Use with caution."""
        self._memories.clear()
        self._index.clear()
        # Recreate storage (drops tables)
        if os.path.exists(self.db_path):
            os.remove(self.db_path)
        self._storage = MemoryStorage(self.db_path)
    
    def stats(self) -> Dict[str, Any]:
        """Get statistics about the memory store."""
        memories = list(self._memories.values())
        
        type_counts = {}
        for mtype in MemoryType:
            type_counts[mtype.value] = sum(
                1 for m in memories if m.memory_type == mtype
            )
        
        strengths = [m.compute_current_strength() for m in memories]
        
        return {
            "total_memories": len(memories),
            "by_type": type_counts,
            "avg_strength": np.mean(strengths) if strengths else 0,
            "min_strength": min(strengths) if strengths else 0,
            "max_strength": max(strengths) if strengths else 0,
            "total_reinforcements": sum(m.reinforcement_count for m in memories),
        }
    
    def close(self):
        """Close storage connection."""
        if self._storage:
            self._storage.close()
    
    def __enter__(self):
        return self
    
    def __exit__(self, *args):
        self.close()
    
    def __len__(self):
        return len(self._memories)
    
    def __repr__(self):
        return f"MemoryStore(memories={len(self)}, db='{self.db_path}')"
