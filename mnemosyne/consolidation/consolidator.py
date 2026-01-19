"""
Memory Consolidator

This is where FORGETTING happens - the most cognitively interesting
part of the system. The consolidator:

1. Decays memories over time (reducing their strength)
2. Deletes memories below relevance threshold (forgetting)
3. Clusters related memories together
4. Generates higher-level abstract memories from clusters (consolidation)

This mirrors sleep consolidation in biological memory systems,
where related memories are abstracted into general knowledge
while specific details are forgotten.

The consolidator runs as a background process - not on every query.
This separates the fast path (read) from the slow path (maintenance).
"""

from dataclasses import dataclass
from typing import List, Tuple, Optional, Callable
from datetime import datetime
import numpy as np

from mnemosyne.core.memory import Memory, MemoryType
from mnemosyne.indexing.index import VectorIndex


@dataclass
class ConsolidationResult:
    """Results from a consolidation run."""
    
    # Memories deleted (below threshold)
    deleted_count: int
    deleted_ids: List[str]
    
    # Memories consolidated into summaries
    consolidated_count: int
    new_summaries: List[Memory]
    
    # Statistics
    time_taken_ms: float


class MemoryConsolidator:
    """
    Handles memory decay, deletion, and consolidation.
    
    This is designed to run periodically (e.g., daily) to:
    - Clean up weak memories
    - Abstract clusters into higher-level memories
    - Keep the memory store healthy and focused
    """
    
    def __init__(
        self,
        deletion_threshold: float = 0.1,
        consolidation_threshold: float = 0.75,
        min_cluster_size: int = 3,
        summarizer: Optional[Callable[[List[Memory]], str]] = None,
    ):
        """
        Initialize consolidator.
        
        Args:
            deletion_threshold: Memories with strength below this are deleted
            consolidation_threshold: Similarity threshold for clustering
            min_cluster_size: Minimum memories to form a consolidation cluster
            summarizer: Function to generate summary from cluster (uses mock if None)
        """
        self.deletion_threshold = deletion_threshold
        self.consolidation_threshold = consolidation_threshold
        self.min_cluster_size = min_cluster_size
        self._summarizer = summarizer or self._default_summarizer
    
    def decay_memories(self, memories: List[Memory]) -> List[Memory]:
        """
        Apply decay to all memories.
        
        This doesn't delete anything - just updates strength calculations.
        The actual decay happens via compute_current_strength() which
        factors in time elapsed.
        
        Returns memories that should be deleted (below threshold).
        """
        weak_memories = []
        
        for memory in memories:
            strength = memory.compute_current_strength()
            if strength < self.deletion_threshold:
                weak_memories.append(memory)
        
        return weak_memories
    
    def find_clusters(
        self,
        memories: List[Memory],
        index: VectorIndex
    ) -> List[List[Memory]]:
        """
        Find clusters of semantically related memories.
        
        Uses greedy clustering: for each memory, find others above
        similarity threshold, group them, exclude from future clusters.
        
        Only clusters memories of the same type (beliefs with beliefs, etc.)
        since consolidating across types doesn't make semantic sense.
        """
        if len(memories) < self.min_cluster_size:
            return []
        
        clusters = []
        used_ids = set()
        
        # Group by memory type first
        by_type = {}
        for mem in memories:
            if mem.memory_type not in by_type:
                by_type[mem.memory_type] = []
            by_type[mem.memory_type].append(mem)
        
        for mtype, type_memories in by_type.items():
            # Skip summary types - they're already consolidated
            if mtype == MemoryType.SUMMARY:
                continue
            
            for memory in type_memories:
                if memory.id in used_ids:
                    continue
                
                if memory.embedding is None:
                    continue
                
                # Find similar memories of same type
                similar_ids = [
                    m.id for m in type_memories
                    if m.id not in used_ids
                    and m.id != memory.id
                    and m.embedding is not None
                ]
                
                if not similar_ids:
                    continue
                
                # Search for similar within same type
                results = index.search(
                    memory.embedding,
                    k=10,
                    filter_ids=similar_ids
                )
                
                # Filter by threshold
                cluster_members = [memory]
                for mid, sim in results:
                    if sim >= self.consolidation_threshold:
                        # Find the memory object
                        for m in type_memories:
                            if m.id == mid:
                                cluster_members.append(m)
                                break
                
                # If cluster is large enough, save it
                if len(cluster_members) >= self.min_cluster_size:
                    clusters.append(cluster_members)
                    for m in cluster_members:
                        used_ids.add(m.id)
        
        return clusters
    
    def consolidate_cluster(
        self,
        cluster: List[Memory],
        embed_fn: Callable[[str], np.ndarray]
    ) -> Memory:
        """
        Create a summary memory from a cluster of related memories.
        
        The summary:
        - Combines the semantic content
        - Has type SUMMARY (slowest decay)
        - Links back to source memories
        - Has confidence derived from source confidences
        """
        # Generate summary text
        summary_text = self._summarizer(cluster)
        
        # Compute aggregate confidence (weighted by reinforcement)
        total_weight = sum(1 + m.reinforcement_count for m in cluster)
        weighted_confidence = sum(
            m.confidence * (1 + m.reinforcement_count)
            for m in cluster
        ) / total_weight
        
        # Create summary memory
        summary = Memory(
            compressed_summary=summary_text,
            raw_content="\n---\n".join(m.compressed_summary for m in cluster),
            embedding=embed_fn(summary_text),
            memory_type=MemoryType.SUMMARY,
            confidence=weighted_confidence,
            decay_rate=0.001,  # Very slow decay
            reinforcement_count=sum(m.reinforcement_count for m in cluster),
            consolidated_from=[m.id for m in cluster],
            tags=list(set(tag for m in cluster for tag in m.tags)),
        )
        
        return summary
    
    def _default_summarizer(self, cluster: List[Memory]) -> str:
        """
        Default summarizer - concatenates and shortens.
        
        In production, this would call an LLM to generate
        a proper abstract summary.
        """
        # Sort by confidence and take top points
        sorted_cluster = sorted(cluster, key=lambda m: -m.confidence)
        
        # Build summary from top 3 or all if fewer
        top = sorted_cluster[:3]
        summary_parts = [m.compressed_summary for m in top]
        
        # Simple combination
        combined = " Additionally, ".join(summary_parts)
        
        # Truncate if too long
        if len(combined) > 500:
            combined = combined[:497] + "..."
        
        return f"[Consolidated from {len(cluster)} memories] {combined}"
    
    def run(
        self,
        memories: List[Memory],
        index: VectorIndex,
        embed_fn: Callable[[str], np.ndarray],
        delete_fn: Callable[[List[str]], None],
        save_fn: Callable[[Memory], None],
    ) -> ConsolidationResult:
        """
        Run full consolidation cycle.
        
        Args:
            memories: All current memories
            index: Vector index for similarity search
            embed_fn: Function to embed text
            delete_fn: Function to delete memories by ID
            save_fn: Function to save new memories
            
        Returns:
            ConsolidationResult with statistics
        """
        start = datetime.now()
        
        # Phase 1: Find weak memories for deletion
        weak = self.decay_memories(memories)
        weak_ids = [m.id for m in weak]
        
        if weak_ids:
            delete_fn(weak_ids)
        
        # Phase 2: Find clusters for consolidation
        # Only consider memories that aren't being deleted
        remaining = [m for m in memories if m.id not in weak_ids]
        clusters = self.find_clusters(remaining, index)
        
        # Phase 3: Create summaries and delete source memories
        new_summaries = []
        consolidated_ids = []
        
        for cluster in clusters:
            # Create summary memory
            summary = self.consolidate_cluster(cluster, embed_fn)
            save_fn(summary)
            new_summaries.append(summary)
            
            # Mark source memories for deletion
            # (They're now represented by the summary)
            consolidated_ids.extend(m.id for m in cluster)
        
        if consolidated_ids:
            delete_fn(consolidated_ids)
        
        elapsed = (datetime.now() - start).total_seconds() * 1000
        
        return ConsolidationResult(
            deleted_count=len(weak_ids),
            deleted_ids=weak_ids,
            consolidated_count=len(consolidated_ids),
            new_summaries=new_summaries,
            time_taken_ms=elapsed,
        )


class LLMSummarizer:
    """
    LLM-based cluster summarizer for production use.
    
    Generates proper abstract summaries using an LLM.
    """
    
    PROMPT = """You are consolidating related memories into a single abstract summary.

Input memories:
{memories}

Create a single, cohesive summary that:
1. Captures the essential shared meaning
2. Preserves important nuances
3. Is shorter than the combined input
4. Does not reference being a "summary" or "consolidation"

Write the summary directly, no preamble:"""
    
    def __init__(self, llm_fn: Callable[[str], str]):
        """
        Initialize with LLM call function.
        
        Args:
            llm_fn: Function that takes prompt and returns completion
        """
        self._llm = llm_fn
    
    def __call__(self, cluster: List[Memory]) -> str:
        """Generate summary for cluster."""
        memories_text = "\n\n".join(
            f"- {m.compressed_summary} (confidence: {m.confidence:.2f})"
            for m in sorted(cluster, key=lambda m: -m.confidence)
        )
        
        prompt = self.PROMPT.format(memories=memories_text)
        
        return self._llm(prompt).strip()
