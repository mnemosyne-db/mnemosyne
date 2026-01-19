#!/usr/bin/env python3
"""
Example: Cognitive Memory System in Action

This demonstrates the key features that distinguish this system
from a traditional vector database:

1. Memory is INTERPRETED, not just stored
2. Retrieval is COGNITIVE, not just similarity
3. FORGETTING is a feature - weak memories decay
4. CONSOLIDATION abstracts details into general knowledge

Run with: python examples/basic_usage.py
"""

import sys
import os

# Add parent to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datetime import datetime, timedelta
import time

from mnemosyne import MemoryStore, Memory, MemoryType


def main():
    print("=" * 60)
    print("Mnemosyne: Cognitive Memory System Demo")
    print("=" * 60)
    print()
    
    # Create a fresh memory store (in-memory for demo)
    # Using mock embeddings and cognition for no external dependencies
    store = MemoryStore(
        db_path=":memory:",  # In-memory SQLite for demo
        use_mock_embeddings=True,
        use_mock_cognition=True,
    )
    
    # =========================================================================
    # PART 1: ADDING MEMORIES
    # =========================================================================
    
    print("PART 1: ADDING MEMORIES")
    print("-" * 40)
    print()
    
    # The key insight: we don't store raw text as-is.
    # The cognition layer interprets it first.
    
    memories_to_add = [
        # Preferences (slow decay)
        "I really prefer dark mode interfaces, they're easier on my eyes",
        "I like concise explanations rather than verbose ones",
        
        # Beliefs
        "I think microservices are overused in small projects",
        "In my opinion, Python is great for prototyping",
        
        # Facts
        "The project uses PostgreSQL 14 as the main database",
        "There are 47 active users in the system",
        
        # Intents / Goals
        "I want to refactor the authentication module next week",
        "I'm planning to add dark mode support to the UI",
        
        # Open loops (questions, pending items)
        "Should we migrate to TypeScript for the frontend?",
        "I'm not sure if we need Redis caching yet",
        
        # Actions (fast decay)
        "I just finished reviewing the pull request",
        "Deployed the new version to staging",
    ]
    
    print("Adding memories... (notice the interpretation)")
    print()
    
    for content in memories_to_add:
        memory = store.add_memory(content)
        print(f"  [{memory.memory_type.value:10}] {memory.compressed_summary[:50]}...")
        print(f"               confidence={memory.confidence:.2f}, decay_rate={memory.decay_rate}")
        print()
    
    print(f"Total memories: {len(store)}")
    print()
    
    # =========================================================================
    # PART 2: QUERYING WITH COGNITIVE SCORING
    # =========================================================================
    
    print("PART 2: QUERYING WITH COGNITIVE SCORING")
    print("-" * 40)
    print()
    
    # The query is embedded and compared, but final ranking uses
    # more than just similarity - it includes temporal weight,
    # confidence, and reinforcement.
    
    query = "What are the user's UI preferences?"
    print(f"Query: '{query}'")
    print()
    
    results = store.query_memory(query, k=5)
    
    print("Results (ranked by cognitive relevance, not just similarity):")
    print()
    for i, result in enumerate(results, 1):
        m = result.memory
        print(f"  {i}. [{m.memory_type.value:10}] {m.compressed_summary[:40]}...")
        print(f"     similarity={result.similarity:.3f}, "
              f"time_weight={result.time_weight:.3f}, "
              f"final_score={result.final_score:.3f}")
        print()
    
    # =========================================================================
    # PART 3: FILTERING BY MEMORY TYPE
    # =========================================================================
    
    print("PART 3: FILTERING BY MEMORY TYPE")
    print("-" * 40)
    print()
    
    query = "What's happening with the project?"
    print(f"Query: '{query}'")
    print()
    
    # Query only facts and actions - no opinions
    print("Filtering to FACT and ACTION types only:")
    results = store.query_memory(
        query,
        k=5,
        memory_types=[MemoryType.FACT, MemoryType.ACTION]
    )
    
    for result in results:
        m = result.memory
        print(f"  [{m.memory_type.value:10}] {m.compressed_summary}")
    print()
    
    # =========================================================================
    # PART 4: REINFORCEMENT
    # =========================================================================
    
    print("PART 4: REINFORCEMENT (USE IT OR LOSE IT)")
    print("-" * 40)
    print()
    
    # Find a memory and reinforce it multiple times
    # (simulating repeated access)
    
    preference_memories = store.list_memories(
        memory_type=MemoryType.PREFERENCE,
        limit=1
    )
    
    if preference_memories:
        pref = preference_memories[0]
        print(f"Reinforcing: '{pref.compressed_summary}'")
        print(f"  Before: reinforcement_count={pref.reinforcement_count}")
        
        # Reinforce 5 times (simulating repeated recall)
        for _ in range(5):
            store.reinforce_memory(pref.id)
        
        print(f"  After:  reinforcement_count={pref.reinforcement_count}")
        print()
        
        # Now query again - reinforced memory should score higher
        print("Query 'preferences' - reinforced memory should rank higher:")
        results = store.query_memory("user preferences", k=3)
        for result in results:
            m = result.memory
            print(f"  score={result.final_score:.3f} "
                  f"(reinforced={m.reinforcement_count}x): {m.compressed_summary[:40]}...")
    print()
    
    # =========================================================================
    # PART 5: MEMORY STRENGTH AND DECAY
    # =========================================================================
    
    print("PART 5: MEMORY STRENGTH AND DECAY")
    print("-" * 40)
    print()
    
    print("Memory strengths by type (different decay rates):")
    print()
    
    for mtype in MemoryType:
        memories = store.list_memories(memory_type=mtype)
        if memories:
            avg_strength = sum(m.compute_current_strength() for m in memories) / len(memories)
            avg_decay = sum(m.decay_rate for m in memories) / len(memories)
            print(f"  {mtype.value:12}: {len(memories)} memories, "
                  f"avg_strength={avg_strength:.3f}, avg_decay_rate={avg_decay:.3f}")
    print()
    
    # =========================================================================
    # PART 6: CONSOLIDATION
    # =========================================================================
    
    print("PART 6: CONSOLIDATION (FORGETTING + ABSTRACTION)")
    print("-" * 40)
    print()
    
    # Add more related memories to create clusters
    related_facts = [
        "The project uses FastAPI for the backend",
        "FastAPI is running on port 8000",
        "The FastAPI server uses uvicorn",
        "We have 3 FastAPI endpoints for authentication",
    ]
    
    print("Adding related facts to create a cluster...")
    for content in related_facts:
        store.add_memory(content, memory_type=MemoryType.FACT)
    
    print(f"Total memories before consolidation: {len(store)}")
    
    # Run consolidation
    result = store.decay_and_consolidate()
    
    print(f"\nConsolidation results:")
    print(f"  Deleted (weak): {result.deleted_count}")
    print(f"  Consolidated: {result.consolidated_count}")
    print(f"  New summaries: {len(result.new_summaries)}")
    print(f"  Time: {result.time_taken_ms:.1f}ms")
    print()
    
    if result.new_summaries:
        print("New summary memories created:")
        for summary in result.new_summaries:
            print(f"  [{summary.memory_type.value}] {summary.compressed_summary[:70]}...")
    
    print(f"\nTotal memories after consolidation: {len(store)}")
    print()
    
    # =========================================================================
    # PART 7: STATISTICS
    # =========================================================================
    
    print("PART 7: FINAL STATISTICS")
    print("-" * 40)
    print()
    
    stats = store.stats()
    print(f"Total memories: {stats['total_memories']}")
    print(f"By type:")
    for mtype, count in stats['by_type'].items():
        if count > 0:
            print(f"  {mtype}: {count}")
    print(f"Average strength: {stats['avg_strength']:.3f}")
    print(f"Total reinforcements: {stats['total_reinforcements']}")
    print()
    
    # Cleanup
    store.close()
    
    print("=" * 60)
    print("Demo complete! Key takeaways:")
    print("- Memory is interpreted by cognition, not just stored")
    print("- Retrieval uses cognitive scoring, not just similarity")
    print("- Different memory types decay at different rates")
    print("- Reinforcement strengthens memories")
    print("- Consolidation abstracts clusters into summaries")
    print("=" * 60)


if __name__ == "__main__":
    main()
