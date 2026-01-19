#!/usr/bin/env python3
"""
Example: Time-Based Memory Decay

This demonstrates how memories decay over time, and how
consolidation handles that decay by deleting weak memories
and abstracting clusters.

We simulate passage of time by manually adjusting created_at.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datetime import datetime, timedelta
from mnemosyne import MemoryStore, MemoryType
from mnemosyne.core.memory import Memory, DEFAULT_DECAY_RATES


def main():
    print("=" * 60)
    print("Time-Based Memory Decay Demo")
    print("=" * 60)
    print()
    
    store = MemoryStore(
        db_path=":memory:",
        use_mock_embeddings=True,
        use_mock_cognition=True,
    )
    
    now = datetime.now()
    
    # =========================================================================
    # Create memories at different ages
    # =========================================================================
    
    print("Creating memories at different ages...")
    print()
    
    # Recent memories (1 day old)
    recent = store.add_memory(
        "Just learned about a new API endpoint",
        memory_type=MemoryType.ACTION,
        skip_cognition=True,
    )
    recent.created_at = now - timedelta(days=1)
    
    # Week-old memories
    week_old = store.add_memory(
        "The project uses Redis for caching",
        memory_type=MemoryType.FACT,
        skip_cognition=True,
    )
    week_old.created_at = now - timedelta(days=7)
    
    # Month-old memories
    month_old = store.add_memory(
        "User prefers dark mode",
        memory_type=MemoryType.PREFERENCE,
        skip_cognition=True,
    )
    month_old.created_at = now - timedelta(days=30)
    
    # Old action (should be weak - actions decay fast)
    old_action = store.add_memory(
        "Ran the test suite yesterday",
        memory_type=MemoryType.ACTION,
        skip_cognition=True,
    )
    old_action.created_at = now - timedelta(days=14)  # 2 weeks for an action is ancient
    
    # =========================================================================
    # Show decay in action
    # =========================================================================
    
    print("Memory strengths by age and type:")
    print("-" * 50)
    print()
    
    for mem in store.list_memories(sort_by="created_at"):
        age_days = (now - mem.created_at).days
        strength = mem.compute_current_strength()
        decay_rate = DEFAULT_DECAY_RATES.get(mem.memory_type, 0.05)
        
        bar = "█" * int(strength * 20) + "░" * (20 - int(strength * 20))
        
        print(f"  {mem.memory_type.value:12} | age={age_days:3}d | "
              f"decay={decay_rate:.3f} | strength: [{bar}] {strength:.3f}")
        print(f"              | {mem.compressed_summary[:45]}...")
        print()
    
    # =========================================================================
    # Show how decay affects retrieval
    # =========================================================================
    
    print("\nRetrieval ranking factors in decay:")
    print("-" * 50)
    
    query = "What do we know about the system?"
    print(f"\nQuery: '{query}'")
    print()
    
    results = store.query_memory(query, k=5, auto_reinforce=False)
    
    for r in results:
        age_days = (now - r.memory.created_at).days
        print(f"  score={r.final_score:.3f} | "
              f"sim={r.similarity:.3f} × time={r.time_weight:.3f} | "
              f"age={age_days}d | {r.memory.compressed_summary[:30]}...")
    
    # =========================================================================
    # Run consolidation to clean up
    # =========================================================================
    
    print("\n" + "-" * 50)
    print("Running consolidation (decay threshold = 0.1)...")
    print("-" * 50)
    print()
    
    # Lower threshold for demo
    store._consolidator.deletion_threshold = 0.3
    
    result = store.decay_and_consolidate()
    
    print(f"Deleted {result.deleted_count} weak memories:")
    for mid in result.deleted_ids:
        print(f"  - {mid[:8]}...")
    
    print(f"\nRemaining memories: {len(store)}")
    
    for mem in store.list_memories():
        strength = mem.compute_current_strength()
        print(f"  [{mem.memory_type.value:12}] strength={strength:.3f}: "
              f"{mem.compressed_summary[:40]}...")
    
    store.close()
    
    print()
    print("=" * 60)
    print("Key insight: Different memory types decay at different rates.")
    print("Actions fade quickly. Preferences persist.")
    print("Consolidation removes what's no longer relevant.")
    print("=" * 60)


if __name__ == "__main__":
    main()
