#!/usr/bin/env python3
"""
Example: Agent Memory Simulation

This simulates how an AI agent (like an LLM assistant) might use
the memory system across multiple sessions and contexts.

The key demonstration:
1. Building up memories over conversation turns  
2. Querying contextually relevant memories
3. Memories evolving through reinforcement and decay
4. Open loops tracking unresolved questions
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mnemosyne import MemoryStore, MemoryType


def simulate_conversation(store: MemoryStore, session_id: str, messages: list):
    """Simulate a conversation, adding memories and context."""
    print(f"\n--- Session: {session_id} ---\n")
    
    for role, content in messages:
        if role == "user":
            # User messages might contain preferences, facts, intents
            print(f"User: {content}")
            
            # Add as memory with session context
            mem = store.add_memory(
                content,
                source_context_id=session_id,
                context=f"User said this in session {session_id}"
            )
            print(f"  → Stored as [{mem.memory_type.value}]")
            
        elif role == "query":
            # Agent needs to recall relevant memories
            print(f"\nAgent retrieving memories for: '{content}'")
            
            results = store.query_memory(content, k=3)
            
            if results:
                print("  Recalled:")
                for r in results:
                    print(f"    - [{r.memory.memory_type.value}] "
                          f"{r.memory.compressed_summary[:50]}... "
                          f"(score={r.final_score:.2f})")
            else:
                print("  No relevant memories found")
            print()


def main():
    print("=" * 60)
    print("Agent Memory Simulation")
    print("=" * 60)
    
    store = MemoryStore(
        db_path=":memory:",
        use_mock_embeddings=True,
        use_mock_cognition=True,
    )
    
    # =========================================================================
    # SESSION 1: Learning about the user
    # =========================================================================
    
    simulate_conversation(store, "session-001", [
        ("user", "I'm working on a machine learning project"),
        ("user", "I prefer using PyTorch over TensorFlow"),
        ("user", "My deadline is next Friday"),
        ("query", "What framework should I recommend?"),
    ])
    
    # =========================================================================
    # SESSION 2: Continuing the conversation
    # =========================================================================
    
    simulate_conversation(store, "session-002", [
        ("user", "I'm stuck on the data preprocessing step"),
        ("user", "The dataset has about 10 million rows"),
        ("query", "What do I know about their project?"),
    ])
    
    # =========================================================================
    # SESSION 3: Open loops and questions
    # =========================================================================
    
    simulate_conversation(store, "session-003", [
        ("user", "Should I use GPU for training?"),  # Open loop
        ("user", "I wonder if I need more data"),     # Open loop
        ("query", "What unresolved questions are there?"),
    ])
    
    # Query specifically for open loops
    print("\n--- Checking Open Loops ---\n")
    
    open_loops = store.list_memories(
        memory_type=MemoryType.OPEN_LOOP,
        limit=10
    )
    
    print(f"Found {len(open_loops)} open loops:")
    for mem in open_loops:
        print(f"  ? {mem.compressed_summary}")
    
    # =========================================================================
    # SESSION 4: Resolution and reinforcement
    # =========================================================================
    
    simulate_conversation(store, "session-004", [
        ("user", "We decided to use GPU training in the cloud"),  # Resolves open loop
        ("user", "The PyTorch training loop is working now"),     # Reinforces preference
        ("query", "What's the status of the ML project?"),
    ])
    
    # =========================================================================
    # FINAL: Statistics and memory state
    # =========================================================================
    
    print("\n" + "=" * 60)
    print("FINAL MEMORY STATE")
    print("=" * 60 + "\n")
    
    stats = store.stats()
    print(f"Total memories: {stats['total_memories']}")
    print(f"\nBy type:")
    for mtype, count in stats['by_type'].items():
        if count > 0:
            print(f"  {mtype}: {count}")
    
    print(f"\nAll memories:")
    for mem in store.list_memories(sort_by="created_at", limit=20):
        strength = mem.compute_current_strength()
        print(f"  [{mem.memory_type.value:10}] "
              f"strength={strength:.2f}, "
              f"reinforced={mem.reinforcement_count}x: "
              f"{mem.compressed_summary[:40]}...")
    
    store.close()


if __name__ == "__main__":
    main()
