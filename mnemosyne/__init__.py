"""
Mnemosyne: A Cognitive Memory System for LLMs

This is NOT a generic vector database. It's a memory system that treats
recall as reconstruction, not replay. Key principles:

1. Memory is lossy by design - forgetting is a feature
2. Retrieval favors cognitive relevance over textual similarity  
3. Memories evolve through reinforcement and decay
4. Abstraction emerges from consolidation of related memories

Usage:
    from mnemosyne import MemoryStore
    
    store = MemoryStore()
    store.add_memory("User prefers dark mode interfaces")
    results = store.query_memory("What UI preferences does the user have?")
"""

from mnemosyne.core.memory import Memory, MemoryType
from mnemosyne.core.store import MemoryStore

__all__ = ["Memory", "MemoryType", "MemoryStore"]
__version__ = "0.1.0"
