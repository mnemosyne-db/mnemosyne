#!/usr/bin/env python3
"""
Example: Using Mnemosyne with Groq

This demonstrates how to use Mnemosyne with Groq's super-fast LPU
for cognitive processing. This makes the "write path" (interpretation)
extremely fast.

Prerequisites:
    1. Set GROQ_API_KEY environment variable
    2. uv pip install groq
"""

import sys
import os
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()

# Add parent to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mnemosyne import MemoryStore, MemoryType
from mnemosyne.cognition import GroqCognitionProcessor


def main():
    print("=" * 60)
    print("Mnemosyne + Groq: Ultra-Fast Cognitive Memory")
    print("=" * 60)
    
    # Ensure API key is set
    if not os.environ.get("GROQ_API_KEY"):
        print("Error: GROQ_API_KEY environment variable is not set.")
        print("Please set it before running this example.")
        return

    # Initialize the Groq processor
    # You can specify models like "llama-3.3-70b-versatile"
    groq_processor = GroqCognitionProcessor(model="llama-3.3-70b-versatile")

    # Initialize MemoryStore with the Groq processor
    store = MemoryStore(
        db_path=":memory:",  # Use in-memory DB for example
        use_mock_embeddings=True,  # Use mock embeddings for simplicity
        cognition_processor=groq_processor,
    )

    print("\nPhase 1: Real-time Interpretation via Groq")
    print("-" * 40)

    inputs = [
        "I'm feeling really productive today using this new memory system!",
        "Remind me to refactor the database schema on Friday afternoon.",
        "The project is named Mnemosyne, after the Greek goddess of memory.",
    ]

    for text in inputs:
        start_time = datetime.now()
        memory = store.add_memory(text)
        duration = (datetime.now() - start_time).total_seconds()
        
        print(f"\nRaw: '{text}'")
        print(f"Time taken: {duration:.3f}s")
        print(f"Interpreted as: [{memory.memory_type.value}]")
        print(f"Summary: {memory.compressed_summary}")
        print(f"Confidence: {memory.confidence:.2f}")

    print("\nPhase 2: Cognitive Retrieval")
    print("-" * 40)

    query = "What is the project name and its origin?"
    print(f"Query: '{query}'")
    
    results = store.query_memory(query, k=2)
    
    for i, res in enumerate(results, 1):
        print(f"\n{i}. Score: {res.final_score:.3f}")
        print(f"   Summary: {res.memory.compressed_summary}")
        print(f"   Type: {res.memory.memory_type.value}")

    print("\n" + "=" * 60)
    print("Example complete!")
    print("By using Groq, the interpretation overhead is minimized while")
    print("maintaining high quality semantic structure.")
    print("=" * 60)

if __name__ == "__main__":
    main()
