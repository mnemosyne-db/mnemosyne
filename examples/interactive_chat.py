#!/usr/bin/env python3
"""
Example: Interactive Cognitive Chat with Groq

This example demonstrates a real-time interactive terminal session where
Mnemosyne acts as the "Cognitive Memory" for an AI agent.

Every time you say something:
1. Mnemosyne queries past memories to find relevant context.
2. The agent "recalls" what it knows about the topic.
3. The new input is interpreted via Groq and stored as a structured memory.

Prerequisites:
    1. Set GROQ_API_KEY in your .env file or environment
    2. uv sync --all-extras
"""

import sys
import os
from dotenv import load_dotenv

# Load environment variables from .env
load_dotenv()

# Add parent to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mnemosyne import MemoryStore, MemoryType
from mnemosyne.cognition import GroqCognitionProcessor

# Custom styles for terminal output
# --- Visuals ---
GREEN = "\033[0;32m"
BLUE = "\033[0;34m"
CYAN = "\033[0;36m"
YELLOW = "\033[1;33m"
BOLD = "\033[1m"
NC = "\033[0m" # No Color

def main():
    print(f"{BOLD}{CYAN}=" * 60)
    print("Mnemosyne Interactive Memory Session (Powered by Groq)")
    print("=" * 60 + f"{NC}\n")
    
    # Ensure API key is set
    if not os.environ.get("GROQ_API_KEY"):
        print(f"{YELLOW}Warning: GROQ_API_KEY environment variable is not set.{NC}")
        print("Please set it in your .env file or export it before running.")
        return

    # 1. Initialize Groq Cognition
    # Llama 3 on Groq provides sub-second interpretation and classification
    try:
        groq_processor = GroqCognitionProcessor(model="llama-3.3-70b-versatile")
    except Exception as e:
        print(f"Failed to initialize Groq: {e}")
        return

    # 2. Initialize MemoryStore
    # We'll use a local persistence file to show how it remembers across restarts
    db_name = "interactive_chat.db"
    store = MemoryStore(
        db_path=db_name,
        use_mock_embeddings=True,  # Mock embeddings for deterministic local testing
        cognition_processor=groq_processor
    )

    print(f"{GREEN}Memory loaded.{NC} Currently tracking {BOLD}{len(store)}{NC} memories.")
    print(f"Type '{BOLD}exit{NC}' to quit, '{BOLD}clear{NC}' to reset memory, or '{BOLD}stats{NC}' for info.\n")

    while True:
        try:
            user_input = input(f"{BOLD}You > {NC}").strip()
        except EOFError:
            break

        if not user_input:
            continue
        
        low_input = user_input.lower()
        if low_input == 'exit':
            break
        elif low_input == 'clear':
            store.clear()
            print(f"{YELLOW}Memory wiped.{NC}\n")
            continue
        elif low_input == 'stats':
            stats = store.stats()
            print(f"\n{BLUE}--- Memory Stats ---{NC}")
            print(f"Total: {stats['total_memories']}")
            for mtype, count in stats['by_type'].items():
                if count > 0:
                    print(f"  {mtype}: {count}")
            print(f"Avg Strength: {stats['avg_strength']:.2f}")
            print(f"{BLUE}--------------------{NC}\n")
            continue

        # 🎯 STEP 1: CONTEXTUAL RECALL
        # Before storing the new thing, let's see what we already know.
        print(f"{BLUE}Searching memory...{NC}", end="\r")
        # We query for related context with a high recency bias
        past_memories = store.query_memory(user_input, k=3, recency_bias=0.8)
        
        if past_memories:
            print(f"{YELLOW}Mnemosyne Recalls:{NC}")
            for r in past_memories:
                m = r.memory
                # Different types get different prefixes for "flavor"
                prefix = {
                    MemoryType.PREFERENCE: "User Preference: ",
                    MemoryType.FACT: "Known Fact: ",
                    MemoryType.BELIEF: "User Believes: ",
                    MemoryType.INTENT: "Current Goal: ",
                    MemoryType.OPEN_LOOP: "Unresolved: ",
                }.get(m.memory_type, "")
                
                print(f"  • {prefix}{m.compressed_summary} {CYAN}(conf: {m.confidence:.2f}){NC}")
            print()
        else:
            print(f"{BLUE}No relevant context found.{NC}")

        # 🧠 STEP 2: COGNITIVE INGESTION
        # Interpret the new input via Groq and store it.
        print(f"{BLUE}Interpreting intent...{NC}", end="\r")
        memory = store.add_memory(user_input)
        
        print(f"{GREEN}Remembered!{NC} Type: {BOLD}{memory.memory_type.value}{NC}")
        print(f"Gist: {memory.compressed_summary}\n")

    print(f"\n{CYAN}Session ended. Mnemosyne persistence saved to {db_name}.{NC}")

if __name__ == "__main__":
    main()
