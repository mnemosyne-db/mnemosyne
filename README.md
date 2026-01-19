# Mnemosyne

**A Cognitive Memory System for LLMs**

This is NOT a generic vector database. It's a memory system that treats recall as *reconstruction*, not replay.

## Philosophy

> Memory is reconstructed, not replayed.
> Retrieval favors cognitive relevance, not raw textual similarity.
> Forgetting is a feature, not a bug.

Traditional vector databases treat memory as static embeddings - store text, generate vector, retrieve by similarity. This works for document search but fails for cognitive memory because:

1. **Memory degrades** - The human mind forgets, and that's useful
2. **Memory evolves** - Repeated access strengthens; neglect weakens
3. **Memory abstracts** - Details fade, patterns persist
4. **Memory is interpretive** - We remember meaning, not verbatim text

## Key Features

### 🧠 Cognitive Write Path
Raw text → LLM interpretation → Compressed summary → Embedding

We don't embed raw text. We embed the LLM's **interpretation** of that text.

### 🎯 Cognitive Retrieval
```
score = similarity × time_weight × confidence × log(1 + reinforcement)
```

Retrieval combines:
- Semantic similarity (cosine)
- Temporal recency (recent > old)
- Memory confidence
- Reinforcement strength

### 🌙 Memory Decay
Different memory types decay at different rates:
- **Preferences** persist nearly forever (0.5% daily decay)
- **Facts** decay slowly (2% daily)
- **Actions** fade quickly (20% daily)

### 🔄 Consolidation
Periodic consolidation:
- Deletes weak memories (forgetting)
- Clusters related memories
- Abstracts clusters into summaries
- Old details → General knowledge

### 🚀 Groq Support
Mnemosyne supports ultra-fast cognition using the [Groq SDK](https://github.com/groq/groq-python). This allows the system to interpret and classify memories in milliseconds.

```python
from mnemosyne import MemoryStore
from mnemosyne.cognition import GroqCognitionProcessor

# Initialize with Groq
groq_processor = GroqCognitionProcessor(model="llama-3.3-70b-versatile")
store = MemoryStore(cognition_processor=groq_processor)
```

### 📊 Memory Types

| Type | Description | Decay Rate |
|------|-------------|------------|
| `belief` | Things believed true | 1% |
| `intent` | Goals and plans | 5% |
| `open_loop` | Questions, pending | 15% |
| `fact` | Factual information | 2% |
| `preference` | Likes/dislikes | 0.5% |
| `summary` | Consolidated memories | 0.1% |
| `action` | Things that happened | 20% |

## Installation

### Remote Installation (Unix/macOS/Windows Bash)
Run the following in your terminal to install `uv` (if missing), clone the repo, and set up the environment:
```bash
curl -LsSf https://raw.githubusercontent.com/mnemosyne-db/mnemosyne/main/install.sh | bash
```

### Local Manual Installation
We always use `uv` for dependency management:

```bash
# Clone the repository
git clone https://github.com/mnemosyne-db/mnemosyne
cd mnemosyne

# Install and sync (requires uv)
uv sync --all-extras
```

## Quick Start

```python
from mnemosyne import MemoryStore

store = MemoryStore()

# Add memories (automatically interpreted and classified)
store.add_memory("User prefers dark mode interfaces")
store.add_memory("The project uses PostgreSQL 14")
store.add_memory("Planning to refactor auth module")

# Query with cognitive scoring
results = store.query_memory("What are the UI preferences?")
for r in results:
    print(f"{r.memory.memory_type}: {r.memory.compressed_summary}")
    print(f"  score={r.final_score:.3f}")

# Reinforce important memories
store.reinforce_memory(results[0].memory.id)

# Run consolidation (decay + abstraction)
result = store.decay_and_consolidate()
print(f"Deleted: {result.deleted_count}, Consolidated: {result.consolidated_count}")
```

## Architecture

```
mnemosyne/
├── core/
│   ├── memory.py      # Memory dataclass and types
│   └── store.py       # Main MemoryStore orchestrator
├── embedding/
│   ├── base.py        # Pluggable embedding interface
│   └── mock.py        # Mock + SentenceTransformer backends
├── indexing/
│   └── index.py       # Vector index (swappable with FAISS)
├── cognition/
│   └── processor.py   # LLM interpretation layer
├── persistence/
│   └── storage.py     # SQLite persistence
└── consolidation/
    └── consolidator.py  # Decay and cluster abstraction
```

## Examples

```bash
# Basic usage demo
python examples/basic_usage.py

# Agent memory simulation
python examples/agent_simulation.py

# Time-based decay demo
python examples/time_decay.py

# Interactive chat with Groq (requires GROQ_API_KEY)
python examples/interactive_chat.py
```

## Testing

```bash
uv sync --all-extras
uv run pytest
```

## Design Decisions

### Why embed summaries, not raw text?
Human memory doesn't store verbatim transcripts. We remember the gist, colored by interpretation. Embedding the LLM-generated summary captures semantic intent, not surface text.

### Why different decay rates?
Not all memories are equal. Preferences should persist. Actions are ephemeral. This mirrors how human memory works - we remember who we are longer than what we did yesterday.

### Why consolidation?
As memories accumulate, we need to abstract. Instead of 10 memories about "database config", consolidate into one summary: "The system uses PostgreSQL with specific configurations." Details fade, essence persists.

### Why reinforcement?
"Use it or lose it." Frequently recalled memories resist decay. This creates a natural priority system - important memories get accessed, strengthened, and persist.

## Non-Goals

- ❌ Billion-scale vector search
- ❌ Generic document retrieval
- ❌ Chat application wrapper
- ❌ External service dependencies

## License

[MIT](LICENSE)
