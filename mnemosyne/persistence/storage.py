"""
Memory Storage (SQLite)

Simple persistent storage for Memory objects.
Uses SQLite for durability without external dependencies.

Design decisions:
1. Embeddings stored as BLOB (efficient for vectors)
2. Separate index rebuilding on load (don't trust SQLite for vector ops)
3. Metadata in JSON for flexibility
4. Transaction batching for bulk operations

This layer is intentionally simple - it just persists Memory objects.
All cognitive logic lives in MemoryStore.
"""

import sqlite3
import json
from pathlib import Path
from typing import List, Optional, Iterator
import numpy as np

from mnemosyne.core.memory import Memory


class MemoryStorage:
    """
    SQLite-based persistence for Memory objects.
    
    Handles serialization/deserialization and provides
    basic CRUD operations. Does NOT handle vector indexing -
    that's the VectorIndex's job.
    """
    
    def __init__(self, db_path: str = "memories.db"):
        """
        Initialize storage.
        
        Args:
            db_path: Path to SQLite database file
        """
        self.db_path = Path(db_path)
        self._conn: Optional[sqlite3.Connection] = None
        self._init_db()
    
    def _get_conn(self) -> sqlite3.Connection:
        """Get or create database connection."""
        if self._conn is None:
            self._conn = sqlite3.connect(str(self.db_path))
            self._conn.row_factory = sqlite3.Row
        return self._conn
    
    def _init_db(self):
        """Initialize database schema."""
        conn = self._get_conn()
        conn.execute("""
            CREATE TABLE IF NOT EXISTS memories (
                id TEXT PRIMARY KEY,
                compressed_summary TEXT NOT NULL,
                raw_content TEXT,
                embedding BLOB,
                memory_type TEXT NOT NULL,
                confidence REAL NOT NULL,
                created_at TEXT NOT NULL,
                last_accessed TEXT NOT NULL,
                decay_rate REAL NOT NULL,
                reinforcement_count INTEGER NOT NULL,
                source_context_id TEXT,
                metadata TEXT
            )
        """)
        
        # Index for common queries
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_memory_type 
            ON memories(memory_type)
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_created_at 
            ON memories(created_at)
        """)
        
        conn.commit()
    
    def save(self, memory: Memory):
        """
        Save a memory to storage.
        
        Upserts - will update if ID exists.
        """
        conn = self._get_conn()
        
        # Serialize embedding to bytes
        embedding_blob = None
        if memory.embedding is not None:
            embedding_blob = memory.embedding.astype(np.float32).tobytes()
        
        # Serialize extra metadata
        metadata = json.dumps({
            "tags": memory.tags,
            "consolidated_from": memory.consolidated_from,
        })
        
        conn.execute("""
            INSERT OR REPLACE INTO memories 
            (id, compressed_summary, raw_content, embedding, memory_type,
             confidence, created_at, last_accessed, decay_rate,
             reinforcement_count, source_context_id, metadata)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            memory.id,
            memory.compressed_summary,
            memory.raw_content,
            embedding_blob,
            memory.memory_type.value,
            memory.confidence,
            memory.created_at.isoformat(),
            memory.last_accessed.isoformat(),
            memory.decay_rate,
            memory.reinforcement_count,
            memory.source_context_id,
            metadata,
        ))
        conn.commit()
    
    def save_batch(self, memories: List[Memory]):
        """Save multiple memories in a single transaction."""
        conn = self._get_conn()
        
        for memory in memories:
            embedding_blob = None
            if memory.embedding is not None:
                embedding_blob = memory.embedding.astype(np.float32).tobytes()
            
            metadata = json.dumps({
                "tags": memory.tags,
                "consolidated_from": memory.consolidated_from,
            })
            
            conn.execute("""
                INSERT OR REPLACE INTO memories 
                (id, compressed_summary, raw_content, embedding, memory_type,
                 confidence, created_at, last_accessed, decay_rate,
                 reinforcement_count, source_context_id, metadata)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                memory.id,
                memory.compressed_summary,
                memory.raw_content,
                embedding_blob,
                memory.memory_type.value,
                memory.confidence,
                memory.created_at.isoformat(),
                memory.last_accessed.isoformat(),
                memory.decay_rate,
                memory.reinforcement_count,
                memory.source_context_id,
                metadata,
            ))
        
        conn.commit()
    
    def load(self, memory_id: str) -> Optional[Memory]:
        """Load a single memory by ID."""
        conn = self._get_conn()
        
        row = conn.execute(
            "SELECT * FROM memories WHERE id = ?",
            (memory_id,)
        ).fetchone()
        
        if row is None:
            return None
        
        return self._row_to_memory(row)
    
    def load_all(self) -> Iterator[Memory]:
        """
        Load all memories as an iterator.
        
        Uses iterator to avoid loading everything into memory at once.
        """
        conn = self._get_conn()
        
        cursor = conn.execute("SELECT * FROM memories")
        
        for row in cursor:
            yield self._row_to_memory(row)
    
    def delete(self, memory_id: str) -> bool:
        """
        Delete a memory by ID.
        
        Returns True if deleted, False if not found.
        """
        conn = self._get_conn()
        
        cursor = conn.execute(
            "DELETE FROM memories WHERE id = ?",
            (memory_id,)
        )
        conn.commit()
        
        return cursor.rowcount > 0
    
    def delete_batch(self, memory_ids: List[str]):
        """Delete multiple memories in a single transaction."""
        if not memory_ids:
            return
        
        conn = self._get_conn()
        
        placeholders = ",".join("?" * len(memory_ids))
        conn.execute(
            f"DELETE FROM memories WHERE id IN ({placeholders})",
            memory_ids
        )
        conn.commit()
    
    def count(self) -> int:
        """Return total number of stored memories."""
        conn = self._get_conn()
        row = conn.execute("SELECT COUNT(*) FROM memories").fetchone()
        return row[0]
    
    def _row_to_memory(self, row: sqlite3.Row) -> Memory:
        """Convert a database row to Memory object."""
        from datetime import datetime
        from mnemosyne.core.memory import MemoryType
        
        # Deserialize embedding
        embedding = None
        if row["embedding"] is not None:
            embedding = np.frombuffer(row["embedding"], dtype=np.float32)
        
        # Deserialize metadata
        metadata = json.loads(row["metadata"]) if row["metadata"] else {}
        
        return Memory(
            id=row["id"],
            compressed_summary=row["compressed_summary"],
            raw_content=row["raw_content"],
            embedding=embedding,
            memory_type=MemoryType(row["memory_type"]),
            confidence=row["confidence"],
            created_at=datetime.fromisoformat(row["created_at"]),
            last_accessed=datetime.fromisoformat(row["last_accessed"]),
            decay_rate=row["decay_rate"],
            reinforcement_count=row["reinforcement_count"],
            source_context_id=row["source_context_id"],
            tags=metadata.get("tags", []),
            consolidated_from=metadata.get("consolidated_from", []),
        )
    
    def close(self):
        """Close database connection."""
        if self._conn is not None:
            self._conn.close()
            self._conn = None
