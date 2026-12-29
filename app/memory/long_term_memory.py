
import os
import sqlite3
from pathlib import Path
from datetime import datetime, timezone


# Keep persistent memory outside the public source checkout.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB_PATH = Path(os.environ.get("TRON_DATA_DIR") or (Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "TRON-Community")) / "tron_memory.db"


class LongTermMemory:
    """Local SQLite storage for TRON's long-term memories."""

    def __init__(self, db_path=None):
        self.db_path = Path(db_path) if db_path else DEFAULT_DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._create_table()

    def _connect(self):
        connection = sqlite3.connect(self.db_path, timeout=10)
        connection.row_factory = sqlite3.Row
        return connection

    def _create_table(self):
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )

    def add(self, content):
        """Save a memory and return its ID, or raise an error."""
        content = " ".join(str(content).split())

        if not content:
            raise ValueError("Memory cannot be empty.")

        if len(content) > 1000:
            raise ValueError("Memory cannot exceed 1000 characters.")

        timestamp = datetime.now(timezone.utc).isoformat()

        with self._connect() as connection:
            cursor = connection.execute(
                """
                INSERT INTO memories (content, created_at, updated_at)
                VALUES (?, ?, ?)
                """,
                (content, timestamp, timestamp),
            )
            memory_id = cursor.lastrowid

        if memory_id is None:
            raise RuntimeError("The database did not return a memory ID.")

        return memory_id

    def list_memories(self):
        """Return all memories, oldest first."""
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT id, content, created_at, updated_at
                FROM memories
                ORDER BY id ASC
                """
            ).fetchall()

        return [dict(row) for row in rows]

    def edit(self, memory_id, new_content):
        """Update a memory. Return True if it existed."""
        new_content = " ".join(str(new_content).split())

        if not new_content:
            raise ValueError("Memory cannot be empty.")

        if len(new_content) > 1000:
            raise ValueError("Memory cannot exceed 1000 characters.")

        timestamp = datetime.now(timezone.utc).isoformat()

        with self._connect() as connection:
            cursor = connection.execute(
                """
                UPDATE memories
                SET content = ?, updated_at = ?
                WHERE id = ?
                """,
                (new_content, timestamp, memory_id),
            )

        return cursor.rowcount > 0

    def delete(self, memory_id):
        """Delete one memory. Return True if it existed."""
        with self._connect() as connection:
            cursor = connection.execute(
                "DELETE FROM memories WHERE id = ?",
                (memory_id,),
            )

        return cursor.rowcount > 0

    def clear(self):
        """Delete every stored memory. The caller must confirm first."""
        with self._connect() as connection:
            cursor = connection.execute("DELETE FROM memories")
            deleted_count = cursor.rowcount

        return deleted_count
