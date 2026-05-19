"""Local, regenerable embedding cache for ailog 'cache' storage mode.

The committed .ailog text log is the source of truth; this SQLite cache is a
derived artifact that lives in a gitignored .ailog.cache/ directory and can be
rebuilt at any time with `ailog reindex`.
"""

import hashlib
import sqlite3
from pathlib import Path

import numpy as np

from ailog.embeddings import embed_batch

CACHE_DIR_NAME = ".ailog.cache"
DB_NAME = "index.db"


def cache_dir(log_path: Path) -> Path:
    return log_path.parent / CACHE_DIR_NAME


def content_hash(msg: str, model: str) -> str:
    """Hash that changes if an entry's text or the embedding model changes."""
    return hashlib.sha256(f"{model}\x00{msg}".encode()).hexdigest()


def _connect(log_path: Path) -> sqlite3.Connection:
    directory = cache_dir(log_path)
    directory.mkdir(exist_ok=True)
    conn = sqlite3.connect(directory / DB_NAME)
    conn.execute(
        "CREATE TABLE IF NOT EXISTS embeddings ("
        "id TEXT PRIMARY KEY, content_hash TEXT, model TEXT, vector BLOB)"
    )
    return conn


def upsert_one(log_path: Path, entry_id: str, msg: str, model: str, vector: list[float]) -> None:
    """Insert or replace a single entry's embedding in the cache."""
    conn = _connect(log_path)
    try:
        conn.execute(
            "INSERT OR REPLACE INTO embeddings (id, content_hash, model, vector) "
            "VALUES (?, ?, ?, ?)",
            (entry_id, content_hash(msg, model), model, np.asarray(vector, dtype=np.float32).tobytes()),
        )
        conn.commit()
    finally:
        conn.close()


def ensure_index(
    log_path: Path,
    entries: list[dict],
    client,
    model: str,
) -> tuple[dict[str, np.ndarray], int]:
    """Make the cache consistent with `entries` and return {id: vector}.

    Missing or stale entries are embedded (batched); rows for entries no longer
    in the log are pruned. Returns the vector map and the count newly embedded.
    """
    conn = _connect(log_path)
    try:
        existing = {
            row[0]: (row[1], row[2])
            for row in conn.execute("SELECT id, content_hash, model FROM embeddings")
        }

        to_embed: list[tuple[str, str, str]] = []  # (id, msg, hash)
        for entry in entries:
            entry_id = entry.get("id")
            if not entry_id:
                continue
            msg = entry.get("msg", "")
            digest = content_hash(msg, model)
            cached = existing.get(entry_id)
            if cached is None or cached[0] != digest or cached[1] != model:
                to_embed.append((entry_id, msg, digest))

        newly_embedded = len(to_embed)
        if to_embed:
            vectors = embed_batch(client, [m for _, m, _ in to_embed], model=model)
            conn.executemany(
                "INSERT OR REPLACE INTO embeddings (id, content_hash, model, vector) "
                "VALUES (?, ?, ?, ?)",
                [
                    (entry_id, digest, model, np.asarray(vec, dtype=np.float32).tobytes())
                    for (entry_id, _, digest), vec in zip(to_embed, vectors, strict=True)
                ],
            )
            conn.commit()

        valid_ids = {e.get("id") for e in entries}
        stale = [eid for eid in existing if eid not in valid_ids]
        if stale:
            conn.executemany("DELETE FROM embeddings WHERE id = ?", [(eid,) for eid in stale])
            conn.commit()

        result = {
            row[0]: np.frombuffer(row[1], dtype=np.float32)
            for row in conn.execute("SELECT id, vector FROM embeddings")
        }
        return result, newly_embedded
    finally:
        conn.close()
