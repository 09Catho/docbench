import xxhash
import sqlite3
import os
import json
from typing import Optional
from docbench.scoring import DocumentScore
from pydantic import BaseModel

class CacheStats(BaseModel):
    hits: int
    misses: int
    size_bytes: int

class HashCache:
    def __init__(self, cache_dir: str = "~/.docbench"):
        self.cache_dir = os.path.expanduser(cache_dir)
        os.makedirs(self.cache_dir, exist_ok=True)
        self.db_path = os.path.join(self.cache_dir, "cache.db")
        self._init_db()
        self.hits = 0
        self.misses = 0

    def _init_db(self):
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        c.execute('''CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, score_json TEXT)''')
        conn.commit()
        conn.close()

    def _generate_key(self, pipeline_source: str, schema_json: str, doc_content: bytes) -> str:
        h = xxhash.xxh64()
        h.update(pipeline_source.encode('utf-8'))
        h.update(schema_json.encode('utf-8'))
        h.update(doc_content)
        return h.hexdigest()

    def get(self, key: str) -> Optional[DocumentScore]:
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        c.execute("SELECT score_json FROM cache WHERE key = ?", (key,))
        row = c.fetchone()
        conn.close()

        if row:
            self.hits += 1
            return DocumentScore.model_validate_json(row[0])
        else:
            self.misses += 1
            return None

    def set(self, key: str, score: DocumentScore) -> None:
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        c.execute("INSERT OR REPLACE INTO cache (key, score_json) VALUES (?, ?)", (key, score.model_dump_json()))
        conn.commit()
        conn.close()

    def invalidate_pipeline(self, pipeline_hash: str) -> None:
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        c.execute("DELETE FROM cache")
        conn.commit()
        conn.close()

    def stats(self) -> CacheStats:
        size = os.path.getsize(self.db_path) if os.path.exists(self.db_path) else 0
        return CacheStats(hits=self.hits, misses=self.misses, size_bytes=size)
