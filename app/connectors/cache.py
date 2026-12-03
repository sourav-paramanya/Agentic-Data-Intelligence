"""In-memory and Redis-backed DataFrame caches using Arrow IPC serialization."""

import io
import time
import uuid
from collections import OrderedDict
from threading import Lock

import pandas as pd

from app.connectors.base import BaseDataFrameCache


class InMemoryDataFrameCache(BaseDataFrameCache):
    """Thread-safe, TTL-aware LRU in-memory DataFrame cache for single-process dev."""

    def __init__(self, max_entries: int = 128) -> None:
        self._max_entries = max_entries
        self._store: OrderedDict[str, tuple[pd.DataFrame, float]] = OrderedDict()
        self._lock = Lock()

    def put(self, df: pd.DataFrame, ttl_sec: int = 1800) -> str:
        df_id = f"df_{uuid.uuid4().hex[:12]}"
        expires_at = time.monotonic() + ttl_sec
        with self._lock:
            self._evict_expired()
            while len(self._store) >= self._max_entries:
                self._store.popitem(last=False)
            self._store[df_id] = (df.copy(), expires_at)
        return df_id

    def get(self, dataframe_id: str) -> pd.DataFrame | None:
        with self._lock:
            entry = self._store.get(dataframe_id)
            if entry is None:
                return None
            df, expires_at = entry
            if time.monotonic() > expires_at:
                del self._store[dataframe_id]
                return None
            self._store.move_to_end(dataframe_id)
            return df.copy()

    def delete(self, dataframe_id: str) -> None:
        with self._lock:
            self._store.pop(dataframe_id, None)

    def _evict_expired(self) -> None:
        now = time.monotonic()
        expired = [k for k, (_, exp) in self._store.items() if now > exp]
        for k in expired:
            del self._store[k]


class RedisDataFrameCache(BaseDataFrameCache):
    """Redis-backed DataFrame cache storing Apache Arrow IPC bytes with TTL."""

    def __init__(self, redis_url: str, key_prefix: str = "adi:df:") -> None:
        import redis

        self._client = redis.from_url(redis_url, decode_responses=False)
        self._prefix = key_prefix

    def put(self, df: pd.DataFrame, ttl_sec: int = 1800) -> str:
        df_id = f"df_{uuid.uuid4().hex[:12]}"
        buf = io.BytesIO()
        df.to_parquet(buf, engine="pyarrow", index=False)
        self._client.setex(f"{self._prefix}{df_id}", ttl_sec, buf.getvalue())
        return df_id

    def get(self, dataframe_id: str) -> pd.DataFrame | None:
        raw = self._client.get(f"{self._prefix}{dataframe_id}")
        if raw is None:
            return None
        return pd.read_parquet(io.BytesIO(raw), engine="pyarrow")

    def delete(self, dataframe_id: str) -> None:
        self._client.delete(f"{self._prefix}{dataframe_id}")
