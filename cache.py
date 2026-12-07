"""
Small disk cache for finished API results.

Why: a 1-hour video makes ~6 transcription and ~30 translation calls. If
call 25 fails (rate limit, network), the old code threw everything away and
the next attempt paid for all 30 again. With this cache, a re-run of the
same video reuses every chunk and batch that already succeeded.

Only *validated, complete* results are stored, so a bad response can never
be replayed. Keys are hashes of everything that influences the result
(model, language, prompt, audio bytes), so changing any of them misses the
cache instead of returning a stale answer. Delete the .cache folder at any
time to start fresh.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from typing import Any

from config import CACHE_DIR, CACHE_ENABLED

logger = logging.getLogger(__name__)


def make_key(*parts: Any) -> str:
    digest = hashlib.sha256()
    for part in parts:
        data = part if isinstance(part, bytes) else json.dumps(part, sort_keys=True, ensure_ascii=False).encode("utf-8")
        digest.update(len(data).to_bytes(8, "big"))  # length prefix: ("ab","c") != ("a","bc")
        digest.update(data)
    return digest.hexdigest()


def file_digest(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


class DiskCache:
    def __init__(self, directory: str = CACHE_DIR, enabled: bool = CACHE_ENABLED):
        self.directory = directory
        self.enabled = enabled

    def _path(self, namespace: str, key: str) -> str:
        return os.path.join(self.directory, namespace, key[:2], f"{key}.json")

    def get(self, namespace: str, key: str) -> Any | None:
        if not self.enabled:
            return None
        try:
            with open(self._path(namespace, key), encoding="utf-8") as f:
                return json.load(f)
        except FileNotFoundError:
            return None
        except (OSError, ValueError) as exc:  # corrupt entry: ignore, it will be rewritten
            logger.warning("Ignoring unreadable cache entry %s/%s: %s", namespace, key, exc)
            return None

    def set(self, namespace: str, key: str, value: Any) -> None:
        if not self.enabled:
            return
        path = self._path(namespace, key)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = f"{path}.{os.getpid()}.tmp"
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(value, f, ensure_ascii=False)
            os.replace(tmp, path)  # atomic: a crash never leaves half a file
        except OSError as exc:
            logger.warning("Could not write cache entry %s/%s: %s", namespace, key, exc)


class NullCache(DiskCache):
    def __init__(self):
        super().__init__(directory="", enabled=False)


default_cache = DiskCache()
