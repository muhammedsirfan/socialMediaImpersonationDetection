"""Tiny JSON file cache with a time-to-live, used to save SerpAPI quota."""
import hashlib
import json
import time

from . import config

CACHE_DIR = config.PROJECT_ROOT / ".cache"


def _path(kind: str, key: str):
    digest = hashlib.sha256(f"{kind}:{key}".encode()).hexdigest()[:32]
    return CACHE_DIR / f"{kind}_{digest}.json"


def get(kind: str, key: str):
    p = _path(kind, key)
    if not p.exists():
        return None
    data = json.loads(p.read_text(encoding="utf-8"))
    if time.time() - data["t"] > config.CACHE_HOURS * 3600:
        p.unlink(missing_ok=True)
        return None
    return data["v"]


def put(kind: str, key: str, value):
    CACHE_DIR.mkdir(exist_ok=True)
    _path(kind, key).write_text(json.dumps({"t": time.time(), "v": value}), encoding="utf-8")
