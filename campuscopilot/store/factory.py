"""Backend selection driven by CC_STORE_BACKEND."""

from __future__ import annotations

from ..config import Config, get_config
from .base import Store


def build_store(config: Config | None = None) -> Store:
    """Instantiate the store named by config.store_backend."""
    cfg = config or get_config()
    backend = cfg.store_backend.lower()

    if backend in {"postgres", "pg", "pgvector", "postgresql"}:
        from .pg import PostgresStore

        return PostgresStore(cfg.pg_dsn)
    if backend in {"sqlite", "sqlite3", "numpy"}:
        from .sqlite import SqliteStore

        return SqliteStore(cfg.sqlite_path)
    raise ValueError(f"unknown store backend: {cfg.store_backend}")
