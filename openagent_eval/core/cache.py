"""LLM response cache with pluggable storage backends.

``ResponseCache`` builds request keys and validates entries. Where the
entries live is up to a ``CacheBackend``: ``DiskCacheBackend`` (the default,
one JSON file per entry) or ``RedisCacheBackend`` (a shared cache for teams,
installed with the ``redis`` extra).
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import re
import tempfile
from abc import ABC, abstractmethod
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar
from urllib.parse import urlsplit

from openagent_eval.exceptions import CacheError, ConfigurationError
from openagent_eval.providers.models import TokenUsage

if TYPE_CHECKING:
    from openagent_eval.config.models import Config

logger = logging.getLogger(__name__)

DEFAULT_CACHE_DIR = ".cache/openagent_eval"
DEFAULT_REDIS_URL = "redis://localhost:6379/0"
CACHE_URL_ENV_VAR = "OAEVAL_CACHE_URL"
_KEY_PATTERN = re.compile(r"[0-9a-f]{64}")


class CacheBackend(ABC):
    """Storage for response cache entries, keyed by a SHA-256 hex digest.

    ``get`` must not raise for a missing or unreadable entry: it returns
    ``None`` so the caller falls back to the provider. ``set`` may raise
    ``OSError`` or ``CacheError``; the pipeline logs those and keeps the
    provider's answer.
    """

    name: ClassVar[str] = "base"

    @abstractmethod
    def get(self, key: str) -> dict[str, Any] | None:
        """Return the stored entry for *key*, or ``None``."""

    @abstractmethod
    def set(self, key: str, entry: dict[str, Any]) -> None:
        """Store *entry* under *key*, replacing any existing entry."""

    @abstractmethod
    def clear(self) -> int:
        """Delete every entry this backend owns and return how many."""

    @abstractmethod
    def describe(self) -> str:
        """Return where entries are stored, safe to log (no credentials)."""


class DiskCacheBackend(CacheBackend):
    """One JSON file per entry in a versioned directory (the default)."""

    name: ClassVar[str] = "disk"

    def __init__(self, cache_dir: str | Path = DEFAULT_CACHE_DIR) -> None:
        self.cache_dir = Path(cache_dir) / "responses-v2"

    def _entry_path(self, key: str) -> Path:
        return self.cache_dir / f"{key}.json"

    def get(self, key: str) -> dict[str, Any] | None:
        path = self._entry_path(key)
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        except (OSError, ValueError) as exc:
            logger.debug(
                "Ignoring unreadable response cache entry %s (%s)",
                path,
                type(exc).__name__,
            )
            return None
        return raw if isinstance(raw, dict) else None

    def set(self, key: str, entry: dict[str, Any]) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        serialized = json.dumps(entry, ensure_ascii=False)
        fd, tmp_name = tempfile.mkstemp(dir=self.cache_dir, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(serialized)
            os.replace(tmp_name, self._entry_path(key))
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(tmp_name)
            raise

    def clear(self) -> int:
        if self.cache_dir.is_symlink() or not self.cache_dir.is_dir():
            return 0
        removed = 0
        for entry in self.cache_dir.glob("*.json"):
            if _KEY_PATTERN.fullmatch(entry.stem) is None:
                continue
            with contextlib.suppress(OSError):
                entry.unlink()
                removed += 1
        return removed

    def describe(self) -> str:
        return str(self.cache_dir)


class RedisCacheBackend(CacheBackend):
    """Entries stored in Redis, so a team or CI fleet can share one cache.

    Needs the ``redis`` extra (``pip install 'openagent-eval[redis]'``).
    Connection errors on read are treated as misses, so an unreachable
    Redis slows a run down but never fails it.
    """

    name: ClassVar[str] = "redis"

    def __init__(
        self,
        url: str = DEFAULT_REDIS_URL,
        *,
        prefix: str = "openagent_eval:responses-v2:",
        ttl_seconds: int | None = None,
        client: Any | None = None,
    ) -> None:
        """Create the backend.

        Args:
            url: Redis connection URL, for example ``redis://host:6379/0``.
            prefix: Key prefix, so the cache can share a Redis database.
            ttl_seconds: Optional expiry for each entry. ``None`` keeps
                entries until they are cleared.
            client: An already-built Redis client (used by tests).

        Raises:
            ConfigurationError: If the ``redis`` package isn't installed.
        """
        self.prefix = prefix
        self.ttl_seconds = ttl_seconds
        self._url = url
        self._read_error_logged = False
        if client is None:
            client = self._connect(url)
        self._client = client
        self._errors = self._error_types()

    @staticmethod
    def _connect(url: str) -> Any:
        try:
            import redis
        except ImportError as exc:
            raise ConfigurationError(
                "cache_backend 'redis' needs the redis package. Install it with "
                "pip install 'openagent-eval[redis]'.",
                field="cache_backend",
            ) from exc
        return redis.Redis.from_url(url)

    @staticmethod
    def _error_types() -> tuple[type[Exception], ...]:
        try:
            from redis.exceptions import RedisError
        except ImportError:  # an injected client without redis installed
            return (OSError,)
        return (RedisError, OSError)

    def _name(self, key: str) -> str:
        return f"{self.prefix}{key}"

    def get(self, key: str) -> dict[str, Any] | None:
        try:
            raw = self._client.get(self._name(key))
        except self._errors as exc:
            self._log_read_error(exc)
            return None
        if raw is None:
            return None
        try:
            entry = json.loads(raw)
        except (TypeError, ValueError):
            logger.debug("Ignoring unreadable Redis cache entry %s", key)
            return None
        return entry if isinstance(entry, dict) else None

    def _log_read_error(self, exc: Exception) -> None:
        level = logging.DEBUG if self._read_error_logged else logging.WARNING
        self._read_error_logged = True
        logger.log(
            level,
            "Response cache read from %s failed (%s); calling the provider instead",
            self.describe(),
            type(exc).__name__,
        )

    def set(self, key: str, entry: dict[str, Any]) -> None:
        serialized = json.dumps(entry, ensure_ascii=False)
        try:
            self._client.set(self._name(key), serialized, ex=self.ttl_seconds)
        except self._errors as exc:
            raise CacheError(
                f"Could not write the response cache to {self.describe()}",
                backend=self.name,
                original_error=exc,
            ) from exc

    def clear(self) -> int:
        removed = 0
        try:
            for name in self._client.scan_iter(match=f"{self.prefix}*"):
                text = name.decode() if isinstance(name, bytes) else str(name)
                if _KEY_PATTERN.fullmatch(text[len(self.prefix) :]) is None:
                    continue
                removed += int(self._client.delete(name))
        except self._errors as exc:
            raise CacheError(
                f"Could not clear the response cache in {self.describe()}",
                backend=self.name,
                original_error=exc,
            ) from exc
        return removed

    def describe(self) -> str:
        """Return the Redis URL without any username or password."""
        parts = urlsplit(self._url)
        host = parts.hostname or "localhost"
        port = f":{parts.port}" if parts.port else ""
        return f"{parts.scheme}://{host}{port}{parts.path}"


class ResponseCache:
    """Content-hash-keyed cache for LLM provider responses.

    Entries are keyed by a SHA-256 digest of the generation request. Storage
    is delegated to a ``CacheBackend``, on disk unless another is given.
    """

    def __init__(
        self,
        cache_dir: str | Path = DEFAULT_CACHE_DIR,
        *,
        enabled: bool = True,
        backend: CacheBackend | None = None,
    ) -> None:
        self.backend = backend if backend is not None else DiskCacheBackend(cache_dir)
        self.enabled = enabled

    @property
    def cache_dir(self) -> Path | None:
        """The entry directory for a disk backend, else ``None``."""
        return getattr(self.backend, "cache_dir", None)

    @staticmethod
    def build_key(
        provider: str,
        model: str,
        prompt: str,
        *,
        settings: dict[str, Any] | None = None,
    ) -> str:
        """Hash the prompt and response-affecting request settings."""
        prompt_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        payload = json.dumps(
            {
                "provider": provider or "",
                "model": model or "",
                "prompt_hash": prompt_hash,
                "settings": settings or {},
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def get(
        self,
        provider: str,
        model: str,
        prompt: str,
        *,
        settings: dict[str, Any] | None = None,
    ) -> tuple[str, TokenUsage | None] | None:
        """Return ``(content, usage)`` on cache hit, or ``None`` on miss/error."""
        if not self.enabled:
            return None
        key = self.build_key(provider, model, prompt, settings=settings)
        raw = self.backend.get(key)
        if raw is None or not isinstance(raw.get("content"), str):
            return None
        usage_data = raw.get("usage")
        try:
            usage = TokenUsage(**usage_data) if isinstance(usage_data, dict) else None
        except (TypeError, ValueError):
            logger.debug("Ignoring response cache entry %s with bad usage", key)
            return None
        return raw["content"], usage

    def set(
        self,
        provider: str,
        model: str,
        prompt: str,
        content: str,
        usage: TokenUsage | None = None,
        latency_ms: float | None = None,
        *,
        settings: dict[str, Any] | None = None,
    ) -> None:
        """Store a response entry in the backend."""
        if not self.enabled:
            return
        payload: dict[str, Any] = {
            "provider": provider or "",
            "model": model or "",
            "content": content,
            "usage": usage.model_dump() if usage is not None else None,
            "latency_ms": latency_ms,
        }
        self.backend.set(
            self.build_key(provider, model, prompt, settings=settings), payload
        )

    def clear(self) -> int:
        """Delete all cached responses and return the count removed."""
        return self.backend.clear()

    def describe(self) -> str:
        """Return where entries are stored, safe to log."""
        return self.backend.describe()


def build_response_cache(config: Config) -> ResponseCache:
    """Build the response cache that *config* asks for.

    Raises:
        ConfigurationError: If the backend is unknown or its package is missing.
    """
    backend_name = str(config.cache_backend)
    if backend_name == DiskCacheBackend.name:
        return ResponseCache(cache_dir=config.cache_dir)
    if backend_name == RedisCacheBackend.name:
        url = (
            config.cache_url.get_secret_value()
            if config.cache_url is not None
            else os.getenv(CACHE_URL_ENV_VAR) or DEFAULT_REDIS_URL
        )
        backend = RedisCacheBackend(url, ttl_seconds=config.cache_ttl)
        return ResponseCache(backend=backend)
    raise ConfigurationError(
        f"Unknown cache_backend {backend_name!r}; use 'disk' or 'redis'.",
        field="cache_backend",
    )
