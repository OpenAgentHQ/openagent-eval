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
import threading
from abc import ABC, abstractmethod
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar
from urllib.parse import SplitResult, urlsplit

from openagent_eval.exceptions import CacheError, ConfigurationError
from openagent_eval.providers.models import TokenUsage

if TYPE_CHECKING:
    from collections.abc import Callable

    from openagent_eval.config.models import Config

logger = logging.getLogger(__name__)

DEFAULT_CACHE_DIR = ".cache/openagent_eval"
DEFAULT_REDIS_URL = "redis://localhost:6379/0"
CACHE_URL_ENV_VAR = "OAEVAL_CACHE_URL"
REDIS_CONNECT_TIMEOUT_SECONDS = 2.0
REDIS_SOCKET_TIMEOUT_SECONDS = 2.0
_REDIS_URL_SCHEMES = ("redis", "rediss", "unix")
_KEY_PATTERN = re.compile(r"[0-9a-f]{64}")
_REDIS_GLOB_SPECIAL = re.compile(r"([*?\[\]\\])")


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

    def reset(self) -> None:  # noqa: B027 - optional hook, a no-op by default
        """Clear per-run state, such as being turned off by an outage.

        The pipeline calls this at the start of each run. Backends without
        such state need not override it.
        """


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
    Connecting and each command time out after two seconds; a longer
    ``socket_timeout`` or ``socket_connect_timeout`` in the URL is capped at
    that. The first connection error or timeout turns the backend off for
    the rest of the run: it logs one warning, and from then on reads are
    misses and writes and clears do nothing. An unreachable Redis therefore
    costs one timeout, not one per item, and never fails the run. ``reset``
    turns it back on for the next run.

    Methods may be called from worker threads; the client is thread-safe.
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
            ConfigurationError: If *url* is malformed, has an option Redis
                doesn't support, or the ``redis`` package isn't installed.
        """
        _check_redis_url(url)
        self.prefix = prefix
        self.ttl_seconds = ttl_seconds
        self._url = url
        self._read_error_logged = False
        self._available = True
        self._state_lock = threading.Lock()
        if client is None:
            client = self._connect(url)
        self._client = client
        self._errors, self._connection_errors = self._error_types()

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
        from redis.connection import ConnectionPool, parse_url
        from redis.exceptions import RedisError

        # Parse the URL ourselves rather than calling Redis.from_url, where
        # query options override keyword arguments. Parser messages can
        # quote the URL, so they are replaced and their chain dropped.
        try:
            parse: Callable[[str], dict[str, Any]] = parse_url
            options = parse(url)
        except ValueError:
            raise _bad_url_error("its options could not be parsed") from None
        for name, limit in (
            ("socket_connect_timeout", REDIS_CONNECT_TIMEOUT_SECONDS),
            ("socket_timeout", REDIS_SOCKET_TIMEOUT_SECONDS),
        ):
            options[name] = _capped_timeout(options.get(name), limit)
        try:
            pool = ConnectionPool(**options)
            # The client connects lazily, so build (without connecting) one
            # connection now: an unsupported option then fails here, not as
            # a TypeError on the first cache read.
            pool.connection_class(**pool.connection_kwargs)
        except (TypeError, ValueError, RedisError):
            raise _bad_url_error("it has an option Redis doesn't support") from None
        return redis.Redis(connection_pool=pool)

    @staticmethod
    def _error_types() -> tuple[
        tuple[type[Exception], ...], tuple[type[Exception], ...]
    ]:
        """Return (all client errors, errors that mean the server is unreachable)."""
        try:
            from redis.exceptions import ConnectionError as RedisConnectionError
            from redis.exceptions import RedisError
            from redis.exceptions import TimeoutError as RedisTimeoutError
        except ImportError:  # an injected client without redis installed
            return (OSError,), (OSError,)
        unreachable = (RedisConnectionError, RedisTimeoutError, OSError)
        return (RedisError, OSError), unreachable

    @property
    def available(self) -> bool:
        """``False`` once a connection error or timeout turned the backend off."""
        return self._available

    def reset(self) -> None:
        """Turn the backend back on, so a new run tries Redis again."""
        with self._state_lock:
            self._available = True
            self._read_error_logged = False

    def _disable(self, exc: Exception) -> None:
        """Turn the backend off for the rest of the run, warning once."""
        with self._state_lock:
            if not self._available:
                return
            self._available = False
        logger.warning(
            "Response cache at %s is unreachable (%s); caching is off for the "
            "rest of this run",
            self.describe(),
            type(exc).__name__,
        )

    def _name(self, key: str) -> str:
        return f"{self.prefix}{key}"

    def get(self, key: str) -> dict[str, Any] | None:
        if not self._available:
            return None
        try:
            raw = self._client.get(self._name(key))
        except self._connection_errors as exc:
            self._disable(exc)
            return None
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
        if not self._available:
            return
        serialized = json.dumps(entry, ensure_ascii=False)
        try:
            self._client.set(self._name(key), serialized, ex=self.ttl_seconds)
        except self._connection_errors as exc:
            self._disable(exc)
        except self._errors as exc:
            raise CacheError(
                f"Could not write the response cache to {self.describe()}",
                backend=self.name,
                original_error=exc,
            ) from exc

    def clear(self) -> int:
        """Delete this cache's entries; returns 0 once the backend is off.

        Raises:
            CacheError: If Redis fails while clearing. A connection error or
                timeout also turns the backend off.
        """
        if not self._available:
            return 0
        removed = 0
        # Escape glob characters so a prefix like "team[1]:" matches itself.
        pattern = _REDIS_GLOB_SPECIAL.sub(r"\\\1", self.prefix) + "*"
        try:
            for name in self._client.scan_iter(match=pattern):
                try:
                    text = name.decode() if isinstance(name, bytes) else str(name)
                except UnicodeDecodeError:
                    continue  # not one of ours: our names are UTF-8
                if not text.startswith(self.prefix):
                    continue
                if _KEY_PATTERN.fullmatch(text[len(self.prefix) :]) is None:
                    continue
                removed += int(self._client.delete(name))
        except self._errors as exc:
            if isinstance(exc, self._connection_errors):
                self._disable(exc)
            raise CacheError(
                f"Could not clear the response cache in {self.describe()}",
                backend=self.name,
                original_error=exc,
            ) from exc
        return removed

    def describe(self) -> str:
        """Return the Redis URL without any username, password or query.

        Raises:
            ConfigurationError: If the URL is malformed.
        """
        parts = _check_redis_url(self._url)
        if parts.scheme == "unix":
            return f"unix://{parts.path}"
        host = parts.hostname or "localhost"
        if ":" in host:  # IPv6 literal
            host = f"[{host}]"
        port = f":{parts.port}" if parts.port else ""
        return f"{parts.scheme}://{host}{port}{parts.path}"


def _capped_timeout(value: Any, limit: float) -> float:
    """Return a URL's timeout *value* if it is shorter than *limit*, else *limit*."""
    if isinstance(value, (int, float)) and 0 < value < limit:
        return float(value)
    return limit


def _bad_url_error(reason: str) -> ConfigurationError:
    """Build the error for an unusable cache URL.

    *reason* must be fixed text: never the URL or a parser's message, which
    may quote a password.
    """
    return ConfigurationError(
        f"Invalid cache_url for cache_backend 'redis': {reason}. Use a URL like "
        f"{DEFAULT_REDIS_URL!r} (schemes: {', '.join(_REDIS_URL_SCHEMES)}).",
        field="cache_url",
    )


def _check_redis_url(url: str) -> SplitResult:
    """Split *url*, raising ``ConfigurationError`` if Redis can't use it.

    The error never repeats the URL, which may hold a password.
    """
    try:
        parts = urlsplit(url)
        parts.port  # noqa: B018 - raises ValueError for a non-numeric port
    except ValueError:
        # Python's message can quote the URL (a password read as a port),
        # so give a fixed reason and drop the chain.
        raise _bad_url_error("its host or port could not be parsed") from None
    if parts.scheme not in _REDIS_URL_SCHEMES:
        raise _bad_url_error(f"unsupported scheme {parts.scheme!r}")
    return parts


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

    def reset(self) -> None:
        """Clear the backend's per-run state before a new run."""
        self.backend.reset()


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
