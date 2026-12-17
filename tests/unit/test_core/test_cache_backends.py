"""Tests for the pluggable response cache backends (#357)."""

from __future__ import annotations

import builtins
import json
import logging
from typing import TYPE_CHECKING, Any

import pytest
from pydantic import ValidationError

from openagent_eval.config.models import Config, DatasetConfig, LLMConfig
from openagent_eval.core.cache import (
    CACHE_URL_ENV_VAR,
    CacheBackend,
    DiskCacheBackend,
    RedisCacheBackend,
    ResponseCache,
    build_response_cache,
)
from openagent_eval.exceptions import CacheError, ConfigurationError
from openagent_eval.providers.models import TokenUsage

if TYPE_CHECKING:
    from pathlib import Path

fakeredis = pytest.importorskip("fakeredis")
redis = pytest.importorskip("redis")

KEY = "a" * 64


def _config(**overrides: Any) -> Config:
    return Config(
        dataset=DatasetConfig(path="unused.json"),
        llm=LLMConfig(provider="mock", model="test"),
        **overrides,
    )


class _MemoryBackend(CacheBackend):
    name = "memory"

    def __init__(self) -> None:
        self.entries: dict[str, dict[str, Any]] = {}

    def get(self, key: str) -> dict[str, Any] | None:
        return self.entries.get(key)

    def set(self, key: str, entry: dict[str, Any]) -> None:
        self.entries[key] = entry

    def clear(self) -> int:
        removed = len(self.entries)
        self.entries.clear()
        return removed

    def describe(self) -> str:
        return "memory"


class _BrokenRedis:
    """A client whose every call fails like an unreachable server."""

    def get(self, name: str) -> Any:
        raise redis.exceptions.ConnectionError("connection refused")

    def set(self, name: str, value: str, ex: int | None = None) -> Any:
        raise redis.exceptions.ConnectionError("connection refused")

    def scan_iter(self, match: str) -> Any:
        raise redis.exceptions.ConnectionError("connection refused")


class TestResponseCacheWithBackends:
    def test_custom_backend_round_trip(self) -> None:
        backend = _MemoryBackend()
        cache = ResponseCache(backend=backend)
        usage = TokenUsage(prompt_tokens=3, completion_tokens=2, total_tokens=5)
        cache.set("openai", "gpt-4o", "p", "answer", usage=usage, latency_ms=12.0)

        assert cache.get("openai", "gpt-4o", "p") == ("answer", usage)
        assert cache.cache_dir is None
        assert cache.describe() == "memory"
        assert cache.clear() == 1
        assert cache.get("openai", "gpt-4o", "p") is None

    def test_bad_usage_in_entry_is_a_miss(self) -> None:
        backend = _MemoryBackend()
        cache = ResponseCache(backend=backend)
        key = cache.build_key("openai", "gpt-4o", "p")
        backend.entries[key] = {"content": "x", "usage": {"prompt_tokens": "lots"}}

        assert cache.get("openai", "gpt-4o", "p") is None

    def test_default_backend_is_disk(self, tmp_path: Path) -> None:
        cache = ResponseCache(cache_dir=tmp_path)

        assert isinstance(cache.backend, DiskCacheBackend)
        assert cache.cache_dir == tmp_path / "responses-v2"
        assert cache.describe() == str(tmp_path / "responses-v2")


class TestRedisCacheBackend:
    def _backend(self, **kwargs: Any) -> RedisCacheBackend:
        return RedisCacheBackend(client=fakeredis.FakeRedis(), **kwargs)

    def test_round_trip_through_response_cache(self) -> None:
        cache = ResponseCache(backend=self._backend())
        usage = TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15)
        cache.set("openai", "gpt-4o", "prompt", "hello", usage=usage, latency_ms=8.0)

        assert cache.get("openai", "gpt-4o", "prompt") == ("hello", usage)
        assert cache.get("openai", "gpt-4o", "other prompt") is None

    def test_entries_use_the_prefix_and_ttl(self) -> None:
        client = fakeredis.FakeRedis()
        backend = RedisCacheBackend(client=client, prefix="team:", ttl_seconds=60)
        backend.set(KEY, {"content": "x"})

        assert json.loads(client.get(f"team:{KEY}")) == {"content": "x"}
        assert 0 < client.ttl(f"team:{KEY}") <= 60

    def test_without_ttl_entries_do_not_expire(self) -> None:
        client = fakeredis.FakeRedis()
        RedisCacheBackend(client=client).set(KEY, {"content": "x"})

        assert client.ttl(f"openagent_eval:responses-v2:{KEY}") == -1

    def test_unreadable_entry_is_a_miss(self) -> None:
        client = fakeredis.FakeRedis()
        backend = RedisCacheBackend(client=client)
        client.set(f"{backend.prefix}{KEY}", b"not json")
        client.set(f"{backend.prefix}{'b' * 64}", b"[1, 2]")

        assert backend.get(KEY) is None
        assert backend.get("b" * 64) is None

    def test_clear_removes_only_cache_entries(self) -> None:
        client = fakeredis.FakeRedis()
        backend = RedisCacheBackend(client=client)
        backend.set(KEY, {"content": "x"})
        backend.set("b" * 64, {"content": "y"})
        client.set(f"{backend.prefix}notes", b"keep")
        client.set("unrelated", b"keep")

        assert backend.clear() == 2
        assert client.get(f"{backend.prefix}notes") == b"keep"
        assert client.get("unrelated") == b"keep"

    def test_unreachable_server_reads_as_miss_and_warns_once(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        backend = RedisCacheBackend(client=_BrokenRedis())

        with caplog.at_level(logging.WARNING, logger="openagent_eval.core.cache"):
            assert backend.get(KEY) is None
            assert backend.get(KEY) is None

        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings) == 1
        assert "calling the provider instead" in warnings[0].getMessage()

    def test_write_and_clear_failures_raise_cache_error(self) -> None:
        backend = RedisCacheBackend(client=_BrokenRedis())

        with pytest.raises(CacheError) as write_error:
            backend.set(KEY, {"content": "x"})
        assert write_error.value.backend == "redis"
        assert write_error.value.details["original_error"] == "ConnectionError"

        with pytest.raises(CacheError):
            backend.clear()

    def test_describe_hides_credentials(self) -> None:
        backend = RedisCacheBackend(
            "redis://admin:s3cret@cache.internal:6380/2", client=fakeredis.FakeRedis()
        )

        assert backend.describe() == "redis://cache.internal:6380/2"
        assert "s3cret" not in backend.describe()

    def test_missing_redis_package_is_a_configuration_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        real_import = builtins.__import__

        def fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
            if name == "redis" or name.startswith("redis."):
                raise ImportError("No module named 'redis'")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", fake_import)
        with pytest.raises(ConfigurationError, match=r"openagent-eval\[redis\]"):
            RedisCacheBackend()


class TestBuildResponseCache:
    def test_disk_is_the_default(self, tmp_path: Path) -> None:
        cache = build_response_cache(_config(cache_dir=str(tmp_path)))

        assert isinstance(cache.backend, DiskCacheBackend)
        assert cache.cache_dir == tmp_path / "responses-v2"

    def test_redis_uses_configured_url_and_ttl(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        seen: list[str] = []

        def from_url(url: str, **_: Any) -> Any:
            seen.append(url)
            return fakeredis.FakeRedis()

        monkeypatch.setattr(redis.Redis, "from_url", staticmethod(from_url))
        monkeypatch.setenv(CACHE_URL_ENV_VAR, "redis://from-env:6379/0")
        cache = build_response_cache(
            _config(
                cache_backend="redis",
                cache_url="redis://user:pw@configured:6379/1",
                cache_ttl=30,
            )
        )

        assert isinstance(cache.backend, RedisCacheBackend)
        assert seen == ["redis://user:pw@configured:6379/1"]
        assert cache.backend.ttl_seconds == 30
        assert cache.describe() == "redis://configured:6379/1"

    def test_redis_url_falls_back_to_env_then_localhost(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        seen: list[str] = []

        def from_url(url: str, **_: Any) -> Any:
            seen.append(url)
            return fakeredis.FakeRedis()

        monkeypatch.setattr(redis.Redis, "from_url", staticmethod(from_url))
        monkeypatch.setenv(CACHE_URL_ENV_VAR, "redis://from-env:6379/0")
        build_response_cache(_config(cache_backend="redis"))
        monkeypatch.delenv(CACHE_URL_ENV_VAR)
        build_response_cache(_config(cache_backend="redis"))

        assert seen == ["redis://from-env:6379/0", "redis://localhost:6379/0"]


class TestCacheConfig:
    def test_defaults(self) -> None:
        config = _config()

        assert config.cache is False
        assert config.cache_backend == "disk"
        assert config.cache_url is None
        assert config.cache_ttl is None

    def test_unknown_backend_is_rejected(self) -> None:
        with pytest.raises(ValidationError):
            _config(cache_backend="memcached")

    def test_ttl_must_be_positive(self) -> None:
        with pytest.raises(ValidationError):
            _config(cache_ttl=0)

    def test_cache_url_is_hidden_when_dumped(self) -> None:
        config = _config(cache_backend="redis", cache_url="redis://:pw@h:6379/0")

        assert "pw" not in str(config.model_dump()["cache_url"])
