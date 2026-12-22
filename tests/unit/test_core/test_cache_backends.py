"""Tests for the pluggable response cache backends (#357)."""

from __future__ import annotations

import builtins
import json
import logging
import socket
import threading
import time
import traceback
from typing import TYPE_CHECKING, Any

import pytest
from pydantic import ValidationError

from openagent_eval.config.models import Config, DatasetConfig, LLMConfig
from openagent_eval.core.cache import (
    CACHE_URL_ENV_VAR,
    REDIS_CONNECT_TIMEOUT_SECONDS,
    REDIS_SOCKET_TIMEOUT_SECONDS,
    CacheBackend,
    DiskCacheBackend,
    RedisCacheBackend,
    ResponseCache,
    build_response_cache,
)
from openagent_eval.core.pipeline import Pipeline
from openagent_eval.exceptions import CacheError, ConfigurationError
from openagent_eval.providers.models import LLMResponse, TokenUsage

if TYPE_CHECKING:
    from collections.abc import Iterator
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
    """A client whose every call fails with *error*, counting the calls."""

    def __init__(self, error: Exception | None = None) -> None:
        self.error = error or redis.exceptions.ConnectionError("connection refused")
        self.calls = 0

    def _fail(self) -> Any:
        self.calls += 1
        raise self.error

    def get(self, name: str) -> Any:
        return self._fail()

    def set(self, name: str, value: str, ex: int | None = None) -> Any:
        return self._fail()

    def scan_iter(self, match: str) -> Any:
        return self._fail()


@pytest.fixture
def silent_server() -> Iterator[int]:
    """A TCP server that accepts connections and never replies."""
    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen(8)
    accepted: list[socket.socket] = []

    def accept() -> None:
        while True:
            try:
                conn, _ = server.accept()
            except OSError:
                return
            accepted.append(conn)

    threading.Thread(target=accept, daemon=True).start()
    try:
        yield server.getsockname()[1]
    finally:
        server.close()
        for conn in accepted:
            conn.close()


def _warnings(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [r for r in caplog.records if r.levelno == logging.WARNING]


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

    @pytest.mark.parametrize(
        "error",
        [
            redis.exceptions.ConnectionError("connection refused"),
            redis.exceptions.TimeoutError("timed out"),
            OSError("network unreachable"),
        ],
    )
    def test_unreachable_server_turns_the_backend_off_and_warns_once(
        self, error: Exception, caplog: pytest.LogCaptureFixture
    ) -> None:
        client = _BrokenRedis(error)
        backend = RedisCacheBackend(client=client)

        with caplog.at_level(logging.DEBUG, logger="openagent_eval.core.cache"):
            assert backend.get(KEY) is None
            assert backend.get(KEY) is None
            backend.set(KEY, {"content": "x"})
            assert backend.clear() == 0

        assert client.calls == 1
        assert backend.available is False
        warnings = _warnings(caplog)
        assert len(warnings) == 1
        assert "caching is off for the rest of this run" in warnings[0].getMessage()

    def test_first_failed_write_turns_the_backend_off_without_raising(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        client = _BrokenRedis()
        backend = RedisCacheBackend(client=client)

        with caplog.at_level(logging.WARNING, logger="openagent_eval.core.cache"):
            backend.set(KEY, {"content": "x"})
            backend.set(KEY, {"content": "y"})
            assert backend.get(KEY) is None

        assert client.calls == 1
        assert len(_warnings(caplog)) == 1

    def test_failed_clear_raises_and_turns_the_backend_off(self) -> None:
        client = _BrokenRedis()
        backend = RedisCacheBackend(client=client)

        with pytest.raises(CacheError) as clear_error:
            backend.clear()
        assert clear_error.value.details["original_error"] == "ConnectionError"
        assert backend.available is False
        assert backend.clear() == 0
        assert client.calls == 1

    def test_server_errors_raise_cache_error_and_keep_the_backend_on(self) -> None:
        client = _BrokenRedis(redis.exceptions.ResponseError("READONLY replica"))
        backend = RedisCacheBackend(client=client)

        assert backend.get(KEY) is None
        with pytest.raises(CacheError) as write_error:
            backend.set(KEY, {"content": "x"})
        assert write_error.value.backend == "redis"
        assert write_error.value.details["original_error"] == "ResponseError"
        with pytest.raises(CacheError):
            backend.clear()
        assert backend.available is True
        assert client.calls == 3

    def test_client_is_built_with_timeouts(self) -> None:
        backend = RedisCacheBackend("redis://cache.internal:6380/2")
        kwargs = backend._client.get_connection_kwargs()

        assert kwargs["socket_connect_timeout"] == REDIS_CONNECT_TIMEOUT_SECONDS
        assert kwargs["socket_timeout"] == REDIS_SOCKET_TIMEOUT_SECONDS
        assert REDIS_CONNECT_TIMEOUT_SECONDS == REDIS_SOCKET_TIMEOUT_SECONDS == 2.0

    def test_url_cannot_raise_the_timeouts(self) -> None:
        backend = RedisCacheBackend(
            "redis://admin:s3cret@cache.internal:6380/2"
            "?socket_timeout=60&socket_connect_timeout=0.5"
        )
        kwargs = backend._client.get_connection_kwargs()

        assert kwargs["socket_timeout"] == REDIS_SOCKET_TIMEOUT_SECONDS
        assert kwargs["socket_connect_timeout"] == 0.5
        assert kwargs["db"] == 2
        assert kwargs["username"] == "admin"
        assert kwargs["password"] == "s3cret"

    @pytest.mark.parametrize(
        "url",
        [
            "redis://cache.internal:6379/0?made_up=1",
            "redis://cache.internal:6379/0?socket_timeout=soon",
        ],
    )
    def test_unsupported_url_option_fails_at_construction(self, url: str) -> None:
        with pytest.raises(ConfigurationError, match="Invalid cache_url") as error:
            RedisCacheBackend(url)
        assert error.value.field == "cache_url"

    @pytest.mark.parametrize(
        "url",
        [
            "redis://:dummy-password",
            "redis://admin:dummy-password@cache.internal:6379/0?made_up=1",
            "redis://admin:dummy-password@cache.internal/0?db=dummy-password",
        ],
    )
    def test_url_errors_never_show_the_password(self, url: str) -> None:
        with pytest.raises(ConfigurationError) as error:
            RedisCacheBackend(url)

        shown = "".join(traceback.format_exception(error.value))
        assert "dummy-password" not in shown
        assert error.value.__cause__ is None
        assert error.value.__suppress_context__ is True

    def test_clear_treats_the_prefix_literally(self) -> None:
        client = fakeredis.FakeRedis()
        backend = RedisCacheBackend(prefix="team[1]:", client=client)
        backend.set(KEY, {"content": "x"})
        client.set(f"team1:{KEY}", "other")
        client.set(f"teamX:{KEY}", "other")

        assert backend.clear() == 1
        assert sorted(client.keys()) == [
            f"team1:{KEY}".encode(),
            f"teamX:{KEY}".encode(),
        ]

    def test_clear_skips_names_that_are_not_utf8(self) -> None:
        client = fakeredis.FakeRedis()
        backend = RedisCacheBackend(client=client)
        backend.set(KEY, {"content": "x"})
        odd_name = backend.prefix.encode() + b"\xff" + KEY.encode()
        client.set(odd_name, "other")

        assert backend.clear() == 1
        assert client.keys() == [odd_name]

    def test_reset_turns_a_disabled_backend_back_on(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        client = _BrokenRedis()
        backend = RedisCacheBackend(client=client)
        with caplog.at_level(logging.WARNING, logger="openagent_eval.core.cache"):
            assert backend.get(KEY) is None
            assert backend.available is False
            backend.reset()
            assert backend.available is True
            assert backend.get(KEY) is None

        assert client.calls == 2
        assert len(_warnings(caplog)) == 2

    def test_silent_server_costs_one_timeout_then_is_skipped(
        self,
        silent_server: int,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        monkeypatch.setattr(
            "openagent_eval.core.cache.REDIS_SOCKET_TIMEOUT_SECONDS", 0.3
        )
        backend = RedisCacheBackend(f"redis://127.0.0.1:{silent_server}/0")

        start = time.perf_counter()
        with caplog.at_level(logging.WARNING, logger="openagent_eval.core.cache"):
            assert backend.get(KEY) is None
            for _ in range(5):
                assert backend.get(KEY) is None
                backend.set(KEY, {"content": "x"})
            assert backend.clear() == 0
        elapsed = time.perf_counter() - start

        assert backend.available is False
        assert elapsed < 2.0
        warnings = _warnings(caplog)
        assert len(warnings) == 1
        assert "TimeoutError" in warnings[0].getMessage()

    @pytest.mark.parametrize(
        "url",
        [
            "redis://cache.internal:notaport/0",
            "redis://cache.internal:99999/0",
            "http://cache.internal/0",
            "cache.internal:6379",
        ],
    )
    @pytest.mark.parametrize("injected", [True, False])
    def test_malformed_url_is_a_configuration_error(
        self, url: str, injected: bool
    ) -> None:
        client = fakeredis.FakeRedis() if injected else None

        with pytest.raises(ConfigurationError, match="Invalid cache_url") as error:
            RedisCacheBackend(url, client=client)
        assert error.value.field == "cache_url"

    def test_malformed_url_error_hides_credentials(self) -> None:
        with pytest.raises(ConfigurationError) as error:
            RedisCacheBackend("redis://admin:s3cret@cache.internal:notaport/0")

        assert "s3cret" not in str(error.value)

    def test_describe_rejects_a_malformed_url(self) -> None:
        backend = RedisCacheBackend(client=fakeredis.FakeRedis())
        backend._url = "redis://cache.internal:notaport/0"

        with pytest.raises(ConfigurationError, match="Invalid cache_url"):
            backend.describe()

    @pytest.mark.parametrize(
        ("url", "expected"),
        [
            ("unix:///tmp/redis.sock?db=0", "unix:///tmp/redis.sock"),
            ("redis://[::1]:6379/0", "redis://[::1]:6379/0"),
            ("rediss://cache.internal/1", "rediss://cache.internal/1"),
        ],
    )
    def test_describe_formats_other_url_forms(self, url: str, expected: str) -> None:
        backend = RedisCacheBackend(url, client=fakeredis.FakeRedis())

        assert backend.describe() == expected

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


class _StubLLM:
    name = "openai"
    model_name = "gpt-4o-mini"

    def __init__(self) -> None:
        self.calls = 0

    async def generate_with_usage(self, prompt: str, **_: Any) -> LLMResponse:
        self.calls += 1
        return LLMResponse(
            content=f"answer-{self.calls}",
            model=self.model_name,
            provider=self.name,
            usage=TokenUsage(prompt_tokens=1, completion_tokens=1, total_tokens=2),
            latency_ms=1.0,
        )


class _OutageThenUp:
    """A Redis client that is unreachable until ``up`` is set."""

    def __init__(self) -> None:
        self.up = False
        self.server = fakeredis.FakeRedis()

    def __getattr__(self, name: str) -> Any:
        if not self.up:
            raise redis.exceptions.ConnectionError("connection refused")
        return getattr(self.server, name)


class TestPipelineWithRedis:
    async def test_later_runs_try_redis_again_after_an_outage(self) -> None:
        client = _OutageThenUp()
        llm = _StubLLM()
        pipeline = Pipeline(_config(cache=True), llm=llm)
        backend = RedisCacheBackend(client=client)
        pipeline._cache = ResponseCache(backend=backend)
        rows = [{"question": "q"}, {"question": "r"}]

        down = await pipeline.execute(rows)
        assert down.errors == []
        assert backend.available is False
        assert down.summary["cache_misses"] == 2

        client.up = True
        cold = await pipeline.execute(rows)
        warm = await pipeline.execute(rows)

        assert backend.available is True
        assert cold.summary["cache_misses"] == 2
        assert warm.summary["cache_hits"] == 2
        assert llm.calls == 4

    async def test_bad_backend_enabled_after_construction_fails_the_run_once(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls: list[str] = []
        real_build = build_response_cache

        def counting_build(config: Config) -> ResponseCache:
            calls.append(str(config.cache_backend))
            return real_build(config)

        monkeypatch.setattr(
            "openagent_eval.core.pipeline.build_response_cache", counting_build
        )
        llm = _StubLLM()
        pipeline = Pipeline(
            _config(cache_backend="redis", cache_url="redis://h:6379/0?made_up=1"),
            llm=llm,
        )
        pipeline.config.cache = True

        with pytest.raises(ConfigurationError, match="Invalid cache_url"):
            await pipeline.execute([{"question": f"q{i}"} for i in range(3)])
        assert calls == ["redis"]
        assert llm.calls == 0


class TestBuildResponseCache:
    def test_disk_is_the_default(self, tmp_path: Path) -> None:
        cache = build_response_cache(_config(cache_dir=str(tmp_path)))

        assert isinstance(cache.backend, DiskCacheBackend)
        assert cache.cache_dir == tmp_path / "responses-v2"

    def test_redis_uses_configured_url_and_ttl(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        seen: list[str] = []

        def connect(url: str) -> Any:
            seen.append(url)
            return fakeredis.FakeRedis()

        monkeypatch.setattr(RedisCacheBackend, "_connect", staticmethod(connect))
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

        def connect(url: str) -> Any:
            seen.append(url)
            return fakeredis.FakeRedis()

        monkeypatch.setattr(RedisCacheBackend, "_connect", staticmethod(connect))
        monkeypatch.setenv(CACHE_URL_ENV_VAR, "redis://from-env:6379/0")
        build_response_cache(_config(cache_backend="redis"))
        monkeypatch.delenv(CACHE_URL_ENV_VAR)
        build_response_cache(_config(cache_backend="redis"))

        assert seen == ["redis://from-env:6379/0", "redis://localhost:6379/0"]

    def test_malformed_env_url_is_a_configuration_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(CACHE_URL_ENV_VAR, "http://from-env/0")

        with pytest.raises(ConfigurationError, match="unsupported scheme 'http'"):
            build_response_cache(_config(cache_backend="redis"))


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
