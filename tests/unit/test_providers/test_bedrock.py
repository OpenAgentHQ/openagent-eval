"""Offline Bedrock provider and setup checks."""

from __future__ import annotations

import json
import sys
import threading
import traceback
from unittest.mock import AsyncMock, Mock, patch

import pytest
import yaml
from pydantic import ValidationError
from typer.testing import CliRunner

from openagent_eval.cli.commands.init import LLM_PROVIDERS, _interactive_wizard
from openagent_eval.cli.main import app
from openagent_eval.config.loader import load_config
from openagent_eval.config.models import LLMConfig
from openagent_eval.core.preflight import find_problems
from openagent_eval.exceptions.provider import ProviderError, ProviderExecutionError
from openagent_eval.providers.factory import get_llm_provider
from openagent_eval.providers.llm import Bedrock

MODEL = "us.amazon.nova-lite-v1:0"
SECRET = "synthetic-secret-for-tests"


def response() -> dict:
    return {
        "output": {
            "message": {
                "role": "assistant",
                "content": [{"text": "answer"}, {"text": " two"}],
            }
        },
        "stopReason": "end_turn",
        "usage": {"inputTokens": 17, "outputTokens": 9, "totalTokens": 26},
    }


@pytest.fixture
def sdk(monkeypatch):
    pytest.importorskip("boto3")
    session = Mock()
    monkeypatch.setattr("boto3.Session", session)
    monkeypatch.setenv("AWS_REGION", "us-east-1")
    session.return_value.client.return_value.converse.return_value = response()
    return session


async def test_wizard_config_to_signed_converse(tmp_path, monkeypatch):
    """Use boto3 through request signing and replace only the HTTP boundary."""
    pytest.importorskip("boto3")
    from botocore.awsrequest import AWSResponse
    from botocore.httpsession import URLLib3Session

    for key in ("AWS_PROFILE", "AWS_DEFAULT_PROFILE"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "EXAMPLE")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", SECRET)
    monkeypatch.setenv("AWS_SESSION_TOKEN", "temporary")
    monkeypatch.setenv("AWS_REGION", "us-east-1")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "eu-west-1")
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "unrelated")
    monkeypatch.setenv("AWS_ENDPOINT_URL", "https://wrong.invalid")
    monkeypatch.setenv("AWS_ENDPOINT_URL_BEDROCK_RUNTIME", "https://wrong.invalid")
    number = next(
        i for i, (name, _) in enumerate(LLM_PROVIDERS, 1) if name == "bedrock"
    )
    answers = ["q.json", str(number), "2", MODEL, "1", "1", "4"]
    path = tmp_path / "config.yaml"
    with patch("openagent_eval.cli.commands.init.Prompt.ask", side_effect=answers):
        path.write_text(_interactive_wizard(), encoding="utf-8")
    assert yaml.safe_load(path.read_text())["llm"] == {
        "provider": "bedrock",
        "model": MODEL,
    }
    provider = get_llm_provider(load_config(path).llm)
    event_thread = threading.get_ident()
    sent = []
    reply = response()

    def send(self, request):
        assert threading.get_ident() != event_thread
        sent.append(request.url)
        assert request.headers["Authorization"].startswith(b"AWS4-HMAC-SHA256 ")
        assert request.headers["X-Amz-Security-Token"] == b"temporary"
        assert json.loads(request.body) == {
            "messages": [{"role": "user", "content": [{"text": "question"}]}]
        }
        raw = Mock()
        raw.stream.return_value = [json.dumps(reply).encode()]
        return AWSResponse(request.url, 200, {}, raw)

    monkeypatch.setattr(URLLib3Session, "send", send)
    answer = await provider.generate_with_usage("question", ground_truth="private")
    assert sent == [
        "https://bedrock-runtime.us-east-1.amazonaws.com/"
        "model/us.amazon.nova-lite-v1%3A0/converse"
    ]
    assert answer.content == "answer two"
    assert answer.model == MODEL
    assert answer.provider == "bedrock"
    assert answer.usage.model_dump() == {
        "prompt_tokens": 17,
        "completion_tokens": 9,
        "total_tokens": 26,
    }
    # Botocore rejects an empty tagged union before returning a result.
    reply["output"]["message"]["content"].append({})
    with pytest.raises(ProviderExecutionError, match="invalid response"):
        await provider.generate("question")
    assert len(sent) == 2
    with pytest.raises(ProviderError, match="request parameters") as invalid:
        await provider.generate(SECRET, max_tokens=0)
    assert SECRET not in str(invalid.value)
    with pytest.raises(ProviderError, match="request parameters"):
        await provider.generate("question", model="")
    assert len(sent) == 2
    assert SECRET not in answer.model_dump_json()
    assert SECRET not in path.read_text()


async def test_generation_settings_and_reuse(sdk):
    config = LLMConfig(provider="bedrock", model=MODEL, temperature=0.0, max_tokens=77)
    provider = get_llm_provider(config)
    client = sdk.return_value.client.return_value
    assert await provider.generate("first") == "answer two"
    params = client.converse.call_args.kwargs
    assert params["inferenceConfig"] == {"maxTokens": 77, "temperature": 0.0}
    override = "global.anthropic.claude-test-v1:0"
    result = await provider.generate_with_usage(
        "second", model=override, temperature=0.5, max_tokens=12
    )
    params = client.converse.call_args.kwargs
    assert params["inferenceConfig"] == {"maxTokens": 12, "temperature": 0.5}
    assert params["modelId"] == result.model == override
    assert provider.model_name == MODEL
    assert [part async for part in provider.generate_stream("third")] == ["answer two"]
    sdk.assert_called_once()


async def test_read_timeout_covers_the_default_item_window(sdk):
    await Bedrock(model=MODEL).generate("question")
    config = sdk.return_value.client.call_args.kwargs["config"]
    assert config.read_timeout == 300
    assert config.retries == {"total_max_attempts": 1}


@pytest.mark.parametrize("options", [{}, {"temperature": 0.0}, {"temperature": 0.5}])
async def test_temperature_survives_config_round_trip(sdk, options):
    config = LLMConfig(provider="bedrock", model=MODEL, **options)
    assert config.model_dump()["temperature"] == options.get("temperature")
    reloaded = LLMConfig.model_validate(config.model_dump())
    for llm_config in (config, reloaded):
        await get_llm_provider(llm_config).generate("question")
        request = sdk.return_value.client.return_value.converse.call_args.kwargs
        assert request.get("inferenceConfig", {}) == options


@pytest.mark.parametrize("temperature", [-0.1, 1.5, 3.0, float("nan")])
async def test_sdk_rejects_invalid_temperature(sdk, temperature):
    with pytest.raises(ProviderError, match="temperature"):
        Bedrock(model=MODEL, temperature=temperature)
    with pytest.raises(ProviderError, match="temperature"):
        await Bedrock(model=MODEL).generate_with_usage("query", temperature=temperature)
    sdk.assert_not_called()


def test_temperature_validation_is_provider_specific():
    assert LLMConfig(provider="openai", model="m").temperature == 0.0
    assert LLMConfig(provider="openai", model="m", temperature=1.5).temperature == 1.5
    with pytest.raises(ValidationError, match="Bedrock temperature"):
        LLMConfig(provider="bedrock", model=MODEL, temperature=1.5)
    with pytest.raises(ValidationError, match="temperature"):
        LLMConfig(provider="openai", model="m", temperature=None)


async def test_aws_extra_is_optional(monkeypatch):
    monkeypatch.setitem(sys.modules, "boto3", None)
    with pytest.raises(ProviderError, match=r"openagent-eval\[bedrock\]"):
        await Bedrock(model=MODEL).generate("test")


def test_preflight_checks_sdk(tmp_path, monkeypatch):
    path = tmp_path / "config.yaml"
    path.write_text(
        f"dataset: {{path: q.json}}\nllm: {{provider: bedrock, model: '{MODEL}'}}\n"
        "retriever: {provider: mock}\nmetrics: {generation: [exact_match]}\n"
    )
    monkeypatch.setattr("openagent_eval.core.preflight.is_installed", lambda _: False)
    assert any("boto3" in problem for problem in find_problems(load_config(path)))
    monkeypatch.setattr(
        "openagent_eval.cli.commands.doctor._module_available",
        lambda name: name != "boto3",
    )
    result = CliRunner().invoke(app, ["doctor"], env={"OAEVAL_CONFIG": str(path)})
    assert result.exit_code == 0
    assert "openagent-eval[bedrock]" in result.output
    assert "Set at least one API key" not in result.output


def test_rejects_config_key_without_echoing_it():
    config = LLMConfig(provider="bedrock", model=MODEL, api_key=SECRET)
    with pytest.raises(ProviderError, match="llm.api_key") as info:
        get_llm_provider(config)
    assert SECRET not in str(info.value)


@pytest.mark.parametrize(
    "stop", ["max_tokens", "content_filtered", "guardrail_intervened", "tool_use", None]
)
async def test_rejects_partial_answers(sdk, stop):
    result = sdk.return_value.client.return_value.converse.return_value
    result["stopReason"] = stop
    with pytest.raises(ProviderExecutionError, match="stopReason"):
        await Bedrock(model=MODEL).generate("test")


@pytest.mark.parametrize("field", ["usage", "output"])
async def test_rejects_invalid_results(sdk, field):
    result = sdk.return_value.client.return_value.converse.return_value
    result[field] = {}
    with pytest.raises(ProviderExecutionError, match="invalid text or token usage"):
        await Bedrock(model=MODEL).generate("test")


@pytest.mark.parametrize(
    ("role", "block"),
    [
        ("user", {"text": "reply"}),
        ("assistant", {"toolUse": {"name": "lookup"}}),
        ("assistant", {"SDK_UNKNOWN_MEMBER": {"name": "newBlock"}}),
        ("assistant", {"text": "partial", "toolUse": {}}),
        ("assistant", {}),
    ],
)
async def test_rejects_non_answers_even_between_text_blocks(sdk, role, block):
    result = sdk.return_value.client.return_value.converse.return_value
    message = result["output"]["message"]
    message["role"] = role
    message["content"].insert(1, block)
    with pytest.raises(ProviderExecutionError, match="invalid text or token usage"):
        await Bedrock(model=MODEL).generate("test")


async def test_reasoning_is_not_part_of_the_scored_answer(sdk):
    result = sdk.return_value.client.return_value.converse.return_value
    result["output"]["message"]["content"].insert(
        0, {"reasoningContent": {"reasoningText": {"text": "thinking"}}}
    )
    assert await Bedrock(model=MODEL).generate("test") == "answer two"


async def test_region_and_credentials_fail_without_retries(sdk):
    from botocore.exceptions import NoCredentialsError, NoRegionError

    sdk.return_value.client.side_effect = NoRegionError()
    with pytest.raises(ProviderError, match="AWS_REGION"):
        await Bedrock(model=MODEL).generate("test")
    sdk.return_value.client.side_effect = None
    call = sdk.return_value.client.return_value.converse
    call.side_effect = NoCredentialsError()
    with pytest.raises(ProviderError, match="AWS credentials"):
        await Bedrock(model=MODEL).generate("test")
    call.assert_called_once()


@pytest.mark.parametrize(("hint", "delay"), [("12", 12), ("120", 60), (SECRET, 0.5)])
async def test_retries_throttling_but_never_logs_sdk_messages(sdk, caplog, hint, delay):
    from botocore.exceptions import ClientError

    def error(code, status):
        return ClientError(
            {
                "Error": {"Code": code, "Message": SECRET},
                "ResponseMetadata": {
                    "HTTPStatusCode": status,
                    "HTTPHeaders": {"retry-after": hint, "other": SECRET},
                },
            },
            "Converse",
        )

    call = sdk.return_value.client.return_value.converse
    call.side_effect = [
        error("ThrottlingException", 429),
        error("AccessDeniedException", 403),
    ]
    with (
        patch("asyncio.sleep", new_callable=AsyncMock) as sleep,
        pytest.raises(ProviderExecutionError, match="AccessDeniedException") as info,
    ):
        await Bedrock(model=MODEL).generate("test")
    sleep.assert_awaited_once_with(delay)
    assert call.call_count == 2
    assert SECRET not in caplog.text
    assert SECRET not in "".join(traceback.format_exception(info.value))
