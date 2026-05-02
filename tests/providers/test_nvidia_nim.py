import json
from unittest.mock import AsyncMock, MagicMock, patch

import openai
import pytest
from httpx import Request, Response

from config.nim import NimSettings
from core.anthropic.sse import SSEBuilder
from core.anthropic.stream_contracts import (
    assert_anthropic_stream_contract,
    parse_sse_text,
)
from providers.defaults import NVIDIA_NIM_DEFAULT_BASE
from providers.nvidia_nim import NvidiaNimProvider
from providers.nvidia_nim.client import _convert_nonstream_to_sse


# Mock data classes
class MockMessage:
    def __init__(self, role, content):
        self.role = role
        self.content = content


class MockTool:
    def __init__(self, name, description, input_schema):
        self.name = name
        self.description = description
        self.input_schema = input_schema


class MockBlock:
    def __init__(self, **kwargs):
        for key, value in kwargs.items():
            setattr(self, key, value)


class MockRequest:
    def __init__(self, **kwargs):
        self.model = "test-model"
        self.messages = [MockMessage("user", "Hello")]
        self.max_tokens = 100
        self.temperature = 0.5
        self.top_p = 0.9
        self.system = "System prompt"
        self.stop_sequences = ["STOP"]
        self.tools = []
        self.extra_body = {}
        self.thinking = MagicMock()
        self.thinking.enabled = True
        for k, v in kwargs.items():
            setattr(self, k, v)


def _make_bad_request_error(message: str) -> openai.BadRequestError:
    response = Response(
        status_code=400,
        request=Request("POST", f"{NVIDIA_NIM_DEFAULT_BASE}/chat/completions"),
    )
    body = {"error": {"message": message, "type": "BadRequestError", "code": 400}}
    return openai.BadRequestError(message, response=response, body=body)


@pytest.fixture(autouse=True)
def mock_rate_limiter():
    """Mock the global rate limiter to prevent waiting."""
    with patch("providers.openai_compat.GlobalRateLimiter") as mock:
        instance = mock.get_scoped_instance.return_value
        instance.wait_if_blocked = AsyncMock(return_value=False)

        # execute_with_retry should call through to the actual function
        async def _passthrough(fn, *args, **kwargs):
            return await fn(*args, **kwargs)

        instance.execute_with_retry = AsyncMock(side_effect=_passthrough)
        yield instance


@pytest.mark.asyncio
async def test_init(provider_config):
    """Test provider initialization."""
    with patch("providers.openai_compat.AsyncOpenAI") as mock_openai:
        provider = NvidiaNimProvider(provider_config, nim_settings=NimSettings())
        assert provider._api_key == "test_key"
        assert provider._base_url == "https://test.api.nvidia.com/v1"
        mock_openai.assert_called_once()


@pytest.mark.asyncio
async def test_init_uses_configurable_timeouts():
    """Test that provider passes configurable read/write/connect timeouts to client."""
    from providers.base import ProviderConfig

    config = ProviderConfig(
        api_key="test_key",
        base_url="https://test.api.nvidia.com/v1",
        http_read_timeout=600.0,
        http_write_timeout=15.0,
        http_connect_timeout=5.0,
    )
    with patch("providers.openai_compat.AsyncOpenAI") as mock_openai:
        NvidiaNimProvider(config, nim_settings=NimSettings())
        call_kwargs = mock_openai.call_args[1]
        timeout = call_kwargs["timeout"]
        assert timeout.read == 600.0
        assert timeout.write == 15.0
        assert timeout.connect == 5.0


@pytest.mark.asyncio
async def test_build_request_body(provider_config):
    """Test request body construction."""
    provider = NvidiaNimProvider(provider_config, nim_settings=NimSettings())
    req = MockRequest()
    body = provider._build_request_body(req)

    assert body["model"] == "test-model"
    assert body["temperature"] == 0.5
    assert len(body["messages"]) == 2  # System + User
    assert body["messages"][0]["role"] == "system"
    assert body["messages"][0]["content"] == "System prompt"

    assert "extra_body" in body
    ctk = body["extra_body"]["chat_template_kwargs"]
    assert ctk["thinking"] is True
    assert ctk["enable_thinking"] is True
    assert ctk["reasoning_budget"] == body["max_tokens"]
    assert "reasoning_budget" not in body["extra_body"]


@pytest.mark.asyncio
async def test_build_request_body_omits_reasoning_when_globally_disabled(
    provider_config,
):
    provider = NvidiaNimProvider(
        provider_config.model_copy(update={"enable_thinking": False}),
        nim_settings=NimSettings(),
    )
    req = MockRequest()
    body = provider._build_request_body(req)

    extra = body.get("extra_body", {})
    assert "chat_template_kwargs" not in extra
    assert "reasoning_budget" not in extra


@pytest.mark.asyncio
async def test_build_request_body_omits_reasoning_when_request_disables_thinking(
    provider_config,
):
    provider = NvidiaNimProvider(provider_config, nim_settings=NimSettings())
    req = MockRequest()
    req.thinking.enabled = False
    body = provider._build_request_body(req)

    extra = body.get("extra_body", {})
    assert "chat_template_kwargs" not in extra
    assert "reasoning_budget" not in extra


def test_preflight_and_build_request_issue_206_post_tool_text(nim_provider):
    """Regression: assistant message with tool_use then text plus tool results (GitHub #206)."""
    tool_id = "toolu_issue_206"
    req = MockRequest(
        messages=[
            MockMessage("user", "Use echo once."),
            MockMessage(
                "assistant",
                [
                    MockBlock(
                        type="tool_use",
                        id=tool_id,
                        name="echo_smoke",
                        input={"value": "FCC_206"},
                    ),
                    MockBlock(
                        type="text",
                        text="Commentary after the tool row.",
                    ),
                ],
            ),
            MockMessage(
                "user",
                [
                    MockBlock(
                        type="tool_result", tool_use_id=tool_id, content="FCC_206"
                    ),
                    MockBlock(type="text", text="What was echoed?"),
                ],
            ),
        ],
    )
    nim_provider.preflight_stream(req, thinking_enabled=False)
    body = nim_provider._build_request_body(req, thinking_enabled=False)
    assert "messages" in body
    assert any(m.get("role") == "tool" for m in body["messages"])


@pytest.mark.asyncio
async def test_stream_response_text(nim_provider):
    """Test streaming text response."""
    req = MockRequest()

    # Create mock chunks
    mock_chunk1 = MagicMock()
    mock_chunk1.choices = [
        MagicMock(
            delta=MagicMock(content="Hello", reasoning_content=""), finish_reason=None
        )
    ]
    mock_chunk1.usage = None

    mock_chunk2 = MagicMock()
    mock_chunk2.choices = [
        MagicMock(
            delta=MagicMock(content=" World", reasoning_content=""),
            finish_reason="stop",
        )
    ]
    mock_chunk2.usage = MagicMock(completion_tokens=10)

    async def mock_stream():
        yield mock_chunk1
        yield mock_chunk2

    with patch.object(
        nim_provider._client.chat.completions, "create", new_callable=AsyncMock
    ) as mock_create:
        mock_create.return_value = mock_stream()

        events = [e async for e in nim_provider.stream_response(req)]

        assert len(events) > 0
        assert "event: message_start" in events[0]

        text_content = ""
        for e in events:
            if "event: content_block_delta" in e and '"text_delta"' in e:
                for line in e.splitlines():
                    if line.startswith("data: "):
                        data = json.loads(line[6:])
                        if "delta" in data and "text" in data["delta"]:
                            text_content += data["delta"]["text"]

        assert "Hello World" in text_content


@pytest.mark.asyncio
async def test_stream_response_thinking_reasoning_content(nim_provider):
    """Test streaming with native reasoning_content."""
    req = MockRequest()

    mock_chunk = MagicMock()
    mock_chunk.choices = [
        MagicMock(
            delta=MagicMock(content=None, reasoning_content="Thinking..."),
            finish_reason=None,
        )
    ]
    mock_chunk.usage = None

    async def mock_stream():
        yield mock_chunk

    with patch.object(
        nim_provider._client.chat.completions, "create", new_callable=AsyncMock
    ) as mock_create:
        mock_create.return_value = mock_stream()

        events = [e async for e in nim_provider.stream_response(req)]

        # Check for thinking_delta
        found_thinking = False
        for e in events:
            if (
                "event: content_block_delta" in e
                and '"thinking_delta"' in e
                and "Thinking..." in e
            ):
                found_thinking = True
        assert found_thinking


@pytest.mark.asyncio
async def test_stream_response_suppresses_thinking_when_disabled(provider_config):
    provider = NvidiaNimProvider(
        provider_config.model_copy(update={"enable_thinking": False}),
        nim_settings=NimSettings(),
    )
    req = MockRequest()

    mock_chunk = MagicMock()
    mock_chunk.choices = [
        MagicMock(
            delta=MagicMock(
                content="<think>secret</think>Answer", reasoning_content="Thinking..."
            ),
            finish_reason="stop",
        )
    ]
    mock_chunk.usage = None

    async def mock_stream():
        yield mock_chunk

    with patch.object(
        provider._client.chat.completions, "create", new_callable=AsyncMock
    ) as mock_create:
        mock_create.return_value = mock_stream()

        events = [e async for e in provider.stream_response(req)]

    event_text = "".join(events)
    assert "thinking_delta" not in event_text
    assert "Thinking..." not in event_text
    assert "secret" not in event_text
    assert "Answer" in event_text


def _make_bad_request_error(message: str) -> openai.BadRequestError:
    response = Response(status_code=400, request=Request("POST", "http://test"))
    body = {"error": {"message": message}}
    return openai.BadRequestError(message, response=response, body=body)


@pytest.mark.asyncio
async def test_stream_response_retries_without_chat_template(provider_config):
    provider = NvidiaNimProvider(
        provider_config,
        nim_settings=NimSettings(chat_template="custom_template"),
    )
    req = MockRequest(model="mistralai/mixtral-8x7b-instruct-v0.1")

    mock_chunk = MagicMock()
    mock_chunk.choices = [
        MagicMock(
            delta=MagicMock(content="OK", reasoning_content=""),
            finish_reason="stop",
        )
    ]
    mock_chunk.usage = MagicMock(completion_tokens=2)

    async def mock_stream():
        yield mock_chunk

    first_error = _make_bad_request_error(
        "chat_template is not supported for Mistral tokenizers."
    )

    with patch.object(
        provider._client.chat.completions, "create", new_callable=AsyncMock
    ) as mock_create:
        mock_create.side_effect = [first_error, mock_stream()]

        events = [e async for e in provider.stream_response(req)]

    assert mock_create.await_count == 2

    first_extra = mock_create.call_args_list[0].kwargs["extra_body"]
    second_extra = mock_create.call_args_list[1].kwargs["extra_body"]

    assert first_extra["chat_template"] == "custom_template"
    assert first_extra["chat_template_kwargs"] == {
        "thinking": True,
        "enable_thinking": True,
        "reasoning_budget": 100,
    }
    assert "reasoning_budget" not in first_extra

    assert "chat_template" not in second_extra
    assert second_extra["chat_template_kwargs"] == {
        "thinking": True,
        "enable_thinking": True,
        "reasoning_budget": 100,
    }
    assert "reasoning_budget" not in second_extra

    event_text = "".join(events)
    assert "event: error" not in event_text
    assert "OK" in event_text


@pytest.mark.asyncio
async def test_stream_response_does_not_retry_unrelated_bad_request(provider_config):
    provider = NvidiaNimProvider(
        provider_config,
        nim_settings=NimSettings(chat_template="custom_template"),
    )
    req = MockRequest(model="mistralai/mixtral-8x7b-instruct-v0.1")

    with patch.object(
        provider._client.chat.completions, "create", new_callable=AsyncMock
    ) as mock_create:
        mock_create.side_effect = _make_bad_request_error("unrelated bad request")

        events = [e async for e in provider.stream_response(req)]

    assert mock_create.await_count == 1
    event_text = "".join(events)
    assert "Invalid request sent to provider" in event_text
    assert "event: message_stop" in event_text


@pytest.mark.asyncio
async def test_tool_call_stream(nim_provider):
    """Test streaming tool calls."""
    req = MockRequest()

    # Mock tool call delta
    mock_tc = MagicMock()
    mock_tc.index = 0
    mock_tc.id = "call_1"
    mock_tc.function.name = "search"
    mock_tc.function.arguments = '{"q": "test"}'

    mock_chunk = MagicMock()
    mock_chunk.choices = [
        MagicMock(
            delta=MagicMock(content=None, reasoning_content="", tool_calls=[mock_tc]),
            finish_reason=None,
        )
    ]
    mock_chunk.usage = None

    async def mock_stream():
        yield mock_chunk

    with patch.object(
        nim_provider._client.chat.completions, "create", new_callable=AsyncMock
    ) as mock_create:
        mock_create.return_value = mock_stream()

        events = [e async for e in nim_provider.stream_response(req)]

        starts = [
            e for e in events if "event: content_block_start" in e and '"tool_use"' in e
        ]
        assert len(starts) == 1
        assert "search" in starts[0]


@pytest.mark.asyncio
async def test_stream_response_retries_without_reasoning_budget(nim_provider):
    req = MockRequest()

    mock_chunk = MagicMock()
    mock_chunk.choices = [
        MagicMock(
            delta=MagicMock(content="Recovered", reasoning_content=""),
            finish_reason="stop",
        )
    ]
    mock_chunk.usage = MagicMock(completion_tokens=5)

    async def mock_stream():
        yield mock_chunk

    error = _make_bad_request_error("Unsupported field: reasoning_budget")

    with patch.object(
        nim_provider._client.chat.completions, "create", new_callable=AsyncMock
    ) as mock_create:
        mock_create.side_effect = [error, mock_stream()]

        events = [e async for e in nim_provider.stream_response(req)]

    assert mock_create.await_count == 2
    first_call = mock_create.await_args_list[0].kwargs
    second_call = mock_create.await_args_list[1].kwargs
    assert (
        first_call["extra_body"]["chat_template_kwargs"]["reasoning_budget"]
        == first_call["max_tokens"]
    )
    assert "reasoning_budget" not in second_call["extra_body"]
    assert "reasoning_budget" not in second_call["extra_body"]["chat_template_kwargs"]
    assert second_call["extra_body"]["chat_template_kwargs"]["enable_thinking"] is True
    assert any("Recovered" in event for event in events)
    assert any("message_stop" in event for event in events)


@pytest.mark.asyncio
async def test_stream_response_retries_without_reasoning_content(nim_provider):
    req = MockRequest(
        system=None,
        messages=[
            MockMessage(
                "assistant",
                [
                    MockBlock(type="thinking", thinking="Need the tool."),
                    MockBlock(
                        type="tool_use",
                        id="toolu_reasoning",
                        name="echo_smoke",
                        input={"value": "FCC_TOOL"},
                    ),
                ],
            )
        ],
    )

    mock_chunk = MagicMock()
    mock_chunk.choices = [
        MagicMock(
            delta=MagicMock(content="Recovered", reasoning_content=""),
            finish_reason="stop",
        )
    ]
    mock_chunk.usage = MagicMock(completion_tokens=5)

    async def mock_stream():
        yield mock_chunk

    error = _make_bad_request_error("Unsupported field: reasoning_content")

    with patch.object(
        nim_provider._client.chat.completions, "create", new_callable=AsyncMock
    ) as mock_create:
        mock_create.side_effect = [error, mock_stream()]

        events = [e async for e in nim_provider.stream_response(req)]

    assert mock_create.await_count == 2
    first_call = mock_create.await_args_list[0].kwargs
    second_call = mock_create.await_args_list[1].kwargs
    assert first_call["messages"][0]["reasoning_content"] == "Need the tool."
    assert "reasoning_content" not in second_call["messages"][0]
    assert second_call["messages"][0]["tool_calls"][0]["id"] == "toolu_reasoning"
    assert any("Recovered" in event for event in events)
    assert any("message_stop" in event for event in events)


@pytest.mark.asyncio
async def test_stream_response_bad_request_without_reasoning_budget_does_not_retry(
    nim_provider,
):
    req = MockRequest()
    error = _make_bad_request_error("Unsupported field: top_k")

    with patch.object(
        nim_provider._client.chat.completions, "create", new_callable=AsyncMock
    ) as mock_create:
        mock_create.side_effect = error

        events = [e async for e in nim_provider.stream_response(req)]

    assert mock_create.await_count == 1
    assert any("Invalid request sent to provider" in event for event in events)
    assert any("message_stop" in event for event in events)


class _MockFunction:
    def __init__(self, name: str, arguments: str):
        self.name = name
        self.arguments = arguments


class _MockToolCall:
    def __init__(self, id: str | None, function: _MockFunction):
        self.id = id
        self.function = function


class _MockMessage:
    def __init__(
        self,
        content: str | None = None,
        tool_calls: list | None = None,
        reasoning_content: str | None = None,
    ):
        self.content = content
        self.tool_calls = tool_calls
        self.reasoning_content = reasoning_content


class _MockChoice:
    def __init__(self, message: _MockMessage, finish_reason: str = "stop"):
        self.message = message
        self.finish_reason = finish_reason


class _MockUsage:
    def __init__(self, completion_tokens: int = 10):
        self.completion_tokens = completion_tokens


class _MockResponse:
    def __init__(self, choices: list, usage: _MockUsage | None = None):
        self.choices = choices
        self.usage = usage


def _parse_events(
    raw_events: list[str], prefix_events: list[str] | None = None
) -> list:
    all_events = (prefix_events or []) + raw_events
    raw_text = "".join(all_events)
    return parse_sse_text(raw_text)


def test_convert_nonstream_to_sse_text_only():
    message = _MockMessage(content="Hello world")
    response = _MockResponse([_MockChoice(message, "stop")], _MockUsage(5))
    sse = SSEBuilder("msg_test", "test-model", 10)
    prefix = [sse.message_start()]
    events = _convert_nonstream_to_sse(response, sse, thinking_enabled=False)
    parsed = _parse_events(events, prefix)
    assert_anthropic_stream_contract(parsed)
    assert any(
        e.event == "content_block_start"
        and e.data.get("content_block", {}).get("type") == "text"
        for e in parsed
    )
    text_parts = [
        e.data["delta"]["text"]
        for e in parsed
        if e.event == "content_block_delta"
        and e.data.get("delta", {}).get("type") == "text_delta"
    ]
    assert "Hello world" in "".join(text_parts)


def test_convert_nonstream_to_sse_tool_calls():
    tc = _MockToolCall("call_abc", _MockFunction("read_file", '{"path": "/tmp/x"}'))
    message = _MockMessage(content=None, tool_calls=[tc])
    response = _MockResponse([_MockChoice(message, "tool_calls")], _MockUsage(20))
    sse = SSEBuilder("msg_test", "test-model", 10)
    prefix = [sse.message_start()]
    events = _convert_nonstream_to_sse(response, sse, thinking_enabled=False)
    parsed = _parse_events(events, prefix)
    assert_anthropic_stream_contract(parsed)
    tool_starts = [
        e
        for e in parsed
        if e.event == "content_block_start"
        and e.data.get("content_block", {}).get("type") == "tool_use"
    ]
    assert len(tool_starts) == 1
    assert tool_starts[0].data["content_block"]["name"] == "read_file"
    assert tool_starts[0].data["content_block"]["id"] == "call_abc"
    json_deltas = [
        e
        for e in parsed
        if e.event == "content_block_delta"
        and e.data.get("delta", {}).get("type") == "input_json_delta"
    ]
    args_text = "".join(e.data["delta"]["partial_json"] for e in json_deltas)
    assert json.loads(args_text) == {"path": "/tmp/x"}


def test_convert_nonstream_to_sse_multiple_tool_calls():
    tc1 = _MockToolCall("call_1", _MockFunction("bash", '{"command": "ls"}'))
    tc2 = _MockToolCall("call_2", _MockFunction("read_file", '{"path": "/a"}'))
    message = _MockMessage(content=None, tool_calls=[tc1, tc2])
    response = _MockResponse([_MockChoice(message, "tool_calls")], _MockUsage(30))
    sse = SSEBuilder("msg_test", "test-model", 10)
    prefix = [sse.message_start()]
    events = _convert_nonstream_to_sse(response, sse, thinking_enabled=False)
    parsed = _parse_events(events, prefix)
    assert_anthropic_stream_contract(parsed)
    tool_starts = [
        e
        for e in parsed
        if e.event == "content_block_start"
        and e.data.get("content_block", {}).get("type") == "tool_use"
    ]
    assert len(tool_starts) == 2
    assert tool_starts[0].data["content_block"]["name"] == "bash"
    assert tool_starts[1].data["content_block"]["name"] == "read_file"


def test_convert_nonstream_to_sse_text_then_tool_calls():
    tc = _MockToolCall("call_1", _MockFunction("search", '{"q": "test"}'))
    message = _MockMessage(content="Let me search for that.", tool_calls=[tc])
    response = _MockResponse([_MockChoice(message, "tool_calls")], _MockUsage(25))
    sse = SSEBuilder("msg_test", "test-model", 10)
    prefix = [sse.message_start()]
    events = _convert_nonstream_to_sse(response, sse, thinking_enabled=False)
    parsed = _parse_events(events, prefix)
    assert_anthropic_stream_contract(parsed)
    block_starts = [e for e in parsed if e.event == "content_block_start"]
    types = [e.data["content_block"]["type"] for e in block_starts]
    assert "text" in types
    assert "tool_use" in types


def test_convert_nonstream_to_sse_reasoning_content():
    message = _MockMessage(content="Answer", reasoning_content="Deep thoughts")
    response = _MockResponse([_MockChoice(message, "stop")], _MockUsage(15))
    sse = SSEBuilder("msg_test", "test-model", 10)
    prefix = [sse.message_start()]
    events = _convert_nonstream_to_sse(response, sse, thinking_enabled=True)
    parsed = _parse_events(events, prefix)
    assert_anthropic_stream_contract(parsed)
    thinking_starts = [
        e
        for e in parsed
        if e.event == "content_block_start"
        and e.data.get("content_block", {}).get("type") == "thinking"
    ]
    assert len(thinking_starts) == 1
    thinking_deltas = [
        e
        for e in parsed
        if e.event == "content_block_delta"
        and e.data.get("delta", {}).get("type") == "thinking_delta"
    ]
    thinking_text = "".join(e.data["delta"]["thinking"] for e in thinking_deltas)
    assert "Deep thoughts" in thinking_text


def test_convert_nonstream_to_sse_reasoning_suppressed_when_disabled():
    message = _MockMessage(content="Answer", reasoning_content="secret reasoning")
    response = _MockResponse([_MockChoice(message, "stop")], _MockUsage(15))
    sse = SSEBuilder("msg_test", "test-model", 10)
    prefix = [sse.message_start()]
    events = _convert_nonstream_to_sse(response, sse, thinking_enabled=False)
    parsed = _parse_events(events, prefix)
    assert_anthropic_stream_contract(parsed)
    event_text = "".join(e.raw for e in parsed)
    assert "thinking_delta" not in event_text
    assert "secret reasoning" not in event_text


def test_convert_nonstream_to_sse_empty_content_with_tool():
    tc = _MockToolCall("call_1", _MockFunction("run", '{"cmd": "true"}'))
    message = _MockMessage(content=None, tool_calls=[tc])
    response = _MockResponse([_MockChoice(message, "tool_calls")], _MockUsage(8))
    sse = SSEBuilder("msg_test", "test-model", 10)
    prefix = [sse.message_start()]
    events = _convert_nonstream_to_sse(response, sse, thinking_enabled=False)
    parsed = _parse_events(events, prefix)
    assert_anthropic_stream_contract(parsed)


def test_convert_nonstream_to_sse_tool_call_without_id_gets_uuid():
    tc = _MockToolCall(id=None, function=_MockFunction("my_tool", '{"x": 1}'))
    message = _MockMessage(content=None, tool_calls=[tc])
    response = _MockResponse([_MockChoice(message, "tool_calls")], _MockUsage(5))
    sse = SSEBuilder("msg_test", "test-model", 10)
    prefix = [sse.message_start()]
    events = _convert_nonstream_to_sse(response, sse, thinking_enabled=False)
    parsed = _parse_events(events, prefix)
    tool_starts = [
        e
        for e in parsed
        if e.event == "content_block_start"
        and e.data.get("content_block", {}).get("type") == "tool_use"
    ]
    assert len(tool_starts) == 1
    assert tool_starts[0].data["content_block"]["id"].startswith("tool_")


def test_convert_nonstream_to_sse_estimates_tokens_when_no_usage():
    message = _MockMessage(content="Short reply")
    response = _MockResponse([_MockChoice(message, "stop")], usage=None)
    sse = SSEBuilder("msg_test", "test-model", 10)
    prefix = [sse.message_start()]
    events = _convert_nonstream_to_sse(response, sse, thinking_enabled=False)
    parsed = _parse_events(events, prefix)
    assert_anthropic_stream_contract(parsed)
    deltas = [e for e in parsed if e.event == "message_delta"]
    assert len(deltas) >= 1
    assert deltas[-1].data["usage"]["output_tokens"] > 0


def test_convert_nonstream_to_sse_stop_reason_mapping():
    message = _MockMessage(content="Hi")
    response = _MockResponse([_MockChoice(message, "length")], _MockUsage(3))
    sse = SSEBuilder("msg_test", "test-model", 10)
    prefix = [sse.message_start()]
    events = _convert_nonstream_to_sse(response, sse, thinking_enabled=False)
    parsed = _parse_events(events, prefix)
    deltas = [e for e in parsed if e.event == "message_delta"]
    assert deltas[-1].data["delta"]["stop_reason"] == "max_tokens"


def test_convert_nonstream_to_sse_tool_calls_stop_reason():
    tc = _MockToolCall("call_1", _MockFunction("fn", "{}"))
    message = _MockMessage(content=None, tool_calls=[tc])
    response = _MockResponse([_MockChoice(message, "tool_calls")], _MockUsage(5))
    sse = SSEBuilder("msg_test", "test-model", 10)
    prefix = [sse.message_start()]
    events = _convert_nonstream_to_sse(response, sse, thinking_enabled=False)
    parsed = _parse_events(events, prefix)
    deltas = [e for e in parsed if e.event == "message_delta"]
    assert deltas[-1].data["delta"]["stop_reason"] == "tool_use"


@pytest.mark.asyncio
async def test_stream_response_uses_nonstream_when_tools_present(nim_provider):
    req = MockRequest()
    req.tools = [MockTool("bash", "Run commands", {"type": "object"})]

    tc = _MockToolCall("call_1", _MockFunction("bash", '{"command": "ls"}'))
    mock_message = _MockMessage(content=None, tool_calls=[tc])
    mock_response = _MockResponse(
        [_MockChoice(mock_message, "tool_calls")], _MockUsage(10)
    )

    with patch.object(
        nim_provider._client.chat.completions, "create", new_callable=AsyncMock
    ) as mock_create:
        mock_create.return_value = mock_response
        [_ async for _ in nim_provider.stream_response(req)]
        mock_create.assert_awaited_once()
        call_kwargs = mock_create.call_args
        assert call_kwargs.kwargs.get("stream") is False


@pytest.mark.asyncio
async def test_stream_response_uses_streaming_when_no_tools(nim_provider):
    req = MockRequest()

    mock_chunk = MagicMock()
    mock_chunk.choices = [
        MagicMock(
            delta=MagicMock(content="Hello", reasoning_content=""), finish_reason="stop"
        )
    ]
    mock_chunk.usage = MagicMock(completion_tokens=5)

    async def mock_stream():
        yield mock_chunk

    async def _passthrough(fn, *args, **kwargs):
        return await fn(*args, **kwargs)

    with (
        patch.object(
            nim_provider._client.chat.completions, "create", new_callable=AsyncMock
        ) as mock_create,
        patch.object(
            nim_provider._global_rate_limiter,
            "execute_with_retry",
            new_callable=AsyncMock,
            side_effect=_passthrough,
        ),
    ):
        mock_create.return_value = mock_stream()
        [_ async for _ in nim_provider.stream_response(req)]
        call_kwargs = mock_create.call_args
        assert call_kwargs.kwargs.get("stream") is True


@pytest.mark.asyncio
async def test_nonstream_tools_falls_back_to_streaming_on_rate_limit(nim_provider):
    req = MockRequest()
    req.tools = [MockTool("bash", "Run commands", {"type": "object"})]

    rate_limit_error = openai.RateLimitError(
        "Too Many Requests",
        response=Response(
            status_code=429,
            request=Request("POST", f"{NVIDIA_NIM_DEFAULT_BASE}/chat/completions"),
        ),
        body={"error": {"message": "Too Many Requests", "type": "RateLimitError"}},
    )

    mock_chunk = MagicMock()
    mock_chunk.choices = [
        MagicMock(
            delta=MagicMock(
                content="Hello", reasoning_content="", tool_calls=[MagicMock()]
            ),
            finish_reason="stop",
        )
    ]
    mock_chunk.usage = MagicMock(completion_tokens=5)

    async def mock_stream():
        yield mock_chunk

    call_count = 0

    async def _execute_with_retry(fn, *args, **kwargs):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            raise rate_limit_error
        return await fn(*args, **kwargs)

    with (
        patch.object(
            nim_provider._client.chat.completions, "create", new_callable=AsyncMock
        ) as mock_create,
        patch.object(
            nim_provider._global_rate_limiter,
            "execute_with_retry",
            new_callable=AsyncMock,
            side_effect=_execute_with_retry,
        ),
    ):
        mock_create.return_value = mock_stream()
        events = [e async for e in nim_provider.stream_response(req)]

        assert mock_create.await_count >= 1
        last_call = mock_create.call_args_list[-1]
        assert last_call.kwargs.get("stream") is True
        event_text = "".join(events)
        assert "event: message_stop" in event_text


@pytest.mark.asyncio
async def test_nonstream_tools_emits_error_when_both_paths_fail(nim_provider):
    req = MockRequest()
    req.tools = [MockTool("bash", "Run commands", {"type": "object"})]

    rate_limit_error = openai.RateLimitError(
        "Too Many Requests",
        response=Response(
            status_code=429,
            request=Request("POST", f"{NVIDIA_NIM_DEFAULT_BASE}/chat/completions"),
        ),
        body={"error": {"message": "Too Many Requests", "type": "RateLimitError"}},
    )

    with (
        patch.object(
            nim_provider._client.chat.completions,
            "create",
            new_callable=AsyncMock,
        ),
        patch.object(
            nim_provider._global_rate_limiter,
            "execute_with_retry",
            new_callable=AsyncMock,
            side_effect=rate_limit_error,
        ),
    ):
        events = [e async for e in nim_provider.stream_response(req)]

        event_text = "".join(events)
        assert "event: message_stop" in event_text
        assert "rate" in event_text.lower() or "too many" in event_text.lower()


@pytest.mark.asyncio
async def test_nonstream_tools_emits_error_on_timeout_both_fail(nim_provider):
    req = MockRequest()
    req.tools = [MockTool("bash", "Run commands", {"type": "object"})]

    timeout_error = openai.APITimeoutError(request=Request("POST", "http://test"))

    with (
        patch.object(
            nim_provider._client.chat.completions,
            "create",
            new_callable=AsyncMock,
        ),
        patch.object(
            nim_provider._global_rate_limiter,
            "execute_with_retry",
            new_callable=AsyncMock,
            side_effect=timeout_error,
        ),
    ):
        events = [e async for e in nim_provider.stream_response(req)]

        event_text = "".join(events)
        assert "event: message_stop" in event_text
        assert "provider api request failed" in event_text.lower()


@pytest.mark.asyncio
async def test_nonstream_tools_streaming_fallback_fixes_broken_tool_calls(
    nim_provider,
):
    req = MockRequest()
    req.tools = [MockTool("bash", "Run commands", {"type": "object"})]

    rate_limit_error = openai.RateLimitError(
        "Too Many Requests",
        response=Response(
            status_code=429,
            request=Request("POST", f"{NVIDIA_NIM_DEFAULT_BASE}/chat/completions"),
        ),
        body={"error": {"message": "Too Many Requests"}},
    )

    mock_tc_first = MagicMock()
    mock_tc_first.index = 0
    mock_tc_first.id = "call_abc"
    mock_tc_first.type = "function"
    mock_tc_first.function = MagicMock()
    mock_tc_first.function.name = "bash"
    mock_tc_first.function.arguments = '{"comma'

    mock_tc_continuation = MagicMock()
    mock_tc_continuation.index = 0
    mock_tc_continuation.id = None
    mock_tc_continuation.type = None
    mock_tc_continuation.function = MagicMock()
    mock_tc_continuation.function.name = None
    mock_tc_continuation.function.arguments = 'nd": "ls"}'

    mock_chunk1 = MagicMock()
    mock_chunk1.choices = [
        MagicMock(
            delta=MagicMock(
                content=None, reasoning_content="", tool_calls=[mock_tc_first]
            ),
            finish_reason=None,
        )
    ]
    mock_chunk1.usage = None

    mock_chunk2 = MagicMock()
    mock_chunk2.choices = [
        MagicMock(
            delta=MagicMock(
                content=None, reasoning_content="", tool_calls=[mock_tc_continuation]
            ),
            finish_reason="tool_calls",
        )
    ]
    mock_chunk2.usage = MagicMock(completion_tokens=10)

    async def mock_stream():
        yield mock_chunk1
        yield mock_chunk2

    call_count = 0

    async def _execute_with_retry(fn, *args, **kwargs):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            raise rate_limit_error
        return await fn(*args, **kwargs)

    with (
        patch.object(
            nim_provider._client.chat.completions, "create", new_callable=AsyncMock
        ) as mock_create,
        patch.object(
            nim_provider._global_rate_limiter,
            "execute_with_retry",
            new_callable=AsyncMock,
            side_effect=_execute_with_retry,
        ),
    ):
        mock_create.return_value = mock_stream()
        events = [e async for e in nim_provider.stream_response(req)]

        assert mock_create.await_count >= 1
        last_call = mock_create.call_args_list[-1]
        assert last_call.kwargs.get("stream") is True

        tool_starts = [
            e for e in events if "event: content_block_start" in e and '"tool_use"' in e
        ]
        assert len(tool_starts) >= 1
        assert "bash" in tool_starts[0]

        event_text = "".join(events)
        assert "event: message_stop" in event_text
