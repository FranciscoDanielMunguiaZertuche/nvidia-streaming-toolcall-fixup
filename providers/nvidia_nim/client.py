"""NVIDIA NIM provider implementation."""

import asyncio
import json
import uuid
from collections.abc import AsyncIterator
from typing import Any

import openai
from loguru import logger

from config.nim import NimSettings
from core.anthropic import (
    ContentType,
    HeuristicToolParser,
    SSEBuilder,
    ThinkTagParser,
    append_request_id,
    map_stop_reason,
)
from core.anthropic.sse import ToolCallState
from providers.base import ProviderConfig
from providers.defaults import NVIDIA_NIM_DEFAULT_BASE
from providers.error_mapping import (
    map_error,
    user_visible_message_for_mapped_provider_error,
)
from providers.openai_compat import OpenAIChatTransport, _iter_heuristic_tool_use_sse

from .request import (
    build_request_body,
    clone_body_without_chat_template,
    clone_body_without_reasoning_budget,
    clone_body_without_reasoning_content,
)


def _convert_nonstream_to_sse(
    response: Any,
    sse: SSEBuilder,
    thinking_enabled: bool,
) -> list[str]:
    """Convert a non-streaming OpenAI chat completion to Anthropic SSE events.

    NVIDIA's streaming with tools is fundamentally broken (missing id/type/
    function.name in chunks). Non-streaming returns complete tool_call objects,
    so we send ``stream=False`` and convert the full JSON response here.
    """
    events: list[str] = []
    choice = response.choices[0]
    message = choice.message
    finish_reason = choice.finish_reason

    reasoning = getattr(message, "reasoning_content", None)
    if thinking_enabled and reasoning:
        events.extend(sse.ensure_thinking_block())
        events.append(sse.emit_thinking_delta(reasoning))

    content = message.content
    if content:
        think_parser = ThinkTagParser()
        heuristic_parser = HeuristicToolParser()
        for part in think_parser.feed(content):
            if part.type == ContentType.THINKING:
                if not thinking_enabled:
                    continue
                events.extend(sse.ensure_thinking_block())
                events.append(sse.emit_thinking_delta(part.content))
            else:
                filtered_text, detected_tools = heuristic_parser.feed(part.content)
                if filtered_text:
                    events.extend(sse.ensure_text_block())
                    events.append(sse.emit_text_delta(filtered_text))
                for tool_use in detected_tools:
                    events.extend(_iter_heuristic_tool_use_sse(sse, tool_use))
        remaining = think_parser.flush()
        if remaining:
            if remaining.type == ContentType.THINKING and thinking_enabled:
                events.extend(sse.ensure_thinking_block())
                events.append(sse.emit_thinking_delta(remaining.content))
            elif remaining.type == ContentType.TEXT:
                events.extend(sse.ensure_text_block())
                events.append(sse.emit_text_delta(remaining.content))
        for tool_use in heuristic_parser.flush():
            events.extend(_iter_heuristic_tool_use_sse(sse, tool_use))

    tool_calls = message.tool_calls
    has_started_tool = any(s.started for s in sse.blocks.tool_states.values())
    if tool_calls:
        events.extend(sse.close_content_blocks())
        for i, tc in enumerate(tool_calls):
            tool_id = str(tc.id) if tc.id else f"tool_{uuid.uuid4()}"
            tool_name = (tc.function.name or "tool_call").strip()
            block_idx = sse.blocks.allocate_index()
            sse.blocks.tool_states[i] = ToolCallState(
                block_index=block_idx,
                tool_id=tool_id,
                name=tool_name,
                started=True,
            )
            events.append(
                sse.content_block_start(
                    block_idx, "tool_use", id=tool_id, name=tool_name
                )
            )
            args = tc.function.arguments or "{}"
            events.append(sse.emit_tool_delta(i, args))
        has_started_tool = any(s.started for s in sse.blocks.tool_states.values())
    has_content_blocks = (
        sse.blocks.text_index != -1
        or sse.blocks.thinking_index != -1
        or has_started_tool
    )
    if not has_content_blocks or (
        not has_started_tool
        and not sse.accumulated_text.strip()
        and sse.accumulated_reasoning.strip()
    ):
        events.extend(sse.ensure_text_block())
        events.append(sse.emit_text_delta(" "))

    events.extend(sse.close_all_blocks())

    usage = getattr(response, "usage", None)
    output_tokens = (
        usage.completion_tokens
        if usage and hasattr(usage, "completion_tokens")
        else sse.estimate_output_tokens()
    )
    events.append(sse.message_delta(map_stop_reason(finish_reason), output_tokens))
    events.append(sse.message_stop())
    return events


class NvidiaNimProvider(OpenAIChatTransport):
    """NVIDIA NIM provider using official OpenAI client."""

    def __init__(self, config: ProviderConfig, *, nim_settings: NimSettings):
        super().__init__(
            config,
            provider_name="NIM",
            base_url=config.base_url or NVIDIA_NIM_DEFAULT_BASE,
            api_key=config.api_key,
        )
        self._nim_settings = nim_settings

    def _build_request_body(
        self, request: Any, thinking_enabled: bool | None = None
    ) -> dict:
        """Internal helper for tests and shared building."""
        return build_request_body(
            request,
            self._nim_settings,
            thinking_enabled=self._is_thinking_enabled(request, thinking_enabled),
        )

    async def _stream_response_impl(
        self,
        request: Any,
        input_tokens: int,
        request_id: str | None,
        *,
        thinking_enabled: bool | None,
    ) -> AsyncIterator[str]:
        """NIM-optimized streaming: non-streaming when tools present.

        NVIDIA's streaming with tools drops id/type/function.name from tool_call
        chunks. We send ``stream=False`` for tool-bearing requests, collect the
        complete JSON response, and convert to Anthropic SSE events.
        Text-only and thinking-only requests still use streaming for lower TTFB.

        When non-streaming fails (e.g. 429 rate limit, timeout), we fall back
        to streaming with tool-call fixup (the parent's ``_process_tool_call``
        generates missing IDs, buffers names, etc.) — better to get a fixed-up
        response than no response at all.
        """
        body = self._build_request_body(request, thinking_enabled=thinking_enabled)
        thinking_enabled = self._is_thinking_enabled(request, thinking_enabled)
        has_tools = bool(body.get("tools"))

        if not has_tools:
            async for event in self._streaming_path(
                request, input_tokens, request_id, thinking_enabled=thinking_enabled
            ):
                yield event
            return

        message_id = f"msg_{uuid.uuid4()}"
        sse = SSEBuilder(
            message_id,
            request.model,
            input_tokens,
            log_raw_events=self._config.log_raw_sse_events,
        )
        req_tag = f" request_id={request_id}" if request_id else ""
        logger.info(
            "NIM_NONSTREAM:{} model={} msgs={} tools={} (tools present, using stream=false)",
            req_tag,
            body.get("model"),
            len(body.get("messages", [])),
            len(body.get("tools", [])),
        )

        yield sse.message_start()

        async with self._global_rate_limiter.concurrency_slot():
            nonstream_exc: Exception | None = None
            try:
                response = await self._global_rate_limiter.execute_with_retry(
                    self._client.chat.completions.create,
                    **body,
                    stream=False,
                )
                for event in _convert_nonstream_to_sse(response, sse, thinking_enabled):
                    yield event
                return
            except openai.BadRequestError as e:
                retry_body = self._get_retry_request_body(e, body)
                if retry_body is not None:
                    logger.warning(
                        "NIM_NONSTREAM:{} retrying with modified body after 400",
                        req_tag,
                    )
                    try:
                        response = await self._global_rate_limiter.execute_with_retry(
                            self._client.chat.completions.create,
                            **retry_body,
                            stream=False,
                        )
                        for event in _convert_nonstream_to_sse(
                            response, sse, thinking_enabled
                        ):
                            yield event
                        return
                    except Exception as retry_exc:
                        nonstream_exc = retry_exc
                else:
                    nonstream_exc = e
            except asyncio.CancelledError:
                raise
            except Exception as e:
                nonstream_exc = e

        if nonstream_exc is not None:
            logger.warning(
                "NIM_NONSTREAM:{} non-streaming failed ({}), retrying with streaming",
                req_tag,
                type(nonstream_exc).__name__,
            )
            try:
                async for event in self._streaming_fallback(
                    body, sse, thinking_enabled, req_tag
                ):
                    yield event
                return
            except Exception as fallback_exc:
                if isinstance(fallback_exc, asyncio.CancelledError):
                    raise
                logger.error(
                    "NIM_NONSTREAM:{} streaming fallback also failed ({})",
                    req_tag,
                    type(fallback_exc).__name__,
                )
            for event in sse.close_all_blocks():
                yield event
            mapped_e = map_error(nonstream_exc, rate_limiter=self._global_rate_limiter)
            base_message = user_visible_message_for_mapped_provider_error(
                mapped_e,
                provider_name="NIM",
                read_timeout_s=self._config.http_read_timeout,
            )
            error_message = append_request_id(base_message, request_id)
            if sse.blocks.has_emitted_tool_block():
                yield sse.emit_top_level_error(error_message)
            else:
                for event in sse.emit_error(error_message):
                    yield event
            yield sse.message_delta("end_turn", 1)
            yield sse.message_stop()
            return

    async def _streaming_fallback(
        self,
        body: dict,
        sse: SSEBuilder,
        thinking_enabled: bool,
        req_tag: str,
    ) -> AsyncIterator[str]:
        """Retry a tool-bearing request with streaming after non-streaming fails.

        NVIDIA's streaming with tools drops id/type/function.name from tool_call
        chunks. The parent ``_process_tool_call`` patches these up (generates
        missing IDs, buffers pre-start args, backfills names from request), so
        streaming produces usable results despite the broken chunks.
        """
        think_parser = ThinkTagParser()
        heuristic_parser = HeuristicToolParser()
        finish_reason = None
        usage_info = None

        stream = await self._global_rate_limiter.execute_with_retry(
            self._client.chat.completions.create, **body, stream=True
        )

        async for chunk in stream:
            if getattr(chunk, "usage", None):
                usage_info = chunk.usage
            if not chunk.choices:
                continue
            choice = chunk.choices[0]
            delta = choice.delta
            if delta is None:
                continue
            if choice.finish_reason:
                finish_reason = choice.finish_reason

            reasoning = getattr(delta, "reasoning_content", None)
            if thinking_enabled and reasoning:
                for event in sse.ensure_thinking_block():
                    yield event
                yield sse.emit_thinking_delta(reasoning)

            if delta.content:
                for part in think_parser.feed(delta.content):
                    if part.type == ContentType.THINKING:
                        if not thinking_enabled:
                            continue
                        for event in sse.ensure_thinking_block():
                            yield event
                        yield sse.emit_thinking_delta(part.content)
                    else:
                        filtered_text, detected_tools = heuristic_parser.feed(
                            part.content
                        )
                        if filtered_text:
                            for event in sse.ensure_text_block():
                                yield event
                            yield sse.emit_text_delta(filtered_text)
                        for tool_use in detected_tools:
                            for event in _iter_heuristic_tool_use_sse(sse, tool_use):
                                yield event

            if delta.tool_calls:
                for event in sse.close_content_blocks():
                    yield event
                for tc in delta.tool_calls:
                    tc_info = {
                        "index": tc.index,
                        "id": tc.id,
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    }
                    for event in self._process_tool_call(tc_info, sse):
                        yield event

        remaining = think_parser.flush()
        if remaining:
            if remaining.type == ContentType.THINKING and thinking_enabled:
                for event in sse.ensure_thinking_block():
                    yield event
                yield sse.emit_thinking_delta(remaining.content)
            elif remaining.type == ContentType.TEXT:
                for event in sse.ensure_text_block():
                    yield event
                yield sse.emit_text_delta(remaining.content)
        for tool_use in heuristic_parser.flush():
            for event in _iter_heuristic_tool_use_sse(sse, tool_use):
                yield event

        has_started_tool = any(s.started for s in sse.blocks.tool_states.values())
        has_content_blocks = (
            sse.blocks.text_index != -1
            or sse.blocks.thinking_index != -1
            or has_started_tool
        )
        if not has_content_blocks or (
            not has_started_tool
            and not sse.accumulated_text.strip()
            and sse.accumulated_reasoning.strip()
        ):
            for event in sse.ensure_text_block():
                yield event
            yield sse.emit_text_delta(" ")

        for event in self._flush_task_arg_buffers(sse):
            yield event
        for event in sse.close_all_blocks():
            yield event

        output_tokens = (
            usage_info.completion_tokens
            if usage_info and hasattr(usage_info, "completion_tokens")
            else sse.estimate_output_tokens()
        )
        yield sse.message_delta(map_stop_reason(finish_reason), output_tokens)
        yield sse.message_stop()

    async def _streaming_path(
        self,
        request: Any,
        input_tokens: int,
        request_id: str | None,
        *,
        thinking_enabled: bool | None,
    ) -> AsyncIterator[str]:
        """Fall back to the parent streaming implementation."""
        async for event in super()._stream_response_impl(
            request, input_tokens, request_id, thinking_enabled=thinking_enabled
        ):
            yield event

    def _get_retry_request_body(self, error: Exception, body: dict) -> dict | None:
        """Retry once with a downgraded body when NIM rejects a known field."""
        status_code = getattr(error, "status_code", None)
        if not isinstance(error, openai.BadRequestError) and status_code != 400:
            return None

        error_text = str(error)
        error_body = getattr(error, "body", None)
        if error_body is not None:
            error_text = f"{error_text} {json.dumps(error_body, default=str)}"
        error_text = error_text.lower()

        if "reasoning_budget" in error_text:
            retry_body = clone_body_without_reasoning_budget(body)
            if retry_body is None:
                return None
            logger.warning(
                "NIM_STREAM: retrying without reasoning_budget after 400 error"
            )
            return retry_body

        if "chat_template" in error_text:
            retry_body = clone_body_without_chat_template(body)
            if retry_body is None:
                return None
            logger.warning("NIM_STREAM: retrying without chat_template after 400 error")
            return retry_body

        if "reasoning_content" in error_text:
            retry_body = clone_body_without_reasoning_content(body)
            if retry_body is None:
                return None
            logger.warning(
                "NIM_STREAM: retrying without reasoning_content after 400 error"
            )
            return retry_body

        return None
