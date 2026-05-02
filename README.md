# NVIDIA NIM Streaming Tool-Call Fixup

A transparent proxy and provider-layer fixup system that enables Claude Code to run on NVIDIA's free NIM API tier despite fundamentally broken streaming tool-call support.

## The Problem

NVIDIA NIM offers free API access (40 req/min) to powerful models like GLM-5.1 and Kimi-K2.5, making it possible to run Claude Code at zero cost. However, NVIDIA's streaming endpoint has a critical bug: **tool_call chunks are missing required fields** (`id`, `type`, `function.name`). Only the first chunk of a multi-chunk tool call includes these fields; all continuation chunks omit them, causing client-side parsers to crash or produce malformed tool invocations.

This makes agentic workflows (which rely heavily on tool calls) completely unusable through streaming.

## The Solution: Multi-Layer Fixup

This project implements a **three-layer resilience strategy**:

### Layer 1: Stream-to-Nonstream Conversion (Primary Fix)

When a request contains tools, the proxy silently sends `stream=False` to NVIDIA instead of `stream=True`. Non-streaming responses return complete, well-formed `tool_call` objects with all required fields. The full JSON response is then converted back into Anthropic SSE events (`message_start` → `content_block_start` → `content_block_delta` → `content_block_stop` → `message_delta` → `message_stop`) so Claude Code sees a normal streaming response.

```
Client (stream=true) → Proxy sends stream=false → NVIDIA API
                     ← Proxy converts JSON → SSE events ← Complete response
```

### Layer 2: Streaming Fallback with Tool-Call Fixup

When non-streaming fails (429 rate limit, 500 server error, timeout), the system falls back to streaming with real-time patching of broken chunks:

- **Missing IDs**: Generates stable UUIDs per tool_call index, backfills them into continuation chunks
- **Missing names**: Buffers names from the first chunk, backfills into all continuations; falls back to the request's tool list when NVIDIA never sends a name
- **Ghost chunks**: Detects and removes orphan tool_call chunks that appear before any valid first-chunk
- **Empty tool_calls arrays**: Strips them from deltas to prevent client crashes

### Layer 3: Graceful Error Emission

When both non-streaming and streaming fail, the system emits a structured SSE error event as a last resort, ensuring the client always receives a complete stream termination sequence.

## Dual API Key Routing

To maximize free-tier throughput, the system supports **per-tier API keys** (`NVIDIA_NIM_API_KEY_SONNET`, `NVIDIA_NIM_API_KEY_OPUS`). When both are configured:

- Opus requests route through the Opus key
- Sonnet requests route through the Sonnet key
- Each key gets a separate provider/client instance with its own connection pool

This allows two concurrent Claude Code terminals to operate simultaneously without sharing rate limit quotas.

## Architecture

```
┌─────────────────┐     ┌──────────────────────────┐     ┌──────────────┐
│  Claude Code    │────>│  Free Claude Code Proxy  │────>│  NVIDIA NIM  │
│  (Anthropic API)│<────│  :8082                   │<────│  API         │
└─────────────────┘     └──────────────────────────┘     └──────────────┘
                         │
                         ├─ Model Router (Opus/Sonnet/Haiku → model)
                         ├─ API Key Router (tier → key)
                         ├─ Nonstream Converter (stream=false → SSE)
                         ├─ Streaming Fixup (patch broken chunks)
                         └─ Error Emitter (graceful degradation)
```

### Key Components

| File | Role |
|------|------|
| `providers/nvidia_nim/client.py` | NIM provider: nonstream conversion, streaming fallback, tool-call fixup |
| `providers/openai_compat.py` | Base transport: `_process_tool_call` patches broken streaming chunks |
| `providers/registry.py` | Dual-key routing, cache key segregation |
| `core/anthropic/sse.py` | SSEBuilder, ContentBlockManager, ToolCallState |
| `config/settings.py` | Per-tier API key settings |

## Node.js Reference Proxy

The `fixer.js` standalone proxy implements the same strategy in ~640 lines of Node.js (no dependencies). It demonstrates the stream-to-nonstream conversion and streaming fixup logic independently:

```bash
node fixer.js  # Starts on :8432
# Point Claude Code: ANTHROPIC_BASE_URL=http://localhost:8432
```

## Testing

The Python implementation has 32 dedicated provider tests covering:

- Nonstream → SSE conversion (text, tool calls, thinking, mixed)
- Streaming fallback on rate limit/timeout
- Tool-call fixup (missing id/name/type → patched)
- Error emission when both paths fail
- Dual API key routing and cache key segregation

Full suite: 1173 tests passing.

```bash
uv run pytest tests/providers/test_nvidia_nim.py -v
```

## Impact

- **Zero-cost Claude Code**: Full agentic tool-use workflows on NVIDIA's free tier
- **Resilient**: Three-layer strategy handles NVIDIA API bugs, rate limits, and timeouts
- **2x throughput**: Dual API keys double effective rate limit for simultaneous sessions
- **Production-tested**: Daily driver for coding tasks with Claude Code CLI

## Language Breakdown

- Python (FastAPI): Provider layer, streaming conversion, dual-key routing, test suite
- JavaScript (Node.js): Standalone reference proxy, zero-dependency stream fixup
