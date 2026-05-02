const http = require("http");
const https = require("https");
const fs = require("fs");
const path = require("path");
const { URL } = require("url");

const UPSTREAM = "https://integrate.api.nvidia.com";
const LISTEN_PORT = 8432;
const UPSTREAM_TIMEOUT = 600000;
const LOG_DIR = path.join(__dirname);
const LOG_FILE = path.join(LOG_DIR, "fixer.log");

let logStream = null;

function initLog() {
  logStream = fs.createWriteStream(LOG_FILE, { flags: "a" });
}

function log(level, msg, data) {
  const ts = new Date().toISOString();
  const line = data !== undefined
    ? `[${ts}] [${level}] ${msg} ${typeof data === "string" ? data : JSON.stringify(data)}`
    : `[${ts}] [${level}] ${msg}`;
  console.log(line);
  if (logStream) logStream.write(line + "\n");
}

const agent = new https.Agent({
  keepAlive: true,
  timeout: UPSTREAM_TIMEOUT
});

function retryWithStreaming(originalBody, clientRes, reqId, requestToolNames, proxyHeaders) {
 try {
 const parsed = JSON.parse(originalBody.toString("utf-8"));
 parsed.stream = true;
 const retryBody = Buffer.from(JSON.stringify(parsed));

 const retryHeaders = { ...proxyHeaders };
 retryHeaders["content-length"] = Buffer.byteLength(retryBody);

 const retryOpts = {
 hostname: "integrate.api.nvidia.com",
 port: 443,
 path: "/v1/chat/completions",
 method: "POST",
 headers: retryHeaders,
 agent: agent,
 timeout: UPSTREAM_TIMEOUT
 };

 log("RETRY", `(${reqId}) Retrying with stream=true`);
 const retryReq = https.request(retryOpts, (retryRes) => {
 retryRes.setTimeout(UPSTREAM_TIMEOUT);
 const retryContentType = retryRes.headers["content-type"] || "";
 const isRetryStream = retryContentType.includes("event-stream") || retryContentType.includes("octet-stream");

 if (isRetryStream) {
 log("RETRY", `(${reqId}) Retry streaming response status=${retryRes.statusCode}`);
 clientRes.writeHead(retryRes.statusCode, {
 ...retryRes.headers,
 "x-nvidia-stream-fixer": "active-retry-streaming",
 });
 fixStreamingResponse(retryRes, clientRes, requestToolNames, reqId);
 } else {
 log("RETRY", `(${reqId}) Retry non-streaming response status=${retryRes.statusCode}`);
 clientRes.writeHead(retryRes.statusCode, retryRes.headers);
 retryRes.pipe(clientRes);
 }
 });

 retryReq.on("timeout", () => {
 log("ERROR", `(${reqId}) Retry request timeout`);
 retryReq.destroy();
 if (!clientRes.headersSent) {
 clientRes.writeHead(504);
 clientRes.end("Proxy retry timeout");
 }
 });

 retryReq.on("error", (err) => {
 log("ERROR", `(${reqId}) Retry error: ${err.message}`);
 if (!clientRes.headersSent) {
 clientRes.writeHead(502);
 clientRes.end(`Proxy retry error: ${err.message}`);
 }
 });

 retryReq.write(retryBody);
 retryReq.end();
 } catch (e) {
 log("ERROR", `(${reqId}) Retry parse error: ${e.message}`);
 if (!clientRes.headersSent) {
 clientRes.writeHead(502);
 clientRes.end(`Proxy retry error: ${e.message}`);
 }
 }
}

const server = http.createServer((clientReq, clientRes) => {
  const upstreamUrl = new URL(clientReq.url, UPSTREAM);
  const proxyHeaders = { ...clientReq.headers };
  const reqId = Math.random().toString(36).slice(2, 8);

  delete proxyHeaders["host"];
  delete proxyHeaders["connection"];
  proxyHeaders["host"] = upstreamUrl.hostname;

  const isChatCompletions = clientReq.url.startsWith("/v1/chat/completions");
  const chunks = [];
  let requestToolNames = null;
  let requestModel = null;
  let clientWantsStream = false;
  let requestBody = null;

  clientReq.on("data", (chunk) => chunks.push(chunk));

  clientReq.on("end", () => {
    const body = chunks.length > 0 ? Buffer.concat(chunks) : undefined;

    if (isChatCompletions && body) {
      try {
        const parsed = JSON.parse(body.toString("utf-8"));
        requestModel = parsed.model || "unknown";
        clientWantsStream = parsed.stream === true;
        requestBody = parsed;

        if (Array.isArray(parsed.tools) && parsed.tools.length > 0) {
          requestToolNames = parsed.tools.map(t => t.function?.name).filter(Boolean);
          log("REQ", `(${reqId}) model=${requestModel} stream=${clientWantsStream} tools_count=${requestToolNames.length}`);
        } else {
          log("REQ", `(${reqId}) model=${requestModel} stream=${clientWantsStream} no_tools`);
        }
      } catch (e) {
        log("WARN", `(${reqId}) Failed to parse request body`, e.message);
      }
    }

 let upstreamBody = body;
 const shouldConvertToNonStream = isChatCompletions && requestBody && requestBody.stream === true && Array.isArray(requestBody.tools) && requestBody.tools.length > 0;
 if (shouldConvertToNonStream) {
 requestBody.stream = false;
 if ("stream_options" in requestBody) {
 delete requestBody.stream_options;
 log("STRATEGY", `(${reqId}) removed stream_options (incompatible with stream=false)`);
 }
 upstreamBody = Buffer.from(JSON.stringify(requestBody));
 proxyHeaders["content-length"] = Buffer.byteLength(upstreamBody);
 log("STRATEGY", `(${reqId}) stream=true with tools -> sending non-streaming to upstream, will convert response to SSE for client`);
 } else if (body) {
 proxyHeaders["content-length"] = Buffer.byteLength(body);
 } else {
 delete proxyHeaders["content-length"];
 }

    const opts = {
      hostname: upstreamUrl.hostname,
      port: 443,
      path: upstreamUrl.pathname + upstreamUrl.search,
      method: clientReq.method,
      headers: proxyHeaders,
      agent: agent,
      timeout: UPSTREAM_TIMEOUT
    };

    log("PROXY", `(${reqId}) ${clientReq.method} ${clientReq.url} -> ${upstreamUrl.href}`);

    const upstreamReq = https.request(opts, (upstreamRes) => {
      upstreamRes.setTimeout(UPSTREAM_TIMEOUT);

 const contentType = upstreamRes.headers["content-type"] || "";
 const weSentNonStreaming = shouldConvertToNonStream;
 const isStream =
 !weSentNonStreaming &&
 isChatCompletions &&
 (contentType.includes("event-stream") ||
 contentType.includes("octet-stream"));

 const nvidiaReturnedStream = contentType.includes("event-stream") || contentType.includes("octet-stream");

 if (clientWantsStream && weSentNonStreaming && isChatCompletions && !nvidiaReturnedStream) {
 log("RESP", `(${reqId}) status=${upstreamRes.statusCode} content-type=${contentType} stream=false (non-streaming from upstream, converting to SSE for client)`);
 const nsChunks = [];
 upstreamRes.on("data", (c) => nsChunks.push(c));
 upstreamRes.on("end", () => {
 const raw = Buffer.concat(nsChunks).toString("utf-8");
 log("RESP", `(${reqId}) non-streaming body length=${raw.length}`);
 if (upstreamRes.statusCode >= 400) {
 log("ERROR", `(${reqId}) non-streaming upstream returned ${upstreamRes.statusCode}, falling back to streaming. Error: ${raw.slice(0, 500)}`);
 retryWithStreaming(body, clientRes, reqId, requestToolNames, proxyHeaders);
 return;
 }
 try {
 const parsed = JSON.parse(raw);
 const fixes = fixNonStreamingToolCalls(parsed, requestToolNames);
 if (fixes.length > 0) {
 log("FIX", `(${reqId}) non-streaming fixes applied`, fixes);
 }
 convertToSSE(parsed, clientRes, reqId);
 } catch (e) {
 log("WARN", `(${reqId}) non-streaming parse error, passing through as text`, e.message);
 clientRes.writeHead(upstreamRes.statusCode, { "Content-Type": "text/plain" });
 clientRes.end(raw);
 }
 });
 } else if (clientWantsStream && weSentNonStreaming && nvidiaReturnedStream) {
 log("WARN", `(${reqId}) NVIDIA returned SSE despite stream=false request! Falling back to streaming fix path`);
 clientRes.writeHead(upstreamRes.statusCode, {
 ...upstreamRes.headers,
 "x-nvidia-stream-fixer": "active-fallback-streaming",
 });
 fixStreamingResponse(upstreamRes, clientRes, requestToolNames, reqId);
 } else if (isStream) {
        log("RESP", `(${reqId}) status=${upstreamRes.statusCode} content-type=${contentType} stream=true (passthrough streaming)`);
        clientRes.writeHead(upstreamRes.statusCode, {
          ...upstreamRes.headers,
          "x-nvidia-stream-fixer": "active",
        });
        fixStreamingResponse(upstreamRes, clientRes, requestToolNames, reqId);
      } else {
        log("RESP", `(${reqId}) status=${upstreamRes.statusCode} content-type=${contentType} stream=false (passthrough non-streaming)`);
        clientRes.writeHead(upstreamRes.statusCode, upstreamRes.headers);
        const nsChunks = [];
        upstreamRes.on("data", (c) => nsChunks.push(c));
        upstreamRes.on("end", () => {
          const raw = Buffer.concat(nsChunks).toString("utf-8");
          try {
            const parsed = JSON.parse(raw);
            const fixes = fixNonStreamingToolCalls(parsed, requestToolNames);
            if (fixes.length > 0) {
              log("FIX", `(${reqId}) non-streaming fixes applied`, fixes);
            }
            clientRes.end(JSON.stringify(parsed));
          } catch (e) {
            log("WARN", `(${reqId}) non-streaming parse error, passing through`, e.message);
            clientRes.end(raw);
          }
        });
      }
    });

    upstreamReq.on("timeout", () => {
      log("ERROR", `(${reqId}) Upstream request timeout after ${UPSTREAM_TIMEOUT}ms`);
      upstreamReq.destroy();
      if (!clientRes.headersSent) {
        clientRes.writeHead(504);
        clientRes.end("Proxy upstream timeout");
      }
    });

    upstreamReq.on("error", (err) => {
      log("ERROR", `(${reqId}) Upstream error: ${err.message}`);
      if (!clientRes.headersSent) {
        clientRes.writeHead(502);
        clientRes.end(`Proxy error: ${err.message}`);
      }
    });

    if (upstreamBody) {
      upstreamReq.write(upstreamBody);
    }
    upstreamReq.end();
  });
});

function genId() {
  return "chatcmpl-tool-fix-" + Math.random().toString(36).slice(2, 14);
}

function convertToSSE(obj, clientRes, reqId) {
  const completionId = obj.id || ("chatcmpl-fix-" + Math.random().toString(36).slice(2, 14));
  const created = obj.created || Math.floor(Date.now() / 1000);
  const model = obj.model || "unknown";

  clientRes.writeHead(200, {
    "Content-Type": "text/event-stream; charset=utf-8",
    "Cache-Control": "no-cache",
    "Connection": "keep-alive",
    "x-nvidia-stream-fixer": "converted-from-non-streaming",
  });

  function writeChunk(data) {
    clientRes.write("data: " + JSON.stringify(data) + "\n\n");
  }

 for (const choice of obj.choices || []) {
 const msg = choice.message || {};
 const content = msg.content || "";
 const toolCalls = msg.tool_calls || [];
 const finishReason = choice.finish_reason || "stop";

 writeChunk({
 id: completionId,
 object: "chat.completion.chunk",
 created: created,
 model: model,
 choices: [{
 index: choice.index || 0,
 delta: { role: "assistant", content: "" },
 logprobs: null,
 finish_reason: null
 }]
 });

 if (content) {
      writeChunk({
        id: completionId,
        object: "chat.completion.chunk",
        created: created,
        model: model,
        choices: [{
          index: choice.index || 0,
          delta: { role: "assistant", content: content },
          logprobs: null,
          finish_reason: null
        }]
      });
    }

 if (toolCalls.length > 0) {
 for (let i = 0; i < toolCalls.length; i++) {
 const tc = toolCalls[i];
 const tcIdx = tc.index ?? i;
 writeChunk({
          id: completionId,
          object: "chat.completion.chunk",
          created: created,
          model: model,
          choices: [{
            index: choice.index || 0,
            delta: {
              tool_calls: [{
                index: tcIdx,
                id: tc.id,
                type: tc.type || "function",
                function: {
                  name: tc.function?.name || "unknown_tool",
                  arguments: tc.function?.arguments || "{}"
                }
              }]
            },
            logprobs: null,
            finish_reason: null
          }]
        });
      }
    }

    writeChunk({
      id: completionId,
      object: "chat.completion.chunk",
      created: created,
      model: model,
      choices: [{
        index: choice.index || 0,
        delta: {},
        logprobs: null,
        finish_reason: finishReason
      }]
    });
  }

  if (obj.usage) {
    writeChunk({
      id: completionId,
      object: "chat.completion.chunk",
      created: created,
      model: model,
      choices: [],
      usage: obj.usage
    });
  }

  clientRes.write("data: [DONE]\n\n");
  log("CONVERT", `(${reqId}) converted non-streaming response to SSE, sent [DONE]`);
  clientRes.end();
}

function fixStreamingResponse(upstreamRes, clientRes, requestToolNames, reqId) {
  const toolCallState = new Map();
  let buffer = "";
  let chunkCount = 0;
  let toolCallChunksSeen = 0;
  const allFixes = [];
  const toolCallIndicesSeen = new Set();

  function writeLine(line) {
    clientRes.write(line + "\n");
  }

  function isContinuationChunk(tc) {
    if (!tc) return false;
    const hasId = tc.id !== undefined && tc.id !== null;
    const hasType = tc.type !== undefined && tc.type !== null;
    const hasName = tc.function?.name !== undefined && tc.function?.name !== null && tc.function?.name !== "";
    const hasOnlyArgs = !hasId && !hasType && !hasName;
    const hasArgs = tc.function?.arguments !== undefined;
    if (hasOnlyArgs && hasArgs) return true;
    if (!hasId && !hasType && !hasName && !hasArgs) return true;
    return false;
  }

  function processLine(line) {
    if (!line.startsWith("data: ")) {
      writeLine(line);
      return;
    }

    const data = line.slice(6).trim();
    if (data === "[DONE]") {
      log("STREAM", `(${reqId}) [DONE] chunks=${chunkCount} tool_call_chunks=${toolCallChunksSeen} total_fixes=${allFixes.length} tool_indices=[${[...toolCallIndicesSeen]}]`);
      if (allFixes.length > 0) {
        log("FIX", `(${reqId}) streaming fixes summary`, allFixes);
      }
      writeLine("data: [DONE]");
      return;
    }

    try {
      const parsed = JSON.parse(data);
      const choices = parsed?.choices;
      if (!Array.isArray(choices)) {
        writeLine(line);
        return;
      }

      chunkCount++;

      let chunkFixes = [];

      for (const choice of choices) {
        const delta = choice?.delta;
        if (!delta) continue;

        if (Array.isArray(delta.tool_calls)) {
          if (delta.tool_calls.length === 0) {
            delete delta.tool_calls;
            chunkFixes.push("removed empty tool_calls array");
          } else {
            toolCallChunksSeen++;

            const validToolCalls = [];

            for (const tc of delta.tool_calls) {
              const idx = tc.index ?? 0;
              const fixes = [];

              const continuation = isContinuationChunk(tc);
              const firstAppearance = !toolCallState.has(idx);

              if (firstAppearance && continuation) {
                log("WARN", `(${reqId}) chunk=${chunkCount} tc_idx=${idx} ghost tool_call (no id/type/name), REMOVING from delta`);
                fixes.push(`REMOVED ghost tool_call tc_idx=${idx} (no id, type, or name)`);
                chunkFixes.push(...fixes);
                continue;
              }

              if (!toolCallState.has(idx)) {
                toolCallState.set(idx, {
                  id: null,
                  type: null,
                  name: null,
                  nameReceivedFromNvidia: false
                });
              }
              const state = toolCallState.get(idx);
              toolCallIndicesSeen.add(idx);

              if (tc.id) {
                state.id = tc.id;
              } else if (!state.id) {
                state.id = genId();
                tc.id = state.id;
                fixes.push(`generated id=${tc.id}`);
              } else {
                tc.id = state.id;
                fixes.push(`backfilled id=${tc.id}`);
              }

              if (tc.type) {
                state.type = tc.type;
              } else if (!state.type) {
                state.type = "function";
                tc.type = "function";
                fixes.push("generated type=function");
              } else {
                tc.type = state.type;
                fixes.push(`backfilled type=${tc.type}`);
              }

              const nvidiaName = tc.function?.name || null;
              if (nvidiaName && !state.nameReceivedFromNvidia) {
                state.name = nvidiaName;
                state.nameReceivedFromNvidia = true;
                fixes.push(`nvidia_name=${nvidiaName} (first appearance, idx=${idx})`);
              } else if (nvidiaName && state.nameReceivedFromNvidia && nvidiaName !== state.name) {
                fixes.push(`nvidia repeated wrong name="${nvidiaName}", overriding with real="${state.name}"`);
              }

              if (tc.function) {
                if (!state.name) {
                  if (requestToolNames && idx < requestToolNames.length) {
                    state.name = requestToolNames[idx];
                    state.nameReceivedFromNvidia = false;
                    fixes.push(`fallback function.name=${state.name} from requestToolNames[${idx}]`);
                  } else {
                    state.name = "unknown_tool";
                    fixes.push("fallback function.name=unknown_tool");
                  }
                }
                tc.function.name = state.name;
              } else {
                if (!state.name) {
                  if (requestToolNames && idx < requestToolNames.length) {
                    state.name = requestToolNames[idx];
                    state.nameReceivedFromNvidia = false;
                    fixes.push(`fallback function.name=${state.name} from requestToolNames[${idx}]`);
                  } else {
                    state.name = "unknown_tool";
                    fixes.push("fallback function.name=unknown_tool");
                  }
                }
                tc.function = { name: state.name, arguments: "" };
                fixes.push(`created function object with name=${state.name}`);
              }

              if (fixes.length > 0) {
                chunkFixes.push(...fixes);
              }
              validToolCalls.push(tc);
            }

            if (validToolCalls.length === 0) {
              delete delta.tool_calls;
              chunkFixes.push("removed tool_calls array after filtering ghost entries");
              if (choice.finish_reason === "tool_calls") {
                choice.finish_reason = "stop";
                chunkFixes.push("changed finish_reason from tool_calls to stop (no valid tool_calls remain)");
              }
            } else {
              delta.tool_calls = validToolCalls;
            }
          }
        }
      }

      if (chunkFixes.length > 0) {
        allFixes.push({ chunk: chunkCount, fixes: chunkFixes });
        log("FIX", `(${reqId}) chunk=${chunkCount}`, chunkFixes);
      }

      writeLine("data: " + JSON.stringify(parsed));
    } catch (e) {
      log("WARN", `(${reqId}) Failed to parse SSE chunk #${chunkCount}`, e.message);
      writeLine(line);
    }
  }

  upstreamRes.on("data", (chunk) => {
    buffer += chunk.toString("utf-8");
    const lines = buffer.split("\n");
    buffer = lines.pop() || "";

    for (const line of lines) {
      if (line.trim().length === 0) {
        writeLine("");
        continue;
      }
      processLine(line);
    }
  });

  upstreamRes.on("end", () => {
    if (buffer.trim().length > 0) {
      processLine(buffer);
    }
    log("STREAM", `(${reqId}) upstream ended. chunks=${chunkCount} tool_call_chunks=${toolCallChunksSeen}`);
    clientRes.end();
  });

  upstreamRes.on("error", (err) => {
    log("ERROR", `(${reqId}) Upstream stream error: ${err.message}`);
    clientRes.end();
  });

  upstreamRes.on("timeout", () => {
    log("ERROR", `(${reqId}) Upstream response socket timeout after ${UPSTREAM_TIMEOUT}ms`);
  });
}

function fixNonStreamingToolCalls(obj, requestToolNames) {
  const fixes = [];
  if (!obj?.choices) return fixes;
  for (const choice of obj.choices) {
    const msg = choice?.message;
    if (!msg) continue;
    if (Array.isArray(msg.tool_calls) && msg.tool_calls.length === 0) {
      delete msg.tool_calls;
      if (choice.finish_reason === "tool_calls") {
        choice.finish_reason = "stop";
        fixes.push({ action: "removed_empty_tool_calls_and_changed_finish_reason" });
      } else {
        fixes.push({ action: "removed_empty_tool_calls" });
      }
    }
    if (Array.isArray(msg.tool_calls)) {
      for (let i = 0; i < msg.tool_calls.length; i++) {
        const tc = msg.tool_calls[i];
        const tcFixes = [];
        if (!tc.id) {
          tc.id = genId();
          tcFixes.push(`generated id=${tc.id}`);
        }
        if (tc.type === undefined) {
          tc.type = "function";
          tcFixes.push("set type=function");
        }
        const idx = tc.index ?? i;
        if (!tc.function?.name) {
          if (requestToolNames && idx < requestToolNames.length) {
            tc.function.name = requestToolNames[idx];
            tcFixes.push(`resolved function.name=${requestToolNames[idx]} from request`);
          } else {
            tc.function.name = "unknown_tool";
            tcFixes.push("set function.name=unknown_tool (fallback)");
          }
        }
        if (tcFixes.length > 0) {
          fixes.push({ tc_index: idx, fixes: tcFixes });
        }
      }
    }
  }
  return fixes;
}

initLog();
server.listen(LISTEN_PORT, "127.0.0.1", () => {
  log("START", `NVIDIA stream fixer proxy listening on http://127.0.0.1:${LISTEN_PORT}`);
  log("START", `Strategy: requests with tools -> non-streaming upstream -> convert to SSE for client`);
  log("START", `Upstream timeout: ${UPSTREAM_TIMEOUT}ms, Log file: ${LOG_FILE}`);
});
