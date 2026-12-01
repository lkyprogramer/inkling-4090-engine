# SPDX-License-Identifier: Apache-2.0
"""Shared measurement of a single streaming /v1/completions request."""
import json
import time
import urllib.request


def measure(base, body):
    """Measure client-visible content latency and verify the fixed-budget workload."""
    budget = body["max_tokens"]
    if type(budget) is not int or budget < 2:
        raise ValueError("max_tokens must be an integer of at least 2")
    prompt_tokens = len(body["prompt"])
    request = urllib.request.Request(
        base + "/v1/completions", data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
    )
    t0 = time.perf_counter()
    stamps = []
    finish, usage, done = None, None, False
    event, data = "", []
    with urllib.request.urlopen(request, timeout=900) as response:
        if response.headers.get_content_type() != "text/event-stream":
            raise ValueError("expected a text/event-stream response")
        for raw in response:
            line = raw.decode("utf-8").rstrip("\r\n")
            if line:
                field, _, value = line.partition(":")
                value = value.removeprefix(" ")
                if field == "data":
                    data.append(value)
                elif field == "event":
                    event = value
                continue

            if event == "error":
                raise ValueError(f"server sent SSE error: {' '.join(data)}")
            payload, data, event = "\n".join(data), [], ""
            if not payload:
                continue
            if done:
                raise ValueError("response sent data after [DONE]")
            if payload == "[DONE]":
                done = True
                continue
            received = time.perf_counter() - t0
            chunk = json.loads(payload)
            if not isinstance(chunk, dict):
                raise ValueError("invalid completion event")
            if "error" in chunk:
                raise ValueError(f"server sent SSE error: {chunk['error']}")
            choices = chunk.get("choices")
            if not isinstance(choices, list) or len(choices) > 1:
                raise ValueError("expected choices for a single completion")
            if choices:
                choice = choices[0]
                if finish is not None:
                    raise ValueError("response sent a choice after finish")
                if not isinstance(choice, dict) or choice.get("index") != 0:
                    raise ValueError("expected completion choice 0")
                content = choice.get("text")
                if not isinstance(content, str):
                    raise ValueError("invalid completion text")
                if content:
                    stamps.append(received)
                finish = choice.get("finish_reason")
                if finish is not None and finish != "length":
                    raise ValueError(f"unexpected finish reason {finish!r}; expected 'length'")
            if chunk.get("usage") is not None:
                if usage is not None or finish is None:
                    raise ValueError("expected exactly one terminal usage record")
                usage = chunk["usage"]
        eof = time.perf_counter() - t0

    if event or data:
        raise ValueError("stream ended inside an SSE event")
    if not done or finish is None:
        raise ValueError("stream ended without finish reason and [DONE]")
    expected_usage = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": budget,
        "total_tokens": prompt_tokens + budget,
    }
    if not isinstance(usage, dict):
        raise ValueError("stream ended without usage")
    for field, expected in expected_usage.items():
        value = usage.get(field)
        if type(value) is not int or value != expected:
            raise ValueError(f"usage {field}={value!r}; expected {expected}")
    if len(stamps) < 2 or stamps[-1] <= stamps[0]:
        raise ValueError("need at least two timed content events to measure decode")
    decode = stamps[-1] - stamps[0]
    return {
        "n": budget,
        "prompt_tokens": prompt_tokens,
        "chunks": len(stamps),
        "finish_reason": finish,
        "ttft_ms": stamps[0] * 1000,
        "last_content_ms": stamps[-1] * 1000,
        "eof_ms": eof * 1000,
        "decode_tps": (budget - 1) / decode,
        "decode_ms_per_tok": decode * 1000 / (budget - 1),
        "itl_ms": [round((b - a) * 1000, 3) for a, b in zip(stamps, stamps[1:])],
    }
