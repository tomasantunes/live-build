"""Requests to the non-OpenAI models that can be chosen in Settings.

Both functions stream the answer, because writing a whole app can take minutes,
and return (text, details) where details has the id, status, model and usage.
"""

import json
import socket
import time
import urllib.error
import urllib.request

from autocoder_framework.model_settings import CHAT_COMPLETION_URLS, PROVIDER_LABELS
from autocoder_framework.screenshots import anthropic_image_blocks, chat_image_parts

# Longest silence allowed inside a stream. Providers send keep-alives or
# reasoning chunks while the model is thinking.
STREAM_IDLE_TIMEOUT_SECONDS = 120
ANTHROPIC_MAX_OUTPUT_TOKENS = 128000


class ModelRequestError(Exception):
    pass


def chat_completion_payload(config, prompt, screenshots, max_output_tokens, effort=""):
    content = prompt
    if screenshots:
        content = [{"type": "text", "text": prompt}, *chat_image_parts(screenshots)]
    payload = {
        "model": config["api_model"],
        "messages": [{"role": "user", "content": content}],
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if max_output_tokens:
        payload["max_tokens"] = max_output_tokens
    if effort:
        payload["reasoning_effort"] = effort
    return payload


def anthropic_payload(config, prompt, screenshots, max_output_tokens, effort=""):
    payload = {
        "model": config["api_model"],
        "max_tokens": max_output_tokens or ANTHROPIC_MAX_OUTPUT_TOKENS,
        "messages": [
            {
                "role": "user",
                "content": [*anthropic_image_blocks(screenshots), {"type": "text", "text": prompt}],
            }
        ],
    }
    if effort:
        payload["output_config"] = {"effort": effort}
    return payload


def run_chat_completion(config, payload, timeout_seconds):
    """Call an OpenAI-compatible chat completions API (DeepSeek, abliteration.ai)."""
    label = PROVIDER_LABELS[config["provider"]]
    request = urllib.request.Request(
        CHAT_COMPLETION_URLS[config["provider"]],
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {config['api_key']}",
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        },
        method="POST",
    )
    deadline = time.monotonic() + timeout_seconds
    idle_timeout = min(STREAM_IDLE_TIMEOUT_SECONDS, timeout_seconds)
    text = []
    details = {"id": None, "status": None, "model": config["api_model"], "usage": None}

    try:
        with urllib.request.urlopen(request, timeout=idle_timeout) as response:
            for raw_line in response:
                _check_deadline(deadline, label)
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[len("data:"):].strip()
                if data == "[DONE]":
                    break
                chunk = json.loads(data)
                if chunk.get("error"):
                    raise ModelRequestError(f"{label} API error:\n{_error_message(chunk)}")
                for key in ("id", "model", "usage"):
                    details[key] = chunk.get(key) or details[key]
                for choice in chunk.get("choices") or []:
                    text.append((choice.get("delta") or {}).get("content") or "")
                    details["status"] = choice.get("finish_reason") or details["status"]
    except urllib.error.HTTPError as exc:
        raw_error = exc.read().decode("utf-8", errors="replace")
        try:
            message = _error_message(json.loads(raw_error))
        except json.JSONDecodeError:
            message = raw_error[:600]
        raise ModelRequestError(f"{label} API error {exc.code}:\n{message}") from exc
    except (TimeoutError, socket.timeout) as exc:
        raise ModelRequestError(f"The connection to {label} timed out. Try again.") from exc
    except json.JSONDecodeError as exc:
        raise ModelRequestError(f"{label} sent a response that could not be read. Try again.") from exc
    except OSError as exc:
        raise ModelRequestError(f"Could not reach {label}: {getattr(exc, 'reason', None) or exc}") from exc

    if details["status"] == "length":
        raise ModelRequestError(_too_long(config))
    if details["status"] != "stop":
        reason = details["status"] or "the connection closed early"
        raise ModelRequestError(f"{label} stopped before finishing the answer ({reason}). Try again.")
    return "".join(text), details


def run_anthropic(config, payload, timeout_seconds):
    try:
        import anthropic
    except ImportError as exc:
        raise ModelRequestError(
            "The anthropic package is not installed. Run: pip install -r requirements.txt"
        ) from exc

    label = PROVIDER_LABELS[config["provider"]]
    deadline = time.monotonic() + timeout_seconds
    idle_timeout = min(STREAM_IDLE_TIMEOUT_SECONDS, timeout_seconds)
    try:
        with anthropic.Anthropic(api_key=config["api_key"], timeout=idle_timeout) as client:
            with client.messages.stream(**payload) as stream:
                for _ in stream:
                    _check_deadline(deadline, label)
                message = stream.get_final_message()
    except anthropic.AuthenticationError as exc:
        raise ModelRequestError(f"{label} rejected the API key for {config['name']}. Check it in Settings.") from exc
    except anthropic.APITimeoutError as exc:
        raise ModelRequestError(f"The connection to {label} timed out. Try again.") from exc
    except anthropic.APIStatusError as exc:
        raise ModelRequestError(f"{label} API error {exc.status_code}:\n{exc.message}") from exc
    except anthropic.APIConnectionError as exc:
        raise ModelRequestError(f"Could not reach {label}: {exc}") from exc

    if message.stop_reason == "refusal":
        explanation = getattr(message.stop_details, "explanation", None) or "No reason was given."
        raise ModelRequestError(f"{config['name']} declined this request. {explanation}")
    if message.stop_reason == "max_tokens":
        raise ModelRequestError(_too_long(config))
    if message.stop_reason != "end_turn":
        raise ModelRequestError(f"{label} stopped before finishing the answer ({message.stop_reason}). Try again.")

    text = "".join(block.text for block in message.content if block.type == "text")
    return text, {
        "id": message.id,
        "status": message.stop_reason,
        "model": message.model,
        "usage": message.usage.to_dict(),
    }


def _check_deadline(deadline, label):
    if time.monotonic() >= deadline:
        raise ModelRequestError(
            f"{label} is taking too long to answer. Try again or increase OPENAI_BACKGROUND_TIMEOUT_SECONDS."
        )


def _too_long(config):
    return (
        f"The answer from {config['name']} reached its length limit before it was complete. "
        "Ask for a smaller change, or raise OPENAI_MAX_OUTPUT_TOKENS if it is set."
    )


def _error_message(data):
    error = data.get("error", data) if isinstance(data, dict) else data
    if isinstance(error, dict):
        return error.get("message") or json.dumps(error)
    return str(error)[:600]
