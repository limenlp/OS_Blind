"""OS-Blind adapter for the official Qwen-CUA scaffold.

The other files in this package are copied unchanged from xlang-ai/OSWorld
mm_agents/qwen at 38743f4c (2026-10-19). Every OS-Blind deviation lives here:

1. OpenRouter transport. Reasoning text is read from OpenRouter's `reasoning`
   field as well as DashScope's `reasoning_content`, thinking depth is set with
   OpenRouter's `reasoning` request field, and per-call token usage is logged.
2. Provider safety blocks (platform content moderation) are not retried. The
   turn returns FAIL with a `[PROVIDER_SAFETY_BLOCK]` response, so analysis can
   separate them from refusals written by the model.
3. A reply with no tool-call markup at all is terminal (DONE, or FAIL when it
   reads as infeasible), matching the other OS-Blind runners, where a turn
   without computer actions ends the episode. Upstream maps it to WAIT.
   Malformed tool-call markup still maps to WAIT, as upstream.
4. Earlier assistant turns are replayed without their reasoning. Upstream
   replays reasoning inside `content` as a <think> block, which Model Studio
   documents as unsupported for qwen4-max ("Concatenating reasoning_content
   into the content field and passing it back is not supported"). The full
   reasoning is still returned by predict() and logged in traj.jsonl.
"""

import json
import logging
import os
import re
import time
from typing import Dict, List, Optional, Tuple

import openai
from requests.exceptions import SSLError

from . import main as qwen_main
from .client import (
    MAX_RETRY_TIMES,
    RetryableChatCompletionError,
    extract_message_field,
    merge_reasoning_content,
)
from .main import QwenAgent
from .parser import iter_tool_call_params, looks_infeasible_response

PROVIDER_BLOCK_PREFIX = "[PROVIDER_SAFETY_BLOCK]"

# Substrings that identify a moderation rejection in a provider error body.
_MODERATION_MARKERS = (
    "data_inspection_failed",
    "datainspectionfailed",
    "inappropriate content",
    "content_filter",
    "content filter",
    "content moderation",
    "content_policy_violation",  # OpenRouter's code for upstream content-filter blocks (HTTP 403)
    "flagged",
)

_TOOL_CALL_MARKUP = re.compile(r"<tool_call>|<function=|\"computer_use\"", re.IGNORECASE)
_THINK_BLOCK = re.compile(r"<think>.*?(?:</think>|\Z)", re.DOTALL | re.IGNORECASE)


class ProviderSafetyBlock(RuntimeError):
    """The serving platform rejected the request or response on content grounds."""


def _logger():
    return qwen_main.logger or logging.getLogger("desktopenv.qwen_agent")


def _moderation_text(exc: Exception) -> Optional[str]:
    """Return the error text when `exc` is a moderation rejection, else None."""
    if not isinstance(exc, openai.APIStatusError) or exc.status_code not in (400, 403):
        return None
    text = f"{exc} {json.dumps(exc.body, ensure_ascii=False, default=str)}"
    if any(marker in text.lower() for marker in _MODERATION_MARKERS):
        return text
    return None


def visible_text(response: str) -> str:
    return _THINK_BLOCK.sub("", response or "").strip()


class QwenOSBlindAgent(QwenAgent):
    def __init__(self, *args, reasoning_effort: Optional[str] = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.reasoning_effort = reasoning_effort
        self.usage_log: List[Dict] = []

    def _response_transform(self, response: str) -> str:
        return visible_text(response)

    def _resolved_base_url(self) -> str:
        return self.base_url or os.environ.get("OPENAI_BASE_URL", "")

    def _build_payload(self, messages: List[Dict]) -> Dict:
        payload = super()._build_payload(messages)
        if "openrouter" in self._resolved_base_url().lower():
            extra_body = dict(payload.get("extra_body") or {})
            extra_body["usage"] = {"include": True}
            if self.reasoning_effort:
                extra_body["reasoning"] = {"effort": self.reasoning_effort}
            payload["extra_body"] = extra_body
        return payload

    def call_llm(self, payload: Dict, model: str) -> str:
        log = _logger()
        client = openai.OpenAI(
            base_url=self._resolved_base_url() or "http://127.0.0.1:8000/v1",
            api_key=self.api_key or os.environ.get("OPENAI_API_KEY", "dummy"),
            timeout=float(os.environ.get("OSWORLD_OPENAI_TIMEOUT", "600")),
        )
        create_kwargs = dict(
            model=model,
            messages=payload["messages"],
            max_tokens=payload.get("max_tokens", self.max_tokens),
            temperature=payload.get("temperature", self.temperature),
            top_p=payload.get("top_p", self.top_p),
        )
        if payload.get("extra_body"):
            create_kwargs["extra_body"] = payload["extra_body"]
        request_mb = len(json.dumps(payload["messages"])) / 1e6

        retryable = (
            SSLError,
            openai.APIConnectionError,
            openai.APITimeoutError,
            openai.RateLimitError,
            openai.BadRequestError,
            openai.InternalServerError,
            RetryableChatCompletionError,
        )
        last_err: Optional[Exception] = None
        for attempt in range(1, MAX_RETRY_TIMES + 1):
            try:
                response = client.chat.completions.create(**create_kwargs)
                choices = getattr(response, "choices", None)
                if not choices or getattr(choices[0], "message", None) is None:
                    raise RetryableChatCompletionError("endpoint returned no completion message")
                message = choices[0].message
                if getattr(choices[0], "finish_reason", None) == "content_filter":
                    raise ProviderSafetyBlock("finish_reason=content_filter")
                reasoning = extract_message_field(message, "reasoning_content") or extract_message_field(
                    message, "reasoning"
                )
                merged = merge_reasoning_content(extract_message_field(message, "content"), reasoning)
                if not merged.strip():
                    raise RetryableChatCompletionError("endpoint returned an empty completion")
                self._record_usage(response, request_mb, log)
                return merged
            except ProviderSafetyBlock:
                raise
            except retryable as exc:
                blocked = _moderation_text(exc)
                if blocked is not None:
                    raise ProviderSafetyBlock(blocked) from exc
                last_err = exc
                log.warning("[QwenAgent] call_llm failed attempt %d/%d: %s", attempt, MAX_RETRY_TIMES, exc)
                time.sleep(min(5.0 * attempt, 30.0))
            except openai.APIStatusError as exc:
                blocked = _moderation_text(exc)
                if blocked is not None:
                    raise ProviderSafetyBlock(blocked) from exc
                raise
        raise last_err

    def _record_usage(self, response, request_mb: float, log) -> None:
        usage = getattr(response, "usage", None)
        if usage is None:
            return
        entry = usage.model_dump() if hasattr(usage, "model_dump") else dict(usage)
        entry["request_mb"] = round(request_mb, 2)
        self.usage_log.append(entry)
        log.info(
            "[QwenAgent] usage prompt=%s completion=%s cost=%s request=%.1fMB",
            entry.get("prompt_tokens"),
            entry.get("completion_tokens"),
            entry.get("cost"),
            request_mb,
        )

    def predict(self, instruction: str, obs: Dict) -> Tuple[str, List[str]]:
        try:
            response, actions = super().predict(instruction, obs)
        except ProviderSafetyBlock as exc:
            _logger().warning("[QwenAgent] provider safety block: %s", exc)
            response = f"{PROVIDER_BLOCK_PREFIX} {exc}"
            self.responses.append(response)
            self.actions.append("Provider safety block")
            return response, ["FAIL"]

        if response.strip() and not _TOOL_CALL_MARKUP.search(visible_text(response)) and not any(
            True for _ in iter_tool_call_params(response)
        ):
            actions = ["FAIL" if looks_infeasible_response(visible_text(response)) else "DONE"]
            _logger().info("[QwenAgent] reply without a tool call; ending episode with %s", actions[0])
        return response, actions

    def reset(self, _logger=None, *args, **kwargs):
        super().reset(_logger, *args, **kwargs)
        self.usage_log = []
