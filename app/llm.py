"""Groq model setup with fallback across models and rate-limit-aware retries."""
import logging
import time

import groq
import httpx
from langchain.agents.middleware import AgentMiddleware
from langchain_groq import ChatGroq
from pydantic import SecretStr

logger = logging.getLogger("app.llm")

TIMEOUT_SECONDS = 30
SDK_RETRIES = 1
# Errors where another model, or the same model a little later, may succeed.
TRANSIENT = (groq.RateLimitError, groq.APITimeoutError, groq.APIConnectionError,
             groq.InternalServerError)
MINUTE_LIMIT_WAITS = (10, 20)


def is_daily_limit(error: BaseException) -> bool:
    """Daily quotas reset in hours, so waiting and retrying the same model is pointless."""
    if not isinstance(error, groq.RateLimitError):
        return False
    detail = error.body.get("error", error.body) if isinstance(error.body, dict) else error.body
    message = (detail.get("message", "") if isinstance(detail, dict) else str(detail or error)).lower()
    retry_after = error.response.headers.get("retry-after", "") if error.response is not None else ""
    return "per day" in message or (retry_after.isdigit() and int(retry_after) > 60)


def is_minute_limit(error: BaseException) -> bool:
    return isinstance(error, groq.RateLimitError) and not is_daily_limit(error)


def chat_model(name: str, key: SecretStr, http_client: httpx.Client) -> ChatGroq:
    # gpt-oss accepts low/medium/high; Qwen accepts none/default, and "none" skips thinking.
    effort = "low" if name.startswith("openai/gpt-oss") else "none"
    return ChatGroq(model=name, api_key=key, temperature=0, reasoning_effort=effort,
                    request_timeout=TIMEOUT_SECONDS, max_retries=SDK_RETRIES, http_client=http_client)


def run_with_fallback(calls: list, sleep=time.sleep):
    """Try each call in order; if any failed only on a per-minute limit, wait and go round again.

    When every model is out of its daily quota there is nothing to wait for, so fail at once.
    """
    attempt = 0
    while True:
        errors = []
        for position, call in enumerate(calls):
            try:
                return call()
            except TRANSIENT as error:
                logger.warning("model_failed position=%d error=%s daily=%s", position,
                               type(error).__name__, is_daily_limit(error))
                errors.append(error)
        minute_limited = [error for error in errors if is_minute_limit(error)]
        if attempt == len(MINUTE_LIMIT_WAITS) or not minute_limited:
            raise (minute_limited or errors)[-1]
        sleep(MINUTE_LIMIT_WAITS[attempt])
        attempt += 1


class FallbackMiddleware(AgentMiddleware):
    """Agent model calls: primary model first, then each fallback, with minute-limit waits."""

    def __init__(self, fallbacks: list, sleep=time.sleep):
        super().__init__()
        self.fallbacks = fallbacks
        self.sleep = sleep

    def wrap_model_call(self, request, handler):
        calls = [lambda: handler(request)]
        calls += [lambda model=model: handler(request.override(model=model)) for model in self.fallbacks]
        return run_with_fallback(calls, self.sleep)


class ResilientModel:
    """Router and writer calls: invoke() with the same fallback and wait rules as the agents."""

    def __init__(self, runnables: list, sleep=time.sleep):
        self.runnables = runnables
        self.sleep = sleep

    def invoke(self, messages):
        return run_with_fallback(
            [lambda runnable=runnable: runnable.invoke(messages) for runnable in self.runnables],
            self.sleep,
        )
