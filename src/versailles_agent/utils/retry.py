import time
import random
from dataclasses import dataclass
from typing import Any, Callable


@dataclass
class RetryConfig:
    max_retries: int = 4
    initial_delay_seconds: float = 1.0
    backoff_multiplier: float = 2.0
    max_delay_seconds: float = 20.0


def _is_retryable_mistral_error(error: Exception) -> bool:
    message = str(error).lower()
    retry_indicators = [
        "429",
        "rate limit",
        "capacity",
        "service tier capacity exceeded",
        "temporarily unavailable",
        "timeout",
    ]
    return any(indicator in message for indicator in retry_indicators)


def _sleep_with_jitter(delay_seconds: float) -> None:
    jitter = random.uniform(0, delay_seconds * 0.25)
    time.sleep(delay_seconds + jitter)


def invoke_with_retry(
    llm: Any,
    prompt: str,
    *,
    retry_config: RetryConfig | None = None,
    on_error: Callable[[Exception, int], None] | None = None,
) -> Any:
    cfg = retry_config or RetryConfig()

    attempt_index = 0
    delay = cfg.initial_delay_seconds

    while True:
        try:
            return llm.invoke(prompt)
        except Exception as error:  # noqa: BLE001 - we want to inspect provider exceptions
            attempt_index += 1
            if on_error:
                try:
                    on_error(error, attempt_index)
                except Exception:
                    pass

            if attempt_index > cfg.max_retries or not _is_retryable_mistral_error(error):
                raise

            _sleep_with_jitter(min(delay, cfg.max_delay_seconds))
            delay = min(delay * cfg.backoff_multiplier, cfg.max_delay_seconds)


