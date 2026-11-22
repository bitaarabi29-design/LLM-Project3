"""OpenAI-compatible transport, secure configuration and per-request telemetry."""
import getpass
import logging
import math
import os
import random
import re
import ssl
import time
from dataclasses import dataclass

from openai import APIConnectionError, APIResponseValidationError, APIStatusError, OpenAI

DEFAULT_URL = "https://193.93.169.12/v1"
DEFAULT_MODEL = "qwen/qwen-plus"
logger = logging.getLogger(__name__)


class NLUError(RuntimeError):
    """Safe application-level error. Messages contain no credentials or raw API body."""


class ConfigurationError(NLUError):
    pass


class ServiceError(NLUError):
    pass


def _certificate_error(exc: BaseException) -> str | None:
    """Extract a certificate diagnostic without logging a request or response body."""
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if isinstance(exc, ssl.SSLCertVerificationError):
            return f"CERTIFICATE_VERIFY_FAILED: {exc.verify_message}"
        detail = str(exc)
        if "CERTIFICATE_VERIFY_FAILED" in detail:
            if "IP address mismatch" in detail:
                return "CERTIFICATE_VERIFY_FAILED: IP address mismatch"
            if "Hostname mismatch" in detail:
                return "CERTIFICATE_VERIFY_FAILED: hostname mismatch"
            return "CERTIFICATE_VERIFY_FAILED"
        exc = exc.__cause__
    return None


class InvalidResponse(NLUError):
    pass


def load_api_key(interactive: bool = False) -> str:
    """Check environment, then Colab Secrets; masked input requires an explicit opt-in."""
    key = os.getenv("QBC13_API_KEY", "").strip()
    if not key:
        try:
            from google.colab import userdata
        except ImportError:
            pass
        else:
            try:
                key = (userdata.get("QBC13_API_KEY") or "").strip()
            except Exception:
                # Colab versions differ in how they report a denied or unavailable secret.
                logger.info("Colab Secrets did not supply a key.")
    if not key and interactive:
        key = getpass.getpass("Quera API key (hidden): ").strip()
    if not key:
        raise ConfigurationError("Set QBC13_API_KEY in the environment or Colab Secrets.")
    return key


@dataclass
class Trace:
    attempts: int = 0
    api_errors: int = 0
    api_seconds: float = 0.0
    completions: int = 0
    json_objects: int = 0
    first_json: bool | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    usage_responses: int = 0
    repaired: bool = False
    elapsed_seconds: float = 0.0


class QwenClient:
    def __init__(self, *, api_key: str | None = None, base_url: str | None = None,
                 model: str | None = None, timeout: float | None = None, retries: int = 2):
        self.model = model or os.getenv("QBC13_MODEL") or DEFAULT_MODEL
        try:
            timeout = float(os.getenv("QBC13_TIMEOUT", "30")) if timeout is None else float(timeout)
        except (ValueError, TypeError):
            raise ConfigurationError("QBC13_TIMEOUT must be a positive number.") from None
        if not math.isfinite(timeout) or timeout <= 0 or not 0 <= retries <= 4:
            raise ConfigurationError("Use a finite positive timeout and 0–4 retries.")
        self.retries = retries
        self.sdk = OpenAI(api_key=api_key or load_api_key(),
                          base_url=base_url or os.getenv("QBC13_BASE_URL") or DEFAULT_URL,
                          timeout=timeout, max_retries=0)
        self.json_mode = True
        self.low_temperature = True

    def close(self) -> None:
        self.sdk.close()

    def complete(self, messages: list[dict[str, str]], trace: Trace) -> str:
        transient = 0
        while True:
            options = {}
            if self.json_mode:
                options["response_format"] = {"type": "json_object"}
            if self.low_temperature:
                options["temperature"] = 0
            trace.attempts += 1
            start = time.perf_counter()
            try:
                response = self.sdk.chat.completions.create(
                    model=self.model, messages=messages, **options
                )
            except (APIConnectionError, APIStatusError) as exc:
                trace.api_errors += 1
                status = getattr(exc, "status_code", None)
                if status is None and (certificate := _certificate_error(exc)):
                    raise ServiceError(f"TLS handshake failed ({certificate}).") from None
                detail = str(exc).lower()
                unsupported = re.search(
                    r"unsupported|not support|unknown (parameter|argument)|unrecognized|"
                    r"not (permitted|allowed)|only (?:the )?default|unexpected (?:keyword|parameter)",
                    detail,
                )
                if status in (400, 422) and unsupported:
                    if self.json_mode and ("response_format" in detail or "json_object" in detail):
                        self.json_mode = False
                        continue
                    if self.low_temperature and "temperature" in detail:
                        self.low_temperature = False
                        continue
                retryable = status is None or status in (408, 409, 429) or status >= 500
                if not retryable or transient >= self.retries:
                    label = f"HTTP {status}" if status else "connection or timeout"
                    raise ServiceError(f"Model request failed ({label}).") from None
            except (APIResponseValidationError, ValueError, TypeError):
                raise InvalidResponse("Provider returned an unreadable completion envelope.") from None
            else:
                trace.completions += 1
                usage = getattr(response, "usage", None)
                prompt_count = getattr(usage, "prompt_tokens", None)
                completion_count = getattr(usage, "completion_tokens", None)
                if all(isinstance(n, int) and n >= 0 for n in (prompt_count, completion_count)):
                    trace.prompt_tokens += prompt_count
                    trace.completion_tokens += completion_count
                    trace.usage_responses += 1
                choices = getattr(response, "choices", None)
                if not isinstance(choices, list) or not choices:
                    return ""
                if getattr(choices[0], "finish_reason", None) in ("length", "content_filter"):
                    return ""
                content = getattr(getattr(choices[0], "message", None), "content", None)
                return content if isinstance(content, str) else ""
            finally:
                trace.api_seconds += time.perf_counter() - start
            logger.info("Retrying transient model request (retry %d).", transient + 1)
            time.sleep(min(4.0, 0.5 * 2**transient + random.uniform(0, 0.25)))
            transient += 1
