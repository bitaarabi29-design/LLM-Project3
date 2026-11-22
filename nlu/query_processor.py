"""Public text-to-dictionary entry point; clients can be injected for offline tests."""
import json
import re
import time
from functools import lru_cache
from typing import Protocol

from pydantic import ValidationError

from .llm_client import InvalidResponse, QwenClient, Trace
from .normalizer import normalize
from .prices import resolve_price
from .prompt_templates import messages
from .query_schema import Extraction, StructuredQuery


class CompletionClient(Protocol):
    def complete(self, messages: list[dict[str, str]], trace: Trace) -> str: ...


def _unique_object(pairs: list) -> dict:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate object key.")
    return obj


def _invalid_constant(_: str):
    raise ValueError("Non-JSON constant.")


def _object(raw: str, trace: Trace) -> dict:
    raw = raw.strip()
    fence = re.fullmatch(r"\x60{3}(?:json)?\s*(.*?)\s*\x60{3}", raw, re.I | re.S)
    is_raw_object = False
    try:
        obj = json.loads(fence[1] if fence else raw, object_pairs_hook=_unique_object,
                         parse_constant=_invalid_constant)
        if not isinstance(obj, dict):
            raise ValueError("Expected one object.")
        is_raw_object = fence is None
        return obj
    finally:
        trace.json_objects += int(is_raw_object)
        if trace.first_json is None:
            trace.first_json = is_raw_object


def _assemble(original: str, normalized: str, extraction: Extraction) -> StructuredQuery:
    data = extraction.model_dump(exclude={"price"})
    for group in (extraction.hard_constraints, extraction.soft_preferences,
                  extraction.satisfaction_preferences, extraction.intended_use):
        if any(item.evidence not in original for item in group):
            raise ValueError("Evidence must be copied from the original query.")
    if any(b not in original for b in extraction.brand_include + extraction.brand_exclude):
        raise ValueError("Brand mentions must occur in the original.")
    if set(extraction.brand_include) & set(extraction.brand_exclude):
        raise ValueError("Contradictory global brand filters.")
    if any(item.basis == "inferred" for item in extraction.hard_constraints):
        raise ValueError("Inferences cannot become mandatory filters.")
    if extraction.price and extraction.price.expression not in original:
        raise ValueError("Price must be copied from the original query.")
    if extraction.price:
        # Exact substring matching alone accepts «۲ میلیون» inside «۱۲ میلیون ریال».
        quote = re.escape(normalize(extraction.price.expression))
        complete = rf"(?<![0-9.,]){quote}(?![0-9]|[.,][0-9]|\s*(?:ریال|تومن|تومان|میلیون|میلیارد|هزار|دلار|یورو))"
        if not re.search(complete, normalized):
            raise ValueError("Price quote cuts off part of the amount or currency.")
    bounds, issue = resolve_price(extraction.price)
    if issue and issue not in data["ambiguities"]:
        data["ambiguities"].append(issue)
    if data["ambiguities"] or extraction.intent == "unclear":
        data["needs_clarification"] = True
    return StructuredQuery(original_query=original, normalized_query=normalized, **data, **bounds)


class QueryProcessor:
    def __init__(self, client: CompletionClient):
        self.client = client

    def parse(self, text: str, *, trace: Trace | None = None) -> dict:
        normalized = normalize(text)
        if not normalized:
            raise ValueError("Query must contain visible text.")
        trace = trace if trace is not None else Trace()
        conversation = messages(text, normalized)
        start = time.perf_counter()
        try:
            for attempt in range(2):
                raw = self.client.complete(conversation, trace)
                try:
                    obj = _object(raw, trace)
                    extraction = Extraction.model_validate(obj)
                    return _assemble(text, normalized, extraction).model_dump(mode="json")
                except (ValueError, RecursionError) as exc:
                    if attempt:
                        raise InvalidResponse("Two completions failed JSON, schema or evidence validation.") from None
                    # Return field names/error types only, never raw model text or input data.
                    reason = "Invalid JSON, duplicate keys, or ungrounded evidence."
                    if isinstance(exc, ValidationError):
                        reason = ", ".join(
                            f"{'.'.join(map(str, e['loc']))} ({e['type']})"
                            for e in exc.errors(include_input=False)[:8]
                        )
                    trace.repaired = True
                    conversation = [*conversation, {"role": "user", "content":
                        "Regenerate the complete object using the original query. "
                        "Copy evidence exactly. Validation feedback: " + reason}]
        finally:
            trace.elapsed_seconds = time.perf_counter() - start


@lru_cache(maxsize=1)
def _default_processor() -> QueryProcessor:
    return QueryProcessor(QwenClient())


def parse_query(text: str) -> dict:
    """Parse one Persian request into a validated, JSON-serializable dictionary."""
    if not normalize(text):
        raise ValueError("Query must contain visible text.")
    return _default_processor().parse(text)
