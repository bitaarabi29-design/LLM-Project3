"""Privacy-preserving Langfuse instrumentation for the synchronous shopping graph."""
from __future__ import annotations

import base64
import json
import math
import os
import re
import sys
import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from decimal import Decimal
from functools import wraps
from threading import Lock
from urllib.parse import urlsplit

from langfuse import Langfuse, LangfuseOtelSpanAttributes as LF
from opentelemetry import trace
from opentelemetry.context import Context
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SpanExporter, SpanExportResult
from opentelemetry.sdk.trace.sampling import ALWAYS_ON

from graph_app import EXTRACT_PROMPT, ROUTER_PROMPT, ROUTES, build_graph

ROOT = "digikala.request"
MODELS = {"openai/gpt-4.1-mini", "openai/gpt-4.1", "gpt-4.1-mini", "gpt-4.1"}
MODEL_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}\Z")
NODES = {"router", "discover", "qa", "resolve", "compare", "manager", "fallback",
         "failed", "out_of_scope"}
EVENTS = {"failed", "out_of_scope", "router:empty", "router:default:discover",
          "router:rules:compare", "router:rules:manager", "discover:ok", "discover:empty",
          "discover:clarify", "qa:no_product", "qa:llm_error", "qa:ok", "resolve:need_two",
          "compare:ok", "compare:rejected", "manager:ok", "fallback:discover:ok",
          "fallback:discover:empty", "fallback:manager:ok"}
EVENTS.update("router:llm:" + route for route in ROUTES)
EVENTS.update(node + ":error" for node in NODES)
SAFE_ERRORS = {"TimeoutError", "RuntimeError", "ValueError", "TypeError", "KeyError",
               "ConnectionError", "APIConnectionError", "APITimeoutError", "RateLimitError",
               "APIStatusError", "AuthenticationError", "BadRequestError", "InternalServerError"}
_CURRENT = ContextVar("shopping_observation", default=None)
_PATCH_LOCK = Lock()


def _known_error(name):
    return name if name in SAFE_ERRORS else "exception"


def _event(delta):
    events = delta.get("trace", [])
    last = events[-1] if isinstance(events, list) and events else None
    if isinstance(last, str):
        if last in EVENTS:
            return last
        if re.fullmatch(r"resolve:[0-9]+", last):
            return "resolve:ids"
    return "other"


def _meta(span, **values):
    for key, value in values.items():
        if value is not None:
            span.set_attribute(f"{LF.OBSERVATION_METADATA}.{key}", value)


def _error(span, reason):
    span.set_attribute(LF.OBSERVATION_LEVEL, "ERROR")
    span.set_attribute(LF.OBSERVATION_STATUS_MESSAGE, reason)
    span.set_status(trace.Status(trace.StatusCode.ERROR, reason))


def _get(obj, name):
    return obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)


def _count(obj, *names):
    for name in names:
        value = _get(obj, name)
        if type(value) is int and value >= 0:
            return value
    return None


def _usage(raw):
    inputs = _count(raw, "prompt_tokens", "input_tokens")
    outputs = _count(raw, "completion_tokens", "output_tokens")
    details = _get(raw, "prompt_tokens_details") or _get(raw, "input_tokens_details")
    cached = _count(details, "cached_tokens")
    values = {"input": inputs, "output": outputs, "total": _count(raw, "total_tokens")}
    return {k: v for k, v in values.items() if v is not None}, cached


def _usage_snapshot(trace_arg):
    try:
        raw = _get(trace_arg, "usage")
        counts, cached = _usage(raw)
        return id(raw), counts, cached
    except Exception:
        return None


def _rates(config):
    if not isinstance(config, dict):
        raise ValueError("MONITOR_PRICES_JSON must be an object")
    prices = {}
    for model, rate in config.items():
        if not isinstance(rate, dict) or not {"input", "output"} <= set(rate) <= {
                "input", "output", "cached_input"}:
            raise ValueError("Each tariff needs input, output and optional cached_input")
        row = {}
        for key, value in rate.items():
            if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
                raise ValueError("Tariffs must be finite nonnegative JSON numbers")
            number = Decimal(str(value))
            if not number.is_finite() or number < 0 or not math.isfinite(float(number)):
                raise ValueError("Tariffs must be finite nonnegative JSON numbers")
            row[key] = number
        prices[model] = row
    return prices


def _estimate(rate, usage, cached):
    if not rate or "input" not in usage or "output" not in usage:
        return None
    inputs = usage["input"]
    amount = inputs * rate["input"]
    if "cached_input" in rate:
        if cached is None or cached > inputs:
            return None
        amount += cached * (rate["cached_input"] - rate["input"])
    result = {"input": amount / 1_000_000,
              "output": usage["output"] * rate["output"] / 1_000_000}
    result["total"] = sum(result.values())
    return result


class Delivery(SpanExporter):
    """Count exporter outcomes. A flush alone does not prove HTTP acceptance."""
    def __init__(self, exporter):
        self.exporter = exporter
        self.lock = Lock()
        self.accepted = self.failed = 0

    def export(self, spans):
        try:
            result = self.exporter.export(spans)
        except Exception:
            result = SpanExportResult.FAILURE
        with self.lock:
            if result == SpanExportResult.SUCCESS:
                self.accepted += len(spans)
            else:
                self.failed += len(spans)
        return result

    def stats(self):
        with self.lock:
            return {"exported_spans": self.accepted, "failed_export_spans": self.failed}

    def shutdown(self):
        self.exporter.shutdown()


@dataclass
class Request:
    monitor: Monitor
    nodes: list = field(default_factory=list)
    calls: list = field(default_factory=list)
    http_codes: list = field(default_factory=list)
    lock: Lock = field(default_factory=Lock)

    def summary(self):
        calls = self.calls
        costs = [c["estimated_usd"] for c in calls if c.get("estimated_usd") is not None]
        result = {"http_attempts": len(self.http_codes),
                  "http_failures": sum(code is None or code >= 400 for code in self.http_codes),
                  "llm_calls": len(calls), "llm_failures": sum(c["failed"] for c in calls),
                  "priced_calls": len(costs), "unpriced_calls": len(calls) - len(costs),
                  "estimated_usd": float(sum(costs)) if len(costs) == len(calls) else None,
                  "known_subtotal_usd": float(sum(costs)) if costs else None}
        for key in ("input", "output"):
            values = [c["usage"][key] for c in calls if key in c["usage"]]
            result[key + "_tokens"] = sum(values) if len(values) == len(calls) else None
            result[key + "_known_calls"] = len(values)
        return result


@dataclass
class Frame:
    request: Request
    span: trace.Span
    # Scoped counter of nested instrumented SDK calls within one custom invocation.
    custom: list | None = None
    node: str | None = None
    http_results: list | None = None
    operation: str | None = None
    route: str | None = None


@contextmanager
def _observe(frame, name, kind="span", *, node=None, custom=None, http_results=None):
    req = frame.request
    parent = trace.set_span_in_context(frame.span, Context())
    span = req.monitor.tracer.start_span(name, context=parent)
    span.set_attributes({LF.OBSERVATION_TYPE: kind, LF.ENVIRONMENT: req.monitor.environment})
    inner = Frame(req, span, custom, node or frame.node, http_results, frame.operation, frame.route)
    if inner.node:
        _meta(span, node=inner.node, route=inner.route, operation=inner.operation)
    token = _CURRENT.set(inner)
    try:
        yield inner
    except BaseException as exc:
        _error(span, _known_error(type(exc).__name__))
        raise
    finally:
        _CURRENT.reset(token)
        span.end()


def _measure_call(frame, result, requested, trace_arg, info, failed, previous_usage):
    monitor = frame.request.monitor
    # Accept only configured model identifiers. Never serialize a model response or Trace.
    raw_http = [r for r in (frame.http_results or []) if r is not None]
    single = raw_http[0] if len(raw_http) == 1 else {}
    reported = _get(result, "model") or single.get("model")
    reported = reported if isinstance(reported, str) else None
    allowed_requested = requested if isinstance(requested, str) and requested in monitor.models else None
    model = reported if reported in monitor.models else allowed_requested
    raw = _get(result, "usage")
    source = "response" if raw is not None else "unavailable"
    if raw is None and single.get("usage") is not None:
        raw = single["usage"]
        source = "http_response"
    if raw is None and trace_arg is not None and _usage_snapshot(trace_arg) != previous_usage:
        # A client may expose a freshly populated provider usage object on its per-call Trace.
        raw = _get(trace_arg, "usage")
        source = "custom_trace" if raw is not None else "unavailable"
    usage, cached = _usage(raw)
    # If a new provider snapshot is unapproved, price only the approved requested alias,
    # explicitly marking the basis. No implicit prefix/fuzzy matching of provider tariffs.
    rate_model = model if model in monitor.prices else allowed_requested
    costs = _estimate(monitor.prices.get(rate_model), usage, cached)
    span = frame.span
    if model:
        span.set_attribute(LF.OBSERVATION_MODEL, model)
    if usage:
        span.set_attribute(LF.OBSERVATION_USAGE_DETAILS, json.dumps(usage))
    if costs is not None:
        span.set_attribute(LF.OBSERVATION_COST_DETAILS, json.dumps({k: float(v) for k, v in costs.items()}))
    _meta(span, requested_model=allowed_requested, model_basis=(
        "response" if reported is not None and reported == model else "requested" if model else "unknown"),
        tariff_model=rate_model if costs is not None else None, cached_input_tokens=cached,
        usage_source=source if usage else "unavailable", cost_source="configured_tariff" if costs else "unavailable",
        **info)
    return {"node": frame.node, "operation": frame.operation, "source": info["source"], "model": model, "failed": failed,
            "usage": usage, "estimated_usd": costs["total"] if costs is not None else None}


def _finish_generation(frame, instance, args, kwargs, result, info, failed, custom=False, previous_usage=None):
    record = {"source": info["source"], "node": frame.node, "model": None,
              "failed": failed, "usage": {}, "estimated_usd": None}
    try:
        requested = getattr(instance, "model", None) if custom else kwargs.get("model")
        arg = kwargs.get("trace", args[1] if len(args) > 1 else None) if custom else None
        record = _measure_call(frame, result, requested, arg, info, failed, previous_usage)
    except Exception:
        # Metric extraction must neither mask an application failure nor replay a call.
        _meta(frame.span, telemetry_detail="unreadable_provider_metrics", **info)
    with frame.request.lock:
        frame.request.calls.append(record)


def _operation(messages):
    # Compare fixed prompts in memory, exporting only their predefined purpose.
    if not isinstance(messages, (tuple, list)) or not messages or not isinstance(messages[0], dict):
        return None
    system = messages[0].get("content")
    if not isinstance(system, str):
        return None
    qa = sys.modules.get("qa_engine")
    for name, prompt in (("route_selection", ROUTER_PROMPT), ("product_extraction", EXTRACT_PROMPT),
                         ("review_answer", getattr(qa, "ANSWER_PROMPT", None)),
                         ("review_verification", getattr(qa, "VERIFY_PROMPT", None))):
        if prompt and system.strip() == prompt.strip():
            return name
    return None


def _install(cls, method, label, *, custom=False):
    with _PATCH_LOCK:
        original = getattr(cls, method)
        if getattr(original, "_shopping_monitor", False):
            return

        @wraps(original)
        def wrapped(instance, *args, **kwargs):
            outer = _CURRENT.get()
            if outer is None:
                return original(instance, *args, **kwargs)
            if not custom and outer.custom is not None:
                outer.custom.append(label)
            children = [] if custom else None
            name = "llm." + label
            with _observe(outer, name, "generation", custom=children, http_results=[]) as frame:
                arg = kwargs.get("trace", args[1] if len(args) > 1 else None) if custom else None
                previous_usage = _usage_snapshot(arg) if arg is not None else None
                messages = kwargs.get("messages", args[0] if custom and args else None)
                frame.operation = _operation(messages) or frame.operation
                _meta(frame.span, operation=frame.operation)
                result = None
                failed = True
                try:
                    result = original(instance, *args, **kwargs)
                    failed = custom and (result is None or isinstance(result, str) and not result.strip())
                    if failed:
                        _error(frame.span, "empty_completion")
                    elif label == "openai.responses" and _get(result, "status") in ("failed", "cancelled"):
                        failed = True
                        _error(frame.span, "provider_failed")
                    return result
                finally:
                    if children:
                        # Only the actual child SDK calls carry usage and count as generations.
                        frame.span.set_attribute(LF.OBSERVATION_TYPE, "span")
                        _meta(frame.span, source=label, nested_sdk_calls=len(children))
                    else:
                        info = {"source": label, "stream_open_only": kwargs.get("stream") is True}
                        _finish_generation(frame, instance, args, kwargs, result, info, failed, custom, previous_usage)


        wrapped._shopping_monitor = True
        setattr(cls, method, wrapped)


def _install_http(cls):
    # Only observe POSTs to explicitly approved inference hosts and endpoint paths.
    with _PATCH_LOCK:
        original = cls.send
        if getattr(original, "_shopping_monitor", False):
            return

        @wraps(original)
        def send(client, request, *args, **kwargs):
            outer = _CURRENT.get()
            if outer is None or request.method != "POST":
                return original(client, request, *args, **kwargs)
            url = urlsplit(str(request.url))
            if url.hostname not in outer.request.monitor.hosts or not url.path.rstrip("/").endswith(
                    ("/chat/completions", "/responses", "/completions")):
                return original(client, request, *args, **kwargs)
            # SDK/custom owns the generation; standalone notebook HTTP owns its own generation.
            standalone = outer.http_results is None
            kind = "generation" if standalone else "span"
            name = "llm.http" if standalone else "llm.http_attempt"
            with _observe(outer, name, kind) as frame:
                code = None
                metrics = {}
                try:
                    response = original(client, request, *args, **kwargs)
                    code = response.status_code
                    if code >= 400:
                        _error(frame.span, "http_failure")
                    # No stream consumption, iteration, body logging or changes to the response.
                    if ((standalone or outer.custom is not None) and 200 <= code < 300 and not kwargs.get("stream", False)
                            and "json" in response.headers.get("content-type", "").lower()):
                        try:
                            body = response.json()
                            usage = _get(body, "usage")
                            if isinstance(usage, dict):
                                # Retain only the token fields used by this integration.
                                counts, cached = _usage(usage)
                                usage = {"input_tokens": counts.get("input"), "output_tokens": counts.get("output"),
                                         "total_tokens": counts.get("total"),
                                         "input_tokens_details": {"cached_tokens": cached}}
                            else:
                                usage = None
                            model = _get(body, "model")
                            metrics = {"model": model if isinstance(model, str) and
                                       model in outer.request.monitor.models else None, "usage": usage}
                        except Exception:
                            pass  # Raw or unbuffered response. Its owner can still expose usage later.
                    return response
                finally:
                    _meta(frame.span, http_status=code)
                    failed = code is None or code >= 400
                    if standalone:
                        _finish_generation(frame, None, (), {}, metrics,
                                           {"source": "direct_http",
                                            "stream_open_only": bool(kwargs.get("stream"))}, failed)
                    with outer.request.lock:
                        outer.request.http_codes.append(code)
                        if not standalone and code is not None and 200 <= code < 300:
                            outer.http_results.append(metrics)

        send._shopping_monitor = True
        cls.send = send


def install_client_hooks(custom_client_class=None):
    """Install before loading project notebooks. Outside a monitored request hooks pass through."""
    import httpx
    import requests
    _install_http(httpx.Client)
    _install_http(requests.Session)
    from openai.resources.chat.completions import Completions as Chat
    from openai.resources.completions import Completions
    from openai.resources.responses import Responses
    for cls, label in [(Chat, "openai.chat"), (Responses, "openai.responses"),
                       (Completions, "openai.completions")]:
        _install(cls, "create", label)
    if custom_client_class is None:
        try:
            from nlu.llm_client import QwenClient as custom_client_class
        except ModuleNotFoundError as exc:
            if exc.name not in {"nlu", "nlu.llm_client"}:
                raise
    if custom_client_class is not None:
        _install(custom_client_class, "complete", "qwen.complete", custom=True)
    return {"openai_sync_create": True, "custom_complete": custom_client_class is not None}


def _connection():
    base, public, secret = (os.getenv(k, "").strip() for k in
                            ("LANGFUSE_BASE_URL", "LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY"))
    url = urlsplit(base)
    local = url.hostname in {"localhost", "127.0.0.1", "::1"}
    if not public or not secret or not url.hostname:
        raise ValueError("Set LANGFUSE_BASE_URL, LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY")
    if (url.scheme != "https" and not (local and url.scheme == "http")) or (
            url.username or url.password or url.query or url.fragment):
        raise ValueError("Use the project HTTPS base URL (or HTTP on localhost)")
    return base.rstrip("/"), public, secret


def check_project():
    """Explicit setup check. Credentials go to the selected server, never into span attributes."""
    base, public, secret = _connection()
    try:
        client = Langfuse(base_url=base, public_key=public, secret_key=secret, tracing_enabled=False)
        return bool(client.auth_check())
    except Exception:
        return False


class Monitor:
    def __init__(self, exporter=None, *, environment="monitoring-demo", prices=None, models=()):
        if environment not in {"monitoring-demo", "shopping-project", "monitoring-test"}:
            raise ValueError("Unsupported monitoring environment")
        self.environment = environment
        self.hosts = {"193.93.169.12", "api.openai.com"} | {
            h.strip().lower() for h in os.getenv("MONITOR_API_HOSTS", "").split(",") if h.strip()}
        self.prices = _rates(prices if prices is not None else json.loads(os.getenv("MONITOR_PRICES_JSON") or "{}"))
        self.models = MODELS | set(models) | set(self.prices) | set(
            m.strip() for m in os.getenv("MONITOR_MODELS", "").split(",") if m.strip())
        for model in self.models:
            if not isinstance(model, str) or not MODEL_ID.fullmatch(model) or model.startswith(
                    ("sk-", "pk-", "Bearer", "eyJ")):
                raise ValueError("Configure model IDs only")
        self.provider = TracerProvider(resource=Resource({"service.name": "digikala-shopping-assistant"}),
                                       sampler=ALWAYS_ON)
        self.tracer = self.provider.get_tracer("digikala.monitoring")
        self.delivery = Delivery(exporter) if exporter is not None else None
        if self.delivery:
            self.provider.add_span_processor(BatchSpanProcessor(self.delivery))

    @classmethod
    def langfuse(cls, **kwargs):
        base, public, secret = _connection()
        auth = base64.b64encode(f"{public}:{secret}".encode()).decode("ascii")
        exporter = OTLPSpanExporter(endpoint=base + "/api/public/otel/v1/traces",
                                    headers={"Authorization": "Basic " + auth,
                                             "x-langfuse-ingestion-version": "4"}, timeout=5)
        return cls(exporter, **kwargs)

    def flush(self):
        if self.delivery is None:
            return {"destination": "local_only"}
        drained = self.provider.force_flush(timeout_millis=15000)
        return {"queue_drained": drained, **self.delivery.stats()}

    def close(self):
        self.provider.shutdown()

    def graph(self, modules, *, custom_client_class=None):
        install_client_hooks(custom_client_class)
        return MonitoredGraph(self, build_graph(modules, observe_node=self._wrap_node))

    def _wrap_node(self, name, fn):
        if name not in NODES:
            return fn

        @wraps(fn)
        def run(state):
            outer = _CURRENT.get()
            if outer is None:
                return fn(state)
            with _observe(outer, "node." + name, node=name) as frame:
                selected = state.get("route")
                frame.route = selected if selected in ROUTES else None
                _meta(frame.span, route=frame.route)
                row = {"node": name, "event": "exception", "error": None}
                start = time.perf_counter_ns()
                try:
                    delta = fn(state)
                    event = _event(delta)
                    row["event"] = event
                    code = delta.get("error")
                    if code == "empty_result":
                        frame.span.set_attribute(LF.OBSERVATION_LEVEL, "WARNING")
                    elif code:
                        reason = "llm_error" if code == "qa:llm_error" else _known_error(str(code).split(":")[-1])
                        row["error"] = reason
                        _error(frame.span, reason)
                    elif name == "failed":
                        _error(frame.span, "graph_failed")
                    elif event == "router:default:discover":
                        frame.span.set_attribute(LF.OBSERVATION_LEVEL, "WARNING")
                    return delta
                except BaseException as exc:
                    row["error"] = _known_error(type(exc).__name__)
                    raise
                finally:
                    row["duration_ms"] = (time.perf_counter_ns() - start) / 1e6
                    _meta(frame.span, **row)
                    with outer.request.lock:
                        outer.request.nodes.append(row)
        return run


class MonitoredGraph:
    """Synchronous invoke facade. graph_app.ask() calls this same entry point."""
    def __init__(self, monitor, app):
        self.monitor = monitor
        self._app = app

    def get_graph(self, *args, **kwargs):
        return self._app.get_graph(*args, **kwargs)

    def invoke(self, state, config=None, **kwargs):
        out, _ = self.invoke_with_report(state, config, **kwargs)
        return out

    def invoke_with_report(self, state, config=None, **kwargs):
        req = Request(self.monitor)
        start = time.perf_counter_ns()
        span = self.monitor.tracer.start_span(ROOT, context=Context())
        span.set_attributes({LF.OBSERVATION_TYPE: "chain", LF.TRACE_NAME: ROOT,
                             LF.ENVIRONMENT: self.monitor.environment})
        trace_id = format(span.get_span_context().trace_id, "032x")
        token = _CURRENT.set(Frame(req, span))
        out = {}
        crashed = True
        try:
            out = self._app.invoke(state, config, **kwargs)
            crashed = False
        except BaseException as exc:
            _error(span, _known_error(type(exc).__name__))
            raise
        finally:
            try:
                data = out if isinstance(out, dict) else {}
                events = [n["event"] for n in req.nodes]
                path = [n["node"] for n in req.nodes]
                fallback = "fallback" in path
                default = "router:default:discover" in events
                bad = crashed or bool(data.get("error")) or "failed" in path
                status = "failed" if bad else "recovered" if fallback or default else "completed"
                if not bad and "fallback:discover:empty" in events:
                    status = "fallback_empty"
                if bad and not crashed:
                    _error(span, "graph_failed")
                elif status in {"recovered", "fallback_empty"}:
                    span.set_attribute(LF.OBSERVATION_LEVEL, "WARNING")
                route = data.get("route")
                summary = {**req.summary(), "route": route if route in ROUTES else None,
                           "route_source": data.get("route_source") if data.get("route_source") in
                           ("rules", "llm", "default", "empty") else None,
                           "status": status, "fallback_attempted": fallback, "router_default": default,
                           "path": " > ".join(path), "duration_ms": (time.perf_counter_ns() - start) / 1e6}
                _meta(span, **summary)
                public_calls = [{**c, "estimated_usd": float(c["estimated_usd"]) if
                                 c["estimated_usd"] is not None else None} for c in req.calls]
                report = dict(summary, trace_id=trace_id, nodes=req.nodes, calls=public_calls)
            finally:
                _CURRENT.reset(token)
                span.end()
        return out, report
