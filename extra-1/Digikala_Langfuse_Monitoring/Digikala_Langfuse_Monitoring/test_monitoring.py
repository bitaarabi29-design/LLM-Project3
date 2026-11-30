"""Offline contract, privacy, graph and OTLP wire tests. All fixtures are local."""
import base64
import gzip
import json
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace as NS

import httpx
import pytest
import requests
from openai import OpenAI
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from graph_app import Modules, ask, build_graph
from monitoring import LF, ROOT, Monitor, check_project, install_client_hooks

MODEL = "fixture-model"
PRIVATE = "private-" + uuid.uuid4().hex


def modules(**overrides):
    functions = dict(discover=lambda *_: {"status": "empty", "results": []},
                     qa=lambda *_: {"status": "ok", "answer": PRIVATE, "claims": []},
                     compare=lambda *_: {"lines": [PRIVATE]}, manager=lambda _: PRIVATE,
                     llm_json=lambda *_: {"route": "discover"})
    return Modules(**{**functions, **overrides})


def run(app, q):
    return app.invoke_with_report({"question": q, "trace": []})


@pytest.fixture
def setup(monkeypatch):
    monkeypatch.setenv("MONITOR_API_HOSTS", "fixture.invalid")
    monkeypatch.setenv("MONITOR_MODELS", "")
    monkeypatch.setenv("MONITOR_PRICES_JSON", "{}")
    memory = InMemorySpanExporter()
    # Explicit numerical fixtures for arithmetic assertions only; never export to a project.
    monitor = Monitor(memory, environment="monitoring-test", models=[MODEL],
                      prices={MODEL: {"input": 2, "output": 8}})
    yield monitor, memory
    monitor.close()


def spans(setup):
    monitor, memory = setup
    assert monitor.flush()["queue_drained"]
    return memory.get_finished_spans()


def bomb(*args):
    raise RuntimeError(PRIVATE)


@pytest.mark.parametrize("question,options,path,end", [
    ("", {}, ["router", "out_of_scope"], "completed"),
    ("سؤال", {"llm_json": lambda *_: {"route": "qa"}}, ["router", "qa"], "completed"),
    ("سؤال", {"llm_json": bomb}, ["router", "discover"], "recovered"),
    ("مقایسه 123456 و 987654", {}, ["router", "resolve", "compare"], "completed"),
    ("مقایسه", {}, ["router", "resolve"], "completed"),
    ("مقایسه", {"llm_json": bomb}, ["router", "resolve"], "failed"),
    ("مدیر فروشگاه", {"manager": bomb, "fallback_manager": lambda _: PRIVATE},
     ["router", "manager", "fallback"], "recovered"),
    ("مدیر فروشگاه", {"manager": bomb, "fallback_manager": bomb},
     ["router", "manager", "fallback", "failed"], "failed"),
    ("سؤال", {"fallback_discover": lambda *_: {"status": "empty", "results": []}},
     ["router", "discover", "fallback"], "fallback_empty"),
])
def test_path_state_latency_and_original_contract(setup, question, options, path, end):
    monitor, _ = setup
    mods = modules(**options)
    baseline = build_graph(mods)
    observed = monitor.graph(mods)
    assert observed.get_graph().draw_mermaid() == baseline.get_graph().draw_mermaid()
    actual, report = run(observed, question)
    assert actual == baseline.invoke({"question": question, "trace": []})
    assert ask(observed, question) == ask(baseline, question)
    assert [r["node"] for r in report["nodes"]] == path
    assert report["status"] == end and report["duration_ms"] > 0
    assert all(0 <= n["duration_ms"] <= report["duration_ms"] for n in report["nodes"])
    batch = [s for s in spans(setup) if f"{s.context.trace_id:032x}" == report["trace_id"]]
    root, = [s for s in batch if s.name == ROOT]
    assert not root.parent and len(batch) == 1 + len(path)
    assert all(s.parent.span_id == root.context.span_id and root.start_time <= s.start_time <=
               s.end_time <= root.end_time for s in batch if s is not root)
    assert root.attributes[LF.OBSERVATION_METADATA + ".status"] == end
    assert PRIVATE not in "".join(s.to_json() for s in batch)


def client(handler, *, retries=0):
    return OpenAI(api_key=PRIVATE, base_url="https://fixture.invalid/v1", max_retries=retries,
                  http_client=httpx.Client(transport=httpx.MockTransport(handler)))


def completion(usage=None):
    body = {"id": "fixture", "object": "chat.completion", "created": 1, "model": MODEL,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": PRIVATE},
                         "finish_reason": "stop"}]}
    if usage is not None:
        body["usage"] = usage
    return httpx.Response(200, json=body)


def call(sdk, model=MODEL):
    return sdk.chat.completions.create(model=model, messages=[{"role": "user", "content": PRIVATE}])


def test_sdk_retry_usage_cost_and_parentage(setup):
    attempts = []
    def handler(req):
        attempts.append(req)
        if len(attempts) == 1:
            return httpx.Response(429, json={"error": {"message": PRIVATE}}, headers={"retry-after-ms": "1"})
        return completion({"prompt_tokens": 11, "completion_tokens": 3, "total_tokens": 14})
    with client(handler, retries=1) as sdk:
        def manager(_):
            return call(sdk).choices[0].message.content
        _, report = run(setup[0].graph(modules(manager=manager)), "مدیر فروشگاه")
    assert (report["llm_calls"], report["llm_failures"], report["http_attempts"], report["http_failures"]) == (1, 0, 2, 1)
    assert (report["input_tokens"], report["output_tokens"]) == (11, 3)
    assert report["estimated_usd"] == pytest.approx((11 * 2 + 3 * 8) / 1e6)
    batch = spans(setup)
    gen, = [s for s in batch if s.attributes[LF.OBSERVATION_TYPE] == "generation"]
    node, = [s for s in batch if s.name == "node.manager"]
    assert gen.parent.span_id == node.context.span_id
    assert gen.attributes[LF.OBSERVATION_MODEL] == MODEL
    assert json.loads(gen.attributes[LF.OBSERVATION_USAGE_DETAILS])["total"] == 14
    assert json.loads(gen.attributes[LF.OBSERVATION_COST_DETAILS])["total"] == pytest.approx(report["estimated_usd"])
    hops = [s for s in batch if s.name == "llm.http_attempt"]
    assert all(s.parent.span_id == gen.context.span_id for s in hops)
    assert sum(s.attributes.get(LF.OBSERVATION_LEVEL) == "ERROR" for s in hops) == 1
    assert PRIVATE not in "".join(s.to_json() for s in batch)


class TextOnly:
    model = MODEL

    def complete(self, messages, trace_arg):
        return PRIVATE


def test_text_only_custom_unknowns_and_no_double_install(setup):
    assert install_client_hooks(TextOnly)["custom_complete"]
    install_client_hooks(TextOnly)
    _, report = run(setup[0].graph(modules(manager=lambda q: TextOnly().complete(q, NS()))), "مدیر فروشگاه")
    assert report["llm_calls"] == 1 and report["input_tokens"] is report["estimated_usd"] is None
    gen, = [s for s in spans(setup) if s.attributes[LF.OBSERVATION_TYPE] == "generation"]
    assert gen.attributes[LF.OBSERVATION_MODEL] == MODEL
    assert LF.OBSERVATION_COST_DETAILS not in gen.attributes and LF.OBSERVATION_USAGE_DETAILS not in gen.attributes
    assert TextOnly().complete(PRIVATE, NS()) == PRIVATE  # outside a request
    assert len(spans(setup)) == 4


def test_custom_delegating_multiple_sdk_calls(setup):
    with client(lambda _: completion({"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3})) as sdk:
        class Delegating:
            model = MODEL
            def complete(self, messages, trace_arg):
                call(sdk)
                return call(sdk).choices[0].message.content
        install_client_hooks(Delegating)
        _, r = run(setup[0].graph(modules(manager=lambda q: Delegating().complete(q, NS()))), "مدیر فروشگاه")
    batch = spans(setup)
    wrapper, = [s for s in batch if s.name == "llm.qwen.complete"]
    gens = [s for s in batch if s.attributes[LF.OBSERVATION_TYPE] == "generation"]
    assert wrapper.attributes[LF.OBSERVATION_TYPE] == "span"
    assert len(gens) == r["llm_calls"] == 2 and r["input_tokens"] == 4
    assert all(g.parent.span_id == wrapper.context.span_id for g in gens)
    assert LF.OBSERVATION_COST_DETAILS not in wrapper.attributes


def test_missing_partial_zero_and_custom_trace(setup):
    class WithTrace:
        model = MODEL
        def complete(self, messages, trace_arg):
            trace_arg.usage = {"input_tokens": 0}
            return PRIVATE
    install_client_hooks(WithTrace)
    _, r = run(setup[0].graph(modules(manager=lambda q: WithTrace().complete(q, NS()))), "مدیر فروشگاه")
    assert r["input_tokens"] == 0 and r["output_tokens"] is None and r["estimated_usd"] is None
    assert any(s.attributes.get(LF.OBSERVATION_METADATA + ".usage_source") == "custom_trace" for s in spans(setup))


def test_failed_model_recovered_and_secret_protection(setup):
    with client(lambda _: httpx.Response(401, json={"error": {"message": PRIVATE}})) as sdk:
        _, r = run(setup[0].graph(modules(manager=lambda _: call(sdk), fallback_manager=lambda q: PRIVATE)),
                   "مدیر فروشگاه " + PRIVATE)
    assert (r["llm_failures"], r["llm_calls"], r["unpriced_calls"]) == (1, 1, 1)
    assert r["estimated_usd"] is None and r["fallback_attempted"]
    batch = spans(setup)
    assert sum(s.attributes.get(LF.OBSERVATION_LEVEL) == "ERROR" for s in batch) >= 3
    assert PRIVATE not in json.dumps(r) and PRIVATE not in "".join(s.to_json() for s in batch)
    assert all(not s.events for s in batch)


def test_hidden_model_and_unpriced_usage(setup):
    with client(lambda _: httpx.Response(200, json={
        "id": "x", "created": 1, "object": "chat.completion", "model": PRIVATE,
        "choices": [], "usage": {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3}})) as sdk:
        _, r = run(setup[0].graph(modules(manager=lambda _: str(bool(call(sdk, PRIVATE))))), "مدیر فروشگاه")
    assert r["input_tokens"] == 1 and r["estimated_usd"] is None and r["calls"][0]["model"] is None
    assert PRIVATE not in "".join(s.to_json() for s in spans(setup))


def test_explicit_cache_tariff(monkeypatch):
    monkeypatch.setenv("MONITOR_API_HOSTS", "fixture.invalid")
    m = Monitor(prices={MODEL: {"input": 2, "output": 6, "cached_input": 1}})
    with client(lambda _: completion({"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13,
                                      "prompt_tokens_details": {"cached_tokens": 4}})) as sdk:
        _, r = run(m.graph(modules(manager=lambda _: str(bool(call(sdk))))), "مدیر فروشگاه")
    assert r["estimated_usd"] == pytest.approx((6 * 2 + 4 + 3 * 6) / 1e6)
    with client(lambda _: completion({"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13})) as sdk:
        _, r = run(m.graph(modules(manager=lambda _: str(bool(call(sdk))))), "مدیر فروشگاه")
    assert r["estimated_usd"] is None
    m.close()


def test_concurrent_requests_and_ambient_trace(setup):
    m, _ = setup
    app = m.graph(modules())
    def invoke(i):
        with m.tracer.start_as_current_span("ambient"):
            return run(app, "مدیر فروشگاه" if i % 2 else "")[1]
    with ThreadPoolExecutor(max_workers=6) as pool:
        reports = list(pool.map(invoke, range(24)))
    assert len({r["trace_id"] for r in reports}) == len(reports)
    batch = spans(setup)
    for r in reports:
        group = [s for s in batch if f"{s.context.trace_id:032x}" == r["trace_id"]]
        assert len(group) == 3 and next(s for s in group if s.name == ROOT).parent is None


def test_export_failure_does_not_replay_or_break_graph():
    class Broken(InMemorySpanExporter):
        def export(self, spans):
            raise OSError(PRIVATE)
    m = Monitor(Broken())
    executions = []
    app = m.graph(modules(manager=lambda q: executions.append(1) or PRIVATE))
    assert ask(app, "مدیر فروشگاه")["answer"] == PRIVATE and executions == [1]
    assert m.flush() == {"queue_drained": True, "exported_spans": 0, "failed_export_spans": 3}
    m.close()


def test_raw_http_and_stripping_custom_client(setup):
    def handler(req):
        return completion({"prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6})
    with httpx.Client(transport=httpx.MockTransport(handler)) as http:
        def raw():
            return http.post("https://fixture.invalid/v1/chat/completions", json={"messages": [PRIVATE]})
        class TransportClient:
            model = MODEL
            def complete(self, messages, trace_arg):
                return raw().json()["choices"][0]["message"]["content"]
        install_client_hooks(TransportClient)
        def manager(q):
            raw()
            return TransportClient().complete(q, NS())
        _, r = run(setup[0].graph(modules(manager=manager)), "مدیر فروشگاه")
    assert r["llm_calls"] == r["http_attempts"] == 2 and r["input_tokens"] == 8
    gens = [s for s in spans(setup) if s.attributes[LF.OBSERVATION_TYPE] == "generation"]
    assert {s.name for s in gens} == {"llm.http", "llm.qwen.complete"}
    assert any(s.attributes.get(LF.OBSERVATION_METADATA + ".usage_source") == "http_response" for s in gens)


def test_sdk_responses_and_legacy_completion(setup):
    def handler(req):
        if req.url.path.endswith("/responses"):
            return httpx.Response(200, json={"id": "x", "created_at": 1, "object": "response",
                "model": MODEL, "status": "completed", "output": [],
                "usage": {"input_tokens": 8, "output_tokens": 1, "total_tokens": 9,
                          "input_tokens_details": {"cached_tokens": 0}, "output_tokens_details": {"reasoning_tokens": 0}}})
        return httpx.Response(200, json={"id": "x", "created": 1, "object": "text_completion", "model": MODEL,
              "choices": [], "usage": {"prompt_tokens": 4, "completion_tokens": 0, "total_tokens": 4}})
    with client(handler) as sdk:
        def manager(q):
            sdk.responses.create(model=MODEL, input=q)
            sdk.completions.create(model=MODEL, prompt=q)
            return PRIVATE
        _, r = run(setup[0].graph(modules(manager=manager)), "مدیر فروشگاه")
    assert r["llm_calls"] == r["http_attempts"] == 2
    assert r["input_tokens"] == 12 and r["output_tokens"] == 1


def test_sdk_stream_preserves_iterator(setup):
    chunk = {"id": "test", "model": MODEL, "created": 0, "object": "chat.completion.chunk",
             "choices": [{"index": 0, "delta": {"content": PRIVATE}}]}
    body = "data: " + json.dumps(chunk) + "\n\ndata: [DONE]\n\n"
    with client(lambda _: httpx.Response(200, text=body, headers={"Content-Type": "text/event-stream"})) as sdk:
        def manager(q):
            with sdk.chat.completions.create(model=MODEL, messages=[{"role": "user", "content": q}], stream=True) as stream:
                return "".join(item.choices[0].delta.content for item in stream)
        out, r = run(setup[0].graph(modules(manager=manager)), "مدیر فروشگاه")
    assert out["answer"] == PRIVATE and r["llm_calls"] == 1 and r["input_tokens"] is None
    assert any(s.attributes.get(LF.OBSERVATION_METADATA + ".stream_open_only") for s in spans(setup))


def test_real_otlp_export_and_requests_transport(monkeypatch):
    # Real loopback HTTP and protobuf, ephemeral auth fixtures, no Langfuse server or provider.
    monkeypatch.setenv("NO_PROXY", "*")
    monkeypatch.setenv("no_proxy", "*")
    packets, auth_ok, calls = [], [], []
    key, secret = uuid.uuid4().hex, uuid.uuid4().hex
    expected = "Basic " + base64.b64encode(f"{key}:{secret}".encode()).decode()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, status, body, kind):
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            data = self.rfile.read(int(self.headers["Content-Length"]))
            if self.path == "/api/public/otel/v1/traces":
                auth_ok.append(self.headers.get("Authorization") == expected)
                if self.headers.get("Content-Encoding") == "gzip":
                    data = gzip.decompress(data)
                packets.append(data)
                self.reply(200, b"", "application/x-protobuf")
            elif self.path == "/v1/chat/completions":
                calls.append(1)
                self.reply(200, json.dumps({"model": MODEL, "choices": [], "usage": {"prompt_tokens": 0,
                           "completion_tokens": 1, "total_tokens": 1}}).encode(), "application/json")
            else:
                self.reply(404, b"", "text/plain")

        def do_GET(self):
            if self.path == "/api/public/projects" and self.headers.get("Authorization") == expected:
                self.reply(200, json.dumps({"data": [{"id": "fixture", "name": "fixture",
                           "organization": {"id": "org", "name": "org"}, "metadata": {}}]}).encode(), "application/json")
            else:
                self.reply(401, b"{}", "application/json")

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = "http://127.0.0.1:" + str(server.server_port)
    for k, v in {"LANGFUSE_BASE_URL": base, "LANGFUSE_PUBLIC_KEY": key, "LANGFUSE_SECRET_KEY": secret,
                 "MONITOR_API_HOSTS": "127.0.0.1"}.items():
        monkeypatch.setenv(k, v)
    m = Monitor.langfuse(models=[MODEL], prices={}, environment="monitoring-test")
    try:
        assert check_project()
        def manager(q):
            return str(requests.post(base + "/v1/chat/completions", json={"private": PRIVATE}, timeout=3).ok)
        _, r = run(m.graph(modules(manager=manager)), "مدیر فروشگاه " + PRIVATE)
        assert r["input_tokens"] == 0 and r["output_tokens"] == 1 and calls == [1]
        assert m.flush()["exported_spans"] == 4
        assert auth_ok and all(auth_ok)
        batch = [s for p in packets for res in ExportTraceServiceRequest.FromString(p).resource_spans
                 for scope in res.scope_spans for s in scope.spans]
        assert {s.trace_id.hex() for s in batch} == {r["trace_id"]}
        assert len(batch) == 4 and all(x.encode() not in b"".join(packets) for x in (PRIVATE, key, secret, expected))
    finally:
        m.close()
        server.shutdown()
        server.server_close()


def test_actual_qa_and_router_adapters_when_project_present(setup, monkeypatch, tmp_path):
    """Optional: actual supplied adapters, ParquetReviews and ReviewQA; only nlu/provider are substituted."""
    import importlib
    import importlib.util
    import sys
    from types import ModuleType

    if not all(importlib.util.find_spec(name) for name in ("adapters", "make_fake_parquet", "qa_engine")):
        pytest.skip("Place the original project modules beside monitoring.py to exercise real ReviewQA")
    pytest.importorskip("pyarrow")
    nlu = ModuleType("nlu")
    sub = ModuleType("nlu.llm_client")

    class FixtureQwen:
        model = MODEL
        def complete(self, messages, trace_arg):
            payload = json.loads(messages[-1]["content"])
            if "route" in messages[0]["content"]:
                return '{"route":"qa"}'
            if isinstance(payload, list):
                return json.dumps({"results": [{"index": 0, "supported": True}]})
            return json.dumps({"answer": PRIVATE, "enough_evidence": True,
                               "claims": [{"text": PRIVATE, "review_ids": [payload["reviews"][0]["id"]]}]})

    sub.QwenClient, sub.Trace = FixtureQwen, NS
    monkeypatch.setitem(sys.modules, "nlu", nlu)
    monkeypatch.setitem(sys.modules, "nlu.llm_client", sub)
    import adapters
    from make_fake_parquet import make_fake_parquet
    from qa_engine import ReviewQA

    data = make_fake_parquet(tmp_path)
    reviews = adapters.ParquetReviews(data, adapters.OverlapReranker())
    qa = ReviewQA(reviews, FixtureQwen())
    product = int(reviews.df.iloc[0]["product_id"])
    app = setup[0].graph(modules(discover=lambda *_: {"status": "ok", "results": [{"product_id": product}]},
                                 qa=qa.ask, llm_json=adapters.make_llm_json(FixtureQwen())))
    out, r = run(app, "نظر خریداران؟")
    assert out["route"] == "qa" and out["data"]["claims"][0]["text"] == PRIVATE
    assert [c["node"] for c in r["calls"]] == ["router", "qa", "qa"]
    assert [c["operation"] for c in r["calls"]] == ["route_selection", "review_answer", "review_verification"]
    assert r["llm_calls"] == 3 and r["estimated_usd"] is None
    assert PRIVATE not in "".join(s.to_json() for s in spans(setup))


def test_prepopulated_unchanged_custom_usage_is_unknown(setup):
    install_client_hooks(TextOnly)
    existing = NS(usage={"prompt_tokens": 0, "completion_tokens": 0})
    _, r = run(setup[0].graph(modules(manager=lambda q: TextOnly().complete(q, existing))), "مدیر فروشگاه")
    assert r["input_tokens"] is None and r["output_tokens"] is None and r["estimated_usd"] is None
