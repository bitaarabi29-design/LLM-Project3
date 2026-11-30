import json
import os
import shutil
from pathlib import Path
from types import SimpleNamespace as NS

from adapters import (OverlapReranker, ParquetReviews, compare_from_notebook, discover_from_notebook,
                      load_comparison, load_discovery, load_manager, manager_from_notebook)
from graph_app import Modules, ask, build_graph
from make_fake_parquet import make_fake_parquet
from qa_engine import ReviewQA

HERE = Path(__file__).parent
DATA = make_fake_parquet(HERE / "fake_clean")
BASE = HERE / "mgr_base"
shutil.rmtree(BASE / "data" / "clean", ignore_errors=True)
(BASE / "data").mkdir(parents=True, exist_ok=True)
shutil.copytree(DATA, BASE / "data" / "clean")
os.environ["DISCOVERY_LLM_MODE"] = "off"


class FakeCompletions:
    def create(self, **kwargs):
        system = kwargs["messages"][0]["content"]
        if "تحلیل‌گر حرفه‌ای" in system:
            content = json.dumps({"comment_id": "1", "aspects": [], "overall_sentiment": "neutral"})
        else:
            content = "پاسخ مدیریتی آزمایشی"
        return NS(choices=[NS(message=NS(content=content, tool_calls=None), finish_reason="stop")])


class FakeQAClient:
    def complete(self, messages, trace):
        system = messages[0]["content"]
        payload = json.loads(messages[1]["content"])
        if "check whether each claim" in system:
            return json.dumps({"results": [{"index": item["index"], "supported": True} for item in payload]})
        ids = [r["id"] for r in payload["reviews"]][:2]
        return json.dumps({"answer": "پاسخ آزمایشی", "enough_evidence": True,
                           "claims": [{"text": "ادعای آزمایشی", "review_ids": ids}]})


def llm_json(system, payload):
    if "Return exactly one JSON object: {\"route\"" in system:
        return {"route": "qa" if "ایراد" in payload["question"] else "discover"}
    return {"products": ["کیف دوشی", "کوله پشتی"], "focus": "overview", "topic": ""}


def build():
    discovery = load_discovery(HERE, DATA)
    comparison = load_comparison(HERE, DATA)
    manager = load_manager(HERE, BASE, NS(chat=NS(completions=FakeCompletions())), "fake")
    reviews = ParquetReviews(DATA, OverlapReranker())
    qa = ReviewQA(reviews, client=FakeQAClient())
    run, run_fallback = manager_from_notebook(manager)
    return build_graph(Modules(
        discover=discover_from_notebook(discovery), qa=lambda pid, q: qa.ask(pid, q),
        compare=compare_from_notebook(comparison, DATA), manager=run, llm_json=llm_json,
        fallback_manager=run_fallback,
    ))


def test_all_routes_on_real_modules():
    app = build()
    found = ask(app, "یک کیف دوشی ارزان می‌خوام")
    assert found["route"] == "discover" and "کیف" in found["answer"], found
    answered = ask(app, "ایرادهای کیف دوشی چیه؟")
    assert answered["route"] == "qa" and "ادعای آزمایشی" in answered["answer"] and "نظرها" in answered["answer"], answered
    compared = ask(app, "کیف دوشی و کوله پشتی را با هم مقایسه کن")
    assert compared["route"] == "compare" and compared["answer"], compared
    managed = ask(app, "پرتکرارترین شکایت کاربران در این دسته چیست؟")
    assert managed["route"] == "manager" and managed["answer"] == "پاسخ مدیریتی آزمایشی", managed
    print(found["answer"].splitlines()[0])
    print(answered["answer"].replace("\n", " | "))
    print(compared["answer"].replace("\n", " | "))


if __name__ == "__main__":
    test_all_routes_on_real_modules()
    print("integration test passed")
