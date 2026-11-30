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
    def complete(self, messages, trace=None):
        system = messages[0]["content"]
        payload = json.loads(messages[1]["content"])
        if "check whether each claim" in system:
            return json.dumps({"results": [{"index": item["index"], "supported": True} for item in payload]})
        ids = [r["id"] for r in payload["reviews"]][:2]
        return json.dumps({"answer": "پاسخ آزمایشی", "enough_evidence": True,
                           "claims": [{"text": "ادعای آزمایشی", "review_ids": ids}]})


def llm_json(system, payload):
    if '{"product": str}' in system:
        return {"product": "کیف دوشی"}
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


def test_parquet_reviews_handle_string_ids_and_missing_ratings():
    import numpy as np
    import pandas as pd
    folder = HERE / "fake_string_ids"
    folder.mkdir(exist_ok=True)
    products = pd.read_parquet(DATA / "products_clean.parquet")
    comments = pd.read_parquet(DATA / "comments_clean.parquet")
    pid = int(comments["product_id"].iloc[0])
    comments.loc[comments["product_id"] == pid, "rate"] = np.nan
    products["product_id"] = products["product_id"].astype(str)
    comments["product_id"] = comments["product_id"].astype(str)
    products.to_parquet(folder / "products_clean.parquet", index=False)
    comments.to_parquet(folder / "comments_clean.parquet", index=False)
    seen = []

    class Spy(FakeQAClient):
        def complete(self, messages, trace=None):
            seen.append(messages[1]["content"])
            return super().complete(messages, trace)

    reviews = ParquetReviews(folder, OverlapReranker())
    frame = reviews.load_reviews(pid)
    assert frame is not None and len(frame) > 0 and frame["rating"].isna().all()
    reply = ReviewQA(reviews, client=Spy()).ask(str(pid), "ایراد چیست؟")
    assert reply["status"] == "ok" and all("NaN" not in text for text in seen), seen[:1]
    assert reviews.load_reviews("99999999") is None


def find_part2_source():
    for candidate in (os.environ.get("PART2_SRC"), str(HERE / "part2_src")):
        if candidate and (Path(candidate) / "reviews.py").is_file() and (Path(candidate) / "normalizer.py").is_file():
            return Path(candidate)
    return None


class FakeOpenAI:
    def __init__(self):
        self.calls = []
        self.chat = NS(completions=NS(create=self.create))

    def create(self, **kwargs):
        self.calls.append(kwargs)
        reply = {"judgement": False, "verdict": None, "topics": [
            {"text": "دوخت محکم است", "stance": "+", "example": 1, "lines": [1, 2]},
            {"text": "زیپ زود خراب می‌شود", "stance": "-", "example": 3, "lines": [3]}]}
        usage = NS(prompt_tokens=100, completion_tokens=20, prompt_tokens_details=NS(cached_tokens=0))
        choice = NS(message=NS(content=json.dumps(reply, ensure_ascii=False)), finish_reason="stop")
        return NS(usage=usage, choices=[choice])


def test_part2_real_reviews_class_end_to_end():
    source = find_part2_source()
    if source is None:
        print("skipped: put reviews.py, search.py, bm25.py, llm.py, normalizer.py in PART2_SRC or part2_src/")
        return
    import sys
    import pandas as pd
    base = HERE / "fake_real_part2"
    shutil.rmtree(base, ignore_errors=True)
    (base / "src" / "assistant").mkdir(parents=True)
    (base / "data" / "assistant").mkdir(parents=True)
    for name in ("reviews.py", "search.py", "bm25.py", "llm.py", "__init__.py"):
        shutil.copy(source / name, base / "src" / "assistant" / name)
    shutil.copy(source / "normalizer.py", base / "src" / "normalizer.py")
    comments = pd.DataFrame({
        "comment_id": [11, 12, 13, 14], "group": [500, 500, 500, 500], "product_id": [111, 111, 222, 222],
        "title": ["خوب", "عالی", "بد", "متوسط"], "body": ["دوختش محکمه", "دوخت و جنس خوبی داره", "زیپش بعد یک هفته خراب شد", "اندازه‌اش کوچیکه"],
        "rate": [5.0, 4.0, 2.0, 3.0], "status": ["recommended", "recommended", "not_recommended", "no_idea"],
        "is_buyer": [True] * 4, "likes": [3, 1, 0, 0], "dislikes": [0] * 4, "date": pd.Timestamp("2024-01-01"),
        "pros": ["سبک", None, None, None], "cons": [None, None, "زیپ ضعیف", None]})
    comments.to_parquet(base / "data" / "assistant" / "comments.parquet", index=False)
    items = pd.DataFrame({"group": [500, 600], "title": ["کیف دوشی", "هدفون"], "category": ["کیف", "هدفون"], "n_ratings": [10, 0],
                          "rating": [4.2, float("nan")], "n_status": [8, 0], "recommend_pct": [75.0, float("nan")], "n_comments": [4, 0]})
    items.to_parquet(base / "data" / "assistant" / "items.parquet", index=False)
    pd.DataFrame({"product_id": [111, 222, 333, 444], "listing_group": [500, 500, 600, 777]}).to_parquet(
        base / "products.parquet", index=False)

    import openai
    from adapters import load_assistant_qa
    for name in ("llm", "reviews", "bm25", "search", "normalizer"):
        sys.modules.pop(name, None)
    client = FakeOpenAI()
    real_openai = openai.OpenAI
    openai.OpenAI = lambda **kwargs: client
    try:
        qa = load_assistant_qa(base, "sk-test-key", base / "products.parquet", limit=1.0)
    finally:
        openai.OpenAI = real_openai

    problems = qa(111, "ایرادهای پرتکرار این محصول چیست؟")
    assert problems["status"] == "ok", problems
    assert "ایرادها:" in problems["answer"] and "زیپ زود خراب می‌شود" in problems["answer"], problems["answer"]
    assert "دوخت محکم است" not in problems["answer"] and "شناسه‌ها" in problems["answer"], problems["answer"]
    both = qa(222, "آیا با توجه به تجربه‌ی کاربران ارزش خرید دارد؟")
    assert "نکات مثبت:" in both["answer"] and "ایرادها:" in both["answer"], both["answer"]
    assert len(client.calls) == 2
    qa(111, "ایرادهای پرتکرار این محصول چیست؟")
    assert len(client.calls) == 2, "the same question must come from the cache"
    calls_before = len(client.calls)
    assert qa(333, "ایراد چیست؟")["status"] == "no_reviews" and len(client.calls) == calls_before
    assert qa(444, "ایراد چیست؟")["status"] == "no_reviews"
    assert qa(555, "ایراد چیست؟")["status"] == "no_reviews"


def test_part2_assistant_module_loads_and_maps_products_to_groups():
    import sys
    import pandas as pd
    from adapters import load_assistant_qa, qa_from_assistant
    base = HERE / "fake_assistant_base"
    shutil.rmtree(base, ignore_errors=True)
    (base / "src" / "assistant").mkdir(parents=True)
    (base / "data" / "assistant").mkdir(parents=True)
    (base / "src" / "assistant" / "llm.py").write_text(
        "class LLM:\n    def __init__(self, client, store=None, limit=None):\n        self.store, self.limit = store, limit\n")
    (base / "src" / "assistant" / "reviews.py").write_text(
        "class Reviews:\n"
        "    def __init__(self, path, llm, items):\n        self.items = items\n"
        "    def answer(self, group, question, verifier=None, keep_general=True):\n"
        "        if group == 999:\n            return {'failed': True}\n"
        "        return {'answer': f'group={group} keep_general={keep_general} verifier={verifier}', 'topics': []}\n")
    pd.DataFrame({"group": [500, 999], "title": ["الف", "ب"], "category": ["ک", "ک"], "n_ratings": [1, 1], "rating": [4.0, 4.0],
                  "n_status": [1, 1], "recommend_pct": [90.0, 90.0], "n_comments": [3, 3]}).to_parquet(
        base / "data" / "assistant" / "items.parquet", index=False)
    products = pd.DataFrame({"product_id": [111, 222, 333], "listing_group": [500, 500, 999], "title": ["a", "b", "c"], "price": [1.0, 2.0, 3.0]})
    products.to_parquet(base / "products.parquet", index=False)
    for name in ("llm", "reviews"):
        sys.modules.pop(name, None)
    qa = load_assistant_qa(base, "sk-test-key", base / "products.parquet", keep_general=False)
    ok = qa(222, "ایرادها چیست؟")
    assert ok["status"] == "ok" and "group=500" in ok["answer"] and "keep_general=False" in ok["answer"], ok
    assert qa(333, "سؤال")["status"] == "llm_error"
    assert qa(444, "سؤال")["status"] == "no_reviews"
    assert callable(qa_from_assistant)


if __name__ == "__main__":
    test_all_routes_on_real_modules()
    test_parquet_reviews_handle_string_ids_and_missing_ratings()
    test_part2_assistant_module_loads_and_maps_products_to_groups()
    test_part2_real_reviews_class_end_to_end()
    print("integration test passed")
