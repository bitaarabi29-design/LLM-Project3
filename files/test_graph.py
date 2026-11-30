import logging

from graph_app import MSG_EMPTY, MSG_FAIL, MSG_NEED_TWO, MSG_NO_PRODUCT, Modules, ask, build_graph


def product(pid, title="کیف تست", price=300000):
    return {"product_id": pid, "title": title, "price": price, "reason": "دلیل آزمایشی",
            "sample_comments": [{"comment_id": 11, "text": "نظر"}]}


class Spy:
    def __init__(self, fn):
        self.fn = fn
        self.calls = 0

    def __call__(self, *args, **kwargs):
        self.calls += 1
        return self.fn(*args, **kwargs)


def make(route=None, **overrides):
    def llm_json(system, payload):
        if '{"product": str}' in system:
            return {"product": "کیف دوشی"}
        if "route" in system and "Return exactly one JSON object: {\"route\"" in system:
            return {"route": route} if route else None
        question = payload["question"]
        if "اولی" in question:
            return {"products": ["اولی"], "focus": "price", "topic": ""}
        return {"products": ["کیف دوشی", "کوله پشتی"], "focus": "buyers", "topic": ""}

    def discover(text, k=5):
        pid = 1 if "دوشی" in text else 2
        return {"status": "ok", "message": "", "results": [product(pid)]}

    base = dict(
        discover=Spy(discover),
        qa=Spy(lambda pid, q: {"status": "ok", "answer": "پاسخ", "claims": [{"text": "ادعا", "review_ids": [5, 6]}]}),
        compare=Spy(lambda ids, focus, topic: {"lines": [f"مقایسه {ids} {focus}"]}),
        manager=Spy(lambda q: "پاسخ مدیریتی"),
        llm_json=llm_json,
    )
    base.update(overrides)
    return Modules(**base), build_graph(Modules(**base))


def test_rules_route_compare_and_manager():
    _, app = make()
    assert ask(app, "کیف دوشی و کوله پشتی را با هم مقایسه کن")["route"] == "compare"
    assert ask(app, "پرتکرارترین شکایت کاربران در این دسته چیست؟")["route"] == "manager"
    assert ask(app, "مقایسه برندها در دسته کیف")["route"] == "manager"


def test_llm_route_qa_and_discover():
    _, app = make(route="qa")
    out = ask(app, "ایرادهای این کیف چیه؟")
    assert out["route"] == "qa" and "ادعا" in out["answer"] and "5, 6" in out["answer"]
    _, app = make(route="discover")
    out = ask(app, "یک کیف روزمره می‌خوام")
    assert out["route"] == "discover" and "کیف تست" in out["answer"] and "دلیل آزمایشی" in out["answer"]


def test_router_invalid_or_failing_llm_defaults_to_discover():
    _, app = make(route=None)
    assert ask(app, "چیزی بگو")["route"] == "discover"

    def boom(system, payload):
        raise RuntimeError("down")
    _, app = make(llm_json=boom)
    out = ask(app, "یک کیف می‌خوام")
    assert out["route"] == "discover" and "router:default:discover" in out["trace"]


def test_empty_question_and_out_of_scope():
    _, app = make()
    assert ask(app, "   ")["answer"] == MSG_EMPTY
    _, app = make(route="out_of_scope")
    out = ask(app, "امروز هوا چطوره")
    assert out["route"] == "out_of_scope" and "حوزه" in out["answer"]


def test_discover_empty_uses_fallback():
    empty = {"status": "empty", "message": "چیزی نبود", "results": []}
    fallback = Spy(lambda text, k=5: {"status": "ok", "message": "", "results": [product(9, "کیف جایگزین")]})
    _, app = make(route="discover", discover=Spy(lambda t, k=5: empty), fallback_discover=fallback)
    out = ask(app, "یک کیف می‌خوام")
    assert "کیف جایگزین" in out["answer"] and fallback.calls == 1
    assert "fallback:discover:ok" in out["trace"]


def test_discover_exception_uses_fallback_and_double_failure_is_safe():
    def boom(text, k=5):
        raise RuntimeError("secret internal detail")
    fallback = Spy(lambda text, k=5: {"status": "ok", "message": "", "results": [product(9, "کیف جایگزین")]})
    _, app = make(route="discover", discover=boom, fallback_discover=fallback)
    assert "کیف جایگزین" in ask(app, "یک کیف می‌خوام")["answer"]

    def boom2(text, k=5):
        raise RuntimeError("secret internal detail")
    _, app = make(route="discover", discover=boom, fallback_discover=boom2)
    out = ask(app, "یک کیف می‌خوام")
    assert out["answer"] == MSG_FAIL and "secret" not in out["answer"]


def test_discover_empty_without_fallback_keeps_message():
    empty = {"status": "empty", "message": "محصولی با این شرایط نبود", "results": []}
    _, app = make(route="discover", discover=lambda t, k=5: empty)
    assert ask(app, "یک کیف می‌خوام")["answer"] == "محصولی با این شرایط نبود"


def test_discover_clarify_is_returned_without_fallback():
    clarify = {"status": "clarify", "message": "بودجه را روشن‌تر بگویید", "results": []}
    fallback = Spy(lambda t, k=5: {"status": "ok", "message": "", "results": [product(9)]})
    _, app = make(route="discover", discover=lambda t, k=5: clarify, fallback_discover=fallback)
    out = ask(app, "۲۰ تومن")
    assert out["answer"] == "بودجه را روشن‌تر بگویید" and fallback.calls == 0


def test_qa_product_not_found_and_llm_error():
    missing = {"status": "empty", "message": "", "results": []}
    _, app = make(route="qa", discover=lambda t, k=5: missing)
    assert ask(app, "ایرادهای فلان چیه")["answer"] == MSG_NO_PRODUCT
    _, app = make(route="qa", qa=lambda pid, q: {"status": "llm_error", "answer": "", "claims": []})
    assert ask(app, "ایرادهای این کیف چیه")["answer"] == MSG_FAIL


def test_compare_resolves_names_and_ids():
    modules, app = make()
    out = ask(app, "کیف دوشی و کوله پشتی را با هم مقایسه کن")
    assert out["answer"] == "مقایسه [1, 2] buyers"
    modules, app = make()
    out = ask(app, "محصول 10489861 و 2870800 را مقایسه کن")
    assert out["answer"].startswith("مقایسه [10489861, 2870800]") and "resolve:2" in out["trace"]


def test_compare_with_one_product_asks_for_second_and_skips_compare():
    modules, app = make()
    out = ask(app, "اولی را با یکی دیگه مقایسه کن")
    assert out["answer"] == MSG_NEED_TWO and modules.compare.calls == 0


def test_compare_rejection_message_is_shown():
    def reject(ids, focus, topic):
        raise ValueError("شناسهٔ تکراری وارد شده است.")
    _, app = make(compare=reject)
    assert ask(app, "دو محصول را مقایسه کن")["answer"] == "شناسهٔ تکراری وارد شده است."


def test_compare_unexpected_error_is_safe():
    def boom(ids, focus, topic):
        raise RuntimeError("secret")
    _, app = make(compare=boom)
    out = ask(app, "دو محصول را مقایسه کن")
    assert out["answer"] == MSG_FAIL


def test_manager_fallback_and_failure():
    def boom(q):
        raise RuntimeError("api down")
    _, app = make(manager=boom, fallback_manager=lambda q: "پاسخ جایگزین")
    out = ask(app, "پرتکرارترین شکایت در این دسته چیست")
    assert out["answer"] == "پاسخ جایگزین" and "fallback:manager:ok" in out["trace"]
    _, app = make(manager=boom)
    assert ask(app, "پرتکرارترین شکایت در این دسته چیست")["answer"] == MSG_FAIL
    _, app = make(manager=boom, fallback_manager=boom)
    assert ask(app, "پرتکرارترین شکایت در این دسته چیست")["answer"] == MSG_FAIL


def test_nan_or_missing_price_does_not_break_discover():
    def odd(text, k=5):
        return {"status": "ok", "message": "", "results": [
            {"product_id": 1, "title": "الف", "price": float("nan"), "reason": "", "sample_comments": []},
            {"product_id": 2, "title": "ب", "price": None, "reason": "", "sample_comments": [{"text": "بدون شناسه"}]},
            {"product_id": 3}]}
    _, app = make(route="discover", discover=odd)
    out = ask(app, "یک کیف می‌خوام")
    assert out["answer"].count("قیمت نامعلوم") == 3 and out["trace"] == ["router:llm:discover", "discover:ok"]


def test_resolve_llm_failure_ends_in_failed_message():
    def llm(system, payload):
        if "route" in system and "Return exactly one JSON object: {\"route\"" in system:
            return {"route": "compare"}
        raise RuntimeError("down")
    _, app = make(llm_json=llm)
    out = ask(app, "دو محصول را مقایسه کن")
    assert out["answer"] == MSG_FAIL and out["trace"][-1] == "failed"


def test_resolve_ignores_non_list_products():
    modules, app = make(llm_json=lambda system, payload: {"products": "کیف دوشی", "focus": "price", "topic": ""})
    out = ask(app, "این‌ها را مقایسه کن")
    assert out["answer"] == MSG_NEED_TWO and modules.discover.calls == 0 and modules.compare.calls == 0


def test_ask_handles_none_and_non_text_questions():
    _, app = make(route="discover")
    assert ask(app, None)["answer"] == MSG_EMPTY
    assert ask(app, 123)["route"] == "discover"


def test_graph_crash_is_caught():
    class Broken:
        def invoke(self, state):
            raise RuntimeError("boom")
    out = ask(Broken(), "سؤال")
    assert out["answer"] == MSG_FAIL and out["trace"] == ["graph:error"]


def test_qa_uses_explicit_product_id_without_search():
    modules, app = make(route="qa")
    out = ask(app, "ایرادهای محصول 10489861 چیست؟")
    assert modules.discover.calls == 0 and "محصول 10489861" in out["answer"]


def test_qa_searches_by_extracted_name_and_shows_selected_product():
    seen = []

    def discover(text, k=5):
        seen.append(text)
        return {"status": "ok", "message": "", "results": [product(7, "کیف دوشی چرم")]}
    _, app = make(route="qa", discover=discover)
    out = ask(app, "ایرادهای پرتکرار کیف دوشی چیست؟")
    assert seen == ["کیف دوشی"] and "محصول انتخاب‌شده: کیف دوشی چرم (7)" in out["answer"]


def test_qa_falls_back_to_full_question_when_extraction_fails():
    seen = []

    def llm(system, payload):
        if '{"product": str}' in system:
            raise RuntimeError("down")
        return {"route": "qa"}

    def discover(text, k=5):
        seen.append(text)
        return {"status": "ok", "message": "", "results": [product(7)]}
    _, app = make(llm_json=llm, discover=discover)
    ask(app, "ایرادهای پرتکرار کیف دوشی چیست؟")
    assert seen == ["ایرادهای پرتکرار کیف دوشی چیست؟"]


def test_qa_falls_back_when_primary_fails_or_reports_error():
    def boom(pid, q):
        raise RuntimeError("down")
    fallback = Spy(lambda pid, q: {"status": "ok", "answer": "پاسخ جایگزین", "claims": []})
    _, app = make(route="qa", qa=boom, fallback_qa=fallback)
    out = ask(app, "ایرادهای کیف دوشی چیست؟")
    assert "پاسخ جایگزین" in out["answer"] and "qa:fallback:ok" in out["trace"]
    _, app = make(route="qa", qa=lambda pid, q: {"status": "llm_error", "answer": "", "claims": []}, fallback_qa=fallback)
    assert "پاسخ جایگزین" in ask(app, "ایرادهای کیف دوشی چیست؟")["answer"]


def test_qa_primary_success_does_not_call_fallback_and_double_failure_is_safe():
    fallback = Spy(lambda pid, q: {"status": "ok", "answer": "جایگزین", "claims": []})
    _, app = make(route="qa", fallback_qa=fallback)
    out = ask(app, "ایرادهای کیف دوشی چیست؟")
    assert fallback.calls == 0 and "qa:ok" in out["trace"]

    def boom(pid, q):
        raise RuntimeError("down")
    _, app = make(route="qa", qa=boom, fallback_qa=boom)
    assert ask(app, "ایرادهای کیف دوشی چیست؟")["answer"] == MSG_FAIL


def run_all():
    logging.disable(logging.CRITICAL)
    tests = [(name, fn) for name, fn in sorted(globals().items()) if name.startswith("test_")]
    for name, fn in tests:
        fn()
        print("PASS", name)
    print(f"{len(tests)} tests passed")


if __name__ == "__main__":
    run_all()
