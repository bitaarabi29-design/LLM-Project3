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


def run_all():
    tests = [(name, fn) for name, fn in sorted(globals().items()) if name.startswith("test_")]
    for name, fn in tests:
        fn()
        print("PASS", name)
    print(f"{len(tests)} tests passed")


if __name__ == "__main__":
    run_all()
