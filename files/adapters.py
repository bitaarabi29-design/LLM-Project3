import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd

from notebook_loader import load_notebook_defs
from graph_app import Modules

logger = logging.getLogger(__name__)

DISCOVERY_NOTEBOOK = "Product_Discovery_Final.ipynb"
COMPARISON_NOTEBOOK = "Product_Comparison_Final.ipynb"
MANAGER_NOTEBOOK = "digikala_manager_agent_cleaned_2_4_1.ipynb"
MANAGER_BASE_LINE = 'Path(r"C:\\Users\\Asus\\Downloads\\digikala")'
API_URL = "https://193.93.169.12/v1"


def load_discovery(notebooks_dir, data_dir):
    os.environ["DISCOVERY_DATA_DIR"] = str(data_dir)
    os.environ["DISCOVERY_MODE"] = "real"
    ns = load_notebook_defs(Path(notebooks_dir) / DISCOVERY_NOTEBOOK, stop_at="EVAL_SUITE = [")
    return ns


def load_comparison(notebooks_dir, data_dir):
    return load_notebook_defs(
        Path(notebooks_dir) / COMPARISON_NOTEBOOK,
        stop_at="report = compare_products(",
        replacements={"DATA_DIR = Path('data/clean')": f"DATA_DIR = Path(r'{data_dir}')"},
    )


def load_manager(notebooks_dir, base_dir, client, model):
    return load_notebook_defs(
        Path(notebooks_dir) / MANAGER_NOTEBOOK,
        stop_at="تست‌های الزامی",
        skip_if_contains=("getpass(", "test_api_connection(client", "SELECT COUNT(*) FROM products"),
        replacements={MANAGER_BASE_LINE: f'Path(r"{base_dir}")'},
        namespace={"__name__": "notebook_module", "client": client, "MODEL": model},
    )


def discover_from_notebook(ns):
    def discover(text, k=5):
        out = ns["run_end_to_end"](text, k=k)
        results = [{
            "product_id": int(r["product_id"]), "title": r.get("title", ""), "price": r.get("price_toman"),
            "reason": r.get("reason", ""), "sample_comments": r.get("sample_comments", []),
        } for r in out["results"]]
        return {"status": out["status"], "message": out.get("message", ""), "results": results}
    return discover


def compare_from_notebook(ns, data_dir):
    def compare(ids, focus="overview", topic=""):
        report = ns["compare_products"](ids, mode="real", data_dir=Path(data_dir), focus=focus, topic=topic)
        return {"lines": ns["verdict_lines"](report), "report": report}
    return compare


def manager_from_notebook(ns):
    def run(question):
        return ns["run_agent"](question, verbose=False)

    def run_fallback(question):
        return ns["run_agent_fallback"](question, verbose=False)
    return run, run_fallback


class OverlapReranker:
    def predict(self, pairs):
        scores = []
        for query, text in pairs:
            q, t = set(str(query).split()), set(str(text).split())
            scores.append(len(q & t) / (len(q) or 1))
        return np.array(scores)


def load_reranker(name="BAAI/bge-reranker-v2-m3"):
    try:
        from sentence_transformers import CrossEncoder
        return CrossEncoder(name, max_length=512)
    except Exception:
        logger.warning("reranker %s could not be loaded; using word overlap instead", name)
        return OverlapReranker()


class LazyReviews:
    def __init__(self, owner):
        self.owner = owner

    def get(self, product_id, default=None):
        frame = self.owner.load_reviews(product_id)
        return default if frame is None else frame


class ParquetReviews:
    def __init__(self, data_dir, reranker, max_reviews=2000):
        self.comments_path = str(Path(data_dir) / "comments_clean.parquet")
        self.df = pd.read_parquet(Path(data_dir) / "products_clean.parquet", columns=["product_id", "title", "price"])
        self.reranker = reranker
        self.max_reviews = max_reviews
        self.by_product = LazyReviews(self)

    def load_reviews(self, product_id):
        import pyarrow.dataset as ds
        dataset = ds.dataset(self.comments_path, format="parquet")
        columns = ["comment_id", "title", "body", "advantages", "disadvantages", "rate"]
        columns = [c for c in columns if c in dataset.schema.names]
        id_type = str(dataset.schema.field("product_id").type)
        wanted = str(product_id) if "string" in id_type else int(product_id)
        table = dataset.to_table(columns=columns, filter=ds.field("product_id") == wanted)
        frame = table.to_pandas()
        if frame.empty:
            return None

        def text_of(row):
            parts = [row.get("title"), row.get("body")]
            if not any(isinstance(p, str) and p.strip() for p in parts):
                parts = [row.get("advantages"), row.get("disadvantages")]
            return ". ".join(str(p).strip() for p in parts if isinstance(p, str) and p.strip())

        out = pd.DataFrame({
            "review_id": frame["comment_id"], "rating": frame["rate"],
            "text": frame.apply(text_of, axis=1), "product_id": int(product_id) if "string" not in id_type else str(product_id),
        })
        out = out[out["text"].str.len() > 0].head(self.max_reviews)
        return out if len(out) else None


def qa_from_assistant(reviews, group_of, **answer_options):
    def qa(product_id, question):
        group = group_of.get(int(product_id))
        if group is None or pd.isna(group):
            return {"status": "no_reviews", "answer": "برای این محصول نظری ثبت نشده است.", "claims": []}
        try:
            row = reviews.row(int(group)) if callable(getattr(reviews, "row", None)) else None
            if row is not None and getattr(row, "n_comments", 1) == 0:
                return {"status": "no_reviews", "answer": "برای این کالا هنوز نظری با متن ثبت نشده است.", "claims": []}
            result = reviews.answer(int(group), question, **answer_options)
        except KeyError:
            return {"status": "no_reviews", "answer": "برای این محصول نظری ثبت نشده است.", "claims": []}
        if not isinstance(result, dict) or result.get("failed") or not result.get("answer"):
            return {"status": "llm_error", "answer": "", "claims": []}
        return {"status": "ok", "answer": result["answer"], "claims": [], "data": result}
    return qa


def load_assistant_qa(base_dir, api_key, products_path, limit=2.0, **answer_options):
    import sys

    from openai import OpenAI
    base = Path(base_dir)
    for folder in (base / "src" / "assistant", base / "src"):
        if str(folder) not in sys.path:
            sys.path.insert(0, str(folder))
    from llm import LLM
    from reviews import Reviews
    assistant = base / "data" / "assistant"
    (base / "cache").mkdir(exist_ok=True)
    client = OpenAI(base_url=API_URL, api_key=api_key, timeout=120, max_retries=0)
    llm = LLM(client, store=str(base / "cache" / "llm.sqlite"), limit=limit)
    columns = ["group", "title", "category", "n_ratings", "rating", "n_status", "recommend_pct", "n_comments"]
    items = pd.read_parquet(assistant / "items.parquet", dtype_backend="pyarrow", columns=columns)
    reviews = Reviews(str(assistant), llm, items)
    group_of = pd.read_parquet(products_path, columns=["product_id", "listing_group"]).set_index("product_id")["listing_group"]
    return qa_from_assistant(reviews, group_of, **answer_options)


def make_llm_json(client):
    from qa_engine import parse_json

    def call(system, payload):
        import json
        messages = [{"role": "system", "content": system.strip()},
                    {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]
        return parse_json(client.complete(messages))
    return call


def build_modules(notebooks_dir, data_dir, manager_base_dir, api_key, router_model="openai/gpt-4.1-mini",
                  qa_model="openai/gpt-4.1", manager_model="openai/gpt-4.1-mini", fallback_discover=None,
                  assistant_base_dir="auto", assistant_limit=2.0):
    from openai import OpenAI
    from simple_llm import LLMClient
    from qa_engine import ReviewQA

    os.environ["QBC13_API_KEY"] = api_key
    discovery = load_discovery(notebooks_dir, data_dir)
    comparison = load_comparison(notebooks_dir, data_dir)
    manager_client = OpenAI(api_key=api_key, base_url=API_URL, timeout=120)
    manager = load_manager(notebooks_dir, manager_base_dir, manager_client, manager_model)

    reviews = ParquetReviews(data_dir, load_reranker())
    own_qa = ReviewQA(reviews, client=LLMClient(model=qa_model, api_key=api_key))
    qa, fallback_qa, qa_source = own_qa.ask, None, "qa_engine"
    base = manager_base_dir if assistant_base_dir == "auto" else assistant_base_dir
    if base and (Path(base) / "src" / "assistant" / "reviews.py").is_file():
        try:
            qa = load_assistant_qa(base, api_key, Path(data_dir) / "products_clean.parquet", limit=assistant_limit)
            fallback_qa, qa_source = own_qa.ask, "assistant"
        except Exception:
            logger.warning("part 2 module in %s could not be loaded; using qa_engine instead", base, exc_info=True)
    manager_run, manager_fallback = manager_from_notebook(manager)
    return Modules(
        discover=discover_from_notebook(discovery),
        qa=qa,
        compare=compare_from_notebook(comparison, data_dir),
        manager=manager_run,
        llm_json=make_llm_json(LLMClient(model=router_model, api_key=api_key)),
        fallback_discover=fallback_discover,
        fallback_manager=manager_fallback,
        fallback_qa=fallback_qa,
        qa_source=qa_source,
    )
