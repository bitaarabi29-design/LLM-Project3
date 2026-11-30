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


def discover_from_engine(parse_query, engine):
    def discover(text, k=5):
        query = parse_query(text)
        out = engine.search(query, k=k)
        status = {"needs_clarification": "clarify", "out_of_scope": "out_of_scope"}.get(out["status"], out["status"])
        results = out["results"]
        if isinstance(results, dict):
            results = [r for group in results.values() for r in group]
        flat = [{
            "product_id": r["product_id"], "title": r["title"], "price": r.get("price"),
            "reason": "", "sample_comments": [
                {"comment_id": e["review_id"], "text": e["text"]} for e in r.get("evidence", [])],
        } for r in results]
        return {"status": status, "message": out.get("message", ""), "results": flat}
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
        table = dataset.to_table(columns=columns, filter=ds.field("product_id") == int(product_id))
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
            "text": frame.apply(text_of, axis=1), "product_id": int(product_id),
        })
        out = out[out["text"].str.len() > 0].head(self.max_reviews)
        return out if len(out) else None


def make_llm_json(client):
    from nlu.llm_client import Trace
    from qa_engine import parse_json

    def call(system, payload):
        import json
        messages = [{"role": "system", "content": system.strip()},
                    {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]
        return parse_json(client.complete(messages, Trace()))
    return call


def build_modules(notebooks_dir, data_dir, manager_base_dir, api_key, router_model="openai/gpt-4.1-mini",
                  qa_model="openai/gpt-4.1", manager_model="openai/gpt-4.1-mini", engine=None, parse_query=None):
    from openai import OpenAI
    from nlu.llm_client import QwenClient
    from qa_engine import ReviewQA

    os.environ["QBC13_API_KEY"] = api_key
    discovery = load_discovery(notebooks_dir, data_dir)
    comparison = load_comparison(notebooks_dir, data_dir)
    manager_client = OpenAI(api_key=api_key, base_url=API_URL)
    manager = load_manager(notebooks_dir, manager_base_dir, manager_client, manager_model)

    reviews = ParquetReviews(data_dir, load_reranker())
    qa = ReviewQA(reviews, client=QwenClient(model=qa_model))
    manager_run, manager_fallback = manager_from_notebook(manager)
    fallback = discover_from_engine(parse_query, engine) if engine is not None and parse_query else None
    return Modules(
        discover=discover_from_notebook(discovery),
        qa=lambda pid, question: qa.ask(pid, question),
        compare=compare_from_notebook(comparison, data_dir),
        manager=manager_run,
        llm_json=make_llm_json(QwenClient(model=router_model)),
        fallback_discover=fallback,
        fallback_manager=manager_fallback,
    )
