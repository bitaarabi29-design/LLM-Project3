import os
import re

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

from nlu.normalizer import normalize

EMBED_MODEL = "BAAI/bge-m3"
RERANK_MODEL = "BAAI/bge-reranker-v2-m3"
CACHE_FILE = "doc_embs.npy"
CANDIDATES = 100
EVIDENCE_PER_PRODUCT = 3
MAX_REVIEWS_SCORED = 50
BAYES_M = 20


def tokenize(text):
    return re.findall(r"\w+", normalize(text).replace("\u200c", " "))


def rank_of(scores):
    return np.argsort(np.argsort(-scores))


class SearchEngine:
    def __init__(self, products, reviews):
        self.reviews = reviews.copy()
        stats = self.reviews.groupby("product_id")["rating"].agg(
            avg_rating="mean", n_reviews="count"
        )
        self.df = products.merge(stats, on="product_id", how="left").reset_index(drop=True)
        self.df["avg_rating"] = self.df["avg_rating"].fillna(0)
        self.df["n_reviews"] = self.df["n_reviews"].fillna(0)
        self.global_avg = self.reviews["rating"].mean()
        self.by_product = {pid: g for pid, g in self.reviews.groupby("product_id")}
        self.df["bayes"] = (
            self.df["n_reviews"] * self.df["avg_rating"] + BAYES_M * self.global_avg
        ) / (self.df["n_reviews"] + BAYES_M)
        self.df["text"] = [self.build_text(row) for row in self.df.itertuples()]
        self.df["category_norm"] = self.df["category"].fillna("").map(normalize)
        self.df["brand_norm"] = self.df["brand"].fillna("").map(normalize)
        self.embedder = SentenceTransformer(EMBED_MODEL)
        self.reranker = CrossEncoder(RERANK_MODEL, max_length=512)
        self.embs = self.load_embeddings()
        self.bm25 = BM25Okapi([tokenize(t) for t in self.df["text"]])

    def build_text(self, row):
        parts = [row.title, row.category, row.brand, getattr(row, "description", "")]
        group = self.by_product.get(row.product_id)
        if group is not None:
            longest = group["text"].fillna("").str.len().sort_values(ascending=False).index[:3]
            parts += [group.loc[i, "text"][:300] for i in longest]
        return normalize(" ".join(str(p) for p in parts if isinstance(p, str) and p))

    def load_embeddings(self):
        if os.path.exists(CACHE_FILE):
            embs = np.load(CACHE_FILE)
            if len(embs) == len(self.df):
                return embs
        embs = self.embedder.encode(
            self.df["text"].tolist(), normalize_embeddings=True, batch_size=32,
            show_progress_bar=True,
        )
        np.save(CACHE_FILE, embs)
        return embs

    def hard_mask(self, q, category):
        df = self.df
        mask = np.ones(len(df), dtype=bool)
        if category:
            mask &= df["category_norm"].str.contains(re.escape(normalize(category))).values
        if q.get("min_price") is not None:
            mask &= (df["price"] >= q["min_price"] if q["min_price_inclusive"]
                     else df["price"] > q["min_price"]).values
        if q.get("max_price") is not None:
            mask &= (df["price"] <= q["max_price"] if q["max_price_inclusive"]
                     else df["price"] < q["max_price"]).values
        include = [normalize(b).lower() for b in q["brand_include"]]
        if include:
            mask &= df["brand_norm"].str.lower().isin(include).values
        for b in q["brand_exclude"]:
            mask &= ~df["brand_norm"].str.lower().eq(normalize(b).lower()).values
        for c in q["hard_constraints"]:
            if c["attribute"] != "brand":
                continue
            if c.get("scope") and category and normalize(c["scope"]) not in normalize(category):
                continue
            mask &= df["brand_norm"].str.lower().eq(normalize(c["value"]).lower()).values
        return mask

    def query_text(self, q, category):
        parts = [q["normalized_query"], *q["search_phrases"]]
        if category:
            parts.append(category)
        return normalize(" ".join(parts))

    def weights(self, q):
        wanted = {p["attribute"] for p in q["soft_preferences"] + q["satisfaction_preferences"]}
        w_rating = 0.4 if "buyer_feedback" in wanted else 0.25
        w_price = 0.25 if "price" in wanted else 0.1
        return 1 - w_rating - w_price, w_rating, w_price

    def hybrid(self, text, idx):
        sem = self.embs[idx] @ self.embedder.encode(text, normalize_embeddings=True)
        kw = self.bm25.get_scores(tokenize(text))[idx]
        rrf = 1 / (60 + rank_of(sem)) + 1 / (60 + rank_of(kw))
        return idx[np.argsort(-rrf)[:CANDIDATES]]

    def evidence(self, pid, text):
        group = self.by_product.get(pid)
        if group is None:
            return []
        group = group.head(MAX_REVIEWS_SCORED)
        pairs = [[text, str(t)[:600]] for t in group["text"]]
        scores = self.reranker.predict(pairs)
        best = np.argsort(-scores)[:EVIDENCE_PER_PRODUCT]
        return [
            {"review_id": group.iloc[i]["review_id"], "text": group.iloc[i]["text"],
             "rating": float(group.iloc[i]["rating"]), "relevance": float(scores[i])}
            for i in best
        ]

    def search_category(self, q, category, k):
        idx = np.where(self.hard_mask(q, category))[0]
        if len(idx) == 0:
            return []
        text = self.query_text(q, category)
        idx = self.hybrid(text, idx)
        rerank = np.array(self.reranker.predict([[text, self.df["text"].iloc[i]] for i in idx]))
        rating = self.df["bayes"].values[idx] / 5
        prices = self.df["price"].values[idx]
        price_score = 1 - rank_of(prices) / max(len(idx) - 1, 1)
        w_rerank, w_rating, w_price = self.weights(q)
        final = w_rerank * rerank + w_rating * rating + w_price * price_score
        results = []
        for j in np.argsort(-final)[:k]:
            row = self.df.iloc[idx[j]]
            results.append({
                "product_id": row["product_id"], "title": row["title"],
                "category": row["category"], "brand": row["brand"],
                "price": float(row["price"]), "avg_rating": float(row["avg_rating"]),
                "n_reviews": int(row["n_reviews"]), "score": float(final[j]),
                "evidence": self.evidence(row["product_id"], text),
            })
        return results

    def search(self, q, k=10):
        if q["intent"] == "out_of_scope":
            return {"status": "out_of_scope", "message": "این درخواست مربوط به جست‌وجوی محصول نیست.",
                    "results": []}
        if q["needs_clarification"]:
            return {"status": "needs_clarification", "message": " ".join(q["ambiguities"]),
                    "results": []}
        categories = q["product_categories"] or [None]
        if q["multiple_products"] and len(categories) > 1:
            groups = {c: self.search_category(q, c, k) for c in categories}
            status = "ok" if any(groups.values()) else "empty"
            return {"status": status, "message": "", "results": groups}
        results = []
        for c in categories:
            results += self.search_category(q, c, k)
        results = sorted(results, key=lambda r: -r["score"])[:k]
        message = "" if results else "محصولی با این شرایط پیدا نشد."
        return {"status": "ok" if results else "empty", "message": message, "results": results}
