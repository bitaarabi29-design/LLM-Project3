import json
import re

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer

from normalizer import normalize

WORD = re.compile(r"\w+")


def tokens(text):
    # whole words only: "موز" must not match "آموزش"; a zwnj splits "کیف‌ها" into "کیف" and "ها"
    text = normalize(text, collapse_repeats=True) or ""
    return WORD.findall(text.lower().replace("‌", " "))


class BM25:
    def __init__(self, weights, vocabulary):
        self.weights = weights  # documents x words, already BM25-weighted
        self.vocabulary = vocabulary

    @classmethod
    def build(cls, documents, k1=1.2, b=0.75):
        vectorizer = CountVectorizer(analyzer=tokens, dtype=np.float32)
        tf = vectorizer.fit_transform(documents).tocsr()
        length = np.asarray(tf.sum(axis=1)).ravel()
        df = np.bincount(tf.indices, minlength=tf.shape[1])
        idf = np.log(1 + (tf.shape[0] - df + 0.5) / (df + 0.5))
        rows = np.repeat(np.arange(tf.shape[0]), np.diff(tf.indptr))
        norm = k1 * (1 - b + b * length[rows] / length.mean())
        tf.data = (idf[tf.indices] * tf.data * (k1 + 1) / (tf.data + norm)).astype(np.float32)
        vocabulary = {word: int(i) for word, i in vectorizer.vocabulary_.items()}
        return cls(tf.tocsc(), vocabulary)

    def scores(self, query):
        ids = [self.vocabulary[word] for word in tokens(query) if word in self.vocabulary]
        if not ids:
            return np.zeros(self.weights.shape[0], dtype=np.float32)
        return np.asarray(self.weights[:, ids].sum(axis=1)).ravel()

    def save(self, folder):
        sparse.save_npz(f"{folder}/bm25_weights.npz", self.weights)
        with open(f"{folder}/bm25_vocabulary.json", "w", encoding="utf-8") as f:
            json.dump(self.vocabulary, f, ensure_ascii=False)

    @classmethod
    def load(cls, folder):
        with open(f"{folder}/bm25_vocabulary.json", encoding="utf-8") as f:
            vocabulary = json.load(f)
        return cls(sparse.load_npz(f"{folder}/bm25_weights.npz").tocsc(), vocabulary)
