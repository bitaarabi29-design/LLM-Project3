import copy
import hashlib
import json
import os
import re
import sqlite3
import threading
import time

import numpy as np
import openai

# USD per 1M tokens (input, output, input repeated from a recent request), list prices of each company;
# a repeated prefix of at least 1,024 tokens is billed at the third price
PRICES = {
    "google/gemini-2.5-flash-lite": (0.10, 0.40, 0.01),
    "openai/gpt-4o-mini": (0.15, 0.60, 0.075),
    "openai/gpt-4.1-mini": (0.40, 1.60, 0.10),
    "openai/gpt-4.1": (2.00, 8.00, 0.50),
    "openai/text-embedding-3-small": (0.02, 0.0, 0.02),
}


# if a model keeps failing, the same request goes to a model of another company; flash-lite's goes to gpt-4.1-mini,
# which found far more of the evidence than gpt-4o-mini in notebook 13 (recall 0.63 against 0.28)
FALLBACK = {"google/gemini-2.5-flash-lite": "openai/gpt-4.1-mini", "openai/gpt-4o-mini": "google/gemini-2.5-flash-lite",
            "openai/gpt-4.1-mini": "google/gemini-2.5-flash-lite"}
ROOM = 8000  # the largest reply asked for

CHARS_PER_TOKEN = 2  # fewer than in Persian text (about 2.7), so the estimate before a request is never too low


class APIStopped(RuntimeError):
    """No more requests should be sent: the key is refused, its budget is spent, or this run reached its limit."""


def cost(model, tokens_in, tokens_out, tokens_cached=0):
    price_in, price_out, price_cached = PRICES.get(model, (0.0, 0.0, 0.0))
    return ((tokens_in - tokens_cached) * price_in + tokens_cached * price_cached + tokens_out * price_out) / 1e6


class LLM:
    # one place for every API call: answers are cached, failures are retried, spending is capped, and every call is logged.
    # With a store file, every answer is also kept on disk: running a notebook again sends no request for what was
    # already answered, costs nothing, and logs the same tokens and seconds as the first time.

    def __init__(self, client, store=None, limit=None):
        self.client, self.limit = client, limit
        self.log, self.cache = [], {}
        self.store, self.lock = None, threading.Lock()
        self.local = threading.local()  # local.tag marks the calls of one task, when tasks run in parallel
        if store:
            os.makedirs(os.path.dirname(store) or ".", exist_ok=True)
            self.store = sqlite3.connect(store, check_same_thread=False)
            self.store.execute("CREATE TABLE IF NOT EXISTS answers (key TEXT PRIMARY KEY, value TEXT)")
            self.store.execute("CREATE TABLE IF NOT EXISTS vectors (key TEXT PRIMARY KEY, vector BLOB, tokens REAL, seconds REAL)")

    def __del__(self):
        if getattr(self, "store", None):
            self.store.close()

    @property
    def spent(self):
        return sum(r["spent"] for r in self.log)

    def _record(self, step, model, tokens_in, tokens_out, seconds, source="api", error=None, detail=None, tokens_cached=0):
        # source: api (a request was sent), store (the answer of an earlier run), memory (asked before in this run);
        # tokens_cached: input tokens the company billed at the lower price for a repeated prefix
        usd = cost(model, tokens_in, tokens_out, tokens_cached)
        self.log.append({"step": step, "model": model, "tokens_in": tokens_in, "tokens_cached": tokens_cached, "tokens_out": tokens_out,
                         "seconds": seconds, "usd": usd, "cached": source == "memory", "source": source,
                         "spent": usd if source == "api" else 0.0, "error": error, "detail": detail, "tag": getattr(self.local, "tag", None)})

    @staticmethod
    def _detail(error):
        # the API's message, without anything that looks like a key
        return re.sub(r"sk-\S+", "sk-***", str(error))[:300]

    def _check(self, model, chars, max_tokens):
        # stop before a request that could take this run past its limit
        worst = cost(model, chars / CHARS_PER_TOKEN, max_tokens)
        if self.limit is not None and self.spent + worst > self.limit:
            raise APIStopped(f"this run may spend USD {self.limit}; USD {self.spent:.3f} is spent and the next request may cost {worst:.4f}")

    def _stop_if_fatal(self, error):
        # a refused key or a spent budget does not get better with retries or another model
        if isinstance(error, (openai.AuthenticationError, openai.PermissionDeniedError)) or "budget" in str(error).lower():
            raise APIStopped(self._detail(error)) from None

    def _key(self, *parts):
        return hashlib.sha256(json.dumps(parts, ensure_ascii=False).encode()).hexdigest()

    def _fetch(self, table, columns, key):
        with self.lock:
            return self.store.execute(f"SELECT {columns} FROM {table} WHERE key = ?", (key,)).fetchone()

    def _save(self, table, rows):
        with self.lock:
            self.store.executemany(f"INSERT OR REPLACE INTO {table} VALUES ({', '.join('?' * len(rows[0]))})", rows)
            self.store.commit()

    def json(self, model, system, user, step, max_tokens=400):
        # the JSON object in the model's reply; the model is tried twice, then a model of another company once;
        # a reply cut at max_tokens is asked again with twice the room, since the same request would be cut again
        key = (model, system, user)
        if key in self.cache:
            self._record(step, model, 0, 0, 0.0, source="memory")
            return copy.deepcopy(self.cache[key])
        stored = self.store and self._fetch("answers", "value", self._key(*key))
        value = json.loads(stored[0]) if stored else None
        if value and (value["attempts"][-1]["model"] == model or value.get("kept")):  # other fallback answers are asked again
            for attempt in value["attempts"]:  # the same log as the run that asked
                self._record(step, **attempt, source="store")
            self.cache[key] = value["answer"]
            return copy.deepcopy(value["answer"])

        attempts, room, capped = [], max_tokens, False
        for name in [model, model, FALLBACK.get(model)]:
            if name is None or (capped and name == model):  # a reply cut with the largest room would be cut again
                continue
            self._check(name, len(system) + len(user), room)
            t0 = time.time()
            try:
                response = self.client.chat.completions.create(
                    model=name, temperature=0, max_tokens=room,
                    messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
            except openai.OpenAIError as error:
                attempts.append({"model": name, "tokens_in": 0, "tokens_out": 0, "seconds": time.time() - t0,
                                 "error": type(error).__name__, "detail": self._detail(error)})
                self._record(step, **attempts[-1])
                self._stop_if_fatal(error)
                time.sleep(20 if isinstance(error, openai.RateLimitError) else 1)  # rate limits count tokens per minute
                continue
            usage, choice = response.usage, response.choices[0]
            found = re.search(r"\{.*\}", choice.message.content or "", re.S)
            try:
                answer = json.loads(found.group(0))
            except (AttributeError, ValueError):
                answer = None
            problem = "reply cut at max_tokens" if getattr(choice, "finish_reason", None) == "length" else "no JSON in reply"
            repeated = getattr(getattr(usage, "prompt_tokens_details", None), "cached_tokens", None) or 0
            attempts.append({"model": name, "tokens_in": usage.prompt_tokens if usage else 0, "tokens_cached": repeated,
                             "tokens_out": usage.completion_tokens if usage else 0, "seconds": time.time() - t0,
                             "error": None if isinstance(answer, dict) else problem, "detail": None})
            self._record(step, **attempts[-1])
            if isinstance(answer, dict):
                self.cache[key] = copy.deepcopy(answer)
                # kept: the requested model's answer, or the fallback's when the requested model's reply was too long even
                # with the largest room, which would happen again; after other failures (a lost connection) it is asked again
                kept = name != model and capped
                if self.store and (name == model or kept):
                    self._save("answers", [(self._key(*key), json.dumps({"answer": answer, "attempts": attempts, "kept": kept},
                                                                        ensure_ascii=False))])
                return answer
            if problem == "reply cut at max_tokens":
                capped = room >= ROOM
                room = min(room * 2, ROOM)
        return None

    def embed(self, model, texts, dims, step="embedding", batch=256):
        # one unit-length vector per text, asked for in requests of up to 256 texts (the API's limit); None if a request fails three times
        missing = [t for t in dict.fromkeys(texts) if (model, t, dims) not in self.cache]
        if not missing:
            self._record(step, model, 0, 0, 0.0, source="memory")
        if self.store and missing:
            rows = {t: self._fetch("vectors", "vector, tokens, seconds", self._key(model, dims, t)) for t in missing}
            found = {t: row for t, row in rows.items() if row}
            for text, (vector, _, _) in found.items():
                self.cache[(model, text, dims)] = np.frombuffer(vector, dtype=np.float32)
            if found:
                self._record(step, model, round(sum(r[1] for r in found.values())), 0, sum(r[2] for r in found.values()), source="store")
            missing = [t for t in missing if t not in found]

        for start in range(0, len(missing), batch):
            part = missing[start:start + batch]
            for attempt in range(3):
                self._check(model, sum(map(len, part)), 0)
                t0 = time.time()
                try:
                    response = self.client.embeddings.create(model=model, input=part, dimensions=dims)
                except openai.OpenAIError as error:
                    self._record(step, model, 0, 0, time.time() - t0, error=type(error).__name__, detail=self._detail(error))
                    self._stop_if_fatal(error)
                    time.sleep(1)
                    continue
                seconds, size, rows = time.time() - t0, sum(map(len, part)), []
                for item in response.data:  # the reply says which text each vector belongs to
                    text = part[item.index]
                    vector = np.array(item.embedding, dtype=np.float32)
                    self.cache[(model, text, dims)] = vector = vector / np.linalg.norm(vector)
                    share = len(text) / size if size else 1 / len(part)  # each text keeps its share of the request's tokens and seconds
                    rows.append((self._key(model, dims, text), vector.tobytes(), response.usage.total_tokens * share, seconds * share))
                if self.store and rows:
                    self._save("vectors", rows)
                self._record(step, model, response.usage.total_tokens, 0, seconds)
                break
            else:
                return None
        return np.vstack([self.cache[(model, t, dims)] for t in texts])
