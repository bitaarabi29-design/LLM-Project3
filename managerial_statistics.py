"""CPU-only statistical reports for the cleaned Digikala Parquet files."""

from __future__ import annotations

import atexit
import os
from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

CLEAN_DIR = Path("/content/drive/MyDrive/digikala/data/clean")
CATEGORY_FIELDS = ("category", "category1", "category2", "sub_category")
Category = str | Mapping[str, str]
_PRODUCT_FIELDS = ("product_id", "title", "brand", *CATEGORY_FIELDS)
_COMMENT_FIELDS = ("product_id", "recommendation_status", "rate")
_COUNTS = (
    "total_comments", "recommended_count", "not_recommended_count",
    "no_idea_count", "missing_recommendation_count", "valid_recommendation_count",
    "rated_comments",
)


@dataclass
class BrandComparison:
    """rankings is limited and screened; coverage includes the whole category."""

    rankings: pd.DataFrame
    coverage: pd.DataFrame


def _integer(name, value, minimum):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}.")
    return int(value)


def _field(name):
    if name not in CATEGORY_FIELDS:
        raise ValueError(f"Unknown category field {name!r}. Choose from {CATEGORY_FIELDS}.")
    return name


def _filter(category):
    if isinstance(category, str):
        category = {"category": category}
    if not isinstance(category, Mapping) or not category:
        raise ValueError("Use a category name or a nonempty mapping of category fields to names.")
    terms, values = [], []
    for key, value in category.items():
        key = _field(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{key} needs a nonblank string value.")
        terms.append(f'p."{key}" = ?')
        values.append(value)
    return " AND ".join(terms), values


def _inspect(path, required):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing Parquet file: {path}. Check the Drive mount and clean directory.")
    try:
        with pq.ParquetFile(path) as file:
            schema = file.schema_arrow
            rows = file.metadata.num_rows
    except (OSError, pa.ArrowException) as exc:
        raise ValueError(f"Cannot read the Parquet footer of {path}: {exc}") from exc
    missing = set(required).difference(schema.names)
    if missing:
        raise ValueError(f"{path.name} is missing required columns: {', '.join(sorted(missing))}")
    return path, rows, schema.field("product_id").type


def _id_type(dtype):
    if pa.types.is_dictionary(dtype):
        dtype = dtype.value_type
    if pa.types.is_integer(dtype):
        return "integer"
    if pa.types.is_string(dtype) or pa.types.is_large_string(dtype):
        return "text"
    return str(dtype)


# Divide only after pooling counts/sums, so products with few votes have no extra weight.
_METRICS = """
    100.0 * recommended_count / NULLIF(valid_recommendation_count, 0) AS recommendation_pct,
    100.0 * valid_recommendation_count / NULLIF(total_comments, 0) AS recommendation_coverage_pct,
    rating_sum / NULLIF(rated_comments, 0) AS avg_review_rating
"""
_BOUNDS = """
    wilson_pct(recommended_count, valid_recommendation_count, -1) AS wilson_low_pct,
    wilson_pct(recommended_count, valid_recommendation_count,  1) AS wilson_high_pct
"""
# Wilson score interval for a binomial proportion, expressed in percent.
# The explicit endpoints also prevent floating-point noise from breaking exact ties.
_WILSON_SQL = """
    CREATE TEMP MACRO wilson_pct(k, n, side) AS (
        CASE WHEN n = 0 THEN NULL
             WHEN side = -1 AND k = 0 THEN 0.0
             WHEN side = 1 AND k = n THEN 100.0
             ELSE 100.0 * (k + 1.959963984540054^2 / 2.0
                 + side * 1.959963984540054 * sqrt(k * (1.0 - k::DOUBLE / n)
                                                   + 1.959963984540054^2 / 4.0))
                 / (n + 1.959963984540054^2)
        END
    )
"""


class ManagerialStatistics:
    """One read-only input snapshot and a local, reusable per-product comment rollup.

    Use one session per caller/thread and keep the input files fixed during its life.
    Use as a context manager to release the DuckDB connection and temporary storage.
    """

    def __init__(self, products_path=CLEAN_DIR / "products_clean.parquet",
                 comments_path=CLEAN_DIR / "comments_clean.parquet"):
        products, self.product_rows, product_type = _inspect(products_path, _PRODUCT_FIELDS)
        comments, self.comment_rows, comment_type = _inspect(comments_path, _COMMENT_FIELDS)
        self._temp = TemporaryDirectory(prefix="digikala-stats-")
        self._db = None
        try:
            self._db = duckdb.connect(config={
                "threads": 2, "memory_limit": "1GB", "temp_directory": self._temp.name,
                "preserve_insertion_order": False,
            })
            self._db.read_parquet(str(products)).create_view("product_file")
            self._db.read_parquet(str(comments)).create_view("comment_file")
            # Preserve exact text identifiers (including leading zeroes) in mixed-type files.
            key = "product_id" if _id_type(product_type) == _id_type(comment_type) else "CAST(product_id AS VARCHAR)"
            self._prepare(key)
        except BaseException:
            self.close()
            raise

    def _prepare(self, key):
        db = self._db
        db.execute(rf"""
            CREATE TEMP VIEW products AS
            SELECT {', '.join(_PRODUCT_FIELDS)}, {key} AS join_id,
                   CASE WHEN brand IS NULL OR regexp_full_match(brand, '[\s\p{{Z}}]*')
                        THEN NULL ELSE brand END AS report_brand
            FROM product_file
        """)
        if db.execute("""
            SELECT EXISTS(SELECT 1 FROM products GROUP BY join_id
                          HAVING join_id IS NULL OR count(*) > 1)
        """).fetchone()[0]:
            raise ValueError("Product IDs must be unique and non-null for a one-to-one statistics join.")

        db.execute(f"""
            CREATE TEMP TABLE feedback AS
            SELECT {key} AS join_id, count(*) AS total_comments,
                   count(*) FILTER (WHERE recommendation_status = 'recommended') AS recommended_count,
                   count(*) FILTER (WHERE recommendation_status = 'not_recommended') AS not_recommended_count,
                   count(*) FILTER (WHERE recommendation_status = 'no_idea') AS no_idea_count,
                   count(*) FILTER (WHERE recommendation_status IS NULL) AS missing_recommendation_count,
                   recommended_count + not_recommended_count AS valid_recommendation_count,
                   count(rating) AS rated_comments, sum(rating) AS rating_sum
            FROM (
                SELECT product_id, recommendation_status,
                       CASE WHEN isfinite(try_cast(rate AS DOUBLE))
                            THEN try_cast(rate AS DOUBLE) END AS rating
                FROM comment_file
            ) AS reviews
            GROUP BY 1
        """)
        if db.execute("""
            SELECT EXISTS(SELECT 1 FROM feedback
                          WHERE total_comments <> valid_recommendation_count
                                + no_idea_count + missing_recommendation_count)
        """).fetchone()[0]:
            raise ValueError("Unexpected recommendation_status. Expected recommended, not_recommended, no_idea or NULL.")
        if db.execute("""
            SELECT EXISTS(SELECT 1 FROM feedback f ANTI JOIN products p USING (join_id))
        """).fetchone()[0]:
            raise ValueError("At least one comment product_id is null or absent from the product catalog.")
        db.execute(_WILSON_SQL)

    def __enter__(self):
        self._connection()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def close(self):
        if self._db is not None:
            self._db.close()
            self._db = None
        self._temp.cleanup()

    def _connection(self):
        if self._db is None:
            raise RuntimeError("Statistics session is closed. Open a new ManagerialStatistics session.")
        return self._db

    def dataset_summary(self) -> pd.DataFrame:
        """One row of observed snapshot totals, including the four recommendation buckets."""
        sums = ", ".join(f"coalesce(sum({c}), 0)::BIGINT AS {c}" for c in _COUNTS)
        return self._connection().execute(f"""
            SELECT (SELECT count(*) FROM products) AS total_products,
                   (SELECT count(*) FROM products WHERE report_brand IS NULL) AS missing_brand_products,
                   count(*) AS products_with_comments, {sums}
            FROM feedback
        """).df()

    def list_categories(self, field="category", limit=20) -> pd.DataFrame:
        """Observed nonblank values, largest comment volume first, for choosing exact filters."""
        field = _field(field)
        limit = _integer("limit", limit, 1)
        return self._connection().execute(f"""
            SELECT p."{field}" AS category_value, count(*) AS total_products,
                   coalesce(sum(total_comments), 0)::BIGINT AS total_comments
            FROM products p LEFT JOIN feedback USING (join_id)
            WHERE p."{field}" IS NOT NULL AND trim(p."{field}") <> ''
            GROUP BY 1 ORDER BY total_comments DESC, total_products DESC, category_value LIMIT ?
        """, [limit]).df()

    def get_problematic_products(self, category: Category, min_comments=50,
                                 min_valid_votes=30, limit=20) -> pd.DataFrame:
        """Screen by support and upper Wilson bound against the other category products."""
        predicate, values = _filter(category)
        min_comments = _integer("min_comments", min_comments, 0)
        min_valid_votes = max(1, _integer("min_valid_votes", min_valid_votes, 0))
        limit = _integer("limit", limit, 1)
        order = "wilson_high_pct ASC, recommendation_pct ASC, valid_recommendation_count DESC, join_id ASC"
        result = self._connection().execute(f"""
            WITH selected AS MATERIALIZED (
                SELECT f.* FROM products p JOIN feedback f USING (join_id) WHERE {predicate}
            ), totals AS (
                SELECT sum(recommended_count) AS yes_votes, sum(valid_recommendation_count) AS votes
                FROM selected
            ), candidates AS (
                SELECT s.*, {_METRICS}, {_BOUNDS},
                       (votes - valid_recommendation_count)::BIGINT AS peer_valid_votes,
                       100.0 * (yes_votes - recommended_count)
                           / NULLIF(votes - valid_recommendation_count, 0) AS peer_recommendation_pct
                FROM selected s CROSS JOIN totals
                WHERE total_comments >= ? AND valid_recommendation_count >= ?
            ), shortlisted AS (
                SELECT * FROM candidates WHERE peer_valid_votes >= ? AND wilson_high_pct < peer_recommendation_pct
                ORDER BY {order} LIMIT ?
            )
            SELECT p.product_id, p.title, {', '.join('p.' + f for f in CATEGORY_FIELDS)},
                   p.report_brand AS brand, s.* EXCLUDE (join_id, rating_sum)
            FROM shortlisted s JOIN products p USING (join_id) ORDER BY {order}
        """, [*values, min_comments, min_valid_votes, min_valid_votes, limit]).df()
        result.insert(0, "rank", range(1, len(result) + 1))
        return result

    def compare_brands(self, category: Category, min_comments=50, limit=20) -> BrandComparison:
        """Rank known brands by lower Wilson bound. Coverage includes all products and comments."""
        predicate, values = _filter(category)
        min_comments = _integer("min_comments", min_comments, 0)
        limit = _integer("limit", limit, 1)
        db = self._connection()
        totals = ", ".join(f"coalesce(sum(f.{c}), 0)::BIGINT AS {c}" for c in _COUNTS)
        db.execute(f"""
            CREATE OR REPLACE TEMP TABLE brand_totals AS
            SELECT p.report_brand AS brand, count(*) AS total_products,
                   count(f.join_id) AS products_with_comments, {totals}, sum(f.rating_sum) AS rating_sum
            FROM products p LEFT JOIN feedback f USING (join_id)
            WHERE {predicate} GROUP BY p.report_brand
        """, values)
        rankings = db.execute(f"""
            SELECT * EXCLUDE (rating_sum), {_METRICS}, {_BOUNDS}
            FROM brand_totals WHERE brand IS NOT NULL AND total_comments >= ?
                 AND valid_recommendation_count > 0
            ORDER BY wilson_low_pct DESC, recommendation_pct DESC,
                     valid_recommendation_count DESC, brand ASC LIMIT ?
        """, [min_comments, limit]).df()
        rankings.insert(0, "rank", range(1, len(rankings) + 1))

        counts = ("total_products", "products_with_comments", *_COUNTS)
        pooled = ", ".join(f"coalesce(sum(b.{c}), 0)::BIGINT AS {c}" for c in counts)
        coverage = db.execute(f"""
            WITH coverage_counts AS (
                SELECT g.brand_group, {pooled}, sum(b.rating_sum) AS rating_sum
                FROM (VALUES ('known'), ('missing')) g(brand_group)
                LEFT JOIN brand_totals b ON (g.brand_group = 'missing') = (b.brand IS NULL)
                GROUP BY g.brand_group
            )
            SELECT * EXCLUDE (rating_sum), {_METRICS},
                   100.0 * total_products / NULLIF(sum(total_products) OVER (), 0) AS product_share_pct,
                   100.0 * total_comments / NULLIF(sum(total_comments) OVER (), 0) AS comment_share_pct,
                   100.0 * valid_recommendation_count / NULLIF(sum(valid_recommendation_count) OVER (), 0)
                       AS valid_vote_share_pct
            FROM coverage_counts ORDER BY brand_group
        """).df()
        return BrandComparison(rankings, coverage)


_default_session = None


def _default():
    global _default_session
    if _default_session is None:
        directory = Path(os.environ.get("DIGIKALA_CLEAN_DIR", CLEAN_DIR))
        _default_session = ManagerialStatistics(directory / "products_clean.parquet",
                                               directory / "comments_clean.parquet")
    return _default_session


def close_default():
    """Release the module-level session. The next report reopens the inputs."""
    global _default_session
    if _default_session is not None:
        _default_session.close()
        _default_session = None


atexit.register(close_default)


def get_problematic_products(category: Category, min_comments=50, min_valid_votes=30, limit=20) -> pd.DataFrame:
    """Return screened products from the default clean directory, in priority order."""
    return _default().get_problematic_products(category, min_comments, min_valid_votes, limit)


def compare_brands(category: Category, min_comments=50, limit=20) -> BrandComparison:
    """Return named-brand rankings and whole-category brand coverage from the default directory."""
    return _default().compare_brands(category, min_comments, limit)
