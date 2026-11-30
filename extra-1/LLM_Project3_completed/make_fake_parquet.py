import random
from pathlib import Path

import numpy as np
import pandas as pd

TYPES = {
    ("کیف و کوله", "کیف دوشی"): ["کیف دوشی زنانه", "کیف دوشی مردانه", "کیف دوشی چرم"],
    ("کیف و کوله", "کوله پشتی"): ["کوله پشتی مسافرتی", "کوله پشتی دانشجویی", "کوله پشتی لپ تاپ"],
    ("لوازم جانبی", "هدفون"): ["هدفون بی سیم", "هدفون گیمینگ", "هدفون ورزشی"],
    ("پوشاک", "کفش"): ["کفش ورزشی", "کفش پیاده روی", "کتونی دونده"],
}
BRANDS = ["الف", "ب", "پ", "ت", None]
POS = ["جنسش عالیه", "کیفیت خوبی داره", "برای استفاده روزمره مناسبه", "خیلی راحته"]
NEG = ["زود خراب شد", "کیفیتش پایینه", "اندازه‌اش با توضیحات فرق داشت", "پیشنهاد نمی‌کنم"]


def make_fake_parquet(folder, n_per_type=12, seed=1):
    rng = random.Random(seed)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    products, comments = [], []
    pid, cid = 10_000_001, 1
    for (cat1, sub), names in TYPES.items():
        for _ in range(n_per_type):
            title = f"{rng.choice(names)} مدل {rng.randint(100, 999)}"
            n_comments = rng.randint(0, 40)
            quality = rng.uniform(2.5, 4.8)
            ratings = []
            for _ in range(n_comments):
                rate = float(min(5, max(1, round(rng.gauss(quality, 1)))))
                ratings.append(rate)
                good = rate >= 4
                status = rng.choice(["recommended", "recommended", "no_idea"]) if good else rng.choice(["not_recommended", "no_idea"])
                comments.append({
                    "comment_id": cid, "product_id": pid,
                    "title": rng.choice(["عالی", "خوب", "متوسط", "بد"]),
                    "body": rng.choice(POS if good else NEG),
                    "advantages": None, "disadvantages": None, "pros": None, "cons": None,
                    "rate": rate, "recommendation_status": status,
                    "is_buyer": rng.random() < 0.7, "likes": rng.randint(0, 5), "dislikes": rng.randint(0, 2),
                    "seller_title": None, "seller_code": None, "true_to_size_rate": None,
                    "created_at": "۱۰ مهر ۱۴۰۲", "date": pd.Timestamp("2023-10-02"), "year": 1402,
                })
                cid += 1
            products.append({
                "product_id": pid, "title": title, "sub_category": sub, "category1": cat1,
                "category2": sub, "category": sub, "brand": rng.choice(BRANDS), "seller": "فروشنده",
                "price": float(round(rng.uniform(100_000, 5_000_000), -3)), "min_price_last_month": np.nan,
                "rate": round(float(np.mean(ratings)), 2) if ratings else np.nan,
                "rate_count": len(ratings), "is_fake": False, "price_outlier": False, "listing_group": pid,
            })
            pid += 1
    pd.DataFrame(products).to_parquet(folder / "products_clean.parquet", index=False)
    pd.DataFrame(comments).to_parquet(folder / "comments_clean.parquet", index=False)
    return folder
