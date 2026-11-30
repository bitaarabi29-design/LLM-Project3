# ۱. بررسی معماری فعلی پروژه

## داده

پری‌پراس در سه نوتبوک انجام شده (`01_products_preprocessing`، `02_comments_preprocessing`، `03_eda`) و خروجی آن دو فایل Parquet است. همه‌ی بخش‌ها باید از همین دو فایل بخوانند.

| فایل | ستون‌های مهم |
|---|---|
| `products_clean.parquet` | `product_id`، `title`، `category`، `category1`، `category2`، `sub_category`، `brand`، `seller`، `price` (تومان)، `rate` (۰ تا ۵)، `rate_count`، `is_fake`، `price_outlier`، `listing_group` |
| `comments_clean.parquet` | `comment_id`، `product_id`، `title`، `body`، `advantages`، `disadvantages`، `pros`، `cons`، `rate`، `recommendation_status`، `is_buyer`، `likes`، `dislikes`، `year` |

نکته‌های پری‌پراس که روی همه‌ی بخش‌ها اثر دارند:

- `price` به تومان تبدیل شده و `0` به NaN رفته است.
- `rate` محصول به مقیاس ۰ تا ۵ آمده و مقدار نامعتبر NaN است. پس میانگین امتیاز هر محصول ممکن است خالی باشد.
- `brand` برای کالای بی‌برند NaN است (برچسب «متفرقه» حذف شده).
- `recommendation_status` برای غیرخریدارها NaN است.

## ماژول‌های موجود

| بخش | ماژول | تابع ورودی | خروجی | وابستگی |
|---|---|---|---|---|
| ۱ جست‌وجو | `Product_Discovery_Final.ipynb` | `run_end_to_end(q, k)` | `status` (`ok`/`empty`/`clarify`)، `message`، `results` (با دلیل و نظرهای نمونه) | Parquet، LLM اختیاری برای پرسش‌های پیچیده |
| ۱ جست‌وجو (جایگزین) | `nlu` + `search_engine.py` | `parse_query` و `engine.search` | همان قالب بالا | API، embedding و reranker |
| ۲ پرسش و پاسخ | `qa_engine.py` (`ReviewQA`) | `ask(product_id, question)` | `answer`، `claims` با `review_id`، `stats` | LLM، reranker |
| ۳ مقایسه | `Product_Comparison_Final.ipynb` | `compare_products(ids, focus, topic, ...)` و `verdict_lines` | گزارش ساخت‌یافته و جمله‌های نتیجه | فقط Parquet، بدون LLM |
| ۴ تحلیل مدیران | `digikala_manager_agent_*.ipynb` | `run_agent(question)` | متن فارسی | DuckDB، API، ۶ ابزار |

## مشکل‌های یکپارچه‌سازی که پیدا شد

1. **ماژول‌ها نوتبوک‌اند، نه فایل پایتون.** توابع فقط داخل نوتبوک هستند و بالای آن‌ها کد اجرایی (تست، ارزیابی، `getpass`) قرار دارد. پس نمی‌شود مستقیم import کرد.
2. **وضعیت سراسری (global).** Discovery کاتالوگ را در متغیر `active`، Manager کلاینت و اتصال DuckDB را در `client` و `con` و حافظه‌ی `AGENT_MEMORY` نگه می‌دارند.
3. **مسیر ثابت ویندوز** در نوتبوک Manager (`C:\Users\Asus\Downloads\digikala`).
4. **دو سبک کلاینت LLM:** Manager مستقیم از OpenAI SDK استفاده می‌کند، `nlu` از `QwenClient`.
5. **نوع `product_id`:** در Manager رشته است و در Discovery و Comparison عدد صحیح.
6. **بخش ۲ روی داده‌ی واقعی ماژولی نداشت.** `ReviewQA` روی DataFrame داخل حافظه کار می‌کرد و برای شش میلیون نظر نمی‌شد.
7. **دو پیاده‌سازی برای بخش ۱** (Discovery و `nlu` + `search_engine`) با دو قالب خروجی متفاوت.
8. **Comparison فقط شناسه می‌گیرد،** نه نام محصول. کاربر نام می‌گوید.

## نتیجه

یک لایه‌ی هماهنگ‌کننده لازم است که (الف) سؤال را به بخش درست بفرستد، (ب) نام محصول را به شناسه تبدیل کند، (ج) خرابی یک بخش را مدیریت کند و (د) بخش‌ها را بدون بازنویسی‌شان به هم وصل کند. این همان کار LangGraph است (فایل‌های `02` تا `06`).
