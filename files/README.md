# پیاده‌سازی LangGraph برای پروژه‌ی دستیار خرید دیجی‌کالا

## ساختار پوشه

```
LLM-Project3/
├── Product_Discovery_Final.ipynb              (بخش ۱، همکاران)
├── Product_Comparison_Final.ipynb             (بخش ۳، همکاران)
├── digikala_manager_agent_cleaned_2_4_1.ipynb (بخش ۴، همکاران)
├── graph_app.py            گراف، State، مسیریابی، مدیریت خطا
├── adapters.py             اتصال ماژول‌ها به گراف و بخش ۲ روی Parquet
├── notebook_loader.py      اجرای فقط بخش تعریف تابع نوتبوک‌ها
├── qa_engine.py            بخش ۲، نسخه‌ی جایگزین (اگر ماژول همکاران خراب شد)
├── simple_llm.py           کلاینت ساده‌ی API (جایگزین nlu)
├── make_fake_parquet.py    داده‌ی ساختگی با ستون‌های واقعی برای تست
├── test_graph.py           ۲۴ تست سناریو
├── test_integration.py     تست اتصال به کد واقعی همکاران
├── graph_demo.ipynb        اجرا روی داده‌ی واقعی
├── api_key.txt             (خودتان بسازید؛ در .gitignore باشد)
└── docs/                   مستندات (۰۱ تا ۰۶)
```

## بخش ۲ (پرسش و پاسخ همکاران)

گراف بخش ۲ همکاران را خودکار پیدا می‌کند، اگر در پوشه‌ی پروژه‌ی دیجی‌کالا (همان که `data/clean` در آن است) این‌ها باشد:

```
digikala/
├── src/assistant/llm.py          (کلاس LLM)
├── src/assistant/reviews.py      (کلاس Reviews)
├── src/assistant/search.py و bm25.py   (وابستگی‌های همان ماژول)
└── data/assistant/items.parquet و comments.parquet   (خروجی نوتبوک 10_assistant_data)
```

نوتبوک‌های `10_assistant_data` و `13_assistant_reviews` در زمان اجرای گراف لازم نیستند؛ فقط فایل‌هایی که می‌سازند. فایل `src/normalizer.py` (که نوتبوک `01_products_preprocessing` می‌نویسد) هم باید در همان `src` باشد، چون `bm25.py` و `reviews.py` آن را import می‌کنند. تنظیم‌های روش نهایی (مدل، بدون بررسی دوم، کنار گذاشتن نظرهای کلی) از خود `reviews.py` گرفته می‌شود، نه از گراف. اگر این فایل‌ها نباشند یا لود نشوند، `ReviewQA` (`qa_engine.py`) جایش را می‌گیرد و در `graph_demo.ipynb` مقدار `modules.qa_source` نشان می‌دهد کدام استفاده شد (`assistant` یا `qa_engine`).

## نصب

```
pip install langgraph duckdb pyarrow openai pydantic pandas numpy scipy scikit-learn sentence-transformers
```

## اجرا

1. همه‌ی فایل‌ها را در یک پوشه کنار سه نوتبوک همکاران بگذارید. پوشه‌ی `nlu` لازم نیست.
2. تست‌ها (بدون API): `python test_graph.py` و `python test_integration.py`
3. `graph_demo.ipynb` را باز کنید، `DATA_DIR` را به پوشه‌ی `data/clean` (حاوی دو فایل Parquet) تنظیم کنید و کلید را در `api_key.txt` بگذارید.

## مستندات

| فایل | موضوع |
|---|---|
| `docs/01_architecture.md` | بررسی معماری فعلی |
| `docs/02_graph_design.md` | Nodeها و Edgeها |
| `docs/03_state_routing.md` | State و مسیریابی شرطی |
| `docs/04_error_handling.md` | خطا و مسیرهای جایگزین |
| `docs/05_tests.md` | تست سناریوها |
| `docs/06_rationale.md` | دلایل فنی |
