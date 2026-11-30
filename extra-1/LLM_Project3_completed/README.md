# پیاده‌سازی LangGraph برای پروژه‌ی دستیار خرید دیجی‌کالا

## ساختار پوشه

```
LLM-Project3/
├── nlu/                                       (پوشه‌ی همکاران، بدون تغییر)
├── Product_Discovery_Final.ipynb              (بخش ۱، همکاران)
├── Product_Comparison_Final.ipynb             (بخش ۳، همکاران)
├── digikala_manager_agent_cleaned_2_4_1.ipynb (بخش ۴، همکاران)
├── graph_app.py            گراف، State، مسیریابی، مدیریت خطا
├── adapters.py             اتصال ماژول‌ها به گراف و بخش ۲ روی Parquet
├── notebook_loader.py      اجرای فقط بخش تعریف تابع نوتبوک‌ها
├── qa_engine.py            بخش ۲ (پرسش و پاسخ)
├── search_engine.py        جست‌وجوی جایگزین (اختیاری)
├── make_fake_parquet.py    داده‌ی ساختگی با ستون‌های واقعی برای تست
├── test_graph.py           ۱۴ تست سناریو
├── test_integration.py     تست اتصال به کد واقعی همکاران
├── graph_demo.ipynb        اجرا روی داده‌ی واقعی
├── api_key.txt             (خودتان بسازید؛ در .gitignore باشد)
└── docs/                   مستندات (۰۱ تا ۰۶)
```

## نصب

```
pip install langgraph duckdb pyarrow openai pydantic pandas numpy sentence-transformers
```

## اجرا

1. همه‌ی فایل‌ها را در یک پوشه کنار `nlu` و سه نوتبوک همکاران بگذارید.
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
