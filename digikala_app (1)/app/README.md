# Project 3 Dashboard & Live Assistant — Quera AI Bootcamp

<div dir="rtl">

داشبورد تعاملی پروژه‌ی سوم با Streamlit، به همان ترتیب صورت پروژه: بخش ۱ (داده)، بخش ۲ (دستیار خرید: جست‌وجو، جواب از نظرها، مقایسه، تحلیل مدیر و لایه‌ی گفت‌وگو)، بخش ۳ (وضعیت پیشنهاد) و بخش ۴ (ارزیابی)، به‌اضافه‌ی سه صفحه‌ی زنده: گفت‌وگو با دستیار، کنسول مدیر و مانیتورینگ.
همه‌ی عددها و نمودارها از خروجی نوت‌بوک‌ها آمده‌اند (`../outputs/dashboard` و `data/nb`). فونت‌ها کنار برنامه‌اند، پس صفحه‌های نتیجه بدون اینترنت هم اجرا می‌شوند.

</div>

## Run

```
run_dashboard.bat
```

<div dir="rtl">

در ویندوز روی `run_dashboard.bat` دو بار کلیک کنید. بار اول محیط مجازی `.venv` را با Python 3.13 (یا 3.12 و 3.11) می‌سازد و `requirements.txt` را نصب می‌کند؛ بعد داشبورد باز می‌شود. همان کار با دست، از داخل همین پوشه:

</div>

```
py -3.13 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m streamlit run app.py
```

<div dir="rtl">

- **کلید API** فقط از متغیر محیطی `QBC13_API_KEY` خوانده می‌شود و در هیچ فایلی نیست. بدون کلید، دستیار فقط جواب سؤال‌هایی را می‌دهد که قبلاً پرسیده شده‌اند (از `cache/llm.sqlite`) و برای سؤال تازه می‌گوید سرویس در دسترس نیست.
- **store:** هر جواب مدل در `../cache/llm.sqlite` می‌ماند (همان فایل نوت‌بوک‌ها)، پس سؤالی که یک بار پرسیده شده دوباره فوری و رایگان جواب می‌گیرد. سناریوهای آماده‌ی صفحه‌ی گفت‌وگو همان گفت‌وگوهای نوت‌بوک ۱۶ هستند و همه از store می‌آیند.
- **سقف هزینه:** هر گفت‌وگو حداکثر ۰٫۰۵ دلار (`CONVERSATION_USD` در `src/assistant/agent.py`) و هر اجرای اپ حداکثر `APP_LIMIT` دلار (`lib/bot.py`، ۰٫۱) درخواست تازه می‌فرستد.
- **ردیابی:** اگر Phoenix روی همین کامپیوتر اجرا باشد (`phoenix-env\Scripts\python -m phoenix.server.main serve`)، هر نوبت با گره‌ها و تماس‌های مدلش در پروژه‌ی `digikala-assistant-app` در http://localhost:6006 ثبت می‌شود. بدون آن، اپ بی‌ردیابی کار می‌کند.
- **داده‌ی دستیار:** صفحه‌های زنده `../data/assistant` (کالاها، نظرها، BM25 و بردارها) را می‌خوانند؛ بار اول حدود یک دقیقه طول می‌کشد. گفت‌وگوها، بازخوردها و سفارش‌ها در `../cache/app.sqlite` ثبت می‌شوند و صفحه‌ی Monitoring از همین فایل می‌خواند.
- **مدل پایه‌ی بخش ۳:** اگر `../models/tfidf_logreg.joblib` باشد، صفحه‌ی Fine-tuned models یک جعبه‌ی متن دارد که همان مدل را روی CPU اجرا می‌کند.

</div>

## Notes

<div dir="rtl">

**گرد کردن عددها:** همان قاعده‌ی داشبورد پروژه‌ی دوم: فقط نتیجه‌ی مدل‌ها و متریک‌ها گرد می‌شوند (`nice` و `fx` در `lib/ui.py`)؛ آمار داده، تعدادها، بازه‌ها، زمان و هزینه دست نمی‌خورند.

**تم روشن و تاریک:** از منوی ⋮ بین System، Light و Dark. **Presentation mode** پنل‌های کد، یادداشت‌های ریز و footer را پنهان می‌کند. پایین هر صفحه دکمه‌های صفحه‌ی قبلی و بعدی‌اند و کلیدهای ← و → همین کار را می‌کنند.

**نوت‌بوک‌ها:** وقتی نوت‌بوکی عوض شد، `python scripts/export_notebooks.py` را از همین پوشه اجرا کنید تا `data/nb` (سلول‌ها و نمودارهای Plotly) دوباره ساخته شود.

</div>

## Pages

| Section | Page | Source |
|---|---|---|
| Overview | Home — team, mentor, the four parts, project map | — |
| Part 1 · Data | Cleaning · EDA · Item scores | `01`–`04` |
| Part 2 · Assistant | 2.1 Search · 2.2 Answers from comments · 2.3 Comparison · 2.4 Manager analytics · Conversation & agents | `10`–`16` |
| Part 2 · Live demo | Shopping assistant (chat, cards, cart, order with confirmation, behind the scenes) · Manager console · Monitoring | `src/assistant`, `cache/app.sqlite` |
| Part 3 · Recommendation | Fine-tuned models (with the live baseline) · Asking an LLM | `05`–`09` |
| Part 4 · Evaluation | System evaluation | Part 4 notebook |
| Resources | Notebook explorer | all notebooks |

## Folders

```
app.py               navigation, presentation mode, page chrome
views/               one file per page
lib/ui.py            theme, CSS, chart helpers (Plotly + ECharts), notebook figures
lib/data.py          cached CSV loaders (../outputs/dashboard)
lib/bot.py           the assistant of notebook 16, loaded once; store, limits, Phoenix
lib/paths.py         where the assistant's data, store and app database are
lib/viz.py           the conversation graph picture and product cards
lib/live.py          page chrome component (section rail, progress, arrow keys)
lib/assets/          its JavaScript and CSS
data/nb/             the notebooks as JSON, made by scripts/export_notebooks.py
static/              fonts and logo
```
