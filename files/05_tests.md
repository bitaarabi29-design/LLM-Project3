# ۵. تست عملکرد گراف در سناریوهای مختلف

## آنچه اجرا شده

دو دسته تست نوشته و اجرا شد. هر دو بدون API و بدون کلید اجرا می‌شوند.

### الف) `test_graph.py` — ۲۴ تست سناریو با ماژول‌های ساختگی

نتیجه‌ی اجرا: **۲۴ از ۲۴ موفق.** هشت تست آخر (بخش «تست‌های رگرسیون») بعد از دیباگ اضافه شدند.

| تست | چه چیزی را می‌سنجد |
|---|---|
| `test_rules_route_compare_and_manager` | قاعده‌ها «مقایسه»، «در این دسته» و «مقایسه‌ی برندها» را درست مسیریابی می‌کنند |
| `test_llm_route_qa_and_discover` | مسیر `qa` و `discover` با LLM، همراه با شواهد (`review_id`) در پاسخ |
| `test_router_invalid_or_failing_llm_defaults_to_discover` | خروجی نامعتبر یا خطای LLM به مسیر پیش‌فرض می‌رسد |
| `test_empty_question_and_out_of_scope` | سؤال خالی و درخواست نامربوط |
| `test_discover_empty_uses_fallback` | نتیجه‌ی خالی به مسیر جایگزین می‌رود |
| `test_discover_exception_uses_fallback_and_double_failure_is_safe` | استثنا به مسیر جایگزین می‌رود؛ اگر آن هم خراب شود پیام امن می‌آید و متن خطای داخلی نشت نمی‌کند |
| `test_discover_empty_without_fallback_keeps_message` | بدون مسیر جایگزین، پیام ماژول حفظ می‌شود |
| `test_discover_clarify_is_returned_without_fallback` | درخواست توضیح (`clarify`) به مسیر جایگزین نمی‌رود |
| `test_qa_product_not_found_and_llm_error` | محصول پیدا نشد و خطای LLM |
| `test_compare_resolves_names_and_ids` | تبدیل نام به شناسه و استخراج شناسه‌ی عددی از متن |
| `test_compare_with_one_product_asks_for_second_and_skips_compare` | با یک محصول، ماژول مقایسه اصلاً صدا زده نمی‌شود |
| `test_compare_rejection_message_is_shown` | `ValueError` ماژول مقایسه به کاربر نشان داده می‌شود |
| `test_compare_unexpected_error_is_safe` | خطای غیرمنتظره پیام عمومی می‌دهد |
| `test_manager_fallback_and_failure` | Agent خراب است: جایگزین کار می‌کند؛ جایگزین هم خراب باشد پیام امن |

**تست‌های رگرسیون (باگ‌هایی که دیباگ پیدا کرد):**

| تست | باگ |
|---|---|
| `test_nan_or_missing_price_does_not_break_discover` | قیمت خالی (NaN) یا نبودن فیلد، کل پاسخ جست‌وجو را به پیام خطا تبدیل می‌کرد |
| `test_resolve_llm_failure_ends_in_failed_message` | خطا در مرحله‌ی `resolve` به node خطا نمی‌رفت |
| `test_resolve_ignores_non_list_products` | اگر LLM به‌جای فهرست یک رشته برمی‌گرداند، هر حرف رشته جداگانه جست‌وجو می‌شد |
| `test_ask_handles_none_and_non_text_questions` | سؤال `None` یا غیرمتنی خطا می‌داد |
| `test_graph_crash_is_caught` | هر خطای غیرمنتظره‌ی خود گراف به کاربر می‌رسید |
| `test_qa_uses_explicit_product_id_without_search` | شناسه‌ی نوشته‌شده در سؤال نادیده گرفته می‌شد |
| `test_qa_searches_by_extracted_name_and_shows_selected_product` | کل جمله‌ی سؤال به‌جای نام محصول جست‌وجو می‌شد و کاربر نمی‌دید کدام محصول انتخاب شده |
| `test_qa_falls_back_to_full_question_when_extraction_fails` | شکست استخراج نام باید به جست‌وجوی کل سؤال برگردد |

**تست‌های مسیر جایگزین پرسش و پاسخ (بعد از اتصال بخش ۲ همکاران):**

| تست | چه چیزی را می‌سنجد |
|---|---|
| `test_qa_falls_back_when_primary_fails_or_reports_error` | خطا یا `llm_error` ماژول اصلی به `ReviewQA` می‌رود |
| `test_qa_primary_success_does_not_call_fallback_and_double_failure_is_safe` | با موفقیت اصلی، جایگزین صدا زده نمی‌شود؛ خرابی هر دو پیام امن می‌دهد |

### ب) `test_integration.py` — اتصال به کد واقعی همکاران

این تست کد واقعی نوتبوک‌های Discovery، Comparison و Manager را (با `notebook_loader`) لود می‌کند و روی داده‌ی Parquet **ساختگی** با همان ستون‌های واقعی اجرا می‌کند. LLM و API ساختگی‌اند. هر چهار مسیر را از ابتدا تا انتها می‌گذراند و **موفق شد.**

تست یکپارچه سه بررسی دیگر هم دارد:

- `test_part2_assistant_module_loads_and_maps_products_to_groups`: لود ماژول بخش ۲ و تبدیل `product_id` به `listing_group` با یک `Reviews` ساده‌ی ساختگی.
- `test_part2_real_reviews_class_end_to_end`: کلاس‌های **واقعی** `Reviews` و `LLM` همکاران (فایل‌های `reviews.py`، `search.py`، `bm25.py`، `llm.py` و `normalizer.py`) را با داده‌ی `items.parquet` و `comments.parquet` ساختگی و یک کلاینت OpenAI ساختگی اجرا می‌کند. این تست فقط وقتی اجرا می‌شود که فایل‌های همکاران را در پوشه‌ی `part2_src/` بگذارید یا متغیر محیطی `PART2_SRC` را به پوشه‌ی آن‌ها بدهید، وگرنه «skipped» چاپ می‌کند. نتیجه: سؤال یک‌طرفه فقط ایرادها را می‌آورد، سؤال «ارزش خرید» هر دو طرف را، سؤال تکراری از کش جواب می‌گیرد (بدون درخواست جدید)، و کالای بدون نظر LLM را صدا نمی‌زند. **کیفیت واقعی پاسخ‌های مدل را این تست نمی‌سنجد**؛ پاسخ مدل ساختگی است. دومی (`test_parquet_reviews_handle_string_ids_and_missing_ratings`): نظرهای یک محصول با `product_id` رشته‌ای و امتیاز خالی از Parquet خوانده می‌شوند و در درخواست به LLM مقدار `NaN` نمی‌رود.

این تست نشان می‌دهد که اتصال‌ها (نام ستون‌ها، قالب خروجی‌ها، لودر نوتبوک‌ها، خواندن نظرات از Parquet) سازگارند.

## یک یافته‌ی مهم از این تست

کلاس `Reviews.lines` همکاران، با **pandas ۳** (نسخه‌ی ۳.۰.۶ در محیط تست من) برای کالایی که **هیچ نظری ندارد** خطا می‌دهد (`TypeError: operation 'radd' not supported for dtype 'str' with dtype 'float64'`). چون بیش از ۶۰٪ کالاها نظر ندارند، این حالت رایج است. با pandas ۲ خطا نمی‌دهد (نوتبوک ۱۳ این حالت را برای «آباژور بدون نظر» درست جواب داده). گراف از این خطا محافظت می‌کند: کالای بدون نظر را (با `n_comments == 0`) قبل از صدا زدن `Reviews` رد می‌کند. ولی بهتر است همکارتان آن را در `reviews.py` هم درست کند، یا نسخه‌ی pandas را زیر ۳ نگه دارید.

## آنچه اجرا نشده

- اجرا روی **داده‌ی واقعی** دیجی‌کالا (فایل‌ها دست من نبود).
- اجرا با **API و مدل‌های واقعی**. مسیریابی LLM، استخراج نام محصول و پاسخ پرسش و پاسخ فقط با پاسخ‌های ساختگی تست شده‌اند. کیفیت واقعی آن‌ها را من نمی‌توانم ادعا کنم.
- سنجش **سرعت** روی میلیون‌ها نظر.

## جدول اجرای واقعی (خودتان پر کنید)

نوتبوک `graph_demo.ipynb` سلولی دارد که سناریوهای زیر را با داده‌ی واقعی اجرا و جدول مسیر، زمان و پاسخ را چاپ می‌کند. خروجی را اینجا بچسبانید.

| سؤال | مسیر مورد انتظار | مسیر واقعی | زمان (ثانیه) | پاسخ درست بود؟ |
|---|---|---|---|---|
| یک کیف برای استفاده‌ی روزمره می‌خوام که خیلی گرون نباشه و خریدارها هم ازش راضی باشن | discover | | | |
| ایرادهای پرتکرار این محصول چیست؟ (نام محصول واقعی) | qa | | | |
| این دو محصول را با هم مقایسه کن (دو نام واقعی) | compare | | | |
| پرتکرارترین شکایت کاربران در این دسته چیست؟ | manager | | | |
| امروز هوا چطوره؟ | out_of_scope | | | |
| (خالی) | out_of_scope | | | |

## اجرای تست‌ها

```
python test_graph.py
python test_integration.py
```

تست دوم به سه نوتبوک همکاران (Discovery، Comparison و Manager) در کنار فایل‌ها نیاز دارد.
