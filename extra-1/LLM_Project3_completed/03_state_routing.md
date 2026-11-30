# ۳. طراحی State و Conditional Routing

## State

State یک `TypedDict` است که بین همه‌ی node ها می‌چرخد.

| فیلد | معنی |
|---|---|
| `question` | سؤال کاربر |
| `route` | مسیر انتخاب‌شده: `discover`، `qa`، `compare`، `manager`، `out_of_scope` |
| `route_source` | روش تشخیص مسیر: `rules`، `llm`، `default` یا `empty` |
| `product_ids` | شناسه‌های محصول پیداشده (برای پرسش و پاسخ و مقایسه) |
| `focus`، `topic` | معیار مقایسه (`overview`، `price`، `buyers`، `evidence`) و موضوع اختیاری |
| `answer` | پاسخ نهایی برای کاربر |
| `data` | خروجی خام ماژول (برای نمایش جزئیات یا ارزیابی) |
| `error` | کد خطای داخلی (هیچ‌وقت به کاربر نشان داده نمی‌شود) |
| `fallback_used` | آیا مسیر جایگزین امتحان شده؟ |
| `trace` | فهرست مرحله‌های طی‌شده. این فیلد با reducer (`operator.add`) جمع می‌شود. |

## مسیریابی در `router`

سه لایه، به ترتیب ارزان به گران:

1. **قاعده‌ها (بدون هزینه):**
   - عبارت‌هایی مثل «در این دسته»، «برندها»، «ناراضی»، «پرتکرارترین شکایت» → `manager`
   - عبارت‌هایی مثل «مقایسه»، «با هم»، «کدام بهتر» → `compare`
   - قاعده‌ی `manager` قبل از `compare` بررسی می‌شود، پس «مقایسه‌ی برندها» به بخش ۴ می‌رود، نه مقایسه‌ی محصول.
2. **LLM:** اگر هیچ قاعده‌ای نخورد، مدل یکی از پنج مسیر را برمی‌گرداند. خروجی نامعتبر پذیرفته نمی‌شود.
3. **پیش‌فرض:** اگر LLM خطا بدهد یا مسیر نامعتبر برگرداند، مسیر `discover` انتخاب می‌شود (رایج‌ترین نیاز کاربر).

سؤال خالی همان ابتدا بدون هیچ فراخوانی رد می‌شود.

## تابع‌های شرطی

| تابع | ورودی | خروجی‌ها |
|---|---|---|
| مسیر `router` | `route` | `discover` / `qa` / `resolve` / `manager` / `out_of_scope` |
| `after_resolve` | `answer` و تعداد `product_ids` | `compare` یا پایان |
| `after_node` | `error`، `fallback_used`، `route` | پایان / `fallback` / `failed` |
| `after_fallback` | `error` | پایان یا `failed` |

## نمونه‌ی trace

| سؤال | trace |
|---|---|
| یک کیف دوشی ارزان می‌خوام | `router:llm:discover` ← `discover:ok` |
| کیف دوشی و کوله پشتی را با هم مقایسه کن | `router:rules:compare` ← `resolve:2` ← `compare:ok` |
| پرتکرارترین شکایت در این دسته چیست | `router:rules:manager` ← `manager:error` ← `fallback:manager:ok` |
| فقط یک محصول در مقایسه | `router:rules:compare` ← `resolve:need_two` |
