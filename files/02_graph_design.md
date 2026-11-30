# ۲. طراحی گراف: Nodeها و Edgeها

## نمودار

```mermaid
graph TD;
    START([شروع]) --> router(router)
    router -->|discover| discover(discover)
    router -->|qa| qa(qa)
    router -->|compare| resolve(resolve)
    router -->|manager| manager(manager)
    router -->|out_of_scope| out_of_scope(out_of_scope)
    resolve -->|دو شناسه یا بیشتر| compare(compare)
    resolve -->|ناقص| END([پایان])
    discover -->|موفق| END
    qa -->|موفق| END
    compare -->|موفق| END
    manager -->|موفق| END
    discover -->|خطا یا نتیجه‌ی خالی| fallback(fallback)
    manager -->|خطا| fallback
    qa -->|خطا| failed(failed)
    compare -->|خطا| failed
    fallback -->|موفق| END
    fallback -->|خطا| failed
    failed --> END
    out_of_scope --> END
```

## Nodeها

| Node | کار | ماژول متصل |
|---|---|---|
| `router` | تعیین مسیر | قاعده‌ها و در صورت نیاز LLM |
| `discover` | جست‌وجو و پیشنهاد محصول | Discovery |
| `qa` | پیدا کردن محصول و پاسخ از نظرات | Discovery (پیدا کردن محصول)؛ پاسخ: `Reviews` همکاران، و در خرابی `ReviewQA` |
| `resolve` | تبدیل نام محصولات به شناسه، تعیین معیار مقایسه | LLM و Discovery |
| `compare` | مقایسه‌ی شناسه‌ها | Comparison |
| `manager` | تحلیل سطح دسته و برند | Agent بخش ۴ |
| `fallback` | مسیر جایگزین | `run_agent_fallback` (تحلیل مدیران) و تابع جست‌وجوی جایگزین (اختیاری) |
| `failed` | پیام امن برای خطا | ندارد |
| `out_of_scope` | رد درخواست نامربوط | ندارد |

## Edgeها

- **ثابت:** `START → router`، `failed → END`، `out_of_scope → END`.
- **شرطی از `router`:** بر اساس `state["route"]` به یکی از پنج node (مسیر `compare` اول به `resolve` می‌رود).
- **شرطی بعد از `resolve`:** اگر کمتر از دو شناسه پیدا شد پایان، وگرنه `compare`.
- **شرطی بعد از هر بخش:** موفق → پایان؛ خطا و مسیر جایگزین موجود → `fallback`؛ خطا بدون جایگزین → `failed`.
- **شرطی بعد از `fallback`:** موفق → پایان؛ خطا → `failed`.

## چرا `resolve` جدا از `compare` است

ماژول مقایسه فقط شناسه می‌گیرد و اگر کاربر نام بگوید باید اول شناسه پیدا شود. با جدا بودن این مرحله، حالت «کاربر فقط یک محصول گفته» بدون صدا زدن Comparison به پرسش از کاربر ختم می‌شود.

## اتصال ماژول‌ها

گراف هیچ ماژولی را مستقیم import نمی‌کند. همه از طریق `Modules` (چند تابع ساده) داده می‌شوند. فایل `adapters.py` توابع نوتبوک‌ها را به قالب مشترک تبدیل می‌کند (مثلاً `price_toman` به `price`) و `notebook_loader.py` فقط بخش تعریف تابع نوتبوک‌ها را اجرا می‌کند، نه تست‌ها و ارزیابی‌ها را.
