import plotly.graph_objects as go
import streamlit as st

from lib import data, ui
from lib.ui import C, PART

ACCENT = PART['data']
ui.set_accent(ACCENT, C['cyan'])
ui.hero('Part 1 · Notebooks 01 · 02', 'Cleaning Digikala Products & Comments',
        'داده از revision ثابت صورت پروژه (<span class="ltr">89c3133</span>) خوانده شد: ۱٫۲۸ میلیون سطر محصول و ۶٫۱۶ میلیون نظر. اصل کار پاک‌سازی این بود که '
        '<b>هیچ عدد ساختگی‌ای ساخته نشود</b>: هر مقدار پرشده بعداً از زبان دستیار به‌عنوان واقعیت گفته می‌شود، که خلاف grounding است. پس گمشدگی‌ها '
        'شناخته و نام‌گذاری شدند، نه پر.',
        chips=['01_products_preprocessing.ipynb', '02_comments_preprocessing.ipynb', 'src/normalizer.py', 'parquet · string[pyarrow]'], accent=ACCENT)
log = data.csv('cleaning_log.csv')
ui.kpis([
    ('948,352', 'محصول یکتا', 'از ۱٬۲۸۳٬۴۹۶ سطر خام', ACCENT, '📦'),
    ('323,129', 'سطر محصول کاملاً تکراری', 'و ۱۲٬۰۱۵ نسخه‌ی دیگرِ همان id', C['red'], '⧉'),
    ('6,152,588', 'نظر پاک', 'از ۶٬۱۵۶٬۲۸۹ نظر خام', C['green'], '💬'),
    ('Rial → Toman', 'واحد قیمت', 'از مقایسه با قیمت‌هایی که خریداران نوشته‌اند', C['gold'], '﷼'),
], cols=4)

# ================================================================= rows
ui.section('01', 'Rows After Each Step', 'هر مرحله در cleaning_log ثبت شد')
c1, c2 = st.columns(2, gap='large')
for col, table, color in [(c1, 'products', ACCENT), (c2, 'comments', C['green'])]:
    part = log[(log['table'] == table) & (log['step'] != 'clean')]
    with col, st.container(border=True):
        ui.sub(table.capitalize(), 'سطرها بعد از هر مرحله')
        fig = go.Figure(go.Funnel(y=part['step'], x=part['rows'], textinfo='value+percent initial', marker=dict(color=color),
                                  connector=dict(line=dict(color=C['line2'], width=1))))
        fig.update_traces(textfont=dict(color='#0b0710'))
        ui.show(fig, 280)
ui.callout('برای idهای محصول با چند نسخه: نسخه‌ها snapshotهای نزدیک به هم‌اند (Rate بدون تغییر Rate_cnt عوض نمی‌شود)، پس نسخه‌ی با بیشترین Rate_cnt '
           'جدیدترین است. در نظرها، متن یکسان با فاصله‌ی کمتر از ۱۰۰۰ id (کمتر از حدود یک ساعت) ارسال دوباره است و حذف شد؛ دو نفر که روی یک کالای '
           'پرفروش می‌نویسند «عالی» دو نظر واقعی‌اند و می‌مانند.', 'insight')
ui.code('01_products_preprocessing', [16, 17, 19, 22])
ui.code('02_comments_preprocessing', [13, 15, 16, 18, 20, 22])

# ================================================================= hidden values
ui.section('02', 'Hidden Missing Values', 'مقدارهایی که پرند ولی در عمل یعنی «نامعلوم»: rate=0، برند «متفرقه»، قیمت ۰')
c1, c2 = st.columns([1.2, 1], gap='large')
with c1:
    ui.figure('01_products_preprocessing/cell050_0.json', 'NaN صریح در برابر بعد از شناختن مقدارهای پنهان', key='cl_missing', height=330)
with c2:
    ui.figure('01_products_preprocessing/cell038_1.json', 'قله روی ۱- است: قیمت‌ها ریال‌اند', key='cl_price', height=330, title='Price unit check')
st.html(f"""<div class="dec-grid">
<div class="dec"><span class="dec-n">rate</span><h4>rate = 0 → no rating</h4><div class="dec-vs"><span class="ok">NaN</span><span class="no">0 stars</span></div>
<p>سهم rate=0 در نظرهای recommended و not_recommended تقریباً یکی است (۰٫۲۴)، و rate محصول با میانگینِ بدون صفرها می‌خواند: خود دیجی‌کالا صفر را امتیاز حساب نکرده.</p></div>
<div class="dec"><span class="dec-n">brand</span><h4>«متفرقه» → no brand</h4><div class="dec-vs"><span class="ok">None</span><span class="no">largest brand</span></div>
<p>برچسب کالای بی‌برند است و نیمی از محصولات را دارد؛ اگر بماند در مقایسه‌ی برندها بزرگ‌ترین برند دیده می‌شود. ۹۹٫۶٪ کالاهای غیراصل بی‌برندند.</p></div>
<div class="dec"><span class="dec-n">category2</span><h4>empty = no second level</h4><div class="dec-vs"><span class="ok">category = deepest</span><span class="no">impute</span></div>
<p>هر category1 یا همیشه category2 دارد یا هیچ‌وقت؛ پس خالی بودنش گمشدن داده نیست. ستون category عمیق‌ترین سطح موجود است.</p></div>
<div class="dec"><span class="dec-n">status</span><h4>missing status ≠ no_idea</h4><div class="dec-vs"><span class="ok">left out of the model</span><span class="no">fill as no_idea</span></div>
<p>غیرخریدارها هیچ‌وقت وضعیت ندارند و ۱۳۹۵–۱۳۹۶ فیلد هنوز نبود. این target بخش سوم است؛ پر کردنش یعنی ساختن برچسب.</p></div>
</div>""")
c1, c2 = st.columns(2, gap='large')
with c1:
    ui.figure('02_comments_preprocessing/cell028_1.json', 'امتیاز اعشاری چندمعیاره تا ۱۴۰۰ کنار رفت؛ از ۱۴۰۱ امتیاز دادن اجباری شد', key='cl_rate', height=300)
with c2:
    ui.figure('02_comments_preprocessing/cell032_1.json', 'وضعیت پیشنهاد در ۱۳۹۵–۱۳۹۶ تقریباً همه missing', key='cl_status', height=300)
ui.code('01_products_preprocessing', [28, 30, 32, 34, 36, 38, 40, 44, 46, 50])

# ================================================================= text
ui.section('03', 'Persian Text', 'یک تابع کوچک و شفاف به‌جای hazm؛ همان تابع برای عنوان‌ها، نظرها و پیام خریدار')
c1, c2 = st.columns([1.2, 1], gap='large')
with c1:
    ui.figure('01_products_preprocessing/cell061_0.json', 'قبل و بعد از نرمال‌سازی، روی عنوان محصولات', key='cl_text', height=330)
with c2:
    ui.callout('حروف Presentation Forms عربی («ﮐﺘﺎﺏ») ظاهرشان عادی است ولی در جست‌وجو پیدا نمی‌شوند؛ با NFKC به حروف عادی تبدیل می‌شوند. '
               '«ئ» عمداً دست نمی‌خورد (مسئله، پائیز). جمع کردن حروف تکراری فقط برای نظرها و فقط روی حروف فارسی است تا XXXL و 1000 خراب نشوند. '
               'stemming و حذف stopword انجام نشد: متن باید برای جواب LLM و نمایش شاهد طبیعی بماند.', 'info')
ui.code('01_products_preprocessing', [55, 57, 61])

# ================================================================= pros and cons
ui.section('04', 'Pros & Cons Fields', 'پرتکرارترین «عیب»ها در واقع «ندارد»، «هیچی» و «ندیدم» بودند')
c1, c2 = st.columns([1.3, 1], gap='large')
with c1:
    ui.figure('02_comments_preprocessing/cell050_0.json', 'آیتم‌های خام، همان‌طور که خریداران نوشته‌اند', key='cl_pros', height=420)
with c2:
    ui.callout('اگر «ندارد» بماند، در تحلیل مدیر بزرگ‌ترین شکایت دیده می‌شود؛ ولی حذف هر آیتمی که «ندارد» دارد هم غلط است، چون «ضمانت ندارد» شکایت واقعی است. '
               'پس فقط آیتمی که کل حرفش «هیچ» است کنار می‌رود. ستون‌های خام برای مدل بخش سوم می‌مانند («عیبی ندارد» خودش سیگنال است) و برای تحلیل‌ها '
               'ستون‌های pros و cons ساخته شدند.', 'insight')
    ui.callout('قیمت‌های پرت حذف یا cap نشدند: حتی با k=3 موارد flag‌شده کالای واقعی‌اند (فرش دستباف، طلا، کتاب وارداتی). '
               'cap کردن یعنی نشان دادن قیمت غلط به خریدار.', 'warn')
ui.code('02_comments_preprocessing', [42, 44, 45, 47, 49, 50])
ui.code('01_products_preprocessing', [67, 68, 69])
ui.footer()
