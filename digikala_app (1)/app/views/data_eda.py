import streamlit as st

from lib import data, ui
from lib.ui import C, PART

ACCENT = C['cyan']
ui.set_accent(ACCENT, PART['data'])
ui.hero('Part 1 · Notebook 03', 'Exploring the Data',
        'هر یافته‌ی اکتشاف داده به یک تصمیم در سیستم رسید: جست‌وجو به چه چیزی تکیه کند، رضایت چطور سنجیده شود، «ارزان» یعنی چه، و چرا معیار بخش سوم '
        'Macro F1 است. پوشش داده بین دسته‌ها یکسان نیست و بیشتر کالاها نه نظر دارند نه امتیاز.',
        chips=['03_eda.ipynb', '948,352 products', '6,152,588 comments', '5,258,618 labeled'], accent=ACCENT)
ui.kpis([
    ('35%', 'محصولاتی که نظر دارند', '۳۸٪ امتیاز دارند', ACCENT, '💬'),
    ('40%', 'کالاهای تک‌رأی که دقیقاً ۵ دارند', 'از ۱۱ رأی به بالا تقریباً هیچ', C['gold'], '★'),
    ('93×', 'فاصله‌ی میانه‌ی قیمت بین دسته‌ها', '«ارزان» = صدک قیمت داخل همان دسته', C['green'], '﷼'),
    ('8.2×', 'عدم توازن کلاس‌های بخش ۳', 'همیشه recommended: Macro F1 حدود ۰٫۲۹', C['red'], '⚖'),
], cols=4)

ui.section('01', 'Catalog Coverage', 'شاهد نظرها بین دسته‌ها یکسان نیست')
c1, c2 = st.columns([1.3, 1], gap='large')
with c1:
    ui.figure('03_eda/cell007_0.json', 'پوشاک ۴۷٪ محصولات، ۲۴٪ نظرها؛ beauty برعکس', key='e_cov', height=330, accent=ACCENT)
with c2:
    ui.figure('03_eda/cell008_1.json', '۹٬۵۸۰ محصول به سقف حدود ۲۰۰ نظر رسیده‌اند', key='e_cnt', height=330, accent=ACCENT)
ui.callout('برای بیشتر محصولات جست‌وجو باید به عنوان، دسته، برند و قیمت تکیه کند. محصولاتی که به سقف ۲۰۰ نظر رسیده‌اند میانه‌ی ۵۹۰ رأی امتیاز دارند: '
           '<b>حجم واقعی بازخورد از rate_count می‌آید، نه از تعداد نظرها</b> (مهم برای «کالاهای پرفروش» در تحلیل مدیر).', 'insight')
ui.code('03_eda', [7, 8, 9])

ui.section('02', 'Satisfaction', 'امتیاز خام کم‌رأی نویز است؛ درصد پیشنهاد سیگنال دوم و بازتری است')
c1, c2 = st.columns(2, gap='large')
with c1:
    ui.figure('03_eda/cell013_0.json', 'با ۱ رأی ۴۰٪ دقیقاً ۵ و ۱۴٪ زیر ۳', key='e_ext', height=320, accent=ACCENT)
with c2:
    ui.figure('03_eda/cell015_1.json', 'Spearman = 0.69؛ درصد پیشنهاد از ۳۶٪ تا ۹۳٪ باز است', key='e_rvr', height=320, accent=ACCENT)
ui.callout('رتبه‌بندی با امتیاز خام کالاهای کم‌رأی را بالا می‌آورد؛ پس <b>امتیاز shrinkage</b> لازم است (صفحه‌ی Item scores). '
           '۷۵٪ امتیازها بالای ۳٫۷ فشرده‌اند ولی درصد پیشنهاد بازتر است و کالاها را بهتر جدا می‌کند.', 'insight')
ui.code('03_eda', [12, 13, 15])

ui.section('03', 'Price & Brand', '«گران نباشد» نسبت به دسته‌ی همان کالا سنجیده می‌شود')
c1, c2 = st.columns(2, gap='large')
with c1:
    ui.figure('03_eda/cell018_0.json', 'میانه‌ی قیمت بین ۲۰ دسته‌ی بزرگ ۹۳ برابر فرق دارد', key='e_price', height=420, accent=ACCENT)
with c2:
    ui.figure('03_eda/cell020_1.json', 'ارزان‌ترها خیلی بیشتر امتیاز می‌گیرند؛ گران‌تر تضمین رضایت نیست', key='e_pp', height=420, accent=ACCENT)
ui.figure('03_eda/cell023_1.json', 'برنددار ۸۲٪ پیشنهاد، بی‌برند ۷۶٪، غیراصل ۷۴٪ — معنادار ولی Cramér\'s V حدود ۰٫۰۶', key='e_brand', height=300, accent=ACCENT)
ui.code('03_eda', [18, 20, 23])

ui.section('04', 'Comment Text & Helpfulness', 'نظر کوتاه شاهد خوبی نیست؛ نظر منفی بیشتر لایک می‌گیرد')
c1, c2 = st.columns(2, gap='large')
with c1:
    ui.figure('03_eda/cell026_0.json', 'میانه‌ی ۷ کلمه؛ سهم لایک از ۱۰٪ به ۶۱٪ با طول', key='e_len', height=330, accent=ACCENT)
with c2:
    ui.figure('03_eda/cell028_0.json', 'not_recommended تقریباً دو برابر لایک می‌گیرد', key='e_likes', height=330, accent=ACCENT)
ui.callout('اگر شاهد جواب فقط با likes انتخاب شود، نظرهای منفی بیش از سهم واقعی‌شان دیده می‌شوند. این یکی از دلیل‌هایی است که بخش ۲٫۲ به‌جای انتخاب چند نظر، '
           '<b>همه‌ی نظرها</b> را می‌خواند و می‌شمارد.', 'insight')
ui.code('03_eda', [26, 28])

ui.section('05', 'The Part 3 Target', 'recommendation_status: سه کلاس نامتوازن و یک مرز مبهم')
c1, c2 = st.columns([1, 1.3], gap='large')
with c1:
    counts = data.csv('eda_class_counts.csv')
    with st.container(border=True):
        ui.sub('Labeled comments', '۵٬۲۵۸٬۶۱۸ نظر برچسب‌دار')
        ui.donut([(ui.STATUS_FA[s], int(n), ui.STATUS[s]) for s, n in zip(counts['recommendation_status'], counts['count'])],
                 height=300, key='e_donut', center='8.2×', center_sub='imbalance')
with c2:
    ui.figure('03_eda/cell035_0.json', 'با امتیاز ۳: ۵۰٪ پیشنهاد می‌کنم، ۴۲٪ نظری ندارم', key='e_heat', height=360, accent=ACCENT)
c1, c2 = st.columns(2, gap='large')
with c1:
    ui.figure('03_eda/cell041_1.json', '۸٫۹٪ no_idea متنی دارند که بیشتر با برچسب دیگری آمده', key='e_conf', height=320, accent=ACCENT)
with c2:
    ui.figure('03_eda/cell045_0.json', 'هر کلاس واژگان خودش را دارد', key='e_words', height=320, accent=ACCENT)
ui.callout('مدلی که همیشه recommended بگوید accuracy حدود ۷۹٪ ولی Macro F1 حدود ۰٫۲۹ می‌گیرد؛ به همین دلیل معیار Macro F1 است. '
           '۱۷٫۶٪ نظرهای برچسب‌دار متنی دارند که با بیش از یک برچسب آمده («عالی»)، پس recall کلاس no_idea سقفی حدود ۹۱٪ دارد. '
           'سهم not_recommended از ۲۴٪ در ۱۳۹۷ به ۸٫۴٪ در ۱۴۰۲ رسید: توزیع در زمان جابه‌جا می‌شود.', 'warn')
ui.code('03_eda', [31, 33, 35, 41, 45])

ui.section('06', 'Complaints & Time', 'شکایت‌ها به دسته وابسته‌اند؛ حجم نظرها بیش از ۱۰۰ برابر شد')
c1, c2 = st.columns([1.2, 1], gap='large')
with c1:
    ui.figure('03_eda/cell048_0.json', '«قیمت بالا» در همه‌ی دسته‌ها اول؛ «ماندگاری کم» فقط در beauty', key='e_cons', height=420, accent=C['red'])
with c2:
    ui.figure('03_eda/cell051_0.json', 'سهم پیشنهاد از حدود ۷۰٪ به ۸۰٪', key='e_time', height=420, accent=ACCENT)
ui.code('03_eda', [48, 51])
ui.footer()
