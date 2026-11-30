import streamlit as st

from lib import ui
from lib.ui import C, PART

ui.set_accent(C['gold'], C['sky'])

TEAM = ['Aria Hosseini', 'Behzad Dadmehr', 'Bita Arabi', 'Pardis Eslami', 'Fatemeh Ashtari', 'Mohammad Mahan Safaiyan']
# what each member worked on, shown under the name; an empty value shows "Team member"
ROLES = {name: '' for name in TEAM}
GRAD = [('#ff8a3d', '#fcd34d'), ('#38bdf8', '#22d3ee'), ('#a78bfa', '#f472b6'), ('#34d399', '#2dd4bf'),
        ('#fb7185', '#f43f5e'), ('#60a5fa', '#a78bfa')]


def initials(name):
    parts = name.split()
    return (parts[0][0] + parts[-1][0]).upper()


st.html(f"""
<div class="hero" style="--accent:{C['gold']}; --accent2:{C['sky']}; padding: 2.4rem 2.6rem;">
  <div class="glow"></div><div class="glow b"></div>
  <div style="display:flex; gap:2rem; align-items:center; flex-wrap:wrap; direction:rtl;">
    <div style="flex:0 0 auto;">
      <img src="app/static/quera.png" alt="Quera" style="width:150px; height:150px; border-radius:30px; display:block;
           box-shadow: 0 0 0 6px rgba(255,138,61,.12), 0 20px 50px -10px rgba(255,138,61,.5);">
    </div>
    <div style="flex:1 1 420px; min-width:0;">
      <span class="eyebrow"><span class="dot"></span>Quera AI Bootcamp · Summer 1405 · Project 3</span>
      <h1 style="font-size:3.3rem;">A Shopping Assistant<br>That Shows Its Evidence</h1>
      <p class="lead">یک دستیار خرید برای داده‌ی واقعی دیجی‌کالا: <b class="ink" style="--c:{C['gold']}">جست‌وجوی کالا با زبان خودمانی، جواب از نظر خریداران با شناسه‌ی نظر،
      مقایسه‌ی کالاها و تحلیل دسته برای مدیر</b>، همه در یک گفت‌وگو که سبد خرید و ثبت سفارش هم دارد؛
      و کنارش <b class="ink" style="--c:{C['green']}">مدلی که از متن نظر، پیشنهاد خرید را پیش‌بینی می‌کند</b>.
      هر عدد این داشبورد مستقیم از خروجی نوت‌بوک‌های پروژه آمده است.</p>
      <div class="chips"><span class="chip">Digikala · <b>903,116 items · 6.15M comments</b></span>
      <span class="chip">LangGraph · <b>multi-agent</b></span><span class="chip">16 notebooks</span>
      <span class="chip">Streamlit · Plotly · ECharts</span></div>
    </div>
  </div>
</div>""")

# ---------------------------------------------------------------- team
c1, c2 = st.columns([3.2, 1], gap='medium')
with c1:
    ui.sub('Team Members', 'اعضای گروه')
    cards = ''.join(f'<div class="member" style="--a:{a}; --b:{b}"><div class="av">{initials(n)}</div>'
                    f'<div><b>{n}</b><span>{ROLES.get(n) or "Team member"}</span></div></div>' for n, (a, b) in zip(TEAM, GRAD))
    st.html(f'<div class="team">{cards}</div>')
with c2:
    ui.sub('Mentor', 'منتور')
    st.html("""<div class="member" style="--a:#ff8a3d; --b:#38bdf8; padding:1.05rem; border-color: rgba(255,138,61,.35);
              background: linear-gradient(135deg, rgba(255,138,61,.12), rgba(56,189,248,.06));">
              <div class="av" style="width:52px;height:52px;font-size:1.05rem;">MM</div>
              <div><b style="font-size:1.05rem">Melika Molaei</b><span>Project mentor</span></div></div>""")

# ---------------------------------------------------------------- at a glance
ui.section('◎', 'Project at a Glance', 'پروژه در یک نگاه')
ui.kpis([
    ('903,116', 'کالا در کاتالوگ دستیار', 'هر کالا یک گروه از listingهای هم‌عنوان', PART['data'], '🛍'),
    ('6,152,588', 'نظر بعد از پاک‌سازی', 'از ۶٬۱۵۶٬۲۸۹ نظر خام', C['sky'], '💬'),
    ('5.3 s', 'میانه‌ی زمان یک جست‌وجو', 'USD 0.0008 برای هر جست‌وجو', PART['assistant'], '🔎'),
    (ui.fx(0.7886), 'F1 شواهد جواب از نظرها', 'بررسی‌شده با gpt-4.1 به‌عنوان داور', C['amber'], '🧾'),
    (ui.fx(0.9324), 'امتیاز مقایسه‌ی کالاها', '۱۵ از ۱۵ انتخاب، هم‌راستا با داده', C['orange'], '⚖'),
    (ui.fx(0.968), 'F1 شکایت‌ها در برابر برچسب انسانی', 'تحلیل دسته برای مدیر · ۲۰۰ نظر', C['violet'], '📊'),
    ('48/48', 'نوع درخواست درست در گفت‌وگوها', '۵۳ از ۵۳ جواب بدون نشت پرامپت', C['pink'], '🤖'),
    ('0.7548', 'Macro-F1 مدل FaBERT روی test', 'وضعیت پیشنهاد خرید · ۳ کلاس', PART['model'], '🎯'),
], cols=4)

ui.flow([('guard', 'پیام خالی، خیلی بلند، یا خواستن پرامپت و کلید؛ با کد، بدون مدل'),
         ('understand', 'یک تماس ارزان: نوع درخواست، کالای اشاره‌شده، پیام بازنویسی‌شده'),
         ('specialists', 'جست‌وجو · نظرها · مقایسه · تحلیل مدیر · سبد و سفارش'),
         ('reply', 'متن جواب را کد از شواهد می‌سازد؛ عددها از داده، نه از مدل')])

# ---------------------------------------------------------------- the parts
ui.section('⇄', 'Four Parts', 'چهار بخش پروژه · گیج‌ها از ۰ تا ۱ · تیک قرمز = خط پایه')


def tile(href, color, tag, title, text, span=1):
    style = f'--c:{color}' + ('; grid-column: span 2' if span == 2 else '')
    return (f'<a class="tile" href="{href}" target="_self" style="{style}"><div class="tag">{tag}</div><h3>{title}</h3>'
            f'<p>{text}</p><span class="go">←</span></a>')


def head(color, eyebrow, title, text):
    st.html(f"""<span class="eyebrow" style="--accent:{color}"><span class="dot"></span>{eyebrow}</span>
    <h3 style="margin:.7rem 0 .2rem; font-size:1.55rem; font-weight:900; direction:ltr; text-align:right;">{title}</h3>
    <p class="take" style="margin:0">{text}</p>""")


first, second = st.columns([1.25, 1], gap='large')     # right-to-left page: the first column is on the right
with first:
    with st.container(border=True):
        head(PART['assistant'], 'Part 2 · LLM Shopping Assistant', 'Search, Answer, Compare, Analyse',
             'چهار توانایی دستیار، هر کدام با شواهد قابل بررسی، در یک گفت‌وگوی LangGraph.')
        g1, g2 = st.columns(2)
        with g1:
            ui.gauge(0.7886, '2.2 · evidence F1', lo=0, hi=1, color=C['amber'], decimals=3, height=240, key='h_g1',
                     mark=0.4124, sub='gpt-4o-mini 0.4124 · judge gpt-4.1')
        with g2:
            ui.gauge(0.9324, '2.3 · comparison score', lo=0, hi=1, color=C['orange'], decimals=3, height=240, key='h_g2',
                     mark=0.7936, sub='one step 0.7936 · two steps chosen')
        st.html('<div class="tiles">' + ''.join([
            tile('assistant-search', PART['assistant'], 'PART 2.1', 'Product Search', 'برنامه‌ی جست‌وجو با LLM، BM25 + بردار، بررسی تناسب'),
            tile('assistant-reviews', C['amber'], 'PART 2.2', 'Answers From Comments', 'جواب با شناسه‌ی نظرها، بدون حرف بی‌پشتوانه'),
            tile('assistant-compare', C['orange'], 'PART 2.3', 'Comparison', 'داده‌ی فروشگاه، شواهد نظرها و نتیجه‌ی مدل، جدا از هم'),
            tile('assistant-manager', C['violet'], 'PART 2.4', 'Manager Analytics', 'شکایت‌ها، جنبه‌ها، برندها و کالاهای کم‌پیشنهاد'),
            tile('assistant-agents', C['pink'], 'MENTOR BONUS', 'Conversation & Agents', 'LangGraph، مسیریاب، حافظه، سفارش با تأیید، ردیابی', span=2),
        ]) + '</div>')
        ui.sub('Live Demo', 'دستیار زنده')
        st.html('<div class="tiles">' + ''.join([
            tile('live-chat', PART['live'], 'LIVE · CHAT', 'Shopping Assistant', 'گفت‌وگو با کارت کالا، سبد خرید و پشت صحنه‌ی هر جواب', span=2),
            tile('live-manager', C['violet'], 'LIVE · MANAGER', 'Manager Console', 'یک دسته انتخاب کن و تحلیلش را ببین'),
            tile('live-monitor', C['teal'], 'LIVE · OPS', 'Monitoring', 'هزینه، زمان، مسیرها و بازخورد گفت‌وگوها'),
        ]) + '</div>')
with second:
    with st.container(border=True):
        head(PART['data'], 'Part 1 · Data', 'Digikala Products & Comments', 'پاک‌سازی، اکتشاف داده و امتیاز قابل اعتماد برای هر کالا.')
        st.html('<div class="tiles">' + ''.join([
            tile('data-cleaning', PART['data'], 'PART 1', 'Cleaning', 'تکراری‌ها، مقدارهای پنهان و متن فارسی'),
            tile('data-eda', C['cyan'], 'PART 1', 'EDA', 'دسته‌ها، قیمت‌ها، امتیازها و برچسب‌ها'),
            tile('data-scores', C['teal'], 'PART 1', 'Item Scores', 'امتیاز کالای کم‌رأی، با بازه‌ی اطمینان', span=2),
        ]) + '</div>')
    with st.container(border=True):
        head(PART['model'], 'Part 3 · Classification', 'Recommendation Status', 'از متن نظر: پیشنهاد می‌کنم، نظری ندارم یا پیشنهاد نمی‌کنم.')
        ui.gauge(0.7548, 'FaBERT · test macro-F1', lo=0, hi=1, color=PART['model'], fmt='0.7548', height=240, key='h_g3',
                 mark=0.2943, sub='majority 0.2943 · TF-IDF + LR 0.7297')
        st.html('<div class="tiles">' + ''.join([
            tile('rec-models', PART['model'], 'PART 3', 'Fine-tuned Models', 'TF-IDF، ParsBERT و FaBERT'),
            tile('rec-llm', C['teal'], 'PART 3', 'Asking an LLM', 'zero-shot و few-shot در برابر مدل آموزش‌دیده'),
        ]) + '</div>')
    with st.container(border=True):
        head(PART['eval'], 'Part 4 · Evaluation', 'Does the System Hold Up?', 'سنجش کل سیستم روی گفت‌وگوهای جدا که در ساخت دیده نشده‌اند.')
        st.html('<div class="tiles">' + ''.join([
            tile('evaluation', PART['eval'], 'PART 4', 'System Evaluation', 'کیفیت جواب، grounding، بازیابی، زمان، هزینه و حمله‌ها'),
            tile('notebooks', C['slate'], 'RESOURCES', 'Notebooks', 'همه‌ی نوت‌بوک‌ها با کد و خروجی'),
        ]) + '</div>')

# ---------------------------------------------------------------- project map
ui.section('◉', 'Project Map', 'نقشه‌ی پروژه: هر حلقه یک سطح — بخش، زیربخش و روش‌ها')
TREE = {
    'Data': (PART['data'], {
        'Cleaning': ['duplicates', 'hidden values', 'Persian text'],
        'EDA': ['categories', 'prices', 'ratings', 'labels', 'words'],
        'Item scores': ['shrinkage', 'intervals', 'later ratings'],
    }),
    'Assistant': (PART['assistant'], {
        '2.1 Search': ['LLM plan', 'BM25', 'vectors', 'RRF', 'fit check', 'relaxing'],
        '2.2 Comments': ['all comments', 'comment ids', 'judge'],
        '2.3 Compare': ['shop data', 'points', 'two steps', 'clarity'],
        '2.4 Manager': ['category lookup', 'aspects', 'tags', 'brands'],
        'Agents': ['LangGraph', 'router', 'guards', 'cart & order', 'Phoenix'],
    }),
    'Recommendation': (PART['model'], {
        'Baselines': ['TF-IDF', 'LR · SVM · NB', 'thresholds'],
        'Transformers': ['ParsBERT', 'FaBERT', 'ensemble'],
        'LLM': ['zero-shot', 'few-shot', 'cost'],
    }),
    'Evaluation': (PART['eval'], {
        'Part 4': ['held-out chats', 'LLM-as-judge', 'attacks', 'cost & latency'],
    }),
}
data = []
for problem, (col, parts) in TREE.items():
    children = []
    for k, (part, leaves) in enumerate(parts.items()):
        shade = ui.rgba(col, 0.86 - 0.06 * k)
        children.append({'name': part, 'itemStyle': {'color': shade},
                         'children': [{'name': leaf, 'value': 1, 'itemStyle': {'color': ui.rgba(col, 0.38)}} for leaf in leaves]})
    data.append({'name': problem, 'itemStyle': {'color': col}, 'children': children})
with st.container(border=True):
    ui.ec({'tooltip': {**ui.TOOLTIP, 'formatter': '{b}'},
           'series': [{'type': 'sunburst', 'data': data, 'radius': ['12%', '96%'], 'sort': None, 'nodeClick': 'rootToNode',
                       'emphasis': {'focus': 'ancestor'},
                       'itemStyle': {'borderColor': '#0b0710', 'borderWidth': 2, 'borderRadius': 6},
                       'label': {'color': '#0b0710', 'fontFamily': ui.FONT, 'fontWeight': 800},
                       'levels': [{}, {'r0': '12%', 'r': '32%', 'label': {'fontSize': 13, 'rotate': 'tangential'}},
                                  {'r0': '32%', 'r': '58%', 'label': {'fontSize': 11, 'rotate': 'tangential', 'color': '#0b0710'}},
                                  {'r0': '58%', 'r': '96%', 'label': {'fontSize': 11, 'rotate': 'radial', 'color': '#f4eef5', 'fontWeight': 600,
                                                                    'align': 'right'}}]}]},
          height=620, key='home_map')
    ui.note('روی هر بخش کلیک کن تا بزرگ شود؛ روی مرکز کلیک کن تا برگردی.')

ui.footer()
