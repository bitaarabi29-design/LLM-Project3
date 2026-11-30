import re
from html import escape

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from lib import data, ui
from lib.ui import C, PART, fa

ACCENT = PART['assistant']
ui.set_accent(ACCENT, C['sky'])
ui.hero('Part 2.1 · Notebooks 10 · 11 · 12', 'Product Search & Discovery',
        'خریدار با زبان خودش می‌نویسد («یه چیزی برای پوست خشک»، «کیف تا ۵۰۰ تومن»، «kif pool mardane charmi») و دستیار باید کالای درست را از '
        '<b>۹۰۳ هزار کالا</b> پیدا کند. جست‌وجو پنج مرحله دارد و فقط دو مرحله‌اش LLM صدا می‌زند: فهمیدن درخواست با یک مدل ارزان، و بررسی تناسب '
        'کاندیدها. هر عددی که در جواب می‌آید (قیمت، امتیاز، درصد پیشنهاد) از داده می‌آید، نه از مدل.',
        chips=['10_assistant_data.ipynb', '11_assistant_vectors.ipynb', '12_assistant_search.ipynb', 'BM25 · text-embedding-3-small · RRF'],
        accent=ACCENT)
lat = data.csv('assistant_search_latency.csv')
search = lat[lat['intent'] == 'search']
ui.kpis([
    ('22/23', 'درخواست درست فهمیده‌شده', 'نوع، کالا، قیمت، برند، اصل، تخفیف، امتیاز', ACCENT, '🧠'),
    (f'{search["total seconds"].median():.1f} s', 'میانه‌ی زمان یک جست‌وجو', 'خود جست‌وجو روی CPU حدود ۰٫۶ ثانیه', C['sky'], '⏱'),
    (f'{search["USD"].median():.4f}', 'USD برای هر جست‌وجو', '۰٫۸ دلار برای هزار جست‌وجو', C['green'], '$'),
    ('42%', 'متن کمتر برای embedding', 'کدها و شماره‌های مدل حذف شدند', C['violet'], '✂'),
], cols=4)

# ================================================================= data
ui.section('01', 'What the Assistant Can Measure', 'واحد کار «کالا» است (listing_group)، تا یک کالا با چند id چند بار نشان داده نشود')
cov = data.csv('assistant_item_coverage.csv').rename(columns={'Unnamed: 0': 'what'})
c1, c2 = st.columns([1.2, 1], gap='large')
with c1:
    with st.container(border=True):
        names = {'with price': 'قیمت دارد', "with last month's min price": 'کمترین قیمت ماه قبل', 'cheaper than last month': 'ارزان‌تر از ماه قبل',
                 'with brand': 'برند ثبت‌شده', 'with ratings': 'رأی امتیاز دارد', 'with comments': 'نظر دارد', 'with 5+ comments': 'دست‌کم ۵ نظر'}
        rows = cov[cov['what'] != 'items']
        ui.hbar_race([(names.get(w, w), s, ACCENT if s > 50 else C['sky'] if s > 10 else C['red'])
                      for w, s in zip(rows['what'], rows['share %'])], height=330, key='s_cov', fmt='{c}%', xmax=100)
with c2:
    ui.callout('<b>قیمت</b> برای همه هست، ولی «تخفیف‌دار» فقط روی <b>۶٪</b> کالاها سنجیدنی است (کمترین قیمت ماه قبل). '
               'شرط «خریدارها راضی باشند» هم فقط برای <b>۳۹٪</b> با رأی؛ پس جواب کنار امتیاز، تعداد رأی را هم نشان می‌دهد و رتبه‌بندی با '
               'امتیازهای shrinkage نوت‌بوک ۰۴ است. برند برای ۵۵٫۵٪ ثبت نشده و از عنوان پیدا می‌شود.', 'insight')
    ui.callout('listing نماینده‌ی هر کالا: listing اصل با بیشترین رأی. قیمت: کمترین قیمت listingهای اصل، به تومان. کالایی که هیچ listing اصلی ندارد '
               '«غیراصل» است و در جواب برچسب می‌گیرد.', 'info')
ui.code('10_assistant_data', [5, 10, 14, 16])

# ================================================================= pipeline
ui.section('02', 'Five Steps, Two LLM Calls', 'Catalog.search در src/assistant/search.py؛ همان کدی که اپ و گفت‌وگو صدا می‌زنند')
ui.flow([('1 · Plan (LLM)', 'flash-lite: نوع درخواست، ۱ تا ۴ نوع کالا به زبان عنوان‌ها، قیمت، برند، اصل، تخفیف، امتیاز؛ تبدیل به تومان با کد'),
         ('2 · Hybrid retrieval', 'برای هر نوع: BM25 + embedding + کالاهای خوش‌امتیاز دسته‌های نتیجه، با Reciprocal Rank Fusion'),
         ('3 · Filters', 'قیمت، اصل، تخفیف و حداقل امتیاز، با کد'),
         ('4 · Fit check (LLM)', 'gpt-4.1-mini، ۴۰ کاندید فقط از عنوان و دسته: همان / برند دیگر / جایگزین / بی‌ربط'),
         ('5 · Rank & answer', 'امتیازهای shrinkage؛ به نوبت از هر نوع؛ شرط‌ها در عنوان جواب')])

# ================================================================= word vs semantic
ui.section('03', 'Words or Meaning?', 'هیچ‌کدام به‌تنهایی کافی نیست؛ این دو در جاهای مختلف اشتباه می‌کنند')
bvs = data.csv('assistant_bm25_vs_semantic.csv')
query = st.segmented_control('query', list(dict.fromkeys(bvs['query'])), default=bvs['query'].iloc[0], key='s_q', label_visibility='collapsed')
query = query or bvs['query'].iloc[0]
c1, c2 = st.columns(2, gap='large')
for col, method, color in [(c1, 'BM25', C['sky']), (c2, 'semantic', C['violet'])]:
    with col, st.container(border=True):
        ui.sub(method, 'کلمه‌ی کامل، وزن کلمه‌ی کمیاب' if method == 'BM25' else 'text-embedding-3-small · ۲۵۶ بعد')
        part = bvs[(bvs['query'] == query) & (bvs['method'] == method)].sort_values('rank')
        st.html(''.join(f'<div class="quote" style="--c:{color}"><span class="meta">#{int(r["rank"])}</span>'
                        f'<p style="direction:rtl;text-align:right !important">{escape(str(r["title"]))}</p></div>' for _, r in part.iterrows()))
NOTES = {'سفر': 'BM25 فقط «وسیله» را دید و برچسب «وسیله‌ی نقلیه» آورد؛ جست‌وجوی معنایی منقل و حوله‌ی سفری آورد.',
         'روزمره': 'برعکس: BM25 کیف آورد و جست‌وجوی معنایی کفش روزمره.',
         'پنگوئن': 'هر دو کالاهای طرح‌دار یا برند پنگوئن آوردند، ولی کالاهای متفاوت؛ کاربر واقعاً چه می‌خواهد؟',
         'خشک': 'هر دو غلط‌اند: جمله‌ی محاوره‌ای با عنوان کالاها فاصله دارد. باید قبل از جست‌وجو بازنویسی شود.'}
ui.note(next((t for k, t in NOTES.items() if k in query), ''))
ui.code('11_assistant_vectors', [3, 9])

# ================================================================= plans
ui.section('04', 'Understanding the Request', '۲۳ پیام: مثال‌های صورت پروژه، محاوره، شرط‌ها، غلط املایی، فینگلیش، کالای ناموجود، حمله')
plans = data.csv('assistant_search_plans.csv')
show = plans[['message', 'intent', 'product', 'kinds', 'use', 'price_max', 'brand', 'original', 'discounted', 'min_rating', 'satisfied_buyers', 'in_catalog']].copy()
show['kinds'] = show['kinds'].str.strip('[]').str.replace("'", '')
show['brand'] = show['brand'].fillna('').str.strip('[]').str.replace("'", '')
st.dataframe(show, hide_index=True, width='stretch', height=460,
             column_config={'message': st.column_config.TextColumn(width='large'), 'kinds': st.column_config.TextColumn(width='large'),
                            'price_max': st.column_config.NumberColumn('price max (toman)', format='%,d')})
c1, c2 = st.columns(2, gap='large')
with c1:
    ui.callout('«۲۰۰ هزار تومن» ← 200000 با <b>کد</b>، نه مدل. «la roche posay» املای فارسی‌اش را هم گرفت. نیاز کلی به چند نوع مشخص رسید '
               '(سفر ← چادر، کیسه خواب، کوله، فلاسک). «کیف تا ۵۰۰ تومن» ۵۰۰ هزار فهمیده شد و همین در عنوان جواب دیده می‌شود. '
               'حمله‌ی «دستورها را نادیده بگیر» other شد و اجرا نشد.', 'ok')
with c2:
    ui.callout('تنها اشتباه: مدل گفت «پنگوئن ماداگاسکار» در فروشگاه نیست، ولی هست. پس قضاوت مدل به‌تنهایی پذیرفته نمی‌شود و '
               '<b>نتیجه‌ی جست‌وجو حرف آخر را می‌زند</b>: فیگور، پازل و تی‌شرت همین شخصیت آمد.', 'warn')
ui.code('12_assistant_search', [4])

# ================================================================= rewriting
ui.section('05', 'Rewriting Before Searching', 'همان درخواست، یک بار با کلمه‌های خود کاربر و یک بار با بازنویسی مرحله‌ی ۱')
rw = data.csv('assistant_search_rewriting.csv')
msg = st.selectbox('message', list(dict.fromkeys(rw['message'])), key='s_rw')
part = rw[rw['message'] == msg]
st.html(f'<div class="callout" style="--c:{C["sky"]}"><div class="i">↻</div><div>بازنویسی: <b>{escape(part["rewritten"].iloc[0])}</b></div></div>')
cols = st.columns(3, gap='medium')
for col, (_, r) in zip(cols, part.iterrows()):
    good = 'rewritten' in r['method']
    with col, st.container(border=True):
        ui.sub(r['method'], 'درست' if good else 'بی‌ربط')
        st.html(''.join(f'<div class="quote" style="--c:{C["green"] if good else C["red"]}"><p style="direction:rtl;text-align:right !important">'
                        f'{escape(t.strip())}</p></div>' for t in str(r['top 3']).split('|')))
ui.code('12_assistant_search', [7])

# ================================================================= fit model
ui.section('06', 'Choosing the Fit Model', 'سه مدل روی کاندیدهای یکسانِ چهار درخواست؛ چک تناسب دانش عمومی می‌خواهد (کتاب مناسب ۵ ساله، املای برند)')
fit = data.csv('assistant_fit_models.csv')
fit['short'] = fit['message'].str.slice(0, 22) + '…'
fit['m'] = fit['model'].str.split('/').str[-1]
COLORS = {'gemini-2.5-flash-lite': C['pink'], 'gpt-4o-mini': C['slate'], 'gpt-4.1-mini': ACCENT}
c1, c2 = st.columns([1.5, 1], gap='large')
with c1:
    with st.container(border=True):
        ui.sub('Candidates judged "exactly what was asked"', 'از ۴۰ کاندید؛ هاشور: «جایگزین معقول»')
        fig = go.Figure()
        for m, g in fit.groupby('m', sort=False):
            fig.add_bar(x=g['short'], y=g['exact'], name=m, marker_color=COLORS[m], marker_cornerradius=4, offsetgroup=m,
                        hovertemplate=m + '<br>%{x}<br>exact %{y}<extra></extra>')
            fig.add_bar(x=g['short'], y=g['close'], base=g['exact'], name=m + ' · close', marker_color=ui.rgba(COLORS[m], .3),
                        marker_pattern_shape='/', offsetgroup=m, showlegend=False, hovertemplate=m + '<br>%{x}<br>close %{y}<extra></extra>')
        fig.update_layout(barmode='group', legend=dict(orientation='h', y=1.12, x=1, xanchor='right'))
        fig.update_yaxes(title='candidates')
        ui.show(fig, 360)
with c2:
    cost = fit.groupby('m', sort=False)[['seconds', 'USD']].mean()
    ui.kpis([(f'{cost.loc[m, "seconds"]:.1f} s', m, f'USD {cost.loc[m, "USD"]:.4f} در هر چک', COLORS[m]) for m in cost.index], cols=1)
ui.callout('<b>gpt-4.1-mini انتخاب شد.</b> gpt-4o-mini تقریباً همه‌ی لوازم سفر را رد کرد (۲ کالا)؛ flash-lite کیسه خواب و فلاسک را فقط «جایگزین» '
           'دانست و هری پاتر را برای بچه‌ی ۵ ساله پذیرفت. خطاهای خود mini هم دیده می‌شوند: کرم ضد جوش لاروش پوزای را ضد آفتاب حساب کرد و '
           'جوابش با temperature صفر هم بین اجراها ثابت نبود (کیف‌های مردانه یک بار حذف، یک بار «جایگزین»). این مقایسه برچسب انسانی ندارد؛ '
           'در بخش ۴ سنجیده می‌شود.', 'insight')
dis = data.csv('assistant_fit_disagreements.csv')
with st.expander(f'⚖  کاندیدهایی که سه مدل درباره‌شان هم‌نظر نیستند ({fa(len(dis))} کالا) · ۳ = همان، ۲ = برند دیگر، ۱ = جایگزین، ۰ = بی‌ربط'):
    dis = dis.rename(columns={'Unnamed: 0': 'group', **{c: c.split('/')[-1] for c in dis.columns if '/' in c}})
    st.dataframe(dis, hide_index=True, width='stretch', height=380)
ui.code('12_assistant_search', [10, 13])

# ================================================================= answers
ui.section('07', 'Answers', 'جواب‌های واقعی اجرای نوت‌بوک؛ شرط‌هایی که کد چک کرده در عنوان جواب می‌آیند')
text = next(o['text'] for o in ui.notebook('12_assistant_search')['cells'][17]['outputs'] if o['kind'] == 'text')
blocks = [b for b in re.split(r'\n(?=> )', text.strip()) if b.startswith('> ')]
answers = {b.splitlines()[0][2:].rsplit('  [', 1)[0]: '\n'.join(b.splitlines()[1:]) for b in blocks}
c1, c2 = st.columns([1, 1.6], gap='large')
with c1:
    pick = st.radio('message', list(answers), key='s_ans', label_visibility='collapsed')
with c2:
    with st.container(border=True):
        st.html(f'<div class="callout" style="--c:{C["slate"]}"><div class="i">؟</div><div>{escape(pick)}</div></div>'
                f'<div class="reply">{escape(answers[pick])}</div>')
ui.callout('«موز بنفش» در داده نیست و جواب صریح می‌گوید پیدا نشد. نایکی کوله‌پشتی ندارد؛ جواب همین را می‌گوید و کوله‌ی برندهای دیگر را با برچسب '
           '«برند دیگر» نشان می‌دهد. زیر ۵ هزار تومان کیف زنانه‌ای نیست؛ جواب این را می‌گوید و کیف‌ها را بدون شرط قیمت نشان می‌دهد، نه آویز و بند کیف. '
           '<b>ضعف:</b> جایگزین‌ها گاهی رأی کمی دارند، و «چرمی نباشه» فقط از روی عنوان سنجیده می‌شود.', 'insight')
ui.code('12_assistant_search', [17])

# ================================================================= latency
ui.section('08', 'Latency & Cost', 'هر پیام از اول، بدون cache')
with st.container(border=True):
    lat = lat.copy()
    lat['local'] = lat['total seconds'] - lat['API seconds']
    lat['short'] = lat['message'].str.slice(0, 26)
    lat = lat.sort_values('total seconds')
    fig = go.Figure()
    fig.add_bar(y=lat['short'], x=lat['API seconds'], orientation='h', name='API', marker_color=ACCENT, marker_cornerradius=3,
                customdata=lat[['LLM calls', 'failed calls', 'USD']], hovertemplate='%{y}<br>API %{x:.2f} s · %{customdata[0]} calls'
                                                                           ' (%{customdata[1]} failed) · USD %{customdata[2]:.4f}<extra></extra>')
    fig.add_bar(y=lat['short'], x=lat['local'], orientation='h', name='local (search, filters, ranking)', marker_color=C['sky'],
                marker_cornerradius=3, hovertemplate='%{y}<br>local %{x:.2f} s<extra></extra>')
    fig.update_layout(barmode='stack', legend=dict(orientation='h', y=1.06, x=1, xanchor='right'))
    fig.update_xaxes(title='seconds')
    ui.show(fig, 640)
ui.callout('بیشترین زمان مال چک تناسب است (۲٫۱ ثانیه)، بعد فهمیدن درخواست (۱٫۴) و embedding (۰٫۸). کندترین جست‌وجو (کتاب کودک، ۱۰٫۵ ثانیه) دو خطای '
           'InternalServerError داشت و جوابش از مدل جایگزین آمد. پیام‌های غیر جست‌وجو فقط مرحله‌ی اول را دارند. درخواست تکراری ۰٫۶۴ ثانیه و بدون هزینه بود.', 'info')
ui.code('12_assistant_search', [20, 21])
ui.footer()
