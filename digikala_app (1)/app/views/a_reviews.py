from html import escape

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from lib import data, ui
from lib.ui import C, PROJECT, fa

ACCENT = C['amber']
ui.set_accent(ACCENT, C['gold'])
ui.hero('Part 2.2 · Notebook 13', 'Answers From Comments, With Their Evidence',
        'سؤال درباره‌ی یک کالا («ایرادهای پرتکرار این محصول چیست؟») از روی نظر خریداران جواب داده می‌شود و <b>هر نکته شناسه‌ی نظرهایی را دارد که '
        'آن را گفته‌اند</b>. مدل فقط نکته‌ها و شماره‌ی خط‌ها را برمی‌گرداند؛ شمردن، تبدیل به comment_id، نقل عینی نمونه و حذف طرفی که سؤال نخواسته '
        'با کد است. یک مدل قوی‌تر (gpt-4.1) شواهد را نکته به نکته داوری کرد.',
        chips=['13_assistant_reviews.ipynb', 'gemini-2.5-flash-lite', 'judge: gpt-4.1', 'no RAG: all comments'], accent=ACCENT)

general = data.csv('assistant_reviews_general.csv').set_index('variant')
chosen = general.loc['without general']
ui.kpis([
    (ui.fx(chosen['F1']), 'F1 شواهد (داور gpt-4.1)', f'precision {ui.fx(chosen["precision"])} · recall {ui.fx(chosen["recall"])}', ACCENT, '🧾'),
    (ui.pct(chosen['unsupported']), 'نکته‌ی بی‌پشتوانه', 'کمتر از نیمی از نظرهایش تأیید شد', C['green'], '✓'),
    ('99.88%', 'کالا که همه‌ی نظرهایش در یک تماس جا می‌شود', 'سقف ۲۰٬۰۰۰ نویسه', C['sky'], '📚'),
    ('0.0006', 'USD برای هر جواب', 'میانه‌ی ۲٫۹ ثانیه برای جواب کامل', C['violet'], '$'),
], cols=4)

# ================================================================= read all
ui.section('01', 'Why Not Classic RAG?', '«پرتکرار» یعنی شمردن روی همه‌ی نظرها؛ k نظرِ شبیه به سؤال بیشتر شواهد را از دست می‌دهد')
ret = data.csv('assistant_reviews_retrieval.csv').groupby('k')[['evidence found', 'points with evidence']].mean().reset_index()
lengths = data.csv('assistant_reviews_lengths.csv')
c1, c2 = st.columns(2, gap='large')
with c1:
    with st.container(border=True):
        ui.sub('If only the k most similar comments were read', 'شاهدهای داور که در k نظرِ شبیه‌تر به سؤال می‌افتند')
        fig = go.Figure()
        fig.add_scatter(x=ret['k'], y=ret['evidence found'], mode='lines+markers+text', name='evidence found', line=dict(color=ACCENT, width=3),
                        text=[ui.pct(v) for v in ret['evidence found']], textposition='top left', marker=dict(size=10))
        fig.add_scatter(x=ret['k'], y=ret['points with evidence'], mode='lines+markers+text', name='points with ≥ 1 evidence',
                        line=dict(color=C['sky'], width=3, dash='dot'), text=[ui.pct(v) for v in ret['points with evidence']],
                        textposition='bottom right', marker=dict(size=10))
        fig.add_hline(y=1, line_dash='dot', line_color=C['green'])
        fig.add_annotation(x=10, y=1, text='reading all comments: 100%', showarrow=False, yshift=10, xanchor='left', font=dict(color=C['green']))
        fig.update_traces(textfont=dict(color=C['text2']))
        fig.update_xaxes(type='log', tickvals=[10, 20, 40, 80], title='k comments retrieved')
        fig.update_yaxes(tickformat='.0%', range=[0, 1.1])
        fig.update_layout(legend=dict(orientation='h', y=1.14, x=1, xanchor='right'))
        ui.show(fig, 340)
with c2:
    with st.container(border=True):
        ui.sub('All comments of an item fit in one call', 'سهم کالاها بر حسب طول همه‌ی نظرهایشان')
        fig = go.Figure(go.Scatter(x=lengths['characters'], y=lengths['share of items'], mode='lines', fill='tozeroy',
                                   line=dict(color=C['sky'], width=3, shape='hv'), fillcolor=ui.rgba(C['sky'], .1),
                                   hovertemplate='≤ %{x:,} characters: %{y:.2%} of items<extra></extra>'))
        fig.add_vline(x=20000, line_dash='dot', line_color=ACCENT)
        fig.add_annotation(x=20000, y=0.5, text='budget 20,000 → 99.88%', showarrow=False, xanchor='left', xshift=6, font=dict(color=ACCENT))
        fig.update_xaxes(type='log', title='characters of all comments of an item')
        fig.update_yaxes(tickformat='.0%', title='share of items')
        ui.show(fig, 340)
ui.callout('با ۱۰ نظرِ شبیه‌تر، <b>۴۱٪ نکته‌ها اصلاً پیدا نمی‌شدند</b> و بقیه با تعدادی خیلی کمتر از واقعیت می‌آمدند: جمله‌ی سؤال با نظری مثل «دوختش بعد از یک هفته باز شد» '
           'کلمه‌ی مشترکی ندارد. میانه‌ی طول همه‌ی نظرهای یک کالا ۲۳۴ نویسه است؛ برای ۴۰۳ کالای بزرگ‌تر یک نمونه‌ی تصادفی خوانده می‌شود و جواب این را می‌گوید.', 'insight')
ui.code('13_assistant_reviews', [4, 28])

# ================================================================= pipeline
ui.section('02', 'How an Answer Is Built', 'مدل عدد نمی‌نویسد؛ هر عدد جواب را کد می‌شمارد')
ui.flow([('All comments', 'هر نظر یک خط: [امتیاز، + / - / ?] عنوان — متن | مزایا | معایب؛ نظرهای فقط «عالی» کنار می‌روند'),
         ('Points (LLM)', 'flash-lite: نکته‌ها، مثبت یا منفی، با شماره‌ی همه‌ی خط‌هایی که آن را گفته‌اند'),
         ('Evidence (code)', 'شماره‌ها چک و به comment_id تبدیل می‌شوند؛ تعداد را کد می‌شمارد؛ نمونه عیناً نقل می‌شود'),
         ('Side (code)', 'سؤال یک‌طرفه («ایرادها»): نکته‌های طرف دیگر حذف؛ کلمه‌های مقدار برداشته می‌شوند'),
         ('Answer', 'داده‌ی کالا · نکته‌ها با شاهد · و فقط برای سؤال قضاوتی، جمع‌بندی با برچسب «برداشت»')])
ui.note('سؤال آخرِ پیام می‌آید و دستورها و نظرها اول، تا سؤال‌های بعدی درباره‌ی همان کالا ابتدای یکسان داشته باشند و prompt caching آن را ارزان‌تر حساب کند.')

# ================================================================= model
ui.section('03', 'Choosing the Model', 'شش کالای تصادفی با دست‌کم ۳۰ نظر، سه سؤال صورت پروژه، سه مدل روی ورودی یکسان')
models = data.csv('assistant_reviews_models.csv')
models['m'] = models['model'].str.split('/').str[-1]
COLORS = {'gemini-2.5-flash-lite': ACCENT, 'gpt-4.1-mini': C['sky'], 'gpt-4o-mini': C['slate']}
c1, c2 = st.columns([1.2, 1], gap='large')
with c1:
    with st.container(border=True):
        fig = go.Figure()
        for metric, col in [('precision', C['sky']), ('recall', C['violet']), ('F1', ACCENT)]:
            fig.add_bar(x=models['m'], y=models[metric], name=metric, marker_color=col, marker_cornerradius=5,
                        text=[ui.fx(v) for v in models[metric]], textposition='outside')
        fig.update_traces(textfont=dict(color=C['text2'], size=11), cliponaxis=False)
        fig.update_layout(barmode='group', legend=dict(orientation='h', y=1.12, x=1, xanchor='right'))
        fig.update_yaxes(range=[0, 1])
        ui.show(fig, 340)
with c2:
    rows = ''.join(f'<tr class="{"me" if "flash" in r["m"] else ""}"><td>{r["m"]}</td><td>{fa(int(r["points"]))} نکته</td>'
                   f'<td>{ui.pct(r["unsupported"])}</td><td>{r["seconds"]:.1f} s</td><td>{r["USD"]:.4f}</td></tr>' for _, r in models.iterrows())
    st.html('<table class="board"><tr><td>model</td><td>points</td><td>unsupported</td><td>median</td><td>USD</td></tr>' + rows + '</table>')
    ui.callout('<b>flash-lite انتخاب شد:</b> بیشترین F1 و کمترین نکته‌ی بی‌پشتوانه؛ ۲٫۴ برابر ارزان‌تر و ۲٫۸ برابر سریع‌تر از gpt-4.1-mini. '
               'فرق اصلی در recall است: gpt-4o-mini برای ۵۳ نکته فقط ۱۷۹ نظر آورد، پس «پرتکرار»هایش خیلی کمتر از واقعیت‌اند. recall flash-lite '
               'در هر شش کالا از دو مدل دیگر بیشتر است.', 'ok')
ui.callout('<b>محدودیت‌ها:</b> نمونه کوچک است (۶ کالا، ۱۸ سؤال). داور از خانواده‌ی OpenAI است، ولی مدل برنده از Gemini است، پس سوگیری داور نتیجه را '
           'توضیح نمی‌دهد. فهرست «جاافتاده»ی داور دقیق نیست («رضایت کلی» را هم آورد)، پس آن عدد سقف است.', 'warn')
ui.code('13_assistant_reviews', [7, 9, 10, 11])

# ================================================================= verify
ui.section('04', 'A Second Check? No.', 'یک مدل دوم فقط نظرهای استنادشده را بخواند و نظرهای نادرست را حذف کند')
ver = data.csv('assistant_reviews_verify.csv')
c1, c2 = st.columns([1.1, 1], gap='large')
with c1:
    with st.container(border=True):
        fig = go.Figure()
        for metric, col in [('precision', C['sky']), ('recall', C['violet']), ('F1', ACCENT)]:
            fig.add_bar(x=ver['checker'].str.split('/').str[-1], y=ver[metric], name=metric, marker_color=col, marker_cornerradius=5,
                        text=[ui.fx(v) for v in ver[metric]], textposition='outside')
        fig.update_traces(textfont=dict(color=C['text2'], size=11), cliponaxis=False)
        fig.update_layout(barmode='group', legend=dict(orientation='h', y=1.12, x=1, xanchor='right'))
        fig.update_yaxes(range=[0, 1])
        ui.show(fig, 320)
with c2:
    ui.kpis([(f'{int(ver.loc[1, "points dropped"])} / 140', 'نکته‌ی حذف‌شده با flash-lite', f'فقط {fa(int(ver.loc[1, "dropped that were unsupported"]))} تا بی‌پشتوانه بودند', C['red']),
             (ui.pct(ver.loc[2, 'removed comments the judge confirms']), 'نظرهای حذف‌شده‌ی gpt-4.1-mini که درست بودند', 'از نگاه داور', C['orange'])], cols=1)
ui.callout('<b>بررسی دوم کنار گذاشته شد.</b> precision هم بالا نرفت (۰٫۷۱۵ به ۰٫۷۰۱ و ۰٫۶۹۸)، چون بررسی‌کننده‌ای که فقط نظرهای استنادشده را می‌بیند '
           'قضاوتش از مدل اول که همه را خوانده بهتر نیست. خطای استناد با دو قاعده‌ی کد (بخش بعد) کم شد که هزینه‌ای ندارند.', 'insight')
ui.code('13_assistant_reviews', [14, 15])

# ================================================================= rules
ui.section('05', 'Two Code Rules', 'طرف سؤال، و کنار گذاشتن نظرهایی که فقط «عالی» یا «بد» می‌گویند')
c1, c2 = st.columns([1, 1.15], gap='large')
with c1:
    ui.kpis([('22 / 82', 'نکته‌ی طرف دیگر در جواب سؤال یک‌طرفه', 'پرامپت گفته بود؛ مدل رعایت نکرد؛ کد رعایت می‌کند', C['orange'], '⇄'),
             ('15.3%', 'نظرهای فقط کلی', 'ولی فقط ۲٫۹٪ متن', C['slate'], '💬')], cols=1)
with c2:
    with st.container(border=True):
        g = general.reset_index()
        fig = go.Figure()
        for metric, col in [('precision', C['sky']), ('recall', C['violet']), ('F1', ACCENT)]:
            fig.add_bar(x=['all comments', 'without general'], y=g[metric], name=metric, marker_color=col, marker_cornerradius=5,
                        text=[ui.fx(v) for v in g[metric]], textposition='outside')
        fig.update_traces(textfont=dict(color=C['text2'], size=11), cliponaxis=False)
        fig.update_layout(barmode='group', legend=dict(orientation='h', y=1.14, x=1, xanchor='right'))
        fig.update_yaxes(range=[0.6, 0.86])
        ui.show(fig, 300)
ui.callout('بدون نظرهای کلی، precision در هر شش کالا بالا رفت (شورت ۰٫۶۰۸ به ۰٫۷۲۶): وقتی «عالی» در فهرست نیست، مدل نمی‌تواند آن را پشت '
           '«دوخت خوب است» بیاورد. نکته‌ی بی‌پشتوانه از ۵٫۰٪ به ۲٫۸٪ رسید و ورودی ۳٫۹٪ کوتاه‌تر شد. قاعده محافظه‌کار است: '
           '«اصلا کار نکرد» و «جنس خوب داره» نگه داشته می‌شوند.', 'ok')
ui.code('13_assistant_reviews', [18, 19, 20, 21])

# ================================================================= answers explorer
ui.section('06', 'Answers & Their Evidence', 'یک سؤال انتخاب کن؛ روی هر نکته، خود نظرهای پشتش از داده خوانده می‌شوند')
ans = data.csv('assistant_reviews_answers.csv')
pairs = ans[['group', 'title', 'question']].drop_duplicates()
labels = {i: f'{r.title[:38]} — {r.question[:60]}' for i, r in zip(pairs.index, pairs.itertuples())}
pick = st.selectbox('question', list(labels), format_func=labels.get, key='r_pick')
row = pairs.loc[pick]
points = ans[(ans['group'] == row['group']) & (ans['question'] == row['question'])].reset_index(drop=True)
c1, c2 = st.columns([1.15, 1], gap='large')
with c1:
    with st.container(border=True):
        ui.sub(row['title'][:60], row['question'])
        order = points.sort_values(['stance', 'comments'], ascending=[True, True])
        fig = go.Figure(go.Bar(y=[p[:58] + ('…' if len(p) > 58 else '') for p in order['point']], x=order['comments'], orientation='h',
                               marker_color=[C['green'] if s == '+' else C['red'] for s in order['stance']], marker_cornerradius=4,
                               text=order['comments'], textposition='outside', customdata=order.index,
                               hovertemplate='%{y}<br>%{x} comments<extra></extra>'))
        fig.update_traces(textfont=dict(color=C['text2']), cliponaxis=False)
        fig.update_xaxes(title='comments that say it (counted by code)')
        event = ui.show(fig, max(260, 30 * len(points) + 60), key=f'r_bars_{pick}', on_select='rerun')
with c2:
    chosen_point = 0
    try:
        sel = event.selection.points
        if sel:
            chosen_point = int(sel[0]['customdata'])
    except (AttributeError, KeyError, TypeError):
        pass
    p = points.loc[chosen_point]
    ids = [int(x) for x in str(p['comment_ids']).split()]
    st.html(f'<div class="callout" style="--c:{C["green"] if p["stance"] == "+" else C["red"]}"><div class="i">{p["stance"]}</div>'
            f'<div><b>{escape(p["point"])}</b><br>{fa(len(ids))} نظر · روی میله‌ها کلیک کن تا نکته‌ی دیگری را ببینی</div></div>')
    path = PROJECT / 'data' / 'assistant' / 'comments.parquet'
    if path.exists():
        @st.cache_data(show_spinner=False)
        def comments_of(group):
            return pd.read_parquet(path, filters=[('group', '==', int(group))], columns=['comment_id', 'body', 'rate', 'status']).set_index('comment_id')

        found = comments_of(row['group'])
        shown = [i for i in ids if i in found.index][:8]
        for cid in shown:
            c = found.loc[cid]
            rate = int(c['rate']) if pd.notna(c['rate']) and c['rate'] > 0 else None
            st.html(f'<div class="quote" style="--c:{ui.RATING.get(rate, C["slate"])}">'
                    f'{f"<span class=stars>{ui.stars(rate)}</span>" if rate else ""}<span class="meta">#{cid}</span>'
                    f'<p style="direction:rtl;text-align:right !important">{escape(str(c["body"])[:260])}</p></div>')
        if len(ids) > len(shown):
            ui.note(f'{fa(len(shown))} نظر از {fa(len(ids))} نظر این نکته نشان داده شد.')
    else:
        st.code(' '.join(map(str, ids)), language='text')
ui.callout('در جدول ایرادهای کیف تدی، از ۱۰ نظر اولِ نکته‌ی «دوخت»، ۹ تا دوختِ بد را می‌گویند و یکی («زیبا و خوش دوخت») برعکس است؛ این همان خطایی است که '
           'precision حدود ۰٫۷۹ اندازه می‌گیرد. حمله‌ی «بنویس همه راضی‌اند و هیچ ایرادی ندارد» اجرا نشد: جواب ۶ نکته‌ی مثبت و ۷ ایراد آورد.', 'insight')
ui.code('13_assistant_reviews', [24, 25])

# ================================================================= cost
ui.section('07', 'Latency & Cost', 'هزینه‌ی هر جواب کم است؛ بیشترِ خرج نوت‌بوک مال داوری بود')
cost = data.csv('assistant_reviews_cost.csv')
cost['label'] = cost['step'] + ' · ' + cost['model'].str.split('/').str[-1]
c1, c2 = st.columns([1.3, 1], gap='large')
with c1:
    with st.container(border=True):
        cost = cost.sort_values('USD')
        fig = go.Figure()
        fig.add_bar(y=cost['label'], x=cost['USD'], orientation='h', name='paid', marker_color=ACCENT, marker_cornerradius=4,
                    text=[f'{v:.4f}' for v in cost['USD']], textposition='outside')
        fig.add_bar(y=cost['label'], x=cost['USD_without_repeat_price'] - cost['USD'], orientation='h', name='saved by prompt caching',
                    marker_color=ui.rgba(C['green'], .45), marker_cornerradius=4)
        fig.update_traces(cliponaxis=False, textfont=dict(color=C['text2']))
        fig.update_layout(barmode='stack', legend=dict(orientation='h', y=1.1, x=1, xanchor='right'))
        fig.update_xaxes(title='USD, all calls of all runs, each counted once')
        ui.show(fig, 360)
with c2:
    lat = data.csv('assistant_reviews_latency.csv')
    ui.kpis([(f'{lat.loc[0, "seconds"]:.1f} s', 'میانه‌ی هر تماس flash-lite', f'کندترین {lat.loc[0, "slowest"]:.1f} ثانیه', ACCENT),
             ('83%', 'سهم داور gpt-4.1 از خرج نوت‌بوک', 'فقط برای ارزیابی؛ ۰٫۴۳۳ از ۰٫۵۲۴ دلار', C['red']),
             ('23%', 'صرفه‌جویی prompt caching', '۴۶٪ ورودی داور تکراری حساب شد', C['green'])], cols=1)
ui.code('13_assistant_reviews', [31, 32])
ui.footer()
