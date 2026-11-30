import plotly.graph_objects as go
import streamlit as st

from lib import data, ui
from lib.ui import C, fa

ACCENT = C['teal']
ui.set_accent(ACCENT, C['sky'])
ui.hero('Part 1 · Notebook 04', 'Item Scores — Ratings With Few Votes',
        'امتیاز ۵ از ۲ رأی و ۴٫۷ از ۱۰۰۰ رأی قابل مقایسه نیستند. هر کالا بین میانگین خودش و میانگین دسته‌اش قرار می‌گیرد و k از خود داده درمی‌آید '
        '(Empirical Bayes)؛ همین مدل یک <b>بازه‌ی ۹۰٪</b> هم می‌دهد. جست‌وجو و مقایسه‌ی بخش دوم با این امتیازها مرتب می‌کنند و روشن بودن تفاوت را با همین بازه‌ها می‌سنجند.',
        chips=['04_item_scores.ipynb', 'score = (n·mean + k·category mean) / (n + k)', 'k = σ² / τ² = 25'], accent=ACCENT)
ui.kpis([
    ('25', 'k: رأی لازم تا هم‌وزن میانگین دسته', 'σ² = ۱٫۳۳ · τ² = ۰٫۰۵۳', ACCENT, 'k'),
    ('2–3.5×', 'دقیق‌تر از میانگین خام', 'با ۱ تا ۵ رأی اول، روی رأی‌های بعدی', C['green'], '🎯'),
    ('88–89%', 'پوشش واقعی بازه‌ی ۹۰٪', 'امتیاز ستاره‌ای', C['sky'], '↔'),
    ('2.6%', 'کالاهایی با اطمینان زیاد', '۶۱٪ هیچ رأیی ندارند', C['gold'], '◐'),
], cols=4)

ui.section('01', 'The Problem', 'با یک رأی ۴۰٪ کالاها دقیقاً ۵ دارند؛ از ۵۱ رأی به بالا هیچ‌کدام')
c1, c2 = st.columns(2, gap='large')
with c1:
    ui.figure('04_item_scores/cell006_0.json', 'ِ۵ کم‌رأی بیشتر نویز است تا کیفیت', key='sc_five', height=320, accent=ACCENT)
with c2:
    ui.figure('04_item_scores/cell010_0.json', 'خط مدل τ² + σ²/n روی همه‌ی گروه‌ها می‌نشیند', key='sc_fit', height=320, accent=ACCENT)
ui.code('04_item_scores', [6, 9, 10, 11])

ui.section('02', 'Try It', 'n رأی با میانگین m در دسته‌ای با میانگین ۴٫۱: score و بازه‌اش')
SIGMA2, TAU2, PRIOR = 1.33, 0.053, 4.1
c1, c2 = st.columns([1, 1.4], gap='large')
with c1:
    n = st.slider('number of ratings', 1, 1000, 2, key='sc_n')
    m = st.slider('raw mean', 1.0, 5.0, 5.0, 0.1, key='sc_m')
    k = SIGMA2 / TAU2
    score = (n * m + k * PRIOR) / (n + k)
    half = 1.645 * (1 / (1 / TAU2 + n / SIGMA2)) ** 0.5
    share = n / (n + k)
    level = 'low' if share <= 0.5 else 'medium' if share <= 0.8 else 'high'
    ui.kpis([(f'{score:.2f}', 'score', f'بازه‌ی ۹۰٪: {score - half:.2f} تا {score + half:.2f}', ACCENT),
             (level, 'اطمینان', f'سهم خود کالا {share:.2f}', C['gold'])], cols=2)
with c2:
    with st.container(border=True):
        ns = [1, 2, 3, 5, 8, 13, 20, 35, 60, 100, 200, 400, 1000]
        scores = [(x * m + k * PRIOR) / (x + k) for x in ns]
        halves = [1.645 * (1 / (1 / TAU2 + x / SIGMA2)) ** 0.5 for x in ns]
        fig = go.Figure()
        fig.add_scatter(x=ns + ns[::-1], y=[s + h for s, h in zip(scores, halves)] + [s - h for s, h in zip(scores, halves)][::-1],
                        fill='toself', fillcolor=ui.rgba(ACCENT, .14), line=dict(width=0), hoverinfo='skip', name='90% interval')
        fig.add_scatter(x=ns, y=scores, mode='lines', line=dict(color=ACCENT, width=3), name='score')
        fig.add_hline(y=m, line_dash='dot', line_color=C['gold'])
        fig.add_hline(y=PRIOR, line_dash='dot', line_color=C['slate'])
        fig.add_scatter(x=[n], y=[score], mode='markers', marker=dict(size=14, color=C['gold'], line=dict(color=C['bg'], width=2)), name='this item')
        fig.update_xaxes(type='log', title='number of ratings')
        fig.update_yaxes(title='stars', range=[1, 5.2])
        fig.update_layout(legend=dict(orientation='h', y=1.12, x=1, xanchor='right'))
        ui.show(fig, 320)
ui.note('خط زرد نقطه‌چین میانگین خام، خط خاکستری میانگین دسته. مثال صورت سؤال: ۵ از ۲ رأی به ۴٫۱۳ می‌رسد (۳٫۷۶ تا ۴٫۴۹)، ۴٫۷ از ۱۰۰۰ رأی ۴٫۶۸ می‌ماند.')

ui.section('03', 'Validation on Later Ratings', 'n امتیاز اول هر کالا دیده می‌شود و میانگین امتیازهای بعدی‌اش پیش‌بینی می‌شود')
c1, c2 = st.columns(2, gap='large')
with c1:
    ui.figure('04_item_scores/cell017_0.json', 'خطای score حدود ۰٫۲۵ ستاره، در برابر ۰٫۴۴ تا ۰٫۸۹ برای میانگین خام', key='sc_val', height=340, accent=ACCENT)
with c2:
    ui.figure('04_item_scores/cell018_0.json', 'k یادگرفته‌شده (۲۲٫۶) با بهترین k روی آزمون (۱۸) یک خطا دارد', key='sc_k', height=340, accent=ACCENT)
ui.callout('<b>مثال صورت سؤال در داده‌ی واقعی:</b> ۵٬۵۵۷ کالا با دو امتیاز ۵ شروع کردند؛ score آن‌ها ۴٫۰۴ است و امتیازهای بعدی‌شان به‌طور میانگین '
           '<b>۴٫۱۱</b> شد، نه ۵. امتیازهای اول کالا از امتیازهای بعدی بالاتر نیستند، پس مشکل فقط کمی رأی است، نه تازه بودن کالا.', 'ok')
ui.code('04_item_scores', [15, 16, 17, 18])

ui.section('04', 'Rank by Score or by Interval Low?', 'امتیازهای قبل از یک تاریخ مرتب می‌کنند و امتیازهای بعد قضاوت می‌کنند')
c1, c2 = st.columns([1.3, 1], gap='large')
with c1:
    ui.figure('04_item_scores/cell021_2.json', 'score و پایین بازه در ۱۰ کالای اول هر دسته تقریباً یکسان‌اند', key='sc_rank', height=340, accent=ACCENT)
with c2:
    ex = data.csv('score_example_ranking.csv')
    with st.container(border=True):
        how = st.segmented_control('ranked by', list(dict.fromkeys(ex['ranked_by'])), default=ex['ranked_by'].iloc[0], key='sc_ex',
                                   label_visibility='collapsed') or ex['ranked_by'].iloc[0]
        part = ex[ex['ranked_by'] == how].head(10)
        ui.sub('Top 10 sunscreens', how)
        rows = ''.join(f'<tr><td style="direction:rtl;text-align:right">{r.title[:40]}</td><td>{r.rating:.1f} ({fa(r.n_ratings)})</td>'
                       f'<td>{r.rating_score:.2f}</td></tr>' for r in part.itertuples())
        st.html(f'<table class="board"><tr><td>item</td><td>raw (votes)</td><td>score</td></tr>{rows}</table>')
ui.callout('با میانگین خام هر ۱۰ کالا ۵٫۰ از ۱ تا ۴ رأی‌اند؛ با score کالاهای پررأیِ ۴٫۴ بالا می‌آیند. در ترتیب کل کالاها score بهتر است و پایین بازه حتی از '
           'میانگین خام بدتر، چون کالاهای پررأی را بیش از اندازه جلو می‌اندازد. پس بخش دوم با rating_score مرتب می‌کند و بازه را فقط نمایش می‌دهد.', 'insight')
ui.code('04_item_scores', [21, 24, 26, 29])
ui.footer()
