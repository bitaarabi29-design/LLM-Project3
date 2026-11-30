from html import escape

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from lib import bot, ui, viz
from lib.ui import C, fa

ACCENT = C['violet']
ui.set_accent(ACCENT, C['pink'])
ui.hero('Part 2 · Live demo', 'Manager Console',
        'یک دسته انتخاب کن و تحلیلش را ببین: شکایت‌ها با بازه‌ی ۹۵٪، جنبه‌هایی که بیشترین نارضایتی را دارند، اینکه شاکیان چقدر کمتر خرید را پیشنهاد می‌کنند، '
        'برندها، و کالاهای پرفروشی که کم پیشنهاد می‌شوند. همان کد نوت‌بوک ۱۵؛ دسته‌ای که قبلاً تحلیل شده از store می‌آید و تقریباً رایگان است.',
        chips=['Analyst · src/assistant/analyst.py', '1,500-comment sample', 'flash-lite tags', 'Wilson · Benjamini-Hochberg'],
        accent=ACCENT, accent2=C['pink'])

app = bot.load()
analyst = app['bot'].analyst
llm = app['llm']
READY = ['کرم ضد آفتاب', 'کیف زنانه', 'کتاب کودک و نوجوان']     # tagged in notebook 15: answered from the store
ss = st.session_state


@st.cache_data(show_spinner=False)
def category_sizes():
    counts = analyst.items.groupby('category')['n_comments'].sum().astype(int)
    return counts[counts > 0].sort_values(ascending=False)


sizes = category_sizes()
options = READY + [c for c in sizes.index if c not in READY]
c1, c2 = st.columns([2, 1], gap='medium')
with c1:
    category = st.selectbox('category', options, key='mc_cat', format_func=lambda c: f'{c} · {fa(f"{sizes.get(c, 0):,}")} نظر'
                            + (' · آماده' if c in READY else ''))
with c2:
    st.html(f'<div class="callout" style="--c:{C["green"] if category in READY else C["gold"]}"><div class="i">{"✓" if category in READY else "$"}</div>'
            f'<div>{"این دسته در نوت‌بوک ۱۵ تحلیل شده: از store، فوری و رایگان." if category in READY else "دسته‌ی تازه: حدود ۱۲ ثانیه و ۰٫۰۱ دلار برای اولین بار."}</div></div>')


def run(name, fn):
    """Runs one analysis, once per category, and keeps what it cost."""
    key = (name, category)
    cache = ss.setdefault('mc_results', {})
    if key not in cache:
        start = len(llm.log)
        with st.spinner('در حال خواندن و برچسب زدن نظرها…'):
            try:
                result = fn(category)
            except Exception as e:  # a failing analysis does not break the page
                result = {'lines': [f'این تحلیل الان ممکن نشد ({type(e).__name__}).'], 'table': pd.DataFrame()}
        calls = llm.log[start:]
        cache[key] = (result, sum(r['spent'] for r in calls), len(calls))
    return cache[key]


tab1, tab2, tab3, tab4 = st.tabs(['Complaints & aspects', 'Brands', 'Low recommendation', 'Ask a question'])
with tab1:
    if st.button('تحلیل شکایت‌ها', type='primary', key='mc_go') or ('complaints', category) in ss.get('mc_results', {}):
        result, spent, calls = run('complaints', analyst.complaints)
        table = result.get('table', pd.DataFrame())
        ui.note(f'{escape(result["lines"][0])} · {fa(calls)} تماس · USD {spent:.4f}')
        if not table.empty:
            c1, c2 = st.columns([1.3, 1], gap='large')
            with c1:
                with st.container(border=True):
                    ui.sub('Complaints', 'سهم از همه‌ی نظرهای نمونه، با بازه‌ی ۹۵٪ ویلسون')
                    t = table[table['complaints'] > 0].sort_values('complaint share').tail(10)
                    fig = go.Figure(go.Bar(y=t['aspect'], x=t['complaint share'], orientation='h', marker_cornerradius=4,
                                           marker_color=[ACCENT if k == 'product' else C['orange'] for k in t['kind']],
                                           error_x=dict(type='data', symmetric=False, array=t['complaint high'] - t['complaint share'],
                                                        arrayminus=t['complaint share'] - t['complaint low'], color=C['text2'], thickness=1.5, width=5),
                                           customdata=t[['complaints', 'comments']],
                                           hovertemplate='%{y}: %{x:.1%}<br>%{customdata[0]} of %{customdata[1]}<extra></extra>'))
                    fig.update_xaxes(tickformat='.0%')
                    ui.show(fig, 360)
                    ui.legend([('خود کالا', ACCENT), ('خرید و ارسال', C['orange'])])
            with c2:
                with st.container(border=True):
                    ui.sub('Unhappy share of mentions', 'از همه‌ی اشاره‌ها به یک جنبه، چه سهمی شکایت است')
                    m = table[(table['complaints'] + table['praise']) >= 10].sort_values('unhappy share')
                    fig = go.Figure(go.Bar(y=m['aspect'], x=m['unhappy share'], orientation='h', marker_cornerradius=4,
                                           marker_color=[C['red'] if v > 0.5 else C['green'] for v in m['unhappy share']],
                                           customdata=m['complaints'] + m['praise'], hovertemplate='%{y}: %{x:.0%} of %{customdata} mentions<extra></extra>'))
                    fig.add_vline(x=0.5, line_dash='dot', line_color=C['text2'])
                    fig.update_xaxes(tickformat='.0%', range=[0, 1])
                    ui.show(fig, 360)
            with st.container(border=True):
                ui.sub('Do complainers recommend less?', 'درصد پیشنهاد شاکیان هر جنبه در برابر بقیه؛ ستاره = تفاوت روشن')
                g = table[table['stated with'] >= 10].sort_values('complaint share', ascending=False).head(8)
                fig = go.Figure()
                for _, r in g.iterrows():
                    a = r['recommended with'] / max(r['stated with'], 1)
                    b = r['recommended without'] / max(r['stated without'], 1)
                    fig.add_scatter(x=[a, b], y=[r['aspect'] + (' ★' if r['recommend gap'] < -1.96 else '')] * 2, mode='lines+markers',
                                    line=dict(color=C['line2'], width=3), marker=dict(size=11, color=[C['red'], C['green']]), showlegend=False,
                                    hovertemplate='%{x:.0%}<extra></extra>')
                fig.update_xaxes(tickformat='.0%', range=[0, 1])
                ui.show(fig, 300)
                ui.legend([('شاکیان', C['red']), ('بقیه', C['green'])])
        with st.expander('متن جواب، همان‌طور که مدیر در گفت‌وگو می‌بیند'):
            st.html(f'<div class="reply">{escape(chr(10).join(result["lines"]))}</div>')
with tab2:
    if st.button('مقایسه‌ی برندهای اصلی', type='primary', key='mc_brands') or ('brands', category) in ss.get('mc_results', {}):
        result, spent, calls = run('brands', analyst.brands)
        table = result.get('table', pd.DataFrame())
        ui.note(f'{fa(calls)} تماس · USD {spent:.4f}')
        if not table.empty:
            fig = go.Figure(go.Scatter(x=table['recommend'], y=table['top complaint share'], mode='markers+text', text=table['brand'],
                                       textposition='top center', marker=dict(size=(table['comments'] ** 0.5) * 1.6 + 10, color=ACCENT, opacity=.85,
                                                                               line=dict(color=C['bg'], width=2)),
                                       customdata=table[['comments', 'top complaint', 'clear complaint gaps']],
                                       hovertemplate='%{text}<br>recommend %{x:.0%} · top complaint: %{customdata[1]} %{y:.0%}<br>'
                                                     '%{customdata[0]} comments<br>%{customdata[2]}<extra></extra>'))
            fig.add_vline(x=float(table['rest recommend'].mean()), line_dash='dot', line_color=C['text2'])
            fig.update_traces(textfont=dict(color=C['text']))
            fig.update_xaxes(tickformat='.0%', title='recommended (all votes of the brand)')
            fig.update_yaxes(tickformat='.0%', title='share of its top complaint')
            with st.container(border=True):
                ui.show(fig, 380)
        st.html(f'<div class="reply">{escape(chr(10).join(result["lines"]))}</div>')
with tab3:
    if st.button('کالاهای پرفروش با پیشنهاد پایین', type='primary', key='mc_low') or ('low', category) in ss.get('mc_results', {}):
        result, spent, calls = run('low', analyst.low_recommend)
        ui.note(f'{fa(calls)} تماس · USD {spent:.4f}')
        table = result.get('table', pd.DataFrame())
        if len(table):
            st.html(viz.cards(table, color=ACCENT))
        st.html(f'<div class="reply">{escape(chr(10).join(result["lines"]))}</div>')
with tab4:
    question = st.text_input('question', f'پرتکرارترین شکایت خریدارها توی دسته‌ی {category} چیه؟', key='mc_q', label_visibility='collapsed')
    if st.button('بپرس', type='primary', key='mc_ask') and question.strip():
        start = len(llm.log)
        with st.spinner('در حال تحلیل…'):
            answer = analyst.analyse(question.strip())
        spent = sum(r['spent'] for r in llm.log[start:])
        ui.kpis([(str(answer.get('analysis')), 'نوع تحلیل', '، '.join(answer.get('categories') or []) or '—', ACCENT),
                 (f'{spent:.4f}', 'USD', f'{fa(len(llm.log) - start)} تماس', C['gold'])], cols=2)
        st.html(f'<div class="reply">{escape(answer["answer"])}</div>')
ui.footer()
