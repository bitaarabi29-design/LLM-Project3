from html import escape

import plotly.graph_objects as go
import streamlit as st

from lib import data, ui
from lib.ui import C, PART, fa

ACCENT = C['teal']
ui.set_accent(ACCENT, PART['model'])
ui.hero('Part 3 · Notebook 09', 'Asking an LLM Instead of Training',
        'آیا بدون آموزش و فقط با پرسیدن از یک LLM هم می‌شود وضعیت پیشنهاد را تشخیص داد؟ چهار مدل API پروژه روی ۱۰۰۰ نظر validation سنجیده شدند، '
        'بهترین تنظیم یک بار روی ۲۰۰۰ نظر test اجرا شد و مدل‌های آموزش‌دیده روی <b>همان نظرها</b> کنارش آمدند.',
        chips=['09_recommendation_llm.ipynb', '20 comments per request', 'temperature 0', 'paired bootstrap'], accent=ACCENT)
val = data.csv('llm_val_results.csv')
test = data.csv('llm_test_sample.csv').set_index('model')
cost = data.csv('llm_latency_cost.csv')
ui.kpis([
    (f'{test.loc[test.index.str.contains("gpt-4.1")].iloc[0]["macro_f1"]:.4f}', 'gpt-4.1 روی ۲۰۰۰ نظر test', 'few-shot', ACCENT, '🤖'),
    (f'{test.loc["FaBERT", "macro_f1"]:.4f}', 'FaBERT روی همان نظرها', 'فاصله‌ی ۰٫۰۴۱۵، معنادار', PART['model'], '🎯'),
    ('$115', 'برچسب یک میلیون نظر با gpt-4.1', 'FaBERT: بدون هزینه‌ی API', C['red'], '$'),
    ('17/17', 'جمله‌های آزمون کاربر با gpt-4.1', 'از جمله «😡😡😡»', C['gold'], '✓'),
], cols=4)

ui.section('01', 'The Prompt', 'همان سؤالی که دیجی‌کالا از نویسنده می‌پرسد، با سه گزینه‌ی خودش')
ui.flow([('Batch of 20', 'دستور و مثال‌ها یک بار برای ۲۰ نظر شماره‌دار؛ جواب یک JSON با ۲۰ برچسب'),
         ('Few-shot', 'از هر کلاس سه نظر کوتاه از train (۴ تا ۲۵ کلمه)'),
         ('Broken reply', 'با temperature صفر تکرار همان جواب خراب را می‌دهد؛ پس نصف می‌شود تا تک‌نظر'),
         ('Validation → test', 'تنظیم روی ۱۰۰۰ نظر validation؛ یک بار روی ۲۰۰۰ نظر test')])

ui.section('02', 'Choosing the LLM Setting', '۱۰۰۰ نظر validation با توزیع طبیعی کلاس‌ها')
v = val.copy()
v['label'] = v['model'].str.split('/').str[-1] + ' · ' + v['prompt']
c1, c2 = st.columns([1.3, 1], gap='large')
with c1:
    with st.container(border=True):
        fig = go.Figure(go.Scatter(x=v['USD per 1M comments'], y=v['macro_f1'], mode='markers+text', text=v['label'], textposition='top center',
                                   marker=dict(size=v['seconds per comment'] * 60 + 12, color=[C['slate'], C['sky'], C['pink'], C['violet'], ACCENT],
                                               line=dict(color=C['bg'], width=2)),
                                   customdata=v[['f1_no_idea', 'tokens per comment', 'seconds per comment']],
                                   hovertemplate='%{text}<br>Macro F1 %{y:.4f} · no_idea F1 %{customdata[0]:.3f}<br>%{customdata[1]:.0f} tokens · '
                                                 '%{customdata[2]:.3f} s per comment · USD %{x:.1f} per 1M<extra></extra>'))
        fig.add_hline(y=0.7532, line_dash='dot', line_color=PART['model'])
        fig.add_annotation(x=1, xref='paper', y=0.7532, text='FaBERT on all validation 0.7532', showarrow=False, yshift=10, xanchor='right',
                           font=dict(color=PART['model']))
        fig.update_traces(textfont=dict(color=C['text2'], size=11))
        fig.update_xaxes(type='log', title='USD per 1M comments (log) · bubble = seconds per comment')
        fig.update_yaxes(title='Macro F1 on 1,000 validation comments', range=[0.58, 0.78])
        ui.show(fig, 380)
with c2:
    ui.callout('few-shot gpt-4o-mini را از ۰٫۶۱۱۸ به ۰٫۶۷۰۳ رساند. gpt-4.1 بهترین است (۰٫۷۱۱۸) ولی ۲۰ برابر flash-lite (۰٫۶۹۸۳) هزینه دارد. '
               'gpt-4.1-mini هم گران‌تر و هم ضعیف‌تر از flash-lite است. فقط gpt-4.1 در فاصله‌ی ۰٫۰۰۵ از بهترین است، پس همان انتخاب شد.', 'insight')
    bad = data.csv('llm_bad_replies.csv')
    ui.note('جواب خراب فقط از gpt-4o-mini: ' + '، '.join(f'{fa(int(r["bad replies"]))} بار «{r["problem"]}» در دسته‌های {fa(int(r["batch size"]))}تایی'
                                                          for _, r in bad.iterrows()) + '. هیچ نظری بی‌جواب نماند.')
    ui.callout('<b>سخت‌ترین کلاس</b> برای همه‌ی LLMها no_idea است، با F1 حداکثر ۰٫۴۲۸۶؛ FaBERT روی کل validation ۰٫۵۳۷۱. مرز این کلاس را برچسب‌های خود '
               'کاربران مشخص می‌کنند و مدل آموزش‌دیده آن را از داده یاد گرفته.', 'warn')
ui.code('09_recommendation_llm', [5, 9, 11])

ui.section('03', 'The Same 2,000 Test Comments', 'paired bootstrap: همان نمونه‌ها برای هر دو مدل')
c1, c2 = st.columns([1.3, 1], gap='large')
with c1:
    with st.container(border=True):
        t = test.reset_index()
        colors = [C['sky'], C['violet'], PART['model'], C['teal'], ACCENT]
        fig = go.Figure(go.Bar(x=t['model'].str.replace('openai/', ''), y=t['macro_f1'], marker_color=colors[:len(t)], marker_cornerradius=6,
                               error_y=dict(type='data', symmetric=False, array=t['ci_high'] - t['macro_f1'], arrayminus=t['macro_f1'] - t['ci_low'],
                                            color=C['text2'], thickness=1.5, width=6),
                               text=[f'{v:.4f}' for v in t['macro_f1']], textposition='outside'))
        fig.update_traces(textfont=dict(color=C['text2']), cliponaxis=False)
        fig.update_yaxes(range=[0.6, 0.82], title='Macro F1 (95% CI)')
        ui.show(fig, 330)
with c2:
    ui.callout('FaBERT ۰٫۷۴۵۹، gpt-4.1 ۰٫۷۰۴۲؛ فاصله‌ی <b>۰٫۰۴۱۵</b> معنادار است (بازه‌ی ۰٫۰۱۲۹ تا ۰٫۰۶۸۱). حتی یک مدل قوی بدون آموزش به مدل آموزش‌دیده نمی‌رسد.', 'ok')
ui.code('09_recommendation_llm', [13])

ui.section('04', 'Tests Like a User', 'همان جمله‌های نوت‌بوک ۰۸؛ ستون‌های دیگر مدل‌های آموزش‌دیده')
tests = data.csv('llm_user_tests.csv').fillna({'text': '(empty)', 'expected': '—', 'FaBERT': '—', 'LLM': '—'})
rows = ''.join(f'<tr class="{"" if r["FaBERT"] == r["expected"] else "me"}"><td style="direction:rtl;text-align:right">{escape(str(r["text"]))}</td>'
               f'<td>{r["expected"]}</td><td>{r["FaBERT"]}</td><td>{r["LLM"]}</td></tr>' for _, r in tests.iterrows())
st.html(f'<table class="board"><tr><td>text</td><td>expected</td><td>FaBERT</td><td>gpt-4.1</td></tr>{rows}</table>')
ui.note('ردیف رنگی: تنها جمله‌ای که FaBERT اشتباه گفت و gpt-4.1 درست («😡😡😡»). LLM معنی ایموجی را از پیش‌آموزش می‌داند؛ مدل آموزش‌دیده فقط آنچه در داده دیده.')

ui.section('05', 'Latency & Cost', 'برای میلیون‌ها نظر برچسب‌دار، مدل آموزش‌دیده بهتر است')
with st.container(border=True):
    fig = go.Figure(go.Bar(y=cost['model'], x=cost['hours for 1M comments'], orientation='h', marker_cornerradius=4,
                           marker_color=[C['sky'], PART['model'], C['green'], C['red']],
                           text=[f'{h:.2f} h · ${u:.0f}' for h, u in zip(cost['hours for 1M comments'], cost['API USD for 1M comments'])],
                           textposition='outside', customdata=cost['ms per comment'],
                           hovertemplate='%{y}<br>%{x:.2f} hours · %{customdata:.1f} ms per comment<extra></extra>'))
    fig.update_traces(cliponaxis=False, textfont=dict(color=C['text2']))
    fig.update_xaxes(type='log', title='hours to label 1M comments (log)')
    ui.show(fig, 260)
ui.callout('gpt-4.1 برای هر نظر حدود ۱٫۳ ثانیه طول می‌کشد: حدود ۱۰۰ برابر FaBERT روی GPU و ۹ برابر روی CPU. LLM وقتی به کار می‌آید که داده‌ی برچسب‌دار نباشد؛ '
           'همین کار در بخش ۲ پروژه انجام شد، جایی که برچسبی برای «نکته‌های نظرها» وجود نداشت.', 'insight')
ui.code('09_recommendation_llm', [16, 19])
ui.footer()
