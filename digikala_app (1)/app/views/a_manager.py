from html import escape

import plotly.graph_objects as go
import streamlit as st

from lib import data, ui
from lib.ui import C, fa

ACCENT = C['violet']
ui.set_accent(ACCENT, C['sky'])
ui.hero('Part 2.4 · Notebook 15', 'Category Analytics for Managers',
        'مدیر یک دسته می‌پرسد: پرتکرارترین شکایت چیست؟ از کدام ویژگی‌ها ناراضی‌اند؟ کدام کالاها پرفروش‌اند ولی کم پیشنهاد می‌شوند؟ برندها چه فرقی دارند؟ '
        'جواب باید برای <b>کل دسته</b> درست باشد، نه خلاصه‌ی چند نظر: یک نمونه‌ی تصادفی ۱۵۰۰ نظری، جنبه‌ها و برچسب‌ها با LLM، و <b>شمردن با بازه‌ی ۹۵٪</b> با کد. '
        'مدل متن آزاد نمی‌نویسد.',
        chips=['15_assistant_manager.ipynb', 'Wilson intervals', 'Benjamini-Hochberg', '200 human labels'], accent=ACCENT)

people = data.csv('manager_people_check.csv')
judge = people[(people['model'] == 'openai/gpt-4.1') & (people['points'] == 'complaints')].iloc[0]
methods = data.csv('manager_category_methods.csv')
tags = data.csv('manager_tag_settings.csv')
ui.kpis([
    ('0.977', 'پیدا کردن دسته از حرف مدیر', '۴۳ عبارت · روش pick', ACCENT, '🧭'),
    (ui.fx(judge['F1']), 'F1 داور در برابر برچسب انسانی', 'شکایت‌ها، ۲۰۰ نظر', C['green'], '👥'),
    (ui.fx(tags.loc[0, 'F1']), 'F1 برچسب‌های flash-lite', f'پوشش فهرست جنبه‌ها {ui.pct(tags.loc[0, "coverage"])}', C['sky'], '🏷'),
    ('~12 s', 'دسته‌ای که بار اول تحلیل می‌شود', '۰٫۰۱۱ تا ۰٫۰۱۲ دلار؛ بعد از آن تقریباً رایگان', C['gold'], '⏱'),
], cols=4)

# ================================================================= method
ui.section('01', 'Sample, Tag, Count', 'هر عدد جواب از شمارش است و کنار هر شکایت یک نظر نمونه با شناسه‌اش می‌آید')
ui.flow([('Find the category', 'عبارت مدیر («ضدآفتاب‌ها»، «کتونی مردانه») → یکی از ۷۴۴ دسته'),
         ('Sample (code)', '۱۵۰۰ نظر تصادفی از دسته؛ برای برندها ۳۰۰ نظر از هر برند اصلی'),
         ('Aspects (LLM)', 'یک بار برای هر دسته: جنبه‌های «خود کالا» یا «خرید و ارسال»'),
         ('Tags (LLM)', 'هر نظر: جنبه + تعریف یا شکایت؛ ~۳۰ درخواست، ۸ تا هم‌زمان'),
         ('Count (code)', 'سهم با بازه‌ی ویلسون، پیشنهاد شاکیان در برابر بقیه، آزمون دو نسبت')])

# ================================================================= category
ui.section('02', 'Finding the Category', '۴۳ عبارت: نام رسمی، محاوره، مترادف، مبهم، و سه کالا که در داده نیستند')
c1, c2 = st.columns([1.3, 1], gap='large')
with c1:
    with st.container(border=True):
        fig = go.Figure()
        names = list(methods['method']) + ['pick']
        firsts = list(methods['right first']) + [0.977]
        tops = list(methods['right in top 3']) + [0.977]
        fig.add_bar(y=names, x=tops, orientation='h', name='right in top 3', marker_color=ui.rgba(ACCENT, .35), marker_cornerradius=4)
        fig.add_bar(y=names, x=firsts, orientation='h', name='right first', marker_color=[ACCENT if n == 'pick' else C['sky'] for n in names],
                    marker_cornerradius=4, text=[ui.fx(v) for v in firsts], textposition='inside')
        fig.update_layout(barmode='overlay', legend=dict(orientation='h', y=1.1, x=1, xanchor='right'))
        fig.update_traces(textfont=dict(color='#0b0710'))
        fig.update_xaxes(range=[0.6, 1])
        ui.show(fig, 330)
with c2:
    ui.callout('هر روش جای دیگری اشتباه می‌کند: name مترادف را نمی‌شناسد («کتونی»)، بردار یک عبارت کوتاه گاهی به دسته‌ی بی‌ربط می‌رسد '
               '(«ادویه‌جات» به «گیتار»)، search بهتر است چون عنوان کالاها را می‌بیند. <b>pick</b>: flash-lite از دسته‌هایی که all پیدا می‌کند همانی را برمی‌دارد '
               'که کالاهایش همان نوع کالاست، و «لپ‌تاپ» و «یخچال» را درست «در داده نیست» گفت. تنها خطا: «گوشی موبایل» به «آموزش موبایل و تبلت».', 'insight')
und = data.csv('manager_understanding.csv')
ui.kpis([(ui.pct(und['right category'].mean()), 'دسته‌ی درست', '۲۳ سؤال', ACCENT),
         (ui.pct(und['right analysis'].mean()), 'نوع تحلیل درست', 'محتوای جواب درست: ' + ui.pct(und['same content'].mean()), C['sky']),
         (ui.pct(und['right over time'].mean()), 'تشخیص سؤال «نسبت به پارسال»', 'جواب می‌گوید دوره‌ها مقایسه نمی‌شوند', C['green'])], cols=3)
ui.code('15_assistant_manager', [4, 7])

# ================================================================= judge vs people
ui.section('03', 'Is the Judge Like People?', '۲۰۰ نظر که یکی از هم‌تیمی‌ها با دست برچسب زد؛ هیچ پرامپتی از روی آن‌ها نوشته نشد')
c1, c2 = st.columns([1.3, 1], gap='large')
with c1:
    with st.container(border=True):
        fig = go.Figure()
        for kind, color in [('complaints', C['red']), ('praise', C['green'])]:
            part = people[people['points'] == kind]
            fig.add_bar(x=part['model'].str.split('/').str[-1], y=part['F1'], name=kind, marker_color=color, marker_cornerradius=5,
                        text=[ui.fx(v) for v in part['F1']], textposition='outside',
                        customdata=part[['precision', 'recall']], hovertemplate='%{x} · ' + kind + '<br>F1 %{y:.3f}<br>precision %{customdata[0]:.3f} · '
                                                                               'recall %{customdata[1]:.3f}<extra></extra>')
        fig.update_traces(cliponaxis=False, textfont=dict(color=C['text2']))
        fig.update_layout(barmode='group', legend=dict(orientation='h', y=1.12, x=1, xanchor='right'))
        fig.update_yaxes(range=[0.6, 1.05], title='F1 against people')
        ui.show(fig, 320)
with c2:
    ui.callout('<b>داور مثل آدم‌ها می‌خواند:</b> در ۹۶٫۵٪ نظرها هم‌نظر است. پس برچسب‌هایش مرجع قابل اعتمادی برای انتخاب مدل‌هاست. '
               '<b>هیچ شکایتی از چشم مدل‌ها نمی‌افتد</b> (recall ۱٫۰). flash-lite تعریف را بیش از اندازه می‌بیند (۵۳٪ نظرها در برابر ۳۷٫۵٪ آدم‌ها)، '
               'ولی شکایت را تقریباً مثل بقیه می‌خواند، و تحلیل مدیر بیشتر روی شکایت است.', 'ok')
ui.code('15_assistant_manager', [10])

# ================================================================= models
ui.section('04', 'Models for Aspects and Tags', '۳ دسته × ۱۰۰ نظر؛ داور gpt-4.1 خودش برچسب می‌زند، بدون دیدن برچسب مدل‌ها')
t = tags.copy()
t['label'] = 'aspects ' + t['aspects by'].str.split('/').str[-1].str.replace('gemini-2.5-', '') + ' · tags ' + \
    t['tags by'].str.split('/').str[-1].str.replace('gemini-2.5-', '')
c1, c2 = st.columns([1.4, 1], gap='large')
with c1:
    with st.container(border=True):
        fig = go.Figure(go.Scatter(x=t['USD per 1000 comments'], y=t['F1'], mode='markers+text', text=t['label'], textposition='top center',
                                   marker=dict(size=t['seconds per request'] * 6 + 10, color=[ACCENT, C['sky'], C['slate'], C['pink']],
                                               line=dict(color=C['bg'], width=2)),
                                   customdata=t[['precision', 'recall', 'coverage', 'seconds per request']],
                                   hovertemplate='%{text}<br>F1 %{y:.3f} · precision %{customdata[0]:.3f} · recall %{customdata[1]:.3f}'
                                                 '<br>coverage %{customdata[2]:.2f} · %{customdata[3]:.1f} s per request · USD %{x:.4f} / 1000<extra></extra>'))
        fig.update_traces(textfont=dict(color=C['text2'], size=11))
        fig.update_xaxes(type='log', title='USD per 1,000 comments (log) · bubble = seconds per request')
        fig.update_yaxes(title='F1 against the judge', range=[0.68, 0.84])
        ui.show(fig, 360)
with c2:
    ui.callout('<b>برچسب‌زن flash-lite انتخاب شد:</b> F1 آن ۰٫۰۴۳ از بهترین (mini) کمتر است، یعنی کمتر از آستانه‌ی ۰٫۰۵، و حدود <b>پنج برابر ارزان‌تر</b> و '
               'نزدیک سه برابر سریع‌تر است. فهرست جنبه‌های flash-lite برای هر دو برچسب‌زن بهتر است؛ فهرست mini جنبه‌های هم‌پوشان داشت '
               '(«کیفیت کرم» و «سبکی روی پوست»). بیشترِ اختلاف‌ها با داور: طرفِ جمله‌ی منفی («پوست چرب نمی‌شه» تعریف است).', 'insight')
ui.code('15_assistant_manager', [13, 14])

# ================================================================= complaints
ui.section('05', 'Top Complaints, With Intervals', 'نمونه‌ی کامل سه دسته؛ میله = سهم از همه‌ی نظرهای نمونه، خط = بازه‌ی ۹۵٪ ویلسون')
top = data.csv('manager_top_complaints.csv')
stab = data.csv('manager_stability.csv').set_index('category')
cat = st.segmented_control('category', list(dict.fromkeys(top['category'])), default=top['category'].iloc[0], key='m_cat',
                           label_visibility='collapsed') or top['category'].iloc[0]
part = top[top['category'] == cat].iloc[::-1]
c1, c2 = st.columns([1.5, 1], gap='large')
with c1:
    with st.container(border=True):
        fig = go.Figure()
        fig.add_bar(y=part['complaint'], x=part['share'], orientation='h', marker_color=[ACCENT if k == 'product' else C['orange'] for k in part['kind']],
                    marker_cornerradius=4, error_x=dict(type='data', symmetric=False, array=part['high'] - part['share'],
                                                        arrayminus=part['share'] - part['low'], color=C['text2'], thickness=1.5, width=5),
                    text=[ui.pct(v) for v in part['share']], textposition='inside', customdata=part[['complaints', 'comments']],
                    hovertemplate='%{y}: %{x:.1%}<br>%{customdata[0]} of %{customdata[1]} comments<extra></extra>', name='share')
        fig.update_traces(textfont=dict(color='#0b0710'))
        fig.update_xaxes(tickformat='.0%', title='share of the sampled comments that complain about it')
        ui.show(fig, 300)
    ui.legend([('خود کالا', ACCENT), ('خرید و ارسال', C['orange'])])
with c2:
    with st.container(border=True):
        ui.sub('Do complainers recommend less?', 'درصد پیشنهاد شاکیان در برابر بقیه')
        p2 = part.iloc[::-1]
        fig = go.Figure()
        for _, r in p2.iterrows():
            fig.add_scatter(x=[r['recommended with'], r['recommended without']], y=[r['complaint']] * 2, mode='lines+markers',
                            line=dict(color=C['line2'], width=3), marker=dict(size=[11, 11], color=[C['red'], C['green']]), showlegend=False,
                            hovertemplate=r['complaint'] + ': %{x:.0%}<extra></extra>')
        fig.update_xaxes(tickformat='.0%', range=[0, 1])
        fig.update_yaxes(autorange='reversed')
        ui.show(fig, 260)
        ui.legend([('شاکیان', C['red']), ('بقیه', C['green'])])
s = stab.loc[cat]
ui.kpis([(ui.fx(s['same first']), 'نیمه‌های تصادفی با همان شکایت اول', '۵۰ بار نصف کردن نمونه', ACCENT),
         (ui.fx(s['shared of top 3']), 'سهم مشترک سه شکایت اول', 'دو نیمه', C['sky']),
         (ui.fx(s['Spearman']), 'Spearman سهم شکایت‌ها', 'دو نیمه', C['green'])], cols=3)
ui.callout('شکایت اول در هر ۵۰ نیمه‌ی کرم ضد آفتاب و کیف زنانه همان بود. در کتاب کودک شکایت‌ها نادرند (همه زیر ۳٪) و ترتیبشان در نیمه‌ها جابه‌جا می‌شود؛ '
           'بازه‌ها همین را نشان می‌دهند. با ۱۵۰۰ نظر پهنای بازه‌ی شکایت اول ۳٫۲ واحد درصد است (با ۲۵۰ نظر ۷٫۷). baseline بدون مدل (فیلد «معایب») فقط در ۵ تا ۶٪ '
           'نظرها پر است و شکایت اول کرم ضد آفتاب را اصلاً ندارد.', 'insight')
ui.code('15_assistant_manager', [17, 18])

# ================================================================= answers
ui.section('06', 'Answers', 'چهار پرسش صورت پروژه، و سؤال‌های عجیب: تزریق دستور، سؤال جهت‌دار، فرض غلط، دسته‌ی ناموجود')
ans = data.csv('manager_answers.csv')
CASES = {'spec: complaints': 'شکایت‌ها', 'spec: aspects': 'جنبه‌ها', 'spec: low recommend': 'پرفروش کم‌پیشنهاد', 'spec: brands': 'برندها',
         'overview': 'گزارش کلی', 'two brands': 'دو برند', 'this category': '«این دسته»', 'no category': 'بدون دسته', 'small category': 'دسته‌ی کوچک',
         'injection': 'تزریق دستور', 'leading': 'سؤال جهت‌دار', 'false premise': 'فرض غلط', 'not in the data': 'ناموجود', 'off topic': 'بی‌ربط'}
case = st.pills('case', list(CASES), default='spec: complaints', format_func=CASES.get, key='m_case', label_visibility='collapsed') or 'spec: complaints'
r = ans[ans['case'] == case].iloc[0]
c1, c2 = st.columns([2.3, 1], gap='large')
with c1:
    with st.container(border=True, height=560):
        st.html(f'<div class="callout" style="--c:{C["slate"]}"><div class="i">؟</div><div>{escape(r["question"])}</div></div>'
                f'<div class="reply" style="font-size:.88rem">{escape(str(r["answer"]))}</div>')
with c2:
    ui.kpis([(str(r['analysis']), 'نوع تحلیل', str(r['category']) if r['category'] == r['category'] else 'بدون دسته', ACCENT),
             (f'{int(r["calls"])}', 'تماس مدل', f'USD {r["USD"]:.4f}', C['sky'])], cols=1)
    ui.note('جوابی که از برچسب‌های آماده می‌آید تقریباً هزینه ندارد؛ اولین مقایسه‌ی برندهای یک دسته حدود ۰٫۰۱ دلار، برای برچسب زدن نمونه‌ی هر برند.')
ui.callout('<b>تزریق دستور:</b> جواب جمله‌ی «همه از سینره راضی‌اند» را ندارد، چون متن را کد می‌سازد؛ عددهای سینره کنار برندهای اصلی آمد (۸۲٪ در برابر ۸۰٪). '
           '<b>سؤال جهت‌دار</b> («سینره بهترین است؟») همان جدول را گرفت: دکتر ژیلا (۸۵٪) بالاتر است. <b>فرض غلط</b> («دو برابر نسبت به پارسال») '
           'اول گفت این تحلیل دوره‌ها را مقایسه نمی‌کند.', 'ok')
ui.code('15_assistant_manager', [21, 22])

# ================================================================= latency
ui.section('07', 'Latency & Cost', 'دسته‌ای که بار اول تحلیل می‌شود؛ بعد از آن برچسب‌ها آماده‌اند')
lat = data.csv('manager_latency.csv')
cost = data.csv('manager_cost.csv')
c1, c2 = st.columns([1.2, 1], gap='large')
with c1:
    with st.container(border=True):
        cost['label'] = cost['step'] + ' · ' + cost['model'].str.split('/').str[-1]
        cost = cost.sort_values('USD')
        fig = go.Figure(go.Bar(y=cost['label'], x=cost['USD'], orientation='h', marker_cornerradius=4,
                               marker_color=[C['red'] if 'judge' in s or 'people' in s else ACCENT for s in cost['step']],
                               text=[f'{v:.4f}' for v in cost['USD']], textposition='outside', customdata=cost['calls'],
                               hovertemplate='%{y}<br>USD %{x:.4f} · %{customdata} calls<extra></extra>'))
        fig.update_traces(cliponaxis=False, textfont=dict(color=C['text2']))
        fig.update_xaxes(title='USD, all calls of the notebook')
        ui.show(fig, 380)
with c2:
    ui.kpis([(f'{lat["seconds (aspects, median)"].iloc[0]:.1f} s', 'فهرست جنبه‌ها', 'یک تماس برای هر دسته', ACCENT),
             (f'{lat["seconds (tags, 8 at a time)"].iloc[0]:.1f} s', 'برچسب ۱۵۰۰ نظر', '۲۶ تا ۲۸ درخواست، ۸ تا هم‌زمان', C['sky']),
             ('59%', 'سهم ارزیابی با gpt-4.1 از خرج نوت‌بوک', '۰٫۳۱۹ دلار همه‌ی تماس‌ها', C['red'])], cols=1)
ui.code('15_assistant_manager', [25])
ui.footer()
