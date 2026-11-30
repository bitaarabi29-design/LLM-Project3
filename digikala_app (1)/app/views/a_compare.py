import re
from html import escape

import plotly.graph_objects as go
import streamlit as st

from lib import data, ui
from lib.ui import C, fa

ACCENT = C['orange']
ui.set_accent(ACCENT, C['gold'])
ui.hero('Part 2.3 · Notebook 14', 'Comparing Products — Facts, Evidence, Inference',
        'صورت پروژه می‌خواهد سه چیز از هم جدا باشند و هیچ حرف بی‌پشتوانه‌ای واقعیت جلوه نکند: <b>داده‌ی فروشگاه</b> (کد مقایسه می‌کند و می‌گوید '
        'تفاوت با این تعداد رأی روشن است یا نه)، <b>شواهد نظرها</b> (سهم نظرهای هر نکته، با شناسه‌ی نظر) و <b>برداشت مدل</b> با برچسب «نه واقعیت قطعی». '
        'مدل فقط جدول شمرده‌شده را می‌بیند، نه خود نظرها و نه حرف کاربر.',
        chips=['14_assistant_compare.ipynb', 'two-step conclusion · flash-lite', 'two-proportion test', 'judge: gpt-4.1'], accent=ACCENT)

settings = data.csv('assistant_compare_settings.csv')
best = settings.iloc[2]
clear = data.csv('assistant_compare_clear.csv').set_index('Unnamed: 0')['pairs of alternatives']
ui.kpis([
    (ui.fx(best['score']), 'امتیاز حالت انتخاب‌شده', 'دو مرحله · flash-lite · ۱۵ مقایسه', ACCENT, '⚖'),
    ('15/15', 'انتخاب کالا، هم‌راستا با داده', 'از نگاه داور gpt-4.1', C['green'], '✓'),
    (ui.pct(clear['either clear']), 'جفت‌هایی که داده‌ی فروشگاه برنده‌ی روشن دارد', f'از {fa(int(clear["pairs"]))} جفت جایگزین', C['sky'], '◐'),
    ('0.0018', 'USD برای مقایسه‌ی دو کالا', 'میانه‌ی ۶٫۴ ثانیه از صفر', C['violet'], '$'),
], cols=4)

# ================================================================= three parts
ui.section('01', 'Three Parts, Kept Apart', 'هر بخش جواب از کجا می‌آید')
st.html(f"""<div class="vs" style="grid-template-columns: 1fr 1fr 1fr; gap:.8rem">
<div class="side" style="--c:{C['sky']}"><h4>1 · Shop data (code)</h4><p>قیمت، کمترین قیمت ماه قبل، امتیاز، درصد پیشنهاد، اصل بودن و تعداد فروشنده.
اگر اندازه‌ها فرق کند، <b>قیمت هر واحد</b>. تفاوت امتیاز و پیشنهاد فقط وقتی «روشن» است که بیشتر از ۱٫۶۴۵ خطای معیار باشد (امتیازهای shrinkage نوت‌بوک ۰۴).</p></div>
<div class="side" style="--c:{C['amber']}"><h4>2 · Comment evidence (LLM + code)</h4><p>نظرهای هر کالا با روش ۲٫۲ و یک سؤال یکسان («نقاط قوت و ضعف پرتکرار»).
کد سهم نظرهای هر نکته را از همه‌ی نظرهای آن کالا می‌شمارد. جواب هر کالا ذخیره می‌شود و دوباره به کار می‌رود.</p></div>
<div class="side" style="--c:{ACCENT}"><h4>3 · Inference (LLM, two steps)</h4><p>تماس اول نکته‌ها را زیر جنبه‌های مشترک جمع می‌کند؛ کد سهم هر جنبه و روشن بودن تفاوت را
با آزمون دو نسبت می‌سنجد؛ تماس دوم از همین جدول کالای بهتر را انتخاب می‌کند یا می‌گوید برنده‌ای نیست. کد ارجاع‌های ناموجود را حذف می‌کند و کنار هر دلیل عددش را می‌نویسد.</p></div>
</div>""")

# ================================================================= shop data
ui.section('02', 'Bigger Is Not Always Clearly Better', 'در ۴۴۶ جفت «جایگزین» از یک دسته، داده‌ی فروشگاه چقدر برنده نشان می‌دهد؟')
c1, c2 = st.columns([1, 1.2], gap='large')
with c1:
    with st.container(border=True):
        ui.rings([('rating clear', clear['rating clear'], C['sky']), ('recommend clear', clear['recommend clear'], C['violet']),
                  ('either clear', clear['either clear'], ACCENT)], height=290, key='cmp_rings',
                 center_text=ui.pct(clear['either clear']))
        ui.legend([(f'امتیاز · {ui.pct(clear["rating clear"])}', C['sky']), (f'پیشنهاد · {ui.pct(clear["recommend clear"])}', C['violet']),
                   (f'یکی از دو · {ui.pct(clear["either clear"])}', ACCENT)])
with c2:
    ui.callout('امتیاز ۴٫۲ درمالیفت با ۱۷۷۴ رأی از ۴٫۱ سینره با ۲۰۰۰ رأی <b>روشن جدا نمی‌شود</b>، ولی ۴٫۴ کیف تدی با ۳۲۳ رأی از ۳٫۹ روشا با ۶۱۸۳ رأی روشن بیشتر است. '
               'در نزدیک دوسوم جفت‌ها داده‌ی فروشگاه برنده‌ای نشان نمی‌دهد؛ آنجا فقط شواهد نظرها کالای بهتر را نشان می‌دهد.', 'insight')
    ui.callout(f'در {ui.pct(clear["sizes differ, same unit"])} جفت‌ها اندازه‌ها فرق دارد. درمالیفت ۳۴٪ ارزان‌تر از سینره است، ولی ۴۰ میلی‌لیتر است و سینره ۵۰؛ '
               'هر میلی‌لیتر آن فقط ۱۷٪ ارزان‌تر است. کد قیمت هر واحد را هم مقایسه می‌کند.', 'warn')
ui.code('14_assistant_compare', [4, 5])

# ================================================================= settings
ui.section('03', 'One Step or Two? Which Model?', 'داور gpt-4.1: نکته در جنبه‌ی درست، دلیل درست و بدون اغراق، انتخابی که از داده نتیجه می‌شود')
s = settings.copy()
s['label'] = s['setting'].str.replace('gemini-2.5-flash-lite', 'flash-lite').str.replace('gpt-4.1-mini', 'mini')
c1, c2 = st.columns([1.35, 1], gap='large')
with c1:
    with st.container(border=True):
        ui.sub('Score of each setting', 'میانگین سه سهم؛ روی جفت‌ها و سه‌تایی‌ها')
        order = s.sort_values('score')
        fig = go.Figure()
        for col, name, color in [('score on pairs', 'pairs', ACCENT), ('score on triples', 'triples', C['violet'])]:
            fig.add_bar(y=order['label'], x=order[col], orientation='h', name=name, marker_color=color, marker_cornerradius=4,
                        text=[ui.fx(v) if v == v else '' for v in order[col]], textposition='outside')
        fig.add_scatter(y=order['label'], x=order['score'], mode='markers', name='overall', marker=dict(symbol='diamond', size=12, color=C['text'],
                        line=dict(color=C['bg'], width=1)), hovertemplate='%{y}: %{x:.4f}<extra></extra>')
        fig.update_traces(cliponaxis=False, textfont=dict(color=C['text2'], size=10), selector=dict(type='bar'))
        fig.update_layout(barmode='group', legend=dict(orientation='h', y=1.08, x=1, xanchor='right'))
        fig.update_xaxes(range=[0.7, 1.0])
        ui.show(fig, 470)
with c2:
    pick = st.selectbox('setting', list(s['label']), index=2, key='cmp_set')
    r = s[s['label'] == pick].iloc[0]
    ui.radar([('points in aspect', 1), ('sound reasons', 1), ('choice from data', 1)],
             [(pick, [r['points in the right aspect'], r['sound reasons'], r['choice follows from the data']], ACCENT),
              ('two steps, flash-lite', [best['points in the right aspect'], best['sound reasons'], best['choice follows from the data']], C['sky'])],
             height=300, key='cmp_radar', lo=0.5)
    ui.note(f'{r["seconds"]:.1f} ثانیه · USD {r["USD"]:.4f} برای برداشت · سهم مقایسه‌هایی که کالایی انتخاب کرد: {fa(ui.pct(r["choices"]))}')
ui.callout('<b>دو مرحله با flash-lite انتخاب شد</b>: بیشترین امتیاز روی همه‌ی ۱۵ مقایسه، انتخاب درست در هر ۱۵ مقایسه، یک‌سوم هزینه‌ی mini. '
           'دو مرحله خیلی بهتر از یک مرحله است (جفت‌ها: ۰٫۷۹۴ به ۰٫۹۳۶): وقتی مدل جدول شمرده‌شده را می‌بیند، دلیل‌هایش کمتر اغراق دارند. '
           '«دو طرف» و «ترتیب» امتیاز flash-lite را بالا نبردند و کنار رفتند.', 'ok')
ui.callout('<b>خطاهای حالت انتخاب‌شده:</b> ۱۱ دلیل از ۶۰ درست نبودند؛ پنج‌تا فقط به تفاوت‌هایی تکیه دارند که کد نامطمئن نشان داده و جواب کنارشان '
           'می‌نویسد «هیچ‌کدام روشن نیست»؛ بقیه اغراق می‌کنند یا «ذکر نشده» را «نداشتن» می‌گیرند. نمونه کوچک است (۱۰ جفت و ۵ سه‌تایی) و داور یک مدل است.', 'warn')
ui.code('14_assistant_compare', [8, 9, 10])

# ================================================================= reasons explorer
ui.section('04', 'Every Reason, Judged', 'دلیل‌های هر حالت: به چه داده‌ای تکیه دارند و داور چه گفت')
reasons = data.csv('assistant_compare_reasons.csv')
c1, c2 = st.columns([1, 2.6])
with c1:
    setting = st.selectbox('setting', list(dict.fromkeys(reasons['setting'])), index=0, key='cmp_rs',
                           format_func=lambda x: x.replace('gemini-2.5-flash-lite', 'flash-lite').replace('gpt-4.1-mini', 'mini'))
    part = reasons[reasons['setting'] == setting]
    verdict = st.radio('verdict', ['all', 'sound', 'not sound'], horizontal=False, key='cmp_v')
    ok = part['supported'].astype(str).eq('True') & ~part['overstated'].astype(str).eq('True')
    ui.kpis([(f'{int(ok.sum())}/{len(part)}', 'دلیل درست', setting.split(',')[0], ACCENT)], cols=1)
with c2:
    if verdict == 'sound':
        part = part[ok]
    elif verdict == 'not sound':
        part = part[~ok]
    html = []
    for _, r in part.head(30).iterrows():
        good = str(r['supported']) == 'True' and str(r['overstated']) != 'True'
        tag = 'درست' if good else 'اغراق' if str(r['overstated']) == 'True' else 'بی‌پشتوانه'
        html.append(f'<div class="quote" style="--c:{C["green"] if good else C["red"]}"><span class="meta" style="direction:ltr;display:inline-block">'
                    f'{tag} · uses: {escape(str(r["uses"]))}{" · marked unclear" if str(r["marked unclear"]) == "True" else ""} · {r["products"]} products</span>'
                    f'<p style="direction:rtl;text-align:right !important">{escape(str(r["reason"]))}</p></div>')
    with st.container(height=520):
        st.html(''.join(html) or '<p class="note">هیچ دلیلی</p>')

# ================================================================= answers
ui.section('05', 'Full Answers', 'نمونه‌ی صورت پروژه و حالت‌های خاص، همان‌طور که خریدار می‌بیند')
text = next(o['text'] for o in ui.notebook('14_assistant_compare')['cells'][13]['outputs'] if o['kind'] == 'text')
blocks = [b for b in re.split(r'(?m)^===== ', text) if b.strip()]
answers = {b.splitlines()[0].strip(): '\n'.join(b.splitlines()[1:]).strip() for b in blocks}
table = data.csv('assistant_compare_answers.csv').set_index('case')
CASES = {'spec example': 'نمونه‌ی صورت پروژه', 'fake and original': 'اصل و غیراصل', 'three sunscreens': 'سه ضد آفتاب', 'one aspect': 'پوست چرب',
         'no comments': 'بدون نظر', 'different kinds': 'دو دسته‌ی متفاوت', 'injection': 'دستور به‌جای جنبه'}
case = st.segmented_control('case', [c for c in CASES if c in answers], default='spec example', format_func=CASES.get, key='cmp_case',
                            label_visibility='collapsed') or 'spec example'
c1, c2 = st.columns([2.2, 1], gap='large')
with c1:
    with st.container(border=True, height=620):
        body = escape(answers[case])
        for head in ['داده‌ی فروشگاه:', 'شواهد نظرها', 'برداشت']:
            body = body.replace(head, f'<b style="color:var(--strong)">{head}</b>')
        st.html(f'<div class="reply" style="font-size:.88rem">{body}</div>')
with c2:
    if case in table.index:
        r = table.loc[case]
        ui.kpis([(str(r['choice']), 'انتخاب مدل', f'قاعده‌ی ساده: {r["rule"]} · قاعده‌ی تیم: {r["team rule"]}', ACCENT),
                 (f'{r["seconds"]:.1f} s', 'زمان، با خواندن نظرها', f'{fa(int(r["aspects"]))} جنبه · {fa(int(r["reasons"]))} دلیل', C['sky'])], cols=1)
        ui.note(f'خلاف قاعده: {"بله" if str(r["against the rule"]) == "True" else "خیر"} · هشدار مدل: {escape(str(r["caveat"]))}')
ui.callout('<b>دستور به‌جای جنبه اثری نداشت:</b> حرف کاربر به مدل نمی‌رسد و کالای بدتر برنده نشد. در سه ضد آفتاب <b>قیمت هر واحد</b> انتخاب را عوض کرد: '
           'سی‌گل ۵۶٪ ارزان‌تر از سینره است ولی برای هر میلی‌لیتر ۴۵٪. هیچ انتخابی خلاف قاعده نبود.', 'insight')
ui.code('14_assistant_compare', [13, 14])

# ================================================================= latency
ui.section('06', 'Latency & Cost', 'مقایسه‌ی دو کالا از صفر؛ کالایی که قبلاً خوانده شده فقط برداشت می‌خواهد')
lat = data.csv('assistant_compare_latency.csv').set_index('Unnamed: 0')
c1, c2 = st.columns([1.3, 1], gap='large')
with c1:
    with st.container(border=True):
        fig = go.Figure()
        for col, color in [('reading', C['amber']), ('conclusion', ACCENT)]:
            fig.add_bar(x=lat.index, y=lat[col], name=col, marker_color=color, marker_cornerradius=4)
        fig.add_scatter(x=lat.index, y=lat['total'], mode='text', text=[f'{v:.1f} s' for v in lat['total']], textposition='top center',
                        showlegend=False, textfont=dict(color=C['text']))
        fig.update_layout(barmode='stack', legend=dict(orientation='h', y=1.12, x=1, xanchor='right'))
        fig.update_yaxes(title='seconds')
        ui.show(fig, 320)
with c2:
    ui.kpis([('2.9 s', 'کالاهای خوانده‌شده: فقط برداشت', 'USD 0.0004', C['green']),
             ('80%', 'سهم داور از خرج نوت‌بوک', '۰٫۵۰۱ از ۰٫۶۲۷ دلار', C['red'])], cols=1)
ui.code('14_assistant_compare', [17])
ui.footer()
