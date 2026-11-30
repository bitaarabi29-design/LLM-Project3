import sys
from html import escape

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from lib import data, ui
from lib.ui import C, PART, PROJECT, STATUS, STATUS_FA, fa

ACCENT = PART['model']
ui.set_accent(ACCENT, C['teal'])
ui.hero('Part 3 · Notebooks 05 · 06 · 07 · 08', 'Recommendation Status From the Comment Text',
        'از متن نظر (عنوان، متن، مزایا و معایب) پیش‌بینی می‌شود که خریدار «پیشنهاد می‌کنم»، «نظری ندارم» یا «پیشنهاد نمی‌کنم» زده است. '
        'تقسیم روی <b>کالا</b> است، نه نظر، تا مدل محصول را حفظ نکند؛ همه‌ی انتخاب‌ها روی validation انجام شد و test فقط یک بار، در آخر، دیده شد. '
        'معیار Macro F1 است، چون کلاس‌ها ۸٫۲ برابر نامتوازن‌اند.',
        chips=['TF-IDF + LogisticRegression', 'ParsBERT v3', 'FaBERT', 'bootstrap over items', 'Tesla T4'], accent=ACCENT)
summary = data.csv('eval_test_summary.csv').set_index('model')
paired = data.csv('eval_test_paired.csv')
ui.kpis([
    ('0.7548', 'Macro F1 مدل FaBERT روی test', 'بازه‌ی ۹۵٪: ۰٫۷۵۲۹ تا ۰٫۷۵۶۵', ACCENT, '🎯'),
    ('+0.0251', 'بهتر از TF-IDF + LR', 'paired bootstrap، معنادار', C['sky'], '↑'),
    ('0.2943', 'کلاس اکثریت', 'همیشه «پیشنهاد می‌کنم»', C['slate'], '⚖'),
    ('2,745/s', 'نظر در ثانیه روی T4', '۱۳۹ میلی‌ثانیه برای هر نظر روی CPU', C['gold'], '⚡'),
], cols=4)

# ================================================================= split
ui.section('01', 'Data & Split', 'تقسیم تصادفی روی نظرها نشت دارد؛ نظرهای یک کالا واژگان مشترک دارند')
c1, c2 = st.columns([1.3, 1], gap='large')
with c1:
    ui.figure('05_recommendation_data/cell013_1.json', 'متن کوتاه رایج («عالی») نشت نیست؛ متن بلندِ تکراری همان یک نظر است', key='r_split', height=320, accent=ACCENT)
with c2:
    ui.callout('۸۰٪ کالاها train، ۱۰٪ validation و ۱۰٪ test؛ کلید listing_group است و هیچ کالایی در دو بخش نیست. از validation و test، نظرهای بیش از '
               '۱۰ کلمه‌ای که در train هم آمده بودند کنار رفتند. <b>rate ورودی نیست</b>: متن نیست و تقریباً خود برچسب است (امتیاز ۵ یعنی ۹۹٪ recommended).', 'info')
    ui.callout('مزایا و معایب برچسب «مزایا:» و «معایب:» می‌گیرند تا مدل بداند «ندارد» زیر کدام آمده: «معایب: ندارد» نشانه‌ی رضایت است.', 'insight')
ui.code('05_recommendation_data', [7, 9, 10, 13, 15])

# ================================================================= baselines
ui.section('02', 'Linear Baselines', '۱۰۰ هزار نظر train، کل validation؛ تنظیم تصمیم با offset برای Macro F1')
comp = data.csv('model_comparison.csv')
comp['label'] = comp['model'] + ' · ' + comp['features']
comp = comp.sort_values('macro_f1_tuned')
c1, c2 = st.columns([1.4, 1], gap='large')
with c1:
    with st.container(border=True):
        ui.sub('Argmax vs tuned decisions', 'تنظیم تصمیم از نوع مدل مهم‌تر است')
        fig = go.Figure()
        fig.add_bar(y=comp['label'], x=comp['macro_f1'], orientation='h', name='argmax', marker_color=ui.rgba(C['slate'], .5), marker_cornerradius=3)
        fig.add_bar(y=comp['label'], x=comp['macro_f1_tuned'] - comp['macro_f1'], base=comp['macro_f1'], orientation='h', name='+ tuned offsets',
                    marker_color=ACCENT, marker_cornerradius=3, customdata=comp['macro_f1_tuned'],
                    hovertemplate='%{y}<br>tuned %{customdata:.4f}<extra></extra>')
        fig.update_layout(barmode='stack', legend=dict(orientation='h', y=1.06, x=1, xanchor='right'))
        fig.update_xaxes(range=[0.55, 0.72], title='Macro F1 on validation')
        ui.show(fig, 520)
with c2:
    ui.figure('06_recommendation_baselines/cell027_0.json', 'هر دو برابر کردن داده ۰٫۶ تا ۰٫۸ واحد؛ کل train', key='r_curve', height=300, accent=ACCENT)
    ui.callout('char n-gram کمکی نکرد (۸ برابر ویژگی، بدون سود). وزن کلاس بعد از offset چیزی اضافه نکرد. دانستن ترتیب کلاس‌ها (دو مدل بله/خیر) هم یکسان بود '
               '(۰٫۷۰۰۸ در برابر ۰٫۷۰۰۴). مدلی که فقط تا ۱۴۰۱ را دیده روی ۱۴۰۲ همان‌قدر خوب است: نوشتن نظرها کهنه نشده.', 'insight')
off = data.csv('model_offsets_check.csv')
loss = (off['other half: its own best offsets'] - off['other half: borrowed offsets']).max()
ui.note(f'offset روی یک نیمه‌ی validation پیدا شد و روی نیمه‌ی دیگر سنجیده شد: حداکثر {fa(f"{loss:.4f}")} '
        'کمتر از بهترین offset خود آن نیمه؛ پس تنظیم تصمیم بیش‌برازش نیست.')
ui.code('06_recommendation_baselines', [9, 10, 17, 20, 24, 26, 30, 32])

# ================================================================= transformers
ui.section('03', 'Fine-tuning Persian Transformers', 'دو مدل هم‌اندازه، یک میلیون نظر، یک epoch، تنظیمات یکسان')
hist = data.csv('transformers_eval_history.csv')
c1, c2 = st.columns([1.3, 1], gap='large')
with c1:
    with st.container(border=True):
        ui.sub('Macro F1 on 50k validation comments during training', 'هر ۲۰۰۰ قدم')
        fig = go.Figure()
        for model, color in [('ParsBERT', C['sky']), ('FaBERT', ACCENT)]:
            h = hist[hist['model'] == model]
            fig.add_scatter(x=h['comments_seen'], y=h['eval_macro_f1'], mode='lines+markers', name=model, line=dict(color=color, width=3),
                            marker=dict(size=8))
        fig.add_hline(y=0.7268, line_dash='dot', line_color=C['slate'])
        fig.add_annotation(x=hist['comments_seen'].min(), y=0.7268, text='TF-IDF + LR 0.7268', showarrow=False, yshift=10, xanchor='left',
                           font=dict(color=C['muted']))
        fig.update_xaxes(title='comments seen')
        fig.update_layout(legend=dict(orientation='h', y=1.12, x=1, xanchor='right'))
        ui.show(fig, 330)
with c2:
    ui.callout('<b>FaBERT</b> روی بیش از ۵۰ گیگابایت متن وبلاگ‌های فارسی، رسمی و غیررسمی، آموزش دیده و به زبان محاوره‌ی نظرها نزدیک‌تر است. '
               'دو مدل هم‌اندازه‌اند و با یک داده و یک تنظیم آموزش دیدند، پس فاصله از پیش‌آموزش آن‌هاست. '
               'نسخه‌هایی که از قبل روی نظرهای دیجی‌کالا fine-tune شده بودند کنار رفتند: ممکن است نظرهای test را با برچسب دیده باشند.', 'insight')
    ui.kpis([('0.7532', 'FaBERT روی کل validation', 'ParsBERT 0.7432 · TF-IDF 0.7268', ACCENT)], cols=1)
ui.code('07_recommendation_transformers', [10, 13, 15])

# ================================================================= test
ui.section('04', 'Test, Once', 'مدل نهایی قبل از test انتخاب شد: ارزان‌ترین مدلی که حداکثر ۰٫۵ واحد از بهترین عقب‌تر است')
c1, c2 = st.columns([1.2, 1], gap='large')
with c1:
    with st.container(border=True):
        ui.sub('Test Macro F1 with 95% CI', 'bootstrap روی کالا، نه تک‌نظر')
        s = summary.reset_index()
        colors = {'majority': C['slate'], 'TF-IDF + LR': C['sky'], 'ParsBERT': C['violet'], 'FaBERT': ACCENT, 'ensemble': C['teal']}
        fig = go.Figure(go.Bar(x=s['model'], y=s['macro_f1'], marker_color=[colors[m] for m in s['model']], marker_cornerradius=6,
                               error_y=dict(type='data', symmetric=False, array=s['ci_high'] - s['macro_f1'], arrayminus=s['macro_f1'] - s['ci_low'],
                                            color=C['text2'], thickness=1.5, width=6),
                               text=[f'{v:.4f}' for v in s['macro_f1']], textposition='outside'))
        fig.update_traces(textfont=dict(color=C['text2']), cliponaxis=False)
        fig.update_yaxes(range=[0, 0.85], title='Macro F1')
        ui.show(fig, 330)
with c2:
    ui.radar([('recommended', 1), ('no_idea', 1), ('not_recommended', 1)],
             [(m, [summary.loc[m, 'f1_recommended'], summary.loc[m, 'f1_no_idea'], summary.loc[m, 'f1_not_recommended']], colors[m])
              for m in ['TF-IDF + LR', 'ParsBERT', 'FaBERT']], height=330, key='r_radar', lo=0.3)
rows = ''.join(f'<tr class="{"me" if "TF-IDF" in r["comparison"] else ""}"><td>{escape(r["comparison"])}</td><td>{r["difference"]:+.4f}</td>'
               f'<td>{r["ci_low"]:+.4f} … {r["ci_high"]:+.4f}</td><td>{"significant" if r["significant"] else "not significant"}</td></tr>'
               for _, r in paired.iterrows())
st.html(f'<table class="board"><tr><td>paired comparison</td><td>difference</td><td>95% CI</td><td></td></tr>{rows}</table>')
ui.callout('FaBERT روی test به <b>۰٫۷۵۴۸</b> رسید، نزدیک validation (۰٫۷۵۳۲): انتخاب‌های روی validation بیش‌برازش نشده‌اند. ترکیب با TF-IDF فقط ۰٫۰۰۰۱ بهتر است '
           'و معنادار نیست، پس طبق قاعده FaBERT به‌تنهایی مدل نهایی است.', 'ok')
ui.code('08_recommendation_evaluation', [8, 11, 12, 13])

# ================================================================= errors
ui.section('05', 'Where the Model Fails', '۹۴٪ خطاها به no_idea مربوط است؛ بخشی از آن‌ها در توان هیچ مدل متنی نیست')
c1, c2 = st.columns([1, 1], gap='large')
with c1:
    ui.figure('08_recommendation_evaluation/cell013_1.json', '۲۷٫۶٪ no_idea به‌عنوان recommended؛ فقط ۰٫۵٪ recommended به‌عنوان not_recommended',
              key='r_cm', height=330, accent=ACCENT)
with c2:
    amb = data.csv('eval_ambiguity.csv')['value'].tolist()
    with st.container(border=True):
        ui.sub('Texts seen 5+ times in train', f'{fa(f"{amb[0]:.1f}")}٪ نظرهای test')
        ui.hbar_race([('ceiling: most common train label', amb[1], C['slate']), ('FaBERT on those texts', amb[2], ACCENT),
                      ('FaBERT on the rest', amb[3], C['sky'])], height=200, key='r_amb', result=True, xmin=0.8, xmax=0.95)
    ui.callout('متن کوتاه و پرتکراری مثل «عالی» در train با برچسب‌های مختلف آمده؛ روی این نظرها FaBERT تقریباً به سقف رسیده. میانگین امتیاز نظرهای recommended '
               'که no_idea پیش‌بینی شده‌اند ۳٫۶۹ است، در برابر ۴٫۳۸ همه‌ی recommendedها: خود این نظرها هم بینابینی‌اند.', 'insight')
c1, c2 = st.columns(2, gap='large')
with c1:
    ui.figure('08_recommendation_evaluation/cell016_0.json', 'نظرهای کوتاه سخت‌ترند: ۰٫۷۳۵۹ برای ۳ تا ۵ کلمه، ۰٫۷۶۹۶ برای بیش از ۵۰', key='r_len', height=300, accent=ACCENT)
with c2:
    ui.figure('08_recommendation_evaluation/cell017_0.json', 'کتاب شعر و ادبیات پایین‌ترین: نظر کتاب درباره‌ی محتواست', key='r_cat', height=300, accent=ACCENT)
ui.code('08_recommendation_evaluation', [16, 17, 20, 21])

# ================================================================= user tests
ui.section('06', 'Tests Like a User', 'نفی، طعنه، غلط املایی، کشیدن حروف، ایموجی، فینگلیش، انگلیسی')
tests = data.csv('eval_user_tests.csv').fillna({'text': '(empty)', 'expected': '—', 'TF-IDF + LR': '—', 'FaBERT': '—'})
cells = []
for _, r in tests.iterrows():
    col = C['green'] if r['correct'] else C['red']
    cells.append(f'<div class="quote" style="--c:{col}"><span class="meta" style="direction:ltr;display:inline-block">expected {r["expected"]} · '
                 f'TF-IDF {r["TF-IDF + LR"]} · FaBERT <b>{r["FaBERT"]}</b> ({r["probability"]:.2f})</span>'
                 f'<p style="direction:rtl;text-align:right !important">{escape(str(r["text"]))}</p></div>')
c1, c2 = st.columns(2, gap='medium')
half = (len(cells) + 1) // 2
with c1:
    st.html(''.join(cells[:half]))
with c2:
    st.html(''.join(cells[half:]))
ui.note('FaBERT ۱۶ جمله از ۱۷ را درست تشخیص داد؛ تنها خطا «😡😡😡» است: نظرهای فقط‌ایموجی در داده خیلی کم‌اند. gpt-4.1 همین را درست گفت (صفحه‌ی بعد).')

# ================================================================= try
MODEL = PROJECT / 'models' / 'tfidf_logreg.joblib'
if MODEL.exists():
    ui.section('07', 'Try the Baseline', 'مدل TF-IDF + LR همین‌جا روی CPU؛ کلمه‌هایی که بیشترین سهم را در تصمیم داشتند')

    @st.cache_resource(show_spinner='Loading the TF-IDF model…')
    def baseline():
        import joblib
        sys.path.insert(0, str(PROJECT / 'src'))
        from normalizer import normalize
        return joblib.load(MODEL), normalize

    (bundle, normalize) = baseline()
    text = st.text_area('comment', 'قیمتش مناسبه ولی کیفیتش معمولیه', key='r_try', label_visibility='collapsed', height=90)
    clean = normalize(text or '', collapse_repeats=True).replace('‌', '')
    if clean.strip():
        x = bundle['vectorizer'].transform([clean])
        scores = bundle['model'].predict_log_proba(x)[0] + bundle['offsets']
        classes = list(bundle['classes'])
        k = int(np.argmax(scores))
        probs = np.exp(scores - scores.max())
        probs /= probs.sum()
        c1, c2 = st.columns([1, 1.3], gap='large')
        with c1:
            st.html(f'<div class="verdict"><span class="big" style="color:{STATUS[classes[k]]}">{STATUS_FA[classes[k]]}</span></div>')
            ui.hbar_race([(STATUS_FA[c], float(p), STATUS[c]) for c, p in zip(classes, probs)], height=170, key='r_try_bars',
                         fmt='{c}', xmax=1, result=True)
            ui.note('احتمال‌ها بعد از offsetهای تنظیم‌شده روی validation، همان‌طور که مدل تصمیم می‌گیرد.')
        with c2:
            names = bundle['vectorizer'].get_feature_names_out()
            row = x.tocoo()
            contrib = sorted(((float(v * bundle['model'].coef_[k][j]), names[j]) for j, v in zip(row.col, row.data)), reverse=True)[:8]
            if contrib:
                fig = go.Figure(go.Bar(y=[n for _, n in contrib][::-1], x=[c for c, _ in contrib][::-1], orientation='h',
                                       marker_color=[STATUS[classes[k]] if c > 0 else C['slate'] for c, _ in contrib][::-1], marker_cornerradius=4))
                fig.update_xaxes(title=f'contribution to «{classes[k]}»')
                ui.show(fig, 260)
ui.footer()
