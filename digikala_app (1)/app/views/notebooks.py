import json

import streamlit as st

from lib import ui
from lib.ui import C, NB

ui.set_accent(C['violet'], C['sky'])
ui.hero('Resources', 'Notebook Explorer',
        'همه‌ی نوت‌بوک‌های پروژه، سلول به سلول، با کد، متن و خروجی. نمودارهای Plotly همان داده‌ی خروجی نوت‌بوک‌اند که با تم داشبورد دوباره رسم شده‌اند.',
        chips=['16 notebooks', 'markdown · code · outputs'], accent=C['violet'])

GROUPS = {
    'Part 1 · Data': ['01_products_preprocessing', '02_comments_preprocessing', '03_eda', '04_item_scores'],
    'Part 2 · Assistant': ['10_assistant_data', '11_assistant_vectors', '12_assistant_search', '13_assistant_reviews',
                           '14_assistant_compare', '15_assistant_manager', '16_assistant_conversation'],
    'Part 3 · Recommendation': ['05_recommendation_data', '06_recommendation_baselines', '07_recommendation_transformers',
                                '08_recommendation_evaluation', '09_recommendation_llm'],
}
index = json.loads((NB / 'index.json').read_text(encoding='utf-8'))
c1, c2, c3 = st.columns([1, 1.5, 1])
with c1:
    group = st.selectbox('section', list(GROUPS), key='nb_group')
with c2:
    key = st.selectbox('notebook', [k for k in GROUPS[group] if k in index], format_func=lambda k: f'{k[:2]} · {index[k]}', key='nb_key')
nb = ui.notebook(key)
cells = nb['cells']
with c3:
    show = st.segmented_control('show', ['all', 'markdown', 'code'], default='all', key='nb_show')

n_code = sum(c['type'] == 'code' for c in cells)
n_fig = sum(o['kind'] == 'figure' for c in cells for o in c['outputs'])
ui.kpis([(str(len(cells)), 'سلول', nb['name'], C['violet']), (str(n_code), 'سلول کد', '', C['sky']),
         (str(len(cells) - n_code), 'سلول markdown', '', C['gold']), (str(n_fig), 'نمودار', '', C['green'])], cols=4)

for c in cells:
    if show == 'markdown' and c['type'] != 'markdown':
        continue
    if show == 'code' and c['type'] != 'code':
        continue
    if c['type'] == 'markdown':
        st.markdown(c['src'], unsafe_allow_html=True)
        continue
    st.caption(f'In [{c["i"]}]')
    st.code(c['src'], language='python')
    for k, o in enumerate(c['outputs']):
        if o['kind'] == 'text':
            st.code(o['text'][:20000], language='text')
        elif o['kind'] == 'figure':
            ui.nbplot(o['path'], key=f'nbfig_{key}_{c["i"]}_{k}')
ui.footer()
