import streamlit as st

from lib import live, ui

st.set_page_config(page_title='Project 3 · Quera AI Bootcamp', page_icon='static/quera.png', layout='wide',
                   initial_sidebar_state='auto')
ui.inject_css()
st.logo('static/quera.png', size='large')

pages = {
    'Overview': [
        st.Page('views/home.py', title='Home', icon=':material/space_dashboard:', default=True),
    ],
    'Part 1 · Data': [
        st.Page('views/data_cleaning.py', title='Cleaning', icon=':material/cleaning_services:', url_path='data-cleaning'),
        st.Page('views/data_eda.py', title='EDA', icon=':material/query_stats:', url_path='data-eda'),
        st.Page('views/data_scores.py', title='Item scores', icon=':material/star_half:', url_path='data-scores'),
    ],
    'Part 2 · Assistant': [
        st.Page('views/a_search.py', title='2.1 · Search', icon=':material/search:', url_path='assistant-search'),
        st.Page('views/a_reviews.py', title='2.2 · Answers from comments', icon=':material/forum:', url_path='assistant-reviews'),
        st.Page('views/a_compare.py', title='2.3 · Comparison', icon=':material/compare_arrows:', url_path='assistant-compare'),
        st.Page('views/a_manager.py', title='2.4 · Manager analytics', icon=':material/insights:', url_path='assistant-manager'),
        st.Page('views/a_conversation.py', title='Conversation & agents', icon=':material/account_tree:', url_path='assistant-agents'),
    ],
    'Part 2 · Live demo': [
        st.Page('views/live_chat.py', title='Shopping assistant', icon=':material/smart_toy:', url_path='live-chat'),
        st.Page('views/live_manager.py', title='Manager console', icon=':material/monitoring:', url_path='live-manager'),
        st.Page('views/live_monitor.py', title='Monitoring', icon=':material/troubleshoot:', url_path='live-monitor'),
    ],
    'Part 3 · Recommendation': [
        st.Page('views/rec_models.py', title='Fine-tuned models', icon=':material/model_training:', url_path='rec-models'),
        st.Page('views/rec_llm.py', title='Asking an LLM', icon=':material/psychology:', url_path='rec-llm'),
    ],
    'Part 4 · Evaluation': [
        st.Page('views/evaluation.py', title='System evaluation', icon=':material/fact_check:', url_path='evaluation'),
    ],
    'Resources': [
        st.Page('views/notebooks.py', title='Notebooks', icon=':material/menu_book:', url_path='notebooks'),
    ],
}

nav = st.navigation(pages, position='sidebar', expanded=True)
with st.sidebar:
    present = st.toggle('Presentation mode', key='present',
                        help='Hides code panels, footnotes and footers and enlarges the text a little, for presenting on a projector.')
    live.chrome()
if present:
    ui.presentation_css()
nav.run()
ui.pager(pages, nav)      # previous / next page in the order of the sidebar; arrow keys too
