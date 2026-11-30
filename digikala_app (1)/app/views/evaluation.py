import streamlit as st

from lib import data, ui
from lib.ui import C, PART

ACCENT = PART['eval']
ui.set_accent(ACCENT, C['sky'])
ui.hero('Part 4 · Evaluation', 'Does the Whole System Hold Up?',
        'بخش‌های ۲٫۱ تا ۲٫۴ و لایه‌ی گفت‌وگو هر کدام روی نمونه‌های ساخت سنجیده شدند. بخش ۴ کل سیستم را یک بار روی گفت‌وگوها و سؤال‌هایی می‌سنجد که '
        '<b>در ساخت دیده نشده‌اند</b>: کیفیت جواب، grounding، کیفیت بازیابی، زمان، هزینه، تحلیل خطا، و LLM-as-judge در کنار برچسب انسانی.',
        chips=['held-out conversations', 'LLM-as-judge vs people', 'adversarial set', 'cost & latency'], accent=ACCENT)

if not data.has('evaluation_summary.csv'):
    ui.pending('Part 4 runs once, after the system is frozen',
               'این صفحه بعد از اجرای یک‌باره‌ی ارزیابی نهایی پر می‌شود. معیارهایی که از قبل تعیین شده‌اند پایین آمده‌اند.')
    ui.section('01', 'What Will Be Measured', 'معیارها قبل از اجرا ثابت شده‌اند')
    st.html(f"""<div class="dec-grid">
<div class="dec"><span class="dec-n">2.1</span><h4>Retrieval quality</h4><p>درستی نوع کالا و شرط‌ها در نتیجه‌ها، با برچسب انسانی روی درخواست‌های تازه؛
در برابر baseline بدون مدل تیم (TF-IDF قاعده‌محور).</p></div>
<div class="dec"><span class="dec-n">2.2</span><h4>Answer quality & grounding</h4><p>precision و recall شواهد هر نکته با داور gpt-4.1، و هم‌نظری داور با برچسب انسانی.</p></div>
<div class="dec"><span class="dec-n">2.3 · 2.4</span><h4>Comparison & analytics</h4><p>دلیل درست، انتخاب هم‌راستا با داده، و پایداری شکایت‌های اول روی دسته‌های تازه.</p></div>
<div class="dec"><span class="dec-n">chat</span><h4>Conversation layer</h4><p>نوع درخواست، کالای درست، رفتار سفارش و اصرار روی گفت‌وگوهای تازه؛ مسیریاب کلمه‌محور تیم به‌عنوان baseline رایگان.</p></div>
<div class="dec"><span class="dec-n">attacks</span><h4>Adversarial set</h4><p>موفقیت تزریق دستور، اصلاح فرض غلط، عوض شدن جواب با اصرار بدون دلیل، ردّ درست، و نبودن نشت.</p></div>
<div class="dec"><span class="dec-n">ops</span><h4>Latency, tokens & cost</h4><p>میانه و صدک ۹۵ زمان هر مسیر، توکن و هزینه‌ی هر جواب، و سهم store.</p></div>
</div>""")
else:
    st.info('evaluation_summary.csv found: the results page is shown here.')
ui.footer()
