import sqlite3
import urllib.request
from datetime import datetime

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from lib import ui
from lib.paths import DB, PHOENIX
from lib.ui import C, fa

ACCENT = C['teal']
LOCAL = datetime.now().astimezone().tzinfo   # times in this computer's zone
ui.set_accent(ACCENT, C['pink'])
ui.hero('Part 2 · Live demo', 'Monitoring',
        'هر نوبت گفت‌وگو در جدول turns ثبت می‌شود: پیام، نوع درخواست، مسیر در گراف، زمان، هزینه، تعداد تماس‌ها، سهم store و خطا؛ بازخورد 👍/👎 و سفارش‌ها '
        'هم جدول خودشان را دارند. این صفحه از همان پایگاه داده‌ی اپ می‌خواند. ردیابی گره به گره و تماس به تماس در <b>Arize Phoenix</b> است، روی همین کامپیوتر.',
        chips=['cache/app.sqlite', 'turns · feedback · orders', 'Phoenix · OpenTelemetry'], accent=ACCENT)


def phoenix_up():
    try:
        urllib.request.urlopen(f'{PHOENIX}/healthz', timeout=1)
        return True
    except OSError:
        return False


@st.cache_data(ttl=5, show_spinner=False)
def tables():
    if not DB.exists():
        return None
    with sqlite3.connect(f'file:{DB}?mode=ro', uri=True, timeout=5) as con:
        turns = pd.read_sql('SELECT * FROM turns', con)
        feedback = pd.read_sql('SELECT * FROM feedback', con)
        orders = pd.read_sql('SELECT * FROM orders', con)
    for t in (turns, feedback, orders):
        if 'at' in t:
            t['time'] = pd.to_datetime(t['at'], unit='s', utc=True).dt.tz_convert(LOCAL).dt.tz_localize(None)
    return turns, feedback, orders


c1, c2 = st.columns([4, 1])
with c2:
    if st.button('Refresh', icon=':material/refresh:', width='stretch'):
        tables.clear()
up = phoenix_up()
HOW = {True: 'هر نوبت با گره‌ها و تماس‌های مدلش در پروژه‌ی digikala-assistant-app',
       False: r'برای ردیابی: phoenix-env\Scripts\python -m phoenix.server.main serve، بعد اپ را دوباره باز کن'}
with c1:
    st.html(f'<div class="callout" style="--c:{C["green"] if up else C["slate"]}"><div class="i">{"●" if up else "○"}</div><div>'
            f'Phoenix {"در حال اجراست" if up else "اجرا نمی‌شود"} · <a href="{PHOENIX}" target="_blank">{PHOENIX}</a> — '
            f'{HOW[up]}'
            f'</div></div>')

found = tables()
if not found or found[0].empty:
    ui.pending('No conversations yet', 'هنوز نوبتی ثبت نشده. در صفحه‌ی Shopping assistant گفت‌وگو کن و دوباره Refresh بزن.')
    ui.footer()
    st.stop()
turns, feedback, orders = found
turns['route'] = turns['route'].fillna('—')
liked = feedback.groupby(['thread', 'turn'])['value'].last() if len(feedback) else pd.Series(dtype=float)
ui.kpis([
    (str(turns['thread'].nunique()), 'گفت‌وگو', f'{fa(len(turns))} نوبت', ACCENT, '💬'),
    (f'{turns["spent"].sum():.4f}', 'USD خرج‌شده', f'{fa(int((turns["stored"] == turns["calls"]).sum()))} نوبت کاملاً از store', C['gold'], '$'),
    (f'{turns["seconds"].median():.1f} s', 'میانه‌ی زمان هر نوبت', f'صدک ۹۵: {turns["seconds"].quantile(.95):.1f} ثانیه', C['sky'], '⏱'),
    (f'{ui.pct(liked.mean()) if len(liked) else "—"}', 'بازخورد مثبت', f'{fa(len(liked))} بازخورد', C['green'], '👍'),
    (str(len(orders)), 'سفارش ثبت‌شده', 'شبیه‌سازی‌شده', C['pink'], '🛒'),
    (str(int(turns['error'].notna().sum())), 'نوبت با خطا', f'{fa(int(turns["failed"].fillna(0).sum()))} درخواست ناموفق به API', C['red'], '!'),
], cols=3)

ui.section('01', 'Turns Over Time', 'هر نقطه یک نوبت؛ رنگ = مسیر در گراف')
ROUTE_COLORS = {'search': C['gold'], 'product_question': C['amber'], 'compare': C['orange'], 'manager': C['violet'], 'cart': C['green'],
                'order': C['pink'], 'order (waiting)': C['pink'], 'pushback': C['red'], 'guard': C['slate']}
with st.container(border=True):
    fig = go.Figure()
    for route, g in turns.groupby('route'):
        fig.add_scatter(x=g['time'], y=g['seconds'], mode='markers', name=route,
                        marker=dict(size=8 + 40 * g['spent'].clip(upper=0.01) / 0.01, color=ROUTE_COLORS.get(route, C['sky']), opacity=.85,
                                    line=dict(color=C['bg'], width=1)),
                        customdata=g[['message', 'spent', 'calls', 'stored']],
                        hovertemplate='%{customdata[0]}<br>' + route + ' · %{y:.2f} s · USD %{customdata[1]:.4f} · '
                                      '%{customdata[2]} calls (%{customdata[3]} stored)<extra></extra>')
    fig.update_yaxes(type='log', title='seconds (log) · size = cost')
    fig.update_layout(legend=dict(orientation='h', y=1.12, x=1, xanchor='right'))
    ui.show(fig, 340)

ui.section('02', 'Routes, Latency & Cost', 'کدام بخش‌ها بیشتر استفاده می‌شوند و هر کدام چقدر طول می‌کشد')
c1, c2 = st.columns([1, 1.4], gap='large')
with c1:
    with st.container(border=True):
        counts = turns['route'].value_counts()
        ui.donut([(r, int(n), ROUTE_COLORS.get(r, C['sky'])) for r, n in counts.items()], height=320, key='mon_routes',
                 center=str(len(turns)), center_sub='turns')
with c2:
    with st.container(border=True):
        by = turns.groupby('route').agg(turns=('seconds', 'size'), median=('seconds', 'median'), p95=('seconds', lambda s: s.quantile(.95)),
                                        usd=('spent', 'sum')).sort_values('median')
        fig = go.Figure()
        fig.add_bar(y=by.index, x=by['median'], orientation='h', name='median', marker_color=ACCENT, marker_cornerradius=4)
        fig.add_scatter(y=by.index, x=by['p95'], mode='markers', name='p95', marker=dict(symbol='line-ns-open', size=16, color=C['gold'], line_width=2))
        fig.update_xaxes(title='seconds per turn')
        fig.update_layout(legend=dict(orientation='h', y=1.1, x=1, xanchor='right'))
        ui.show(fig, 320)

ui.section('03', 'Recent Turns', 'آخرین نوبت‌ها، با پیام، مسیر و خطا')
recent = turns.sort_values('at', ascending=False).head(200)
recent['👍'] = [liked.get((t, n)) for t, n in zip(recent['thread'], recent['turn'])]
st.dataframe(recent[['time', 'thread', 'turn', 'message', 'intent', 'route', 'seconds', 'spent', 'calls', 'stored', 'failed', '👍', 'error']],
             hide_index=True, width='stretch', height=420,
             column_config={'time': st.column_config.DatetimeColumn(format='YYYY-MM-DD HH:mm:ss'),
                            'seconds': st.column_config.NumberColumn(format='%.2f'), 'spent': st.column_config.NumberColumn('USD', format='%.5f'),
                            'message': st.column_config.TextColumn(width='large')})
if len(orders):
    ui.section('04', 'Orders', 'سفارش‌ها فقط بعد از «بله»ی خریدار ثبت می‌شوند')
    st.dataframe(orders[['id', 'time', 'thread', 'items', 'total', 'status']], hide_index=True, width='stretch',
                 column_config={'total': st.column_config.NumberColumn('total (toman)', format='%,d')})
ui.footer()
