"""Copy every delivered notebook (../notebooks/*.ipynb) into data/nb/ as JSON the dashboard reads:
cells with their code or markdown and outputs (text, and Plotly figures as separate files).

Run from the app folder after a notebook changes:
    python scripts/export_notebooks.py
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOKS = ROOT.parent / 'notebooks'
OUT = ROOT / 'data' / 'nb'
PLOTLY = 'application/vnd.plotly.v1+json'
ANSI = re.compile(r'\x1b\[[0-9;]*m')


def plotly_in_html(html):
    # a figure the notebook showed as HTML (Colab): the data and layout given to Plotly.newPlot
    start = html.find('Plotly.newPlot(')
    if start < 0:
        return None
    decoder = json.JSONDecoder()
    rest = html[html.find(',', start) + 1:].lstrip()
    data, end = decoder.raw_decode(rest)
    rest = rest[end:].lstrip().lstrip(',').lstrip()
    layout, _ = decoder.raw_decode(rest)
    return {'data': data, 'layout': layout}


def text_of(value):
    return ''.join(value) if isinstance(value, list) else str(value)


def export(path):
    key = path.stem
    nb = json.loads(path.read_text(encoding='utf-8'))
    figs = OUT / 'figs' / key
    figs.mkdir(parents=True, exist_ok=True)
    cells = []
    for i, cell in enumerate(nb['cells']):
        outputs = []
        for k, out in enumerate(cell.get('outputs', [])):
            data = out.get('data', {})
            if out['output_type'] == 'stream':
                outputs.append({'kind': 'text', 'text': ANSI.sub('', text_of(out['text']))})
            elif out['output_type'] == 'error':
                outputs.append({'kind': 'text', 'text': ANSI.sub('', '\n'.join(out.get('traceback', [])))})
            elif PLOTLY in data or 'Plotly.newPlot(' in text_of(data.get('text/html', '')):
                fig = data.get(PLOTLY) or plotly_in_html(text_of(data['text/html']))
                name = f'cell{i:03d}_{k}.json'
                (figs / name).write_text(json.dumps(fig, ensure_ascii=False), encoding='utf-8')
                outputs.append({'kind': 'figure', 'path': f'{key}/{name}'})
            elif 'text/plain' in data:
                outputs.append({'kind': 'text', 'text': text_of(data['text/plain'])})
        cells.append({'i': i, 'type': cell['cell_type'], 'src': text_of(cell['source']), 'outputs': outputs})
    title = next((c['src'].lstrip('# ').splitlines()[0] for c in cells if c['type'] == 'markdown' and c['src'].startswith('# ')), key)
    (OUT / f'{key}.json').write_text(json.dumps({'name': f'{key}.ipynb', 'title': title, 'cells': cells}, ensure_ascii=False),
                                     encoding='utf-8')
    return key, title


OUT.mkdir(parents=True, exist_ok=True)
index = dict(export(p) for p in sorted(NOTEBOOKS.glob('[0-9][0-9]_*.ipynb')))
(OUT / 'index.json').write_text(json.dumps(index, ensure_ascii=False, indent=1), encoding='utf-8')
print(f'{len(index)} notebooks exported to {OUT}')
