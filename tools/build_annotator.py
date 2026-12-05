"""Build the single-file, file:// compatible, offline annotation tool."""
import json
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from customerpulse.annotations import load_dataset, dataset_identity, make_document
from customerpulse.preprocessing import sentences


def build():
    emails, manifest = load_dataset()
    corpus = dict(dataset=dataset_identity(manifest), emails=[asdict(e) for e in emails],
                  segments={e.email_id: [dict(text=s, start=a, end=b) for s, a, b in sentences(e.body)] for e in emails})
    folder = ROOT / 'tools'
    html = (folder / 'annotator.template.html').read_text(encoding='utf-8')
    replacements = {'CSS': (folder / 'annotator.css').read_text(), 'CORE': (folder / 'annotator-core.js').read_text(),
                    'APP': (folder / 'annotator.js').read_text(), 'DATA': json.dumps(corpus, ensure_ascii=False).replace('<', '\\u003c').replace('\u2028', '\\u2028').replace('\u2029', '\\u2029')}
    for key, value in replacements.items():
        html = html.replace('/*__' + key + '__*/', value)
    (folder / 'annotator.html').write_text(html, encoding='utf-8')
    (ROOT / 'data/research/annotations.blank.json').write_text(json.dumps(make_document(emails, manifest), ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print('Built tools/annotator.html (embedded corpus; no network or server needed)')


if __name__ == '__main__':
    build()
