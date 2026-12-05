"""Import fixed external samples without treating unrelated labels as demand labels."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import random
import re
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
ENRON_REVISION = '766ea1bdd9d54875eff4b3ed229fc39ae4dc3c39'
ENRON_URL = 'https://raw.githubusercontent.com/Charlie9/enron_intent_dataset_verified/' + ENRON_REVISION + '/'
KAGGLE_URL = 'https://www.kaggle.com/api/v1/datasets/download/fenilsonani/email-data-for-email-classification?datasetVersionNumber=1'


def fetch(url):
    with urllib.request.urlopen(url, timeout=60) as response:
        return response.read()


def write(folder, emails, provenance, labels=None):
    folder.mkdir(parents=True, exist_ok=True)
    for name in ['emails.jsonl', 'provenance.json', 'labels.json']:
        if (folder/name).exists():
            raise ValueError(f'Output exists: {folder/name}')
    (folder/'emails.jsonl').write_text(''.join(json.dumps(e, ensure_ascii=False)+'\n' for e in emails), encoding='utf-8')
    provenance['sample_sha256'] = hashlib.sha256((folder/'emails.jsonl').read_bytes()).hexdigest()
    (folder/'provenance.json').write_text(json.dumps(provenance, indent=2)+'\n', encoding='utf-8')
    if labels is not None:
        (folder/'labels.json').write_text(json.dumps(labels, indent=2)+'\n', encoding='utf-8')


def kaggle(raw, folder):
    archive = zipfile.ZipFile(io.BytesIO(raw))
    name = 'email_dataset_for_bert_advanced_realistic.csv'
    rows = list(csv.DictReader(io.StringIO(archive.read(name).decode('utf-8-sig'))))
    chosen = sorted(random.Random(410).sample(range(len(rows)), 100))
    emails = [dict(email_id=f'KG{i+1:05d}', customer_id=f'KG{i+1:05d}', date=rows[i]['Timestamp'][:10],
                   subject='External synthetic content', body=rows[i]['Email Content']) for i in chosen]
    write(folder, emails, dict(source='https://www.kaggle.com/datasets/fenilsonani/email-data-for-email-classification',
        author='Fenil Sonani', version=1, source_sha256=hashlib.sha256(raw).hexdigest(), license='Apache-2.0',
        population=len(rows), seed=410, sample_size=100, source_row_indices=chosen,
        purpose='Unlabeled robustness demonstration; random synthetic prose, not genuine customer needs.',
        changes='Only content and timestamp retained. Identifiers and subject assigned locally. Original broad category labels are not mapped to demand labels.'))


def enron(folder, local=None):
    contents = {name: (local/name).read_bytes() if local else fetch(ENRON_URL+name)
                for name in ['intent_pos', 'intent_neg', 'LICENSE', 'README.md']}
    # Restrict the demonstration to short business-related excerpts without direct contacts.
    business = re.compile(r'\b(report|meeting|schedule|contract|project|budget|invoice|document|proposal|presentation|spreadsheet|conference)\b', re.I)
    sensitive = re.compile(r'@|https?://|\b(?:violence|abusive|twitter|termination|separation|counsel|dose|recruiting|medical|health|hospital|diagnos|patient|salary|social security|credit card|password|lawsuit|attorney|sex|pregnan|divorc|disease|drug|cancer)\w*\b|(?:\d[ -]?){7,}', re.I)
    emails, labels, selection = [], {}, []
    for file, positive in [('intent_neg', False), ('intent_pos', True)]:
        rows = contents[file].decode('utf-8').splitlines()
        eligible = [(i, text.strip()) for i, text in enumerate(rows) if 25 <= len(text.strip()) <= 400
                    and business.search(text) and not sensitive.search(text)]
        chosen = sorted(random.Random(410).sample(eligible, 30))
        for index, body in chosen:
            eid = f'EN-{file}-{index+1:04d}'
            emails.append(dict(email_id=eid, customer_id=eid, date='2000-01-01', subject='Enron business excerpt', body=body))
            labels[eid] = positive
            selection.append(dict(email_id=eid, source_file=file, source_line=index+1))
    write(folder, emails, dict(source='https://github.com/Charlie9/enron_intent_dataset_verified',
        upstream='https://www.loc.gov/item/2018487913/', distributor='https://www.cs.cmu.edu/~enron/',
        revision=ENRON_REVISION, license='MIT (subset repository)', seed=410, sample_size=60,
        source_sha256={name:hashlib.sha256(raw).hexdigest() for name,raw in contents.items()}, selection=selection,
        changes='Business-keyword and contact/sensitive-term filtering, then 30 lines per source class. Body text trimmed; artificial IDs, subject and placeholder date. No sender identity retained.',
        purpose='Transfer diagnostic: source action/response intent versus predicted follow_up. Definitions differ; not a three-category benchmark or a representative Enron sample.',
        label_definition='Upstream binary intent includes future meeting suggestions and response-worthy questions; product_interest and purchase_plan are unannotated.'))
    (folder/'LICENSE.txt').write_bytes(contents['LICENSE'])
    (folder/'SOURCE-README.md').write_bytes(contents['README.md'])
    (folder/'labels.json').write_text(json.dumps(labels, indent=2)+'\n')


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', choices=['kaggle','enron'])
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--local', type=Path, help='Downloaded Kaggle zip or Enron source directory')
    args=p.parse_args()
    if args.source=='kaggle': kaggle(args.local.read_bytes() if args.local else fetch(KAGGLE_URL),args.output)
    else: enron(args.output,args.local)
