"""Strict interchange format shared by the offline annotator and experiments."""
import hashlib
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from .data_io import ROOT, load_emails
from .preprocessing import sentences
from .schemas import CATEGORIES

SCHEMA_VERSION = 2
STATUSES = ('unannotated', 'draft', 'review', 'complete')


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def read_json(path):
    def unique(pairs):
        obj = {}
        for k, v in pairs:
            if k in obj:
                raise ValueError(f'Duplicate JSON key: {k}')
            obj[k] = v
        return obj
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'), object_pairs_hook=unique)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f'Cannot read JSON: {exc}') from exc


def load_dataset(directory=ROOT / 'data/research'):
    directory = Path(directory)
    emails = load_emails(directory / 'emails.jsonl')
    manifest = read_json(directory / 'manifest.json')
    if not isinstance(manifest, dict) or any(not isinstance(manifest.get(k), str) or not manifest[k] for k in ('dataset_id', 'version', 'fingerprint')):
        raise ValueError('Invalid dataset metadata')
    if fingerprint([asdict(e) for e in emails]) != manifest['fingerprint']:
        raise ValueError('Dataset fingerprint mismatch')
    entries = manifest.get('entries')
    if not isinstance(entries, list) or any(not isinstance(r, dict) for r in entries):
        raise ValueError('Invalid split entries')
    ids = [r.get('email_id') for r in entries]
    if len(ids) != len(set(ids)) or set(ids) != {e.email_id for e in emails}:
        raise ValueError('Split IDs must match the corpus exactly, without duplicates')
    mapping = {r['email_id']: r for r in entries}
    owners = {}
    for e in emails:
        row = mapping[e.email_id]
        if 'languages' in manifest and row.get('language') not in manifest['languages']:
            raise ValueError('Missing or unsupported dataset language')
        if row.get('split') not in ('train', 'validation', 'test') or not isinstance(row.get('scenario_family'), str) or not row['scenario_family']:
            raise ValueError('Invalid split or scenario family')
        for group in [('customer', e.customer_id), ('scenario', row['scenario_family'])]:
            if group in owners and owners[group] != row['split']:
                raise ValueError(f'Cross-split leakage: {group}')
            owners[group] = row['split']
    if 'split_counts' in manifest:
        counts = Counter(row['split'] for row in entries)
        if manifest['split_counts'] != dict(counts):
            raise ValueError('Declared split counts do not match the dataset')
    return emails, manifest


def dataset_identity(manifest):
    return {k: manifest[k] for k in ('dataset_id', 'version', 'fingerprint')}


def blank_record(email_id):
    return dict(email_id=email_id, status='unannotated', labels=[], evidence=[], notes='', no_need=False)


def make_document(emails, manifest):
    return dict(schema_version=SCHEMA_VERSION, dataset=dataset_identity(manifest),
                emails=[asdict(e) for e in emails], annotations=[blank_record(e.email_id) for e in emails])


def validate_document(doc, emails, manifest):
    """Return validated records keyed by ID. No missing record becomes a negative."""
    if not isinstance(doc, dict) or type(doc.get('schema_version')) is not int or doc['schema_version'] != SCHEMA_VERSION:
        raise ValueError('Unsupported annotation schema version')
    if doc.get('dataset') != dataset_identity(manifest):
        raise ValueError('Dataset version or fingerprint mismatch')
    originals = {e.email_id: asdict(e) for e in emails}
    raw = doc.get('emails')
    if not isinstance(raw, list) or any(not isinstance(e, dict) or not isinstance(e.get('email_id'), str) for e in raw):
        raise ValueError('Invalid embedded emails')
    ids = [e['email_id'] for e in raw]
    if len(ids) != len(set(ids)) or {e['email_id']: e for e in raw} != originals:
        raise ValueError('Duplicate email ID or original email text/metadata mismatch')
    rows = doc.get('annotations')
    if not isinstance(rows, list):
        raise ValueError('Annotations must be a list')
    result = {}
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get('email_id'), str):
            raise ValueError('Invalid annotation record')
        eid = row['email_id']
        if eid not in originals or eid in result:
            raise ValueError(f'Unknown or duplicate annotation ID: {eid}')
        status, labels, evidence = row.get('status'), row.get('labels'), row.get('evidence')
        if status not in STATUSES or not isinstance(labels, list) or any(x not in CATEGORIES for x in labels) or len(labels) != len(set(labels)):
            raise ValueError(f'Invalid status or labels: {eid}')
        if not isinstance(row.get('notes'), str) or type(row.get('no_need')) is not bool or not isinstance(evidence, list):
            raise ValueError(f'Invalid notes, no_need or evidence: {eid}')
        if any(c in labels for c in ('regular','junk')) and len(labels) != 1:
            raise ValueError(f'Regular and junk must be exclusive: {eid}')
        if row['no_need'] and labels:
            raise ValueError(f'No-need conflicts with positive labels: {eid}')
        allowed = {(s, a, b) for s, a, b in sentences(originals[eid]['body'])}
        seen, supported = set(), set()
        for ev in evidence:
            if not isinstance(ev, dict) or ev.get('category') not in labels or not isinstance(ev.get('text'), str) or type(ev.get('start')) is not int or type(ev.get('end')) is not int:
                raise ValueError(f'Invalid evidence: {eid}')
            key = (ev['category'], ev['start'], ev['end'])
            if (ev['text'], ev['start'], ev['end']) not in allowed or key in seen:
                raise ValueError(f'Evidence must be a unique exact sentence with Unicode offsets: {eid}')
            seen.add(key)
            supported.add(ev['category'])
        if status == 'complete' and ((not labels and not row['no_need']) or set(labels) != supported):
            raise ValueError(f'Completed record requires explicit no-need or evidence for every label: {eid}')
        if status == 'review' and not row['notes'].strip():
            raise ValueError(f'Review requires notes: {eid}')
        if status == 'unannotated' and (labels or evidence or row['no_need'] or row['notes']):
            raise ValueError(f'Unannotated record contains edits: {eid}')
        result[eid] = row
    if set(result) != set(originals):
        raise ValueError('Annotation IDs must cover all emails; use unannotated status for unfinished records')
    return result


def load_annotations(path, emails, manifest):
    return validate_document(read_json(path), emails, manifest)


def coverage(records, manifest):
    return {split: dict(Counter(records[r['email_id']]['status'] for r in manifest['entries'] if r['split'] == split))
            for split in ('train', 'validation', 'test')}


def require_complete(records, ids):
    unfinished = [i for i in ids if records[i]['status'] != 'complete']
    if unfinished:
        raise ValueError(f'{len(unfinished)} emails still need confirmed annotations (e.g. {unfinished[0]}). No formal experiment was run.')
