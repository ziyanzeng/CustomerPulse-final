import copy
import json
import tempfile
import unittest
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from customerpulse.annotations import (load_dataset, load_annotations, make_document, validate_document,
                                       fingerprint, require_complete, read_json)
from customerpulse.classifier import train_model, save_model, load_model, sentence_targets
from customerpulse.data_io import ROOT
from customerpulse.experiments import compare_methods, frozen_compare, main
from customerpulse.pipeline import run_pipeline, export_result
from customerpulse.preprocessing import sentences
from customerpulse.schemas import Email, CATEGORIES


def fixture(count=32):
    """Independent mechanical test data; never used as research annotations."""
    clauses = ['We are interested in Atlas.', 'We plan to buy 25 Atlas seats next month.', 'Please call next week.', 'Please send a quote.', 'We hereby place an order for 10 Atlas seats.', 'Atlas is broken and we are dissatisfied.', 'Could you reduce the previous price?', 'Please send a new sample for testing.', 'The minutes are attached for your records.', 'Claim your lottery prize now.']
    emails, entries = [], []
    for i in range(count):
        split = ('train' if i < 16 else 'validation' if i < 24 else 'test') if count == 32 else ('train' if i < 180 else 'validation' if i < 240 else 'test')
        indices = [[],[0],[1],[2],[3],[4],[5],[6],[7],[0,3],[8],[9],[0,1,2],[3,5],[2,5],[1,4]][i%16]
        chosen = [clauses[j] for j in indices]
        body = '你好 ✅\n' + '\n'.join(chosen + ['This is a filing reference.'])
        e = Email(f'FIX{i:03d}', f'fixture-{split}', '2026-10-01', 'Independent test', body)
        emails.append(e)
        entries.append(dict(email_id=e.email_id, split=split, scenario_family=split))
    manifest = dict(dataset_id='independent-mechanics-fixture', version='1', fingerprint=fingerprint([asdict(e) for e in emails]), entries=entries)
    doc = make_document(emails, manifest)
    for e, r in zip(emails, doc['annotations']):
        r['status'] = 'complete'
        for text, start, end in sentences(e.body):
            if text in clauses:
                cat = CATEGORIES[clauses.index(text)]
                r['labels'].append(cat)
                r['evidence'].append(dict(category=cat, text=text, start=start, end=end))
        r['no_need'] = not r['labels']
    return emails, manifest, doc


class AnnotationTests(unittest.TestCase):
    def setUp(self):
        self.emails, self.manifest, self.doc = fixture()

    def test_roundtrip_unicode_multilabel_and_explicit_negative(self):
        rows = validate_document(json.loads(json.dumps(self.doc)), self.emails, self.manifest)
        self.assertTrue(rows['FIX000']['no_need'])
        self.assertEqual(len(rows['FIX009']['labels']), 2)
        ev = rows['FIX001']['evidence'][0]
        self.assertEqual(ev['start'], 5)  # emoji is one Python character
        self.assertEqual(self.emails[1].body[ev['start']:ev['end']], ev['text'])

    def test_partial_records_never_become_negatives(self):
        doc = make_document(self.emails, self.manifest)
        rows = validate_document(doc, self.emails, self.manifest)
        with self.assertRaisesRegex(ValueError, 'confirmed'):
            sentence_targets(self.emails, rows)
        doc['annotations'][0]['status'] = 'complete'
        with self.assertRaisesRegex(ValueError, 'explicit no-need'):
            validate_document(doc, self.emails, self.manifest)

    def test_invalid_import_matrix(self):
        mutations = [
            lambda d: d.update(schema_version=1),
            lambda d: d['dataset'].update(version='old'),
            lambda d: d['emails'].__setitem__(1, d['emails'][0]),
            lambda d: d['emails'][0].update(body='modified'),
            lambda d: d['annotations'].__setitem__(1, d['annotations'][0]),
            lambda d: d['annotations'][1].update(evidence=[]),
            lambda d: d['annotations'][1]['evidence'][0].update(start=6),
            lambda d: d['annotations'][1]['evidence'][0].update(text='fabricated'),
            lambda d: d['annotations'][1].update(no_need=True),
            lambda d: d['annotations'][1].update(status='review', notes='  '),
            lambda d: d['annotations'][1]['evidence'].append(d['annotations'][1]['evidence'][0]),
            lambda d: d['annotations'].pop(),
        ]
        for mutation in mutations:
            with self.subTest(mutation=mutation):
                doc = copy.deepcopy(self.doc); mutation(doc)
                with self.assertRaises(ValueError):
                    validate_document(doc, self.emails, self.manifest)

    def test_broken_json_and_duplicate_keys(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / 'bad.json'
            for bad in ['{not json', '{"a":1,"a":2}']:
                p.write_text(bad)
                with self.assertRaises(ValueError): read_json(p)

    def test_repeated_sentences_are_distinct_evidence(self):
        body = '你好 ✅\nPlease send a quote.\nPlease send a quote.'
        emails = [Email('R', 'X', '2026-10-01', 'Repeat', body)]
        manifest = dict(dataset_id='repeat', version='1', fingerprint=fingerprint([asdict(emails[0])]))
        doc = make_document(emails, manifest); row = doc['annotations'][0]
        row.update(status='complete', labels=['follow_up'])
        row['evidence'] = [dict(category='follow_up', text=s, start=a, end=b) for s,a,b in sentences(body) if s.startswith('Please')]
        self.assertEqual(len(validate_document(doc, emails, manifest)['R']['evidence']), 2)
        self.assertNotEqual(row['evidence'][0]['start'], row['evidence'][1]['start'])

    def test_research_split_and_demo_isolation(self):
        emails, m = load_dataset()
        self.assertEqual(Counter(r['split'] for r in m['entries']), {'train':1080,'validation':540,'test':180})
        self.assertEqual(len({e.body for e in emails}), 1800)
        self.assertTrue(all(e.email_id.startswith('CP') for e in emails))
        self.assertEqual(len((ROOT / 'tests/fixtures/original-demo/emails.jsonl').read_text().splitlines()), 30)
        ids = {e.email_id:e.customer_id for e in emails}
        for attribute in ('scenario_family','customer'):
            groups = {s:{r['scenario_family'] if attribute=='scenario_family' else ids[r['email_id']] for r in m['entries'] if r['split']==s} for s in ('train','validation','test')}
            self.assertFalse(groups['train'] & groups['validation'] | groups['train'] & groups['test'] | groups['validation'] & groups['test'])

    def test_load_dataset_rejects_group_leakage(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            (p/'emails.jsonl').write_text(''.join(json.dumps(asdict(e))+'\n' for e in self.emails))
            m = copy.deepcopy(self.manifest); m['entries'][16]['scenario_family']='train'
            (p/'manifest.json').write_text(json.dumps(m))
            with self.assertRaisesRegex(ValueError,'leakage'): load_dataset(p)


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.emails, cls.manifest, doc = fixture()
        cls.rows = validate_document(doc, cls.emails, cls.manifest)
        cls.model = train_model(cls.emails[:16], cls.emails[16:24], cls.rows, manifest=cls.manifest)

    def test_model_save_load_and_pipeline_parity(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td)/'model.joblib'; save_model(self.model,path)
            for method in ('rules','tfidf'):
                result = run_pipeline(self.emails, ['fixture-test'], '2026-10-01', '2026-10-01', method=method, model=load_model(path))
                self.assertEqual(len(result['emails']),8)
                self.assertTrue(result['findings'])
                for f in result['findings']:
                    e = next(e for e in result['emails'] if e.email_id==f.email_id)
                    self.assertEqual(e.body[f.start:f.end], f.evidence)
                self.assertEqual(export_result(result), export_result(run_pipeline(self.emails[24:], method=method, model=self.model)))
            self.assertEqual(run_pipeline([], method='tfidf', model=self.model)['findings'], [])

    def test_both_methods_report_email_and_evidence_metrics(self):
        result = compare_methods(self.emails[24:], self.rows, self.model)
        for method in result.values():
            self.assertEqual(method['email_count'],8)
            self.assertEqual(set(method['per_category']),set(CATEGORIES))
            self.assertTrue(0 <= method['micro_f1'] <= 1)
            self.assertTrue(method['evidence']['exact_source_integrity'])
            self.assertTrue(method['evidence_review'])

    def test_test_labels_do_not_affect_training(self):
        rows = copy.deepcopy(self.rows)
        for e in self.emails[24:]: rows[e.email_id].update(labels=[],evidence=[],no_need=True)
        model = train_model(self.emails[:16], self.emails[16:24], rows, manifest=self.manifest)
        self.assertEqual(model['metadata']['selected'],self.model['metadata']['selected'])
        self.assertEqual(model['metadata']['train_validation_digest'],self.model['metadata']['train_validation_digest'])
        for (_, current), (_, original) in zip(model['vectorizer'].transformer_list, self.model['vectorizer'].transformer_list):
            self.assertEqual(current.vocabulary_, original.vocabulary_)
            self.assertEqual(current.idf_.tolist(), original.idf_.tolist())

    def test_missing_model_and_degenerate_labels(self):
        with self.assertRaisesRegex(ValueError,'not trained'): run_pipeline(self.emails,method='tfidf')
        rows = copy.deepcopy(self.rows)
        for r in rows.values(): r.update(labels=[],evidence=[],no_need=True)
        with self.assertRaisesRegex(ValueError,'positive and negative'): train_model(self.emails[:16],self.emails[16:24],rows)

    def test_incomplete_formal_evaluation_creates_no_report(self):
        emails, manifest = load_dataset(); blank = make_document(emails, manifest)
        with tempfile.TemporaryDirectory() as td:
            p=Path(td); (p/'annotations.json').write_text(json.dumps(blank))
            with self.assertRaises(SystemExit): main(['evaluate','--annotations',str(p/'annotations.json'),'--output',str(p/'final.json')])
            self.assertFalse((p/'final.json').exists())
            main(['import-annotations','--annotations',str(p/'annotations.json'),'--output',str(p/'confirmed.jsonl')])
            self.assertEqual((p/'confirmed.jsonl').read_text(),'')

    def test_cli_full_workflow_on_independent_temporary_fixture(self):
        emails, manifest, doc = fixture(300)
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)
            (p/'emails.jsonl').write_text(''.join(json.dumps(asdict(e))+'\n' for e in emails))
            (p/'manifest.json').write_text(json.dumps(manifest))
            (p/'annotations.json').write_text(json.dumps(doc))
            common=['--dataset',str(p),'--annotations',str(p/'annotations.json'),'--model',str(p/'test-model.joblib')]
            main(['train']+common)
            main(['evaluate']+common+['--output',str(p/'mechanics-only.json')])
            result=read_json(p/'mechanics-only.json')
            self.assertEqual(result['email_count'],60)
            self.assertEqual(result['dataset']['dataset_id'],'independent-mechanics-fixture')
            self.assertTrue((p/'mechanics-only.tfidf.errors.json').exists())
            rows=validate_document(doc,emails,manifest); rows[emails[1].email_id].update(labels=[],evidence=[],no_need=True)
            with self.assertRaisesRegex(ValueError,'changed after model freeze'): frozen_compare(emails,manifest,rows,load_model(p/'test-model.joblib'))
            with self.assertRaises(SystemExit): main(['evaluate']+common+['--output',str(p/'again.json')])


if __name__ == '__main__': unittest.main()
