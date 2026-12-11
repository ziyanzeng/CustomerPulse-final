import contextlib
import io
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path
import tempfile
import unittest

from customerpulse import Analyzer, AnalysisConfig, Email, ModelError, export_result
from customerpulse.cli import main
from customerpulse.annotations import load_dataset, load_annotations
from customerpulse.data_io import ROOT, load_emails
from customerpulse.preprocessing import sentences
from customerpulse.classifier import train_model, save_model
from test_research import fixture


class IntegrationTests(unittest.TestCase):
    def email(self, body, email_id='external-123'):
        return Email(email_id, 'customer-from-eis', '2026-12-05', 'Business message', body)

    def run_cli(self, args):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return main(args)

    def test_bilingual_sentences_preserve_source(self):
        text = ' 你好✅。\r\nPlease reply!请回复？\n请回复？  '
        values = list(sentences(text))
        self.assertEqual([s for s, _, _ in values], ['你好✅。', 'Please reply!', '请回复？', '请回复？'])
        for s, a, b in values: self.assertEqual(text[a:b], s)
        self.assertNotEqual(values[-1][1], values[-2][1])

    def test_chinese_multilabel_and_explicit_fields(self):
        e = self.email('我们对Flake graphite很感兴趣。我们计划下个月购买20个Flake graphite席位。请下周发送报价。')
        result = Analyzer().analyze([e])
        self.assertEqual({f.category for f in result['findings']}, {'product_interest','purchase_plan','quote_request'})
        purchase = next(f for f in result['findings'] if f.category == 'purchase_plan')
        self.assertEqual((purchase.products, purchase.quantity, purchase.timing), (('Flake graphite',), '20 席位', '下个月'))
        self.assertTrue(all(e.body[f.start:f.end] == f.evidence for f in result['findings']))
        self.assertEqual(result['summaries'][0].customer_id, e.customer_id)

    def test_negative_cancelled_historical_conditional(self):
        texts = ['我们对Flake graphite不感兴趣。', '我们不打算采购Flake graphite。', '采购Flake graphite的计划已取消。',
                 '去年计划采购Flake graphite。', '如果以后有机会，也许会考虑采购Flake graphite。', '请不要发送报价。',
                 'We planned to buy Flake graphite last year.', 'We no longer intend to purchase Flake graphite.',
                 'If funding arrives someday, we might consider Flake graphite.', 'Our callback request was withdrawn.']
        for text in texts:
            with self.subTest(text=text): self.assertEqual({f.category for f in Analyzer().analyze([self.email(text)])['findings']}, {'regular'})

    def test_external_aliases_configuration_roundtrip(self):
        original = AnalysisConfig(product_aliases={'InventoryPro':['库存通','InventoryPro']})
        config = AnalysisConfig.from_dict(json.loads(json.dumps(original.to_dict())))
        result = Analyzer(config).analyze([self.email('我们计划采购12套库存通。')])
        self.assertEqual(result['findings'][0].products, ('InventoryPro',))
        self.assertEqual(result['findings'][0].quantity, '12 套')
        self.assertEqual(Analyzer().rules['products'].get('InventoryPro'), None)

    def test_sdk_validation_empty_dates_and_ids(self):
        engine = Analyzer()
        self.assertEqual(export_result(engine.analyze([])), {'emails':[], 'findings':[], 'summaries':[]})
        for rows in [[self.email('Hello'), self.email('Duplicate')], [dict(email_id='bad')]]:
            with self.assertRaises(ValueError): engine.analyze(rows)
        with self.assertRaises(ValueError): engine.analyze([self.email('Hello')], start_date='2026-12-10', end_date='2026-12-01')
        with self.assertRaises(ValueError): engine.analyze([], customer_ids='ABC')

    def test_invalid_configuration_and_missing_model(self):
        for config in [AnalysisConfig(method='other'), AnalysisConfig(threshold=0),
                       AnalysisConfig(threshold=True), AnalysisConfig(product_aliases={'X':[]})]:
            with self.assertRaises(ValueError): Analyzer(config)
        with self.assertRaises(ModelError): Analyzer(AnalysisConfig(method='tfidf', model_path='does-not-exist.joblib'))
        with self.assertRaises(ValueError): AnalysisConfig.from_dict({'schema_version':1,'unknown':True})

    def test_cli_sdk_parity_and_protected_outputs(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td); source=p/'input.jsonl'; output=p/'result.json'; settings=p/'settings.json'
            email=self.email('我们计划本月购买8套雪松。Please send a quote.')
            source.write_text(json.dumps(asdict(email),ensure_ascii=False)+'\n',encoding='utf-8')
            config=AnalysisConfig(); settings.write_text(json.dumps(config.to_dict()))
            args=['analyze','--input',str(source),'--output',str(output),'--config',str(settings)]
            self.assertEqual(self.run_cli(args),0)
            before=output.read_bytes()
            self.assertEqual(json.loads(before),json.loads(json.dumps(export_result(Analyzer(config).analyze([email])))))
            self.assertEqual(self.run_cli(args),2); self.assertEqual(output.read_bytes(),before)
            self.assertEqual(self.run_cli(['validate-data','--input',str(source)]),0)
            self.assertEqual(self.run_cli(['validate-data','--input',str(p/'absent')]),4)
            self.assertEqual(self.run_cli(args[:-2]+['--method','tfidf','--output',str(p/'other.json')]),3)

    def test_cli_unwritable_output_and_invalid_input(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td); source=p/'input.jsonl'; source.write_text(json.dumps(asdict(self.email('Hello'))))
            blocked=p/'file'; blocked.write_text('not a directory')
            self.assertEqual(self.run_cli(['analyze','--input',str(source),'--output',str(blocked/'output.json')]),4)
            source.write_text('{broken')
            self.assertEqual(self.run_cli(['validate-data','--input',str(source)]),2)

    def test_dataset_language_industry_balance_and_stale_rejection(self):
        emails, manifest=load_dataset()
        self.assertEqual(manifest['version'],'5.0.0')
        for split, n in [('train',540),('validation',270),('test',90)]:
            self.assertEqual(Counter(r['language'] for r in manifest['entries'] if r['split']==split),{'en':n,'zh':n})
        for family in {r['scenario_family'] for r in manifest['entries']}:
            self.assertEqual(Counter(r['language'] for r in manifest['entries'] if r['scenario_family']==family),{'en':5,'zh':5})
        self.assertEqual(manifest['dataset_id'],'customerpulse-carbon-business-1800')
        self.assertEqual(Counter(r['industry'] for r in manifest['entries']), {k:300 for k in manifest['industries']})
        self.assertEqual(len({e.body for e in emails}),1800)
        records=load_annotations(ROOT/'data/annotations/annotations.json',emails,manifest)
        from customerpulse.schemas import CATEGORIES
        for split in ('train','validation','test'):
            for category in CATEGORIES:
                counts=Counter(r['language'] for r in manifest['entries'] if r['split']==split and category in records[r['email_id']]['labels'])
                self.assertGreater(counts['en'],0)
                self.assertEqual(counts['en'],counts['zh'])
        for industry in manifest['industries']:
            self.assertEqual(Counter(r['split'] for r in manifest['entries'] if r['industry']==industry),dict(train=180,validation=90,test=30))
        text=' '.join(e.subject+' '+e.body for e in emails).lower()
        for excluded in ['atlas','beacon','cedar','licenses','software','席位','软件','许可证']:
            self.assertNotIn(excluded,text)
        from customerpulse.annotations import make_document, validate_document
        stale=make_document(emails,manifest)
        stale['dataset']['version']='3.0.0'
        with self.assertRaises(ValueError): validate_document(stale,emails,manifest)

    def test_threshold_override_does_not_change_saved_model(self):
        emails, manifest, doc=fixture()
        rows={r['email_id']:r for r in doc['annotations']}
        model=train_model(emails[:16],emails[16:24],rows,manifest=manifest)
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'model.joblib'; save_model(model,p); before=p.read_bytes()
            strict=Analyzer(AnalysisConfig(method='tfidf',model_path=p,threshold=0.999))
            relaxed=Analyzer(AnalysisConfig(method='tfidf',model_path=p,threshold=0.001))
            self.assertLess(len(strict.analyze(emails)['findings']),len(relaxed.analyze(emails)['findings']))
            self.assertEqual(p.read_bytes(),before)

    def test_installed_cli_training_evaluation_and_incomplete_rejection(self):
        emails, manifest, doc = fixture()
        manifest['split_counts'] = dict(train=16, validation=8, test=8)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td); dataset = p/'dataset'; dataset.mkdir()
            (dataset/'emails.jsonl').write_text(''.join(json.dumps(asdict(e))+'\n' for e in emails))
            (dataset/'manifest.json').write_text(json.dumps(manifest))
            labels=p/'annotations.json'; labels.write_text(json.dumps(doc))
            shared=['--dataset',str(dataset),'--annotations',str(labels)]
            self.assertEqual(self.run_cli(['train',*shared,'--output-dir',str(p/'model')]),0)
            args=['evaluate',*shared,'--model',str(p/'model/model.joblib'),'--output-dir',str(p/'results')]
            self.assertEqual(self.run_cli(args),0)
            report=json.loads((p/'results/metrics.json').read_text())
            self.assertEqual(report['email_count'],8)
            self.assertEqual(set(report['methods']),{'rules','tfidf'})
            self.assertTrue((p/'results/run-manifest.json').exists())
            doc['annotations'][-1]['status']='unannotated'; labels.write_text(json.dumps(doc))
            self.assertEqual(self.run_cli(args[:-1]+[str(p/'partial')]),2)
            self.assertFalse((p/'partial/metrics.json').exists())

    def test_one_active_self_authored_corpus(self):
        self.assertFalse((ROOT/'data/external').exists())
        self.assertFalse((ROOT/'data/sample').exists())
        self.assertEqual(len(load_emails(ROOT/'data/research/emails.jsonl')),1800)


if __name__ == '__main__': unittest.main()
