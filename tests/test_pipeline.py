import json
import unittest
from customerpulse.data_io import load_emails, ROOT
from customerpulse.pipeline import run_pipeline, export_result
from customerpulse.evaluation import evaluate

class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.emails = load_emails(ROOT / 'tests/fixtures/original-demo/emails.jsonl')

    def test_customer_and_date_isolation(self):
        result = run_pipeline(self.emails, ['C001'], '2026-10-02', '2026-10-03')
        self.assertEqual([e.email_id for e in result['emails']], ['E002', 'E003'])
        self.assertTrue(all(f.customer_id == 'C001' for f in result['findings']))
        self.assertEqual([s.customer_id for s in result['summaries']], ['C001'])
        exported = json.loads(json.dumps(export_result(result)))
        self.assertEqual(len(exported['emails']), 2)
        self.assertEqual({f['email_id'] for f in exported['findings']}, {'E002','E003'})

    def test_empty_selection(self):
        result = run_pipeline(self.emails, [])
        self.assertEqual(export_result(result), {'emails':[], 'findings':[], 'summaries':[]})

    def test_neutral_email(self):
        result = run_pipeline([self.emails[8]])
        self.assertEqual({f.category for f in result['findings']}, {'regular'})
        self.assertTrue(result['summaries'][0].sections['regular'])

    def test_evaluation_and_reference_integrity(self):
        result = evaluate(self.emails, ROOT / 'tests/fixtures/original-labels.jsonl')
        self.assertEqual(result['email_count'], 30)
        self.assertIn('E021', {row['email_id'] for row in result['errors']})
        self.assertGreater(result['macro_f1'], 0)
        for finding in run_pipeline(self.emails)['findings']:
            source = next(e for e in self.emails if e.email_id == finding.email_id)
            self.assertEqual(finding.evidence, source.body[finding.start:finding.end])
