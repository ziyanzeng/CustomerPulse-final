import unittest
from customerpulse.schemas import Email
from customerpulse.extraction import analyze
from customerpulse.evaluation import score

class ExtractionTests(unittest.TestCase):
    def email(self, body):
        return Email('e', 'c', '2026-10-01', 'Subject', body)

    def test_multi_intent_and_exact_evidence(self):
        email = self.email('  We are interested in Atlas.\nWe plan to buy 20 Flake graphite seats next month. Please send a quote!')
        findings = analyze([email])
        self.assertEqual({f.category for f in findings}, {'product_interest','purchase_plan','quote_request'})
        for f in findings:
            self.assertEqual(email.body[f.start:f.end], f.evidence)
        purchase = next(f for f in findings if f.category == 'purchase_plan')
        self.assertEqual((purchase.quantity, purchase.timing), ('20 seats', 'next month'))

    def test_negation(self):
        for body in ['We are not interested in Atlas.', 'We do not plan to buy Atlas.',
                     'We are not planning to purchase Beacon.', 'Please do not call.',
                     'We no longer plan to purchase Atlas.']:
            with self.subTest(body=body):
                self.assertEqual({f.category for f in analyze([self.email(body)])}, {'regular'})

    def test_newline_without_punctuation(self):
        email = self.email('We are interested in Atlas\nPlease call next week')
        findings = analyze([email])
        self.assertEqual({f.category for f in findings}, {'product_interest', 'follow_up'})
        for finding in findings:
            self.assertEqual(email.body[finding.start:finding.end], finding.evidence)

    def test_missing_fields_not_inferred(self):
        finding = analyze([self.email('We plan to buy soon.')])[0]
        self.assertEqual(finding.products, ())
        self.assertIsNone(finding.quantity)
        self.assertIsNone(finding.timing)

    def test_metrics_known_answer(self):
        expected = {'1':{'product_interest'}, '2':{'product_interest'}, '3':set()}
        predicted = {'1':{'product_interest'}, '2':set(), '3':{'product_interest'}}
        result = score(expected, predicted)
        self.assertEqual(result['per_category']['product_interest']['f1'], 0.5)
        self.assertAlmostEqual(result['macro_f1'], 1/20)
        self.assertEqual(len(result['errors']), 2)

    def test_metrics_reject_mismatched_ids(self):
        with self.assertRaises(ValueError):
            score({'a':set()}, {'b':set()})
