import json
import unittest
from customerpulse.data_io import load_emails, ROOT

class DataTests(unittest.TestCase):
    def setUp(self):
        self.row = dict(email_id='x', customer_id='c', date='2026-10-01', subject='Hello', body='Hello.')

    def encode(self, *rows):
        return '\n'.join(json.dumps(x) for x in rows).encode()

    def test_sample(self):
        emails = load_emails(ROOT / 'tests/fixtures/original-demo/emails.jsonl')
        self.assertEqual(len(emails), 30)
        self.assertEqual(len({e.customer_id for e in emails}), 6)

    def test_invalid_inputs(self):
        for raw in [b'', b'{bad}', b'[]', b'\xff', self.encode({'email_id':'x'}),
                    self.encode(self.row, self.row), self.encode(dict(self.row, date='yesterday')),
                    self.encode(dict(self.row, body=' ')), self.encode(dict(self.row, date='2026-02-30'))]:
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                load_emails(raw)

    def test_unknown_customer_accepted(self):
        self.assertEqual(load_emails(self.encode(self.row))[0].customer_id, 'c')
