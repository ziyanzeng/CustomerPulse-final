import json
from pathlib import Path
import unittest

from customerpulse import Analyzer, Email
from customerpulse.data_io import ROOT
from customerpulse.preprocessing import sentences


class CarbonDomainTests(unittest.TestCase):
    def test_first_contact_and_distinct_commercial_intents(self):
        probes=json.loads((ROOT/'tests/fixtures/live-inquiries.json').read_text())
        for row in probes:
            with self.subTest(email_id=row['email_id']):
                email=Email(**{k:v for k,v in row.items() if k!='expected'})
                findings=Analyzer().analyze([email])['findings']
                self.assertEqual({f.category for f in findings},set(row['expected']))
                self.assertTrue(all(email.body[f.start:f.end]==f.evidence for f in findings))

    def test_decimal_material_quantities_and_source_offsets(self):
        for body,quantity,product in [
            ('✅ Please quote 2.5 tonnes of flake graphite for next month.','2.5 tonnes','Flake graphite'),
            ('请提供2.5吨石墨化石油焦的报价。','2.5 吨','Graphitized petroleum coke'),
            ('We plan to buy 1200 kg of graphite powder next month.','1200 kg','Graphite powder'),
            ('Please quote a 25-tonne lot of calcined petroleum coke.','25 tonne','Calcined petroleum coke'),
        ]:
            with self.subTest(body=body):
                email=Email('Q','C','2026-12-10','Material request',body)
                findings=Analyzer().analyze([email])['findings']
                self.assertEqual(len(findings),1)
                self.assertEqual(findings[0].quantity,quantity)
                self.assertEqual(findings[0].products,(product,))
                self.assertEqual(body[findings[0].start:findings[0].end],findings[0].evidence)
                self.assertEqual(len(list(sentences(body))),1)

    def test_no_software_aliases_in_installed_defaults(self):
        aliases=Analyzer().rules['products']
        self.assertNotIn('Atlas',aliases)
        self.assertIn('Graphitized petroleum coke',aliases)
        email=Email('A','C','2026-12-10','Material request','请提供GPC与鳞片石墨的报价。')
        self.assertEqual(set(Analyzer().analyze([email])['findings'][0].products),{'Graphitized petroleum coke','Flake graphite'})

    def test_frozen_classifier_keeps_initial_inquiries_out_of_junk(self):
        from customerpulse import AnalysisConfig
        engine=Analyzer(AnalysisConfig(method='tfidf',model_path=ROOT/'artifacts/model/model.joblib'))
        probes=json.loads((ROOT/'tests/fixtures/live-inquiries.json').read_text())
        for row in probes[:3]:
            with self.subTest(email_id=row['email_id']):
                email=Email(**{k:v for k,v in row.items() if k!='expected'})
                self.assertEqual({f.category for f in engine.analyze([email])['findings']},{'product_interest'})
