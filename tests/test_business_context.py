import json
import unittest
from dataclasses import replace

from customerpulse import Analyzer, Email, AnalysisConfig
from customerpulse.data_io import ROOT
from customerpulse.extraction import make_finding, normalize_findings
from customerpulse.preprocessing import active_sentences, current_text
from customerpulse.schemas import CATEGORIES


class BusinessContextTests(unittest.TestCase):
    def test_quote_history_and_unicode_offsets(self):
        body='你好 ✅\n请寄送2公斤样品。\n> Please quote a price.\nOn Monday, Buyer wrote:\nWe hereby place an order.'
        email=Email('Q','C','2026-12-10','Trial',body)
        spans=list(active_sentences(body))
        self.assertEqual([s for s,_,_ in spans],['你好 ✅','请寄送2公斤样品。'])
        self.assertTrue(all(body[a:b]==s for s,a,b in spans))
        self.assertNotIn('place an order',current_text(email))
        self.assertEqual({f.category for f in Analyzer().analyze([email])['findings']},{'sample_request'})

    def test_quantity_roles_unknown_codes_and_literal_prices(self):
        body='We plan to buy 10 tons a month at the previous price of 100dolars per ton CIF; please send a sample of 2kg of product 45007.'
        email=Email('E','C','2026-12-10','Trial',body)
        plan=make_finding(email,'purchase_plan',body,0,len(body))
        sample=make_finding(email,'sample_request',body,0,len(body))
        self.assertEqual(plan.quantity,'10 tons')
        self.assertEqual(sample.quantity,'2 kg')
        self.assertEqual([v['role'] for v in plan.quantity_mentions],['material','sample'])
        self.assertEqual(plan.products,())
        self.assertEqual(plan.product_codes[0]['text'],'product 45007')
        self.assertEqual(plan.price_mentions[0]['text'],'100dolars per ton')
        self.assertEqual(plan.trade_terms[0]['text'],'CIF')
        for key in ('quantity_mentions','product_codes','price_mentions','trade_terms'):
            self.assertTrue(all(body[v['start']:v['end']]==v['text'] for v in getattr(plan,key)))

    def test_incidental_junk_cannot_erase_business_evidence(self):
        email=Email('E','C','2026-12-10','Unknown grade','Please send a sample of grade 56921. Friendly business regards.')
        base=make_finding(email,'sample_request',email.body,0,len(email.body))
        self.assertEqual([f.category for f in normalize_findings([email],[base,replace(base,category='junk')])],['sample_request'])

    def test_new_reference_coverage_and_legacy_training_only(self):
        from customerpulse.annotations import load_dataset,load_annotations
        emails,m=load_dataset();records=load_annotations(ROOT/'data/annotations/annotations.json',emails,m)
        for entry in m['entries']:
            if entry.get('origin')=='legacy-reviewed':self.assertEqual(entry['split'],'train')
        for split in ('train','validation','test'):
            mine=[e for e in m['entries'] if e['split']==split]
            self.assertEqual(sum(e['language']=='en' for e in mine),len(mine)//2)
            for lang in ('en','zh'):
                self.assertEqual({c for e in mine if e['language']==lang for c in records[e['email_id']]['labels']},set(CATEGORIES))
            self.assertTrue(any(len(records[e['email_id']]['labels'])>=3 for e in mine))

    def test_frozen_model_handles_development_price_sample_example(self):
        rows=json.loads((ROOT/'tests/fixtures/live-inquiries.json').read_text())
        probe=next(r for r in rows if r['email_id']=='USER-PRICE-SAMPLE')
        email=Email(**{k:v for k,v in probe.items() if k!='expected'})
        engine=Analyzer(AnalysisConfig(method='tfidf',model_path=ROOT/'artifacts/model/model.joblib'))
        result=engine.analyze([email])['findings']
        self.assertEqual({f.category for f in result},set(probe['expected']))
        self.assertTrue(all(email.body[f.start:f.end]==f.evidence for f in result))
