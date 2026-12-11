import io
import json
import math
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from customerpulse import BM25Index, Email, tokenize
from customerpulse.cli import main

ROOT = Path(__file__).resolve().parents[1]


def mail(email_id, customer_id, body, subject="Note", day="2026-10-01"):
    return Email(email_id, customer_id, day, subject, body)


class TokenizerTests(unittest.TestCase):
    def test_english_words_drop_stopwords_and_case(self):
        self.assertEqual(tokenize("Please send THE Atlas quote."), ["send", "atlas", "quote"])

    def test_chinese_runs_become_character_bigrams(self):
        self.assertEqual(tokenize("报价单"), ["报价", "价单"])
        self.assertEqual(tokenize("买"), ["买"])

    def test_mixed_language(self):
        self.assertEqual(tokenize("Atlas报价"), ["atlas", "报价"])


class BM25Tests(unittest.TestCase):
    def setUp(self):
        self.emails = [
            mail("E1", "C1", "Please send an Atlas quote."),
            mail("E2", "C1", "Atlas pricing and an Atlas demo, please."),
            mail("E3", "C2", "Lunch next week?"),
            mail("E4", "C3", "请发送灯塔的报价。"),
        ]
        self.index = BM25Index(self.emails, product_aliases={"Beacon": ["Beacon", "灯塔"]})

    def test_idf_is_nonnegative_and_rarer_terms_weigh_more(self):
        self.assertGreater(self.index.idf("lunch"), self.index.idf("atlas"))
        self.assertGreaterEqual(self.index.idf("atlas"), 0)
        self.assertAlmostEqual(self.index.idf("missing"), math.log(1 + 4.5 / 0.5))

    def test_ranking_prefers_higher_term_frequency_and_omits_nonmatches(self):
        hits = self.index.search("atlas")
        self.assertEqual([h.email_id for h in hits], ["E2", "E1"])
        self.assertTrue(all(h.score > 0 for h in hits))

    def test_snippet_is_an_exact_source_sentence(self):
        hit = self.index.search("demo")[0]
        body = self.emails[1].body
        self.assertEqual(body[hit.snippet_start:hit.snippet_end], hit.snippet)
        self.assertIn("demo", hit.matched_terms)

    def test_product_alias_expansion_crosses_languages(self):
        self.assertEqual([h.email_id for h in self.index.search("Beacon")], ["E4"])

    def test_customer_ranking_sums_email_scores(self):
        ranked = self.index.rank_customers("atlas quote")
        self.assertEqual(ranked[0].customer_id, "C1")
        self.assertEqual(ranked[0].matching_emails, 2)
        total = sum(h.score for h in self.index.search("atlas quote") if h.customer_id == "C1")
        self.assertAlmostEqual(ranked[0].score, total, places=3)

    def test_related_excludes_itself(self):
        related = self.index.related("E1")
        self.assertNotIn("E1", [h.email_id for h in related])
        self.assertEqual(related[0].email_id, "E2")
        with self.assertRaises(ValueError):
            self.index.related("missing")

    def test_parameters_and_empty_index(self):
        with self.assertRaises(ValueError):
            BM25Index(self.emails, b=2)
        with self.assertRaises(ValueError):
            self.index.search("atlas", top_k=0)
        self.assertEqual(BM25Index([]).search("atlas"), [])

    def test_cli_search_and_customer_ranking(self):
        for extra, key in ((["--query", "quote"], "email_id"), (["--query", "quote", "--customers"], "customer_id"),
                           (["--related", "E003"], "email_id")):
            out = io.StringIO()
            with redirect_stdout(out):
                code = main(["search", "--input", str(ROOT / "tests/fixtures/original-demo/emails.jsonl"), "--top-k", "3", *extra])
            self.assertEqual(code, 0)
            results = json.loads(out.getvalue())["results"]
            self.assertTrue(results and key in results[0])


if __name__ == "__main__":
    unittest.main()
