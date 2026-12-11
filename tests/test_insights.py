import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from customerpulse import Analyzer, Email, Finding, build_insights
from customerpulse.cli import main
from customerpulse.insights import period_start, request_key

ROOT = Path(__file__).resolve().parents[1]


def finding(email_id, customer_id, day, category, products=(), text="x"):
    return Finding(email_id, customer_id, day, category, text, 0, len(text), tuple(products))


class InsightTests(unittest.TestCase):
    def setUp(self):
        self.emails = [Email(f"E{i}", "C1" if i < 4 else "C2", day, "s", "b") for i, day in
                       enumerate(["2026-10-01", "2026-10-08", "2026-10-15", "2026-10-22", "2026-10-23"])]
        self.findings = [
            finding("E0", "C1", "2026-10-01", "product_interest", ["Atlas"]),
            finding("E1", "C1", "2026-10-08", "follow_up", text="Send a quote."),
            finding("E2", "C1", "2026-10-15", "purchase_plan", ["Atlas"]),
            finding("E3", "C1", "2026-10-22", "purchase_plan", ["Atlas", "Cedar"]),
            finding("E3", "C1", "2026-10-22", "follow_up", text="Call me."),
            finding("E4", "C2", "2026-10-23", "product_interest", ["Cedar"]),
        ]

    def test_period_start(self):
        self.assertEqual(period_start("2026-10-01", "week"), "2026-09-28")
        self.assertEqual(period_start("2026-10-31", "month"), "2026-10-01")
        with self.assertRaises(ValueError):
            period_start("2026-10-01", "year")

    def test_weekly_trends_fill_empty_periods_and_report_direction(self):
        result = build_insights(self.emails, self.findings)
        self.assertEqual(result["periods"], ["2026-09-28", "2026-10-05", "2026-10-12", "2026-10-19"])
        self.assertEqual(result["trends"]["all_emails"]["counts"], [1, 1, 1, 2])
        self.assertEqual(result["trends"]["purchase_plan"]["counts"], [0, 0, 1, 1])
        self.assertEqual(result["trends"]["purchase_plan"]["direction"], "rising")
        self.assertEqual(result["products"]["Cedar"]["counts"], [0, 0, 0, 2])

    def test_monthly_periods(self):
        result = build_insights(self.emails, self.findings, period="month")
        self.assertEqual(result["periods"], ["2026-10-01"])
        self.assertEqual(result["trends"]["product_interest"]["direction"], "steady")

    def test_recurring_interest_tracks_stage_progression(self):
        recurring = build_insights(self.emails, self.findings)["customers"]["C1"]["recurring_interests"]
        self.assertEqual([r["product"] for r in recurring], ["Atlas"])
        atlas = recurring[0]
        self.assertEqual((atlas["emails"], atlas["first_seen"], atlas["last_seen"]), (3, "2026-10-01", "2026-10-22"))
        self.assertEqual(atlas["stages"], ["product_interest", "purchase_plan"])
        self.assertEqual([e["email_id"] for e in atlas["evidence"]], ["E0", "E2", "E3"])

    def test_pending_requests_age_and_handled_keys(self):
        result = build_insights(self.emails, self.findings, as_of="2026-10-31")
        pending = result["customers"]["C1"]["pending_requests"]
        self.assertEqual([(p["email_id"], p["days_open"]) for p in pending], [("E1", 23), ("E3", 9)])
        handled = build_insights(self.emails, self.findings, handled={request_key("E1")})
        self.assertEqual([p["email_id"] for p in handled["customers"]["C1"]["pending_requests"]], ["E3"])
        early = build_insights(self.emails, self.findings, as_of="2026-10-10")
        self.assertEqual([p["email_id"] for p in early["customers"]["C1"]["pending_requests"]], ["E1"])

    def test_empty_and_invalid_input(self):
        self.assertEqual(build_insights([], [])["periods"], [])
        with self.assertRaises(ValueError):
            build_insights(self.emails, self.findings, period="day")
        with self.assertRaises(ValueError):
            build_insights(self.emails, self.findings, as_of="10/31/2026")

    def test_insights_are_json_serializable_on_sample_data(self):
        from customerpulse.data_io import load_emails
        result = Analyzer().analyze(load_emails(ROOT / "tests/fixtures/original-demo/emails.jsonl"))
        insights = build_insights(result["emails"], result["findings"])
        json.dumps(insights)
        self.assertEqual(sum(insights["trends"]["all_emails"]["counts"]), 30)

    def test_cli_analyze_with_insights(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out.json"
            with redirect_stdout(io.StringIO()):
                code = main(["analyze", "--input", str(ROOT / "tests/fixtures/original-demo/emails.jsonl"), "--output", str(out),
                             "--insights", "--period", "month"])
            self.assertEqual(code, 0)
            payload = json.loads(out.read_text())
            self.assertEqual(payload["insights"]["periods"], ["2026-10-01"])
            self.assertEqual(set(payload), {"emails", "findings", "summaries", "insights"})


if __name__ == "__main__":
    unittest.main()
