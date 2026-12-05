"""Deterministic synthetic corpus. Scenario families never cross fixed splits.

The text is authored for human review; the generator does NOT produce gold labels.
Run from the project root: python tools/prepare_dataset.py
"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from customerpulse.preprocessing import sentences

# One independently worded scenario per customer. Within-family variants stay together.
# Fields: context | exploration | intended order | requested action | negative/history.
FAMILIES = """
Warehouse dispatch|We are interested in {p} for dispatch tracking.|We plan to buy {n} {p} licenses next quarter.|Please send a {p} specification sheet next week.|We are not interested in replacing our barcode printers.
Library catalog|Our librarians are evaluating {p} for the catalog desk.|We intend to purchase {n} {p} seats this month.|Could you schedule a {p} demo next week?|The catalog migration was finished last spring.
Bakery delivery|I would like to learn more about {p} for delivery routes.|We will order {n} {p} units next month.|Please call our route planner about {p} this week.|We will not buy another delivery van.
Museum inventory|The collection team wants to explore what {p} can do.|Our approved budget includes purchasing {n} {p} licenses in Q1 2027.|Could you share the {p} setup checklist?|This is a status update; no response is necessary.
Hotel front desk|We are considering {p} as an option for reception.|We expect to place an order for {n} {p} seats next quarter.|Please arrange a short call about {p}.|We no longer plan to order replacement tablets.
Field repairs|The technicians would like a closer look at {p}.|We have decided to procure {n} {p} licenses next month.|Can you get back to us with the {p} compatibility details?|A vendor sent us a quote yesterday; we are just filing it.
School scheduling|We are assessing whether {p} fits our scheduling work.|We plan to purchase {n} {p} seats in Q2 2027.|Please send the accessibility guide for {p}.|We are not evaluating a replacement for our current calendar.
Print workshop|I am curious about the workflow features in {p}.|We intend to order {n} {p} units this quarter.|Could you call to discuss the {p} trial?|The previous trial ended and no follow-up is needed.
Garden supplier|Our team is interested in the inventory functions of {p}.|We are planning to buy {n} {p} licenses next month.|Please share a quote for {n} {p} licenses.|We bought shelving last year, not software.
Bike rental|We want to understand how {p} handles seasonal demand.|We will purchase {n} {p} seats in Q3 2027.|Would you email us the {p} pricing details?|The rental count in this message is historical, not an order.
Lab booking|We are looking into {p} for equipment reservations.|We have earmarked funds to buy {n} {p} licenses next quarter.|Please schedule a technical walkthrough of {p}.|Do not schedule a sales call; this note is for the archive.
Furniture studio|The designers are evaluating {p} before choosing a tool.|We plan to order {n} {p} units this month.|Could you send a comparison of {p} deployment options?|We do not plan to purchase extra workstations.
Film archive|We would like to investigate {p} for media records.|We intend to buy {n} {p} seats in Q4 2027.|Please follow up with the {p} storage requirements.|Our old request for a callback has already been resolved.
Event catering|We are interested in trying {p} for booking coordination.|We will buy {n} {p} licenses next week.|Could you share a {p} onboarding timeline?|We are not interested in a new booking portal right now.
Harbor maintenance|The crew is evaluating {p} for maintenance logs.|We intend to purchase {n} {p} units next quarter.|Please call on 2027-01-15 to discuss {p}.|The maintenance logs mention an old plan that was cancelled.
Community theater|We are exploring {p} for managing rehearsal requests.|We have committed to ordering {n} {p} seats next month.|Can someone send us the {p} permissions documentation?|Please do not send any more brochures about stage lighting.
Packaging inspection|We wish to examine {p} for inspection records.|We plan to buy {n} {p} licenses in Q2 2027.|We are requesting a demo of {p}.|The inspection report does not require any action from you.
Food cooperative|We are evaluating the reporting capabilities of {p}.|Our next purchase will be {n} {p} seats this quarter.|Could you schedule a call about {p} data exports?|We purchased the current system two years ago.
Sports equipment|We have begun reviewing {p} as a possible stock tool.|We have authorized an order for {n} {p} licenses next month.|Would you provide a written {p} quotation by Friday?|We have no interest in replacing the checkout terminals.
Language center|The coordinators would welcome more information about {p}.|We intend to acquire {n} {p} seats in Q1 2027.|Kindly get in touch about the {p} import process.|The invitation to last month's demo is no longer current.
Renewable service|We are comparing {p} with our existing service tracker.|We will place a purchase order for {n} {p} licenses next quarter.|Let us know when a {p} specialist is free for a meeting.|We are not planning to acquire new tracking hardware.
Book distributor|We want to find out whether {p} suits the returns desk.|We plan to purchase {n} {p} units next week.|Please reply with the {p} service-level terms.|We already received the requested paperwork and need nothing else.
Pottery collective|We are taking a serious look at {p} for workshop bookings.|The collective has agreed to buy {n} {p} seats this month.|Could you arrange a {p} training call?|There is no plan to buy new kilns this year.
Volunteer network|We are interested in learning how {p} manages assignments.|We intend to order {n} {p} licenses in Q3 2027.|We need you to send the {p} account setup instructions.|Our earlier request for help has been withdrawn.
Aquarium operations|We are checking out {p} as a candidate for daily logs.|Our purchasing team will acquire {n} {p} seats next quarter.|Would someone walk us through the {p} backup settings?|The old proposal says we planned to buy equipment, but that plan was rejected.
Costume rental|We would like to see if {p} can support costume returns.|We are planning to purchase {n} {p} licenses in Q4 2027.|Please get back to us about a {p} demonstration.|We are not interested in renewing the old rental software.
Orchard packing|We have an interest in {p} for coordinating packing shifts.|We are ready to order {n} {p} units next month.|Can you supply the {p} installation guide?|There is no request for a quote in this bookkeeping update.
Transit training|Our instructors are considering using {p} for course records.|We will purchase {n} {p} seats this quarter.|Please contact our coordinator to discuss {p}.|The last message described a completed purchase, not a future plan.
Textile sampling|We are studying {p} to see how it handles sample history.|We have made plans to buy {n} {p} licenses next week.|Could you follow up on the {p} trial access request?|We do not intend to order any additional scanners.
Community radio|We are interested in {p} for organizing program requests.|We intend to buy {n} {p} seats in Q2 2027.|We would appreciate a reply with the {p} support options.|We are not asking for a callback about the old contract.
""".strip().splitlines()


def build():
    emails, entries = [], []
    # Variants of a scenario stay in its family, including negative and mixed cases.
    combinations = [(1,), (2,), (3,), (4,), (1, 3), (1, 2), (2, 3), (1, 2, 3), (4, 3), ()]
    for f, line in enumerate(FAMILIES):
        context, *clauses = line.split('|')
        split = 'train' if f < 18 else 'validation' if f < 24 else 'test'
        for v, picks in enumerate(combinations):
            p, n = ('Atlas', 'Beacon', 'Cedar')[(f + v) % 3], 8 + (f * 7 + v * 3) % 93
            selected = [clauses[i - 1].format(p=p, n=n) for i in picks]
            if v == 6:  # repeated sentences must keep independent offsets
                selected.append(selected[-1])
            intro = f"Hello from the {context.lower()} team."
            if v == 8:
                intro += ' Update ✅ — 你好 from our coordinator.'
            body = intro + '\n\n' + '\n'.join(selected or [f"This is our {context.lower()} monthly record for the internal archive."])
            body += f"\nReference: CP-{f + 1:02d}-{v + 1:02d}.\nRegards, operations desk"
            eid = f'CP{len(emails) + 1:03d}'
            emails.append(dict(email_id=eid, customer_id=f'ORG{f + 1:02d}', date=f'2026-{9 + v // 5:02d}-{1 + (f + v) % 28:02d}', subject=f'{context}: correspondence {v + 1}', body=body))
            entries.append(dict(email_id=eid, split=split, scenario_family=f'F{f + 1:02d}'))
    digest = hashlib.sha256(json.dumps(emails, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    target = ROOT / 'data/legacy/english-v1'
    target.mkdir(parents=True, exist_ok=True)
    (target / 'emails.jsonl').write_text(''.join(json.dumps(e, ensure_ascii=False) + '\n' for e in emails), encoding='utf-8')
    manifest = dict(dataset_id='customerpulse-synthetic-300', version='1.0.0', fingerprint=digest,
                    provenance='Deterministically authored fictional scenarios; no real customer data; human labels pending.',
                    split_policy='30 customer/scenario groups, 10 variants each; first 18 train, next 6 validation, last 6 test.', entries=entries)
    (target / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'Prepared {len(emails)} unlabeled emails; sha256 {digest}')


if __name__ == '__main__':
    build()
