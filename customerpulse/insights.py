"""Time- and customer-aware views over extracted findings.

Findings are mined in two contexts: the period an email was sent in and the
customer who sent it. From those, this module derives

* need trends: distinct emails per category and per product in each period;
* movement: whether each category/product rose or fell between the earlier and
  later half of the reporting window;
* recurring interests: products a customer raised in two or more emails;
* pending requests: follow-up requests not marked as handled, with their age.

Every count refers back to email IDs, so each number can be traced to evidence.
"""
from collections import defaultdict
from datetime import date, timedelta

from .data_io import validate_date
from .schemas import CATEGORIES

PERIODS = ("week", "month")


def period_start(value, period="week"):
    """Return the first day of the period containing `value` (weeks start on Monday)."""
    day = date.fromisoformat(value)
    if period == "week":
        return (day - timedelta(days=day.weekday())).isoformat()
    if period == "month":
        return day.replace(day=1).isoformat()
    raise ValueError("period must be week or month")


def _period_range(first, last, period):
    current, keys = date.fromisoformat(period_start(first, period)), []
    end = date.fromisoformat(last)
    while current <= end:
        keys.append(current.isoformat())
        if period == "week":
            current += timedelta(days=7)
        else:
            current = (current.replace(day=28) + timedelta(days=4)).replace(day=1)
    return keys


def _series(email_sets, periods):
    return [len(email_sets.get(p, ())) for p in periods]


def _direction(series):
    """Compare the later half of the window with the earlier half."""
    if len(series) < 2:
        return "steady", 0
    half = len(series) // 2
    earlier, later = sum(series[:half]), sum(series[len(series) - half:])
    delta = later - earlier
    return ("rising" if delta > 0 else "falling" if delta < 0 else "steady"), delta


def request_key(email_id):
    """Stable identifier for marking an email's follow-up requests handled in a host system."""
    return f"{email_id}:follow_up"


def build_insights(emails, findings, *, period="week", as_of=None, handled=()):
    """Summarize trends, recurring interests and pending requests.

    `emails` and `findings` are the selection returned by Analyzer.analyze.
    `as_of` (YYYY-MM-DD) is the date used to age pending requests; it defaults
    to the latest email date. `handled` is a collection of request keys (see
    `request_key`) or email IDs that a host system has already resolved. CustomerPulse sees
    only the analyzed mail, so "pending" means "requested and not marked handled".
    """
    if period not in PERIODS:
        raise ValueError("period must be week or month")
    emails = list(emails)
    if not emails:
        return dict(period=period, periods=[], as_of=as_of, trends={}, products={}, customers={})
    dates = sorted(e.date for e in emails)
    as_of = validate_date(as_of) if as_of is not None else dates[-1]
    handled = set(handled)
    periods = _period_range(dates[0], dates[-1], period)
    email_period = {e.email_id: period_start(e.date, period) for e in emails}

    by_category = defaultdict(lambda: defaultdict(set))
    by_product = defaultdict(lambda: defaultdict(set))
    totals = defaultdict(set)
    for e in emails:
        totals[email_period[e.email_id]].add(e.email_id)
    for f in findings:
        p = email_period[f.email_id]
        by_category[f.category][p].add(f.email_id)
        if f.category in ("product_interest", "purchase_plan"):
            for product in f.products:
                by_product[product][p].add(f.email_id)

    trends = {"all_emails": dict(counts=_series(totals, periods))}
    for category in CATEGORIES:
        counts = _series(by_category[category], periods)
        direction, delta = _direction(counts)
        trends[category] = dict(counts=counts, direction=direction, change=delta)
    products = {}
    for product in sorted(by_product):
        counts = _series(by_product[product], periods)
        direction, delta = _direction(counts)
        products[product] = dict(counts=counts, direction=direction, change=delta,
                                  emails=sum(counts))

    customers = {}
    for customer_id in sorted({e.customer_id for e in emails}):
        mine = [f for f in findings if f.customer_id == customer_id]
        timeline = {c: _series(_group(mine, c, email_period), periods) for c in CATEGORIES}
        customers[customer_id] = dict(
            emails=sum(1 for e in emails if e.customer_id == customer_id),
            timeline=timeline,
            recurring_interests=_recurring(mine),
            pending_requests=_pending(mine, as_of, handled),
        )
    return dict(period=period, periods=periods, as_of=as_of, trends=trends,
                products=products, customers=customers)


def _group(findings, category, email_period):
    groups = defaultdict(set)
    for f in findings:
        if f.category == category:
            groups[email_period[f.email_id]].add(f.email_id)
    return groups


def _recurring(findings):
    mentions = defaultdict(list)
    for f in findings:
        if f.category in ("product_interest", "purchase_plan"):
            for product in f.products:
                mentions[product].append(f)
    result = []
    for product, items in mentions.items():
        email_ids = sorted({f.email_id for f in items})
        if len(email_ids) < 2:
            continue
        dates = sorted(f.date for f in items)
        result.append(dict(
            product=product, emails=len(email_ids), first_seen=dates[0], last_seen=dates[-1],
            stages=sorted({f.category for f in items}),
            evidence=[dict(email_id=f.email_id, date=f.date, category=f.category,
                           text=f.evidence, start=f.start, end=f.end)
                      for f in sorted(items, key=lambda f: (f.date, f.email_id, f.start))]))
    result.sort(key=lambda r: (-r["emails"], r["product"]))
    return result


def _pending(findings, as_of, handled):
    """One entry per email with follow-up requests, oldest first."""
    today = date.fromisoformat(as_of)
    requests = defaultdict(list)
    for f in findings:
        if f.category == "follow_up" and f.date <= as_of:
            requests[f.email_id].append(f)
    items = []
    for email_id, group in requests.items():
        if request_key(email_id) in handled or email_id in handled:
            continue
        group.sort(key=lambda f: f.start)
        items.append(dict(
            key=request_key(email_id), email_id=email_id, date=group[0].date,
            days_open=(today - date.fromisoformat(group[0].date)).days,
            requests=[dict(text=f.evidence, start=f.start, end=f.end, timing=f.timing,
                           products=list(f.products)) for f in group]))
    items.sort(key=lambda r: (r["date"], r["email_id"]))
    return items
