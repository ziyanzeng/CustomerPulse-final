from .schemas import CATEGORIES, CustomerSummary


def summarize(emails, findings):
    summaries = []
    for customer_id in sorted({e.customer_id for e in emails}):
        sections = {category: [f for f in findings if f.customer_id == customer_id and f.category == category]
                    for category in CATEGORIES}
        summaries.append(CustomerSummary(customer_id, sections))
    return summaries


def describe(finding):
    products = ", ".join(finding.products) or "Not mentioned"
    if finding.category in ("purchase_plan", "order_placement", "quote_request"):
        return f"Product: {products} · Quantity: {finding.quantity or 'Not mentioned'} · Timing: {finding.timing or 'Not mentioned'}"
    if finding.category == "follow_up":
        return f"Request: {finding.evidence} · Timing: {finding.timing or 'Not mentioned'}"
    return f"Product: {products} · Evidence: {finding.evidence}"
