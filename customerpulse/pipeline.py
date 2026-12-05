from dataclasses import asdict
from .extraction import analyze
from .summarization import summarize
from .data_io import validate_date


def run_pipeline(emails, customer_ids=None, start_date=None, end_date=None, *, method='rules', model=None, rules=None, engine=None):
    for value in (start_date, end_date):
        if value is not None:
            validate_date(value)
    if start_date is not None and end_date is not None and start_date > end_date:
        raise ValueError('start_date must be on or before end_date')
    if isinstance(customer_ids, str):
        raise ValueError('customer_ids must be a collection, not a string')
    selected = [e for e in emails
                if (customer_ids is None or e.customer_id in customer_ids)
                and (start_date is None or e.date >= start_date)
                and (end_date is None or e.date <= end_date)]
    if method == 'llm':
        if engine is None:
            raise ValueError('An LLM engine is required')
        findings = engine.analyze(selected)
    else:
        findings = analyze(selected, rules=rules, method=method, model=model)
    return {"emails": selected, "findings": findings, "summaries": summarize(selected, findings)}


def export_result(result):
    return {"emails": [asdict(e) for e in result["emails"]],
            "findings": [f.to_dict() for f in result["findings"]],
            "summaries": [asdict(s) for s in result["summaries"]]}
