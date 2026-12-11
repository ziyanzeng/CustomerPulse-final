import json
import re
from pathlib import Path
from importlib.resources import files
from collections.abc import Mapping
from copy import deepcopy
from .preprocessing import sentences
from .schemas import Finding


def load_rules(source=None):
    if source is None:
        rules = json.loads(files('customerpulse').joinpath('resources/extraction_rules.json').read_text(encoding='utf-8'))
    elif isinstance(source, Mapping):
        rules = deepcopy(dict(source))
    else:
        rules = json.loads(Path(source).read_text(encoding='utf-8'))
    from .schemas import CATEGORIES
    if not isinstance(rules, dict) or set(rules.get('categories', {})) != set(CATEGORIES) or not isinstance(rules.get('products'), dict):
        raise ValueError('Rules must define products and all task categories')
    for product, aliases in rules['products'].items():
        if not isinstance(product, str) or not product or not isinstance(aliases, list) or not aliases or any(not isinstance(a, str) or not a for a in aliases):
            raise ValueError('Each product must have a nonempty list of string aliases')
    for spec in rules['categories'].values():
        if not isinstance(spec, dict):
            raise ValueError('Invalid category rules')
        for key in ('patterns', 'negations'):
            if not isinstance(spec.get(key), list) or any(not isinstance(p, str) or not p for p in spec[key]):
                raise ValueError('Rules require pattern and negation lists')
            try:
                for pattern in spec[key]: re.compile(pattern)
            except re.error as exc:
                raise ValueError('Invalid rule regular expression') from exc
    return rules


def alias_pattern(alias):
    # ASCII identifier boundaries also work next to unspaced Chinese text.
    return r'(?<![A-Za-z0-9_])' + re.escape(alias) + r'(?![A-Za-z0-9_])'


def make_finding(email, category, evidence, start, end, rules=None):
    """Shared explicit-field extraction; never infer a missing product/date/quantity."""
    rules = rules if rules is not None else load_rules()
    products = tuple(p for p, aliases in rules["products"].items()
                     if any(re.search(alias_pattern(a), evidence, re.I) for a in aliases))
    product_words = "|".join(re.escape(a) for aliases in rules["products"].values() for a in aliases)
    quantity = re.search(r"(?<!\d)(\d+(?:\.\d+)?)\s*[-–]?\s*(?:个\s*)?(?:(?:" + product_words + r")\s*)?((?:metric\s+)?tonnes?\b|tons?\b|kg\b|kilograms?\b|MT\b|公吨|吨|公斤|千克|units?\b|licenses?\b|seats?\b|个席位|个许可|份许可|套|台|席位|许可证)", evidence, re.I)
    timing = re.search(r"\b(?:next (?:week|month|quarter)|this (?:week|month|quarter)|Q[1-4](?: \d{4})?)\b|\d{4}-\d{2}-\d{2}|\b(?:per month|monthly|in \d+ (?:days?|weeks?|months?)|\d+-month(?: basis)?)\b|每月|\d+个月|(?:下|本|这)(?:周|个月|月|季度)|明年(?:第?[一二三四1-4]季度)?|\d{4}年(?:第?[一二三四1-4]季度)?|周[一二三四五六日天](?:前)?", evidence, re.I)
    return Finding(email.email_id, email.customer_id, email.date, category, evidence, start, end, products,
                   f"{quantity.group(1)} {quantity.group(2)}" if quantity and category in ("purchase_plan", "order_placement", "quote_request") else None,
                   timing.group() if timing and category in ("purchase_plan", "follow_up", "order_placement", "quote_request") else None)


def analyze(emails, rules=None, *, method='rules', model=None):
    """Sentence-level rule baseline; matching never reads reference labels."""
    if method == 'tfidf':
        from .classifier import predict_findings
        if model is None:
            raise ValueError('Classifier is not trained. Train a model or select rules.')
        return predict_findings(emails, model, rules=rules)
    if method != 'rules':
        raise ValueError(f'Unknown analysis method: {method}')
    if rules is None:
        rules = load_rules()
    findings = []
    for email in emails:
        for evidence, start, end in sentences(email.body):
            for category, spec in rules["categories"].items():
                if not any(re.search(p, evidence, re.I) for p in spec["patterns"]):
                    continue
                if any(re.search(p, evidence, re.I) for p in spec["negations"]):
                    continue
                findings.append(make_finding(email, category, evidence, start, end, rules))
    return normalize_findings(emails, findings, rules, regular_fallback=True)


def normalize_findings(emails, findings, rules=None, *, regular_fallback=False):
    """Enforce mutually exclusive message dispositions without changing quoted text."""
    result=[]
    for email in emails:
        mine=[f for f in findings if f.email_id == email.email_id]
        junk=[f for f in mine if f.category == 'junk']
        business=[f for f in mine if f.category not in ('regular','junk')]
        regular=[f for f in mine if f.category == 'regular']
        chosen=junk or business or regular
        if not chosen and regular_fallback:
            spans=list(sentences(email.body))
            if spans:
                text,start,end=max(spans,key=lambda s:len(s[0]))
                chosen=[make_finding(email,'regular',text,start,end,rules)]
        result.extend(chosen)
    return result
