"""Import, train, and frozen held-out comparison; incomplete labels fail closed."""
import argparse
import hashlib
import json
from pathlib import Path

from .annotations import (load_dataset, load_annotations, require_complete, coverage,
                          fingerprint, dataset_identity)
from .classifier import train_model, save_model, load_model, training_digest
from .data_io import ROOT
from .evaluation import score
from .extraction import analyze
from .preprocessing import sentences
from .schemas import CATEGORIES


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def compare_methods(emails, records, model=None, predictions=None):
    require_complete(records, [e.email_id for e in emails])
    expected = {e.email_id: set(records[e.email_id]['labels']) for e in emails}
    comparisons = {}
    for method in (predictions if predictions is not None else ('rules', 'tfidf')):
        findings = (predictions[method] if predictions is not None else
                    analyze(emails, model['rules'], method=method, model=model))
        predicted = {e.email_id: set() for e in emails}
        for f in findings:
            predicted[f.email_id].add(f.category)
        result = score(expected, predicted)
        result.pop('limitation')
        sources = {e.email_id: e for e in emails}
        for err in result['errors']:
            err.update(subject=sources[err['email_id']].subject, body=sources[err['email_id']].body,
                       gold_evidence=records[err['email_id']]['evidence'],
                       predicted_evidence=[f.to_dict() for f in findings if f.email_id == err['email_id']])
        # Exact sentence/category support is a separate metric, not a factuality oracle.
        gold = {(e.email_id, v['category'], v['start'], v['end']) for e in emails for v in records[e.email_id]['evidence']}
        pred = {(f.email_id, f.category, f.start, f.end) for f in findings}
        sentence_gold, sentence_pred = {}, {}
        for e in emails:
            for _, a, b in sentences(e.body):
                key = f'{e.email_id}:{a}:{b}'
                sentence_gold[key] = {c for c in CATEGORIES if (e.email_id, c, a, b) in gold}
                sentence_pred[key] = {c for c in CATEGORIES if (e.email_id, c, a, b) in pred}
        evidence_metrics = score(sentence_gold, sentence_pred)
        evidence_metrics.pop('limitation'); evidence_metrics.pop('errors')
        evidence_metrics['sentence_count'] = evidence_metrics.pop('email_count')
        evidence_metrics['exact_source_integrity'] = all(sources[f.email_id].body[f.start:f.end] == f.evidence for f in findings)
        evidence_metrics['predicted_spans_supported_by_gold'] = len(pred & gold)
        evidence_metrics['predicted_span_count'] = len(pred)
        result['evidence'] = evidence_metrics
        result['evidence_review'] = [dict(email_id=eid, category=cat, start=a, end=b,
                                          text=sources[eid].body[a:b], gold=(eid,cat,a,b) in gold,
                                          predicted=(eid,cat,a,b) in pred, support_review=None)
                                     for eid, cat, a, b in sorted(gold | pred)]
        comparisons[method] = result
    return comparisons


def frozen_compare(emails, manifest, records, model):
    require_complete(records, [e.email_id for e in emails])
    if model['metadata']['dataset_identity'] != dataset_identity(manifest) or model['metadata']['split_digest'] != fingerprint(manifest['entries']):
        raise ValueError('Model dataset or fixed split does not match')
    splits = {r['email_id']: r['split'] for r in manifest['entries']}
    train = [e for e in emails if splits[e.email_id] == 'train']
    val = [e for e in emails if splits[e.email_id] == 'validation']
    test = [e for e in emails if splits[e.email_id] == 'test']
    expected_counts = manifest.get('split_counts', {'train': 180, 'validation': 60, 'test': 60})
    if [len(train), len(val), len(test)] != [expected_counts[s] for s in ('train', 'validation', 'test')]:
        raise ValueError('Evaluation requires the declared fixed split counts')
    meta = model['metadata']
    if meta['train_ids'] != [e.email_id for e in train] or meta['validation_ids'] != [e.email_id for e in val] or meta['train_validation_digest'] != training_digest(train + val, records):
        raise ValueError('Training/validation data or labels changed after model freeze; retrain before opening the test set')
    languages = {r['email_id']: r.get('language', 'en') for r in manifest['entries']}
    return dict(dataset=dataset_identity(manifest), split='test', email_count=len(test),
                annotation_digest=fingerprint([records[e.email_id] for e in emails]),
                model_metadata=meta, rules_fingerprint=fingerprint(model['rules']),
                limitations='Synthetic grouped holdout with a single reference annotation set, without independent adjudication; not evidence of performance on real customer mail. Exact source quotation is separate from semantic support.',
                by_language={lang: compare_methods([e for e in test if languages[e.email_id] == lang], records, model)
                             for lang in sorted({languages[e.email_id] for e in test})},
                methods=compare_methods(test, records, model))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['import-annotations', 'train', 'evaluate'])
    p.add_argument('--annotations', type=Path, required=True)
    p.add_argument('--dataset', type=Path, default=ROOT / 'data/research')
    p.add_argument('--model', type=Path, default=ROOT / 'outputs/tfidf.joblib')
    p.add_argument('--output', type=Path)
    args = p.parse_args(argv)
    try:
        emails, manifest = load_dataset(args.dataset)
        records = load_annotations(args.annotations, emails, manifest)
        counts = coverage(records, manifest)
        if args.command == 'import-annotations':
            target = args.output or ROOT / 'data/annotations/confirmed.jsonl'
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(''.join(json.dumps(records[e.email_id], ensure_ascii=False) + '\n' for e in emails if records[e.email_id]['status'] == 'complete'), encoding='utf-8')
            write_json(target.with_suffix('.coverage.json'), dict(dataset=dataset_identity(manifest), coverage=counts))
            print(json.dumps(dict(confirmed_output=str(target), coverage=counts), indent=2))
        elif args.command == 'train':
            if args.model.exists():
                raise ValueError('Model path already exists; choose a new --model path to preserve the frozen artifact')
            splits = {r['email_id']: r['split'] for r in manifest['entries']}
            train = [e for e in emails if splits[e.email_id] == 'train']
            val = [e for e in emails if splits[e.email_id] == 'validation']
            model = train_model(train, val, records, manifest=manifest)
            save_model(model, args.model)
            write_json(args.model.with_suffix('.metadata.json'), model['metadata'])
            print(f'Frozen model saved to {args.model}; test labels were not used.')
        else:
            # Gate before even loading the executable model artifact or writing results.
            require_complete(records, [e.email_id for e in emails])
            target = args.output or ROOT / 'outputs/final_evaluation.json'
            receipt = args.model.with_suffix('.evaluated.json')
            if target.exists() or receipt.exists():
                raise ValueError('This output or model evaluation receipt already exists; preserve the frozen test result')
            model = load_model(args.model)
            result = frozen_compare(emails, manifest, records, model)
            result['model_sha256'] = hashlib.sha256(args.model.read_bytes()).hexdigest()
            write_json(target, result)
            for method, report in result['methods'].items():
                write_json(target.with_name(target.stem + f'.{method}.errors.json'), report['errors'])
                write_json(target.with_name(target.stem + f'.{method}.evidence-review.json'), report['evidence_review'])
            write_json(receipt, dict(output=str(target.resolve()), model_sha256=result['model_sha256'], annotation_digest=result['annotation_digest']))
            print(f'Frozen test comparison saved to {target}. Do not tune against these test results.')
    except ValueError as exc:
        p.exit(2, f'Error: {exc}\n')


if __name__ == '__main__':
    main()
