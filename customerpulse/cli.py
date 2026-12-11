"""Installed command-line interface. Exit codes: 0 success, 2 data, 3 model, 4 I/O."""
import argparse
from collections import Counter
from dataclasses import asdict
from dataclasses import replace
from pathlib import Path
import json
import sys
import hashlib
import io
import platform

from . import __version__
from .sdk import Analyzer, AnalysisConfig, ModelError
from .llm import ProviderError
from .data_io import load_emails
from .pipeline import export_result
from .insights import build_insights
from .retrieval import BM25Index
from .extraction import load_rules
from .annotations import load_dataset, load_annotations, require_complete, coverage, fingerprint
from .artifacts import atomic_write, write_json


def parser():
    p = argparse.ArgumentParser(prog='customerpulse', description='Evidence-grounded English and Chinese email analysis')
    p.add_argument('--version', action='version', version=__version__)
    sub = p.add_subparsers(dest='command', required=True)
    analyze = sub.add_parser('analyze')
    analyze.add_argument('--input', type=Path, required=True)
    analyze.add_argument('--output', type=Path, required=True)
    analyze.add_argument('--method', choices=['rules', 'tfidf', 'llm'])
    analyze.add_argument('--provider', choices=['gemini', 'openai-compatible'])
    analyze.add_argument('--llm-model')
    analyze.add_argument('--base-url')
    analyze.add_argument('--api-key-env')
    analyze.add_argument('--config', type=Path, help='Exported analysis configuration JSON')
    analyze.add_argument('--threshold', type=float, help='Inference-only threshold override')
    analyze.add_argument('--model', type=Path)
    analyze.add_argument('--rules', type=Path)
    analyze.add_argument('--products', type=Path, help='JSON mapping of product names to aliases')
    analyze.add_argument('--customer', action='append')
    analyze.add_argument('--start-date')
    analyze.add_argument('--end-date')
    analyze.add_argument('--insights', action='store_true', help='Add trends, recurring interests and pending requests')
    analyze.add_argument('--period', choices=['week', 'month'], default='week', help='Trend bucket size for --insights')
    analyze.add_argument('--as-of', help='Date used to age pending requests (default: --end-date, else the latest email date)')
    search = sub.add_parser('search', help='Rank emails and customers for a query with BM25')
    search.add_argument('--input', type=Path, required=True)
    target = search.add_mutually_exclusive_group(required=True)
    target.add_argument('--query', help='Free-text query, English or Chinese')
    target.add_argument('--related', metavar='EMAIL_ID', help='Find emails similar to this email')
    search.add_argument('--top-k', type=int, default=10)
    search.add_argument('--customers', action='store_true', help='Rank customers instead of emails')
    search.add_argument('--products', type=Path, help='JSON mapping of product names to aliases, for query expansion')
    validate = sub.add_parser('validate-data')
    validate.add_argument('--input', type=Path, required=True)
    for name in ('validate-annotations', 'train', 'evaluate'):
        cmd = sub.add_parser(name)
        cmd.add_argument('--dataset', type=Path, required=True)
        cmd.add_argument('--annotations', type=Path, required=True)
        if name == 'validate-annotations':
            cmd.add_argument('--require-complete', action='store_true')
        else:
            cmd.add_argument('--output-dir', type=Path, required=True)
        if name == 'train':
            cmd.add_argument('--rules', type=Path)
            cmd.add_argument('--training-config', type=Path, help='TrainingConfig JSON; omit for validation grid search')
        if name == 'evaluate':
            cmd.add_argument('--model', type=Path)
            cmd.add_argument('--config', type=Path, help='LLM configuration; omit for rules/TF-IDF comparison')
            cmd.add_argument('--split', choices=['validation', 'test'], default='test')
    bench = sub.add_parser('benchmark', help='Run the three-method workspace comparison')
    bench.add_argument('--workspace', type=Path, required=True)
    bench.add_argument('--split', choices=['train','validation','test','all'], default='validation')
    bench.add_argument('--fresh-gemini', action='store_true')
    bench.add_argument('--methods', nargs='+', choices=['rules','tfidf','gemini'], default=['rules','tfidf','gemini'])
    return p


def _available(folder, names):
    for name in names:
        if (folder / name).exists():
            raise ValueError(f'Output exists: {folder / name}; choose another output directory')


def execute(args):
    if args.command == 'benchmark':
        from .workbench import Workspace
        workspace = Workspace(args.workspace)
        result = workspace.benchmark(workspace.settings(), args.split, methods=args.methods, fresh=args.fresh_gemini)
        return dict(run_id=result['run_id'], output=str(workspace.store/'runs'/(result['run_id']+'.json')),
                    coverage={m:r['coverage'] for m,r in result['methods'].items()})
    if args.command == 'search':
        return search(args)
    if args.command in ('analyze', 'validate-data'):
        emails = load_emails(args.input)
        if args.command == 'validate-data':
            return dict(valid=True, email_count=len(emails), customer_count=len({e.customer_id for e in emails}))
        if args.output.exists():
            raise ValueError('Output already exists; choose a new --output path')
        products = json.loads(args.products.read_text(encoding='utf-8')) if args.products else None
        config = AnalysisConfig.from_dict(json.loads(args.config.read_text(encoding='utf-8'))) if args.config else AnalysisConfig()
        overrides = {k: v for k, v in dict(method=args.method, rules=args.rules,
                     product_aliases=products, model_path=args.model, threshold=args.threshold).items() if v is not None}
        llm = dict(config.llm or {})
        llm.update({k: v for k, v in dict(provider=args.provider, model=args.llm_model,
                   base_url=args.base_url, api_key_env=args.api_key_env).items() if v is not None})
        if llm: overrides['llm'] = llm
        analyzer = Analyzer(replace(config, **overrides))
        result = analyzer.analyze(emails, customer_ids=args.customer, start_date=args.start_date, end_date=args.end_date)
        output = export_result(result)
        if analyzer.llm_engine is not None:
            output['run_metadata'] = analyzer.llm_engine.last_run
        if args.insights:
            output['insights'] = build_insights(result['emails'], result['findings'],
                                                period=args.period, as_of=args.as_of or args.end_date)
        write_json(args.output, output)
        return dict(output=str(args.output), email_count=len(result['emails']), findings=len(result['findings']))
    emails, manifest = load_dataset(args.dataset)
    records = load_annotations(args.annotations, emails, manifest)
    if args.command == 'validate-annotations':
        if args.require_complete: require_complete(records, [e.email_id for e in emails])
        return dict(valid=True, coverage=coverage(records, manifest))
    if args.command == 'evaluate' and args.config:
        return evaluate_llm(args, emails, manifest, records)
    from .classifier import train_model, load_model
    out = args.output_dir
    if args.command == 'train':
        _available(out, ['model.joblib', 'model.metadata.json'])
        splits = {entry['email_id']: entry['split'] for entry in manifest['entries']}
        model = train_model([e for e in emails if splits[e.email_id] == 'train'],
                            [e for e in emails if splits[e.email_id] == 'validation'],
                            records, manifest=manifest, rules=args.rules,
                            config=json.loads(args.training_config.read_text()) if args.training_config else None)
        import joblib
        buffer = io.BytesIO()
        joblib.dump(model, buffer)
        atomic_write(out / 'model.joblib', buffer.getvalue())
        write_json(out / 'model.metadata.json', model['metadata'])
        return dict(model=str(out / 'model.joblib'), selected=model['metadata']['selected'])
    if args.model is None:
        raise ValueError('--model is required for rules/TF-IDF evaluation')
    if args.split != 'test':
        raise ValueError('Use the training metadata for local validation metrics')
    require_complete(records, [e.email_id for e in emails])
    names = ['metrics.json', 'errors.json', 'evidence-review.json', 'run-manifest.json']
    _available(out, names)
    from .experiments import frozen_compare
    try:
        model = load_model(args.model)
    except ValueError as exc:
        raise ModelError(str(exc)) from exc
    result = frozen_compare(emails, manifest, records, model)
    errors = {method: report.pop('errors') for method, report in result['methods'].items()}
    review = {method: report.pop('evidence_review') for method, report in result['methods'].items()}
    # Language reports retain metrics only; full error cases live in errors.json.
    for reports in result.get('by_language', {}).values():
        for report in reports.values():
            report.pop('errors', None)
            report.pop('evidence_review', None)
    write_json(out / 'metrics.json', result)
    write_json(out / 'errors.json', errors)
    write_json(out / 'evidence-review.json', review)
    inputs = {'emails': args.dataset / 'emails.jsonl', 'dataset_manifest': args.dataset / 'manifest.json',
              'annotations': args.annotations, 'model': args.model}
    write_json(out / 'run-manifest.json', dict(
        format_version=1, package_version=__version__, python_version=platform.python_version(),
        dataset=result['dataset'], model_metadata=model['metadata'],
        input_sha256={k: hashlib.sha256(v.read_bytes()).hexdigest() for k, v in inputs.items()},
        output_sha256={name: hashlib.sha256((out / name).read_bytes()).hexdigest() for name in names[:-1]},
        reproduction=['customerpulse train --dataset data/research --annotations data/annotations/annotations.json --output-dir NEW_MODEL_DIR',
                      'customerpulse evaluate --dataset data/research --annotations data/annotations/annotations.json --model NEW_MODEL_DIR/model.joblib --output-dir NEW_RESULTS_DIR'],
        protocol='Validation-only selection; frozen test comparison. Reproduction must not be used for test-driven parameter selection.'))
    return dict(output_dir=str(out), email_count=result['email_count'])


def search(args):
    emails = load_emails(args.input)
    aliases = (json.loads(args.products.read_text(encoding='utf-8')) if args.products
               else load_rules()['products'])
    index = BM25Index(emails, product_aliases=aliases)
    if args.related:
        if args.customers:
            raise ValueError('--customers applies to --query searches')
        hits = index.related(args.related, top_k=args.top_k)
    elif args.customers:
        hits = index.rank_customers(args.query, top_k=args.top_k)
    else:
        hits = index.search(args.query, top_k=args.top_k)
    return dict(query=args.query, related_to=args.related, results=[asdict(h) for h in hits])


def evaluate_llm(args, emails, manifest, records):
    from .experiments import compare_methods
    from .annotations import dataset_identity
    from .llm import PROMPT
    from datetime import datetime, timezone
    config = AnalysisConfig.from_dict(json.loads(args.config.read_text(encoding='utf-8')))
    if config.method != 'llm':
        raise ValueError('Evaluation configuration must select llm')
    out = args.output_dir
    names = ['metrics.json', 'errors.json', 'evidence-review.json', 'predictions.json', 'run-manifest.json', 'frozen-config.json']
    _available(out, names)
    entries = {r['email_id']: r for r in manifest['entries']}
    selected = [e for e in emails if entries[e.email_id]['split'] == args.split]
    require_complete(records, [e.email_id for e in selected])
    if not selected:
        raise ValueError('Evaluation split is empty')
    frozen = dict(frozen_at=datetime.now(timezone.utc).isoformat(), configuration=config.to_dict(),
                  prompt_sha256=hashlib.sha256(PROMPT.encode()).hexdigest(), dataset=dataset_identity(manifest))
    write_json(out / 'frozen-config.json', frozen)
    engine = Analyzer(config)
    result = engine.analyze(selected)
    findings = result['findings']
    report = compare_methods(selected, records, predictions={'llm': findings})['llm']
    errors, review = report.pop('errors'), report.pop('evidence_review')
    by_language = {}
    for lang in sorted({entries[e.email_id].get('language', 'en') for e in selected}):
        subset = [e for e in selected if entries[e.email_id].get('language', 'en') == lang]
        ids = {e.email_id for e in subset}
        metrics = compare_methods(subset, records, predictions={'llm': [f for f in findings if f.email_id in ids]})['llm']
        metrics.pop('errors'); metrics.pop('evidence_review')
        by_language[lang] = {'llm': metrics}
    write_json(out / 'metrics.json', dict(dataset=dataset_identity(manifest), split=args.split,
        email_count=len(selected), methods={'llm': report}, by_language=by_language,
        limitations='Synthetic reference annotations without independent adjudication. Remote outputs may vary despite temperature zero.'))
    write_json(out / 'errors.json', {'llm': errors})
    write_json(out / 'evidence-review.json', {'llm': review})
    write_json(out / 'predictions.json', export_result(result))
    write_json(out / 'run-manifest.json', dict(package_version=__version__, runtime=engine.llm_engine.last_run,
        python_version=platform.python_version(), frozen=frozen,
        input_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in
                      [args.dataset / 'emails.jsonl', args.dataset / 'manifest.json', args.annotations, args.config]},
        output_sha256={name: hashlib.sha256((out / name).read_bytes()).hexdigest() for name in names if name != 'run-manifest.json'},
        reproduction=f'customerpulse evaluate --dataset {args.dataset} --annotations {args.annotations} --config {args.config} --split {args.split} --output-dir NEW_RESULTS_DIR'))
    return dict(output_dir=str(out), email_count=len(selected), macro_f1=report['macro_f1'])


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        result=execute(args)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 3 if args.command=='benchmark' and any(v<1 for v in result['coverage'].values()) else 0
    except (ModelError, ProviderError) as exc:
        print(f'Model error: {exc}', file=sys.stderr)
        return 3
    except (ValueError, TypeError) as exc:
        print(f'Validation error: {exc}', file=sys.stderr)
        return 2
    except ImportError:
        print('Optional dependency missing; install customerpulse[ml,llm] for the selected backend.', file=sys.stderr)
        return 3
    except OSError as exc:
        print(f'I/O error: {exc.strerror or type(exc).__name__}', file=sys.stderr)
        return 4


if __name__ == '__main__':
    raise SystemExit(main())
