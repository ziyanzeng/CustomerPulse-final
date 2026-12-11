"""Reusable experiment workspace shared by CLI and the demonstration UI.

Only validation metrics rank configurations. Each run records source identity,
reference identity, configuration, predictions, failures and measured durations.
"""
from copy import deepcopy
from dataclasses import asdict
from datetime import datetime, timezone
import json
import hashlib
import os
from pathlib import Path
import tempfile
import time
from uuid import uuid4

from .annotations import load_dataset, load_annotations, dataset_identity, fingerprint, require_complete, read_json
from .artifacts import write_json
from .classifier import TrainingConfig, load_model, save_model, train_model, training_digest, predict_probabilities, findings_from_probabilities, validate_threshold
from .evaluation import score
from .extraction import load_rules, analyze, make_finding, normalize_findings
from .llm import LLMConfig, LLMEngine, PROTOCOL
from .schemas import CATEGORIES, Finding

METHODS = ('rules', 'tfidf', 'gemini')


def validate_methods(methods):
    if isinstance(methods,str) or not methods or any(m not in METHODS for m in methods) or len(set(methods))!=len(methods):
        raise ValueError('Select one or more distinct methods: rules, tfidf, gemini')
    return tuple(methods)


def method_signature(settings,method):
    if method=='rules':return fingerprint(settings['rules'])
    return fingerprint(dict(configuration=settings[method],products=settings['rules']['products']))


def merge_live_results(previous, current):
    """Preserve other method results only for the identical source email batch."""
    if not previous or previous['email_inputs']!=current['email_inputs']:
        return current
    result=deepcopy(current)
    result['methods']={**previous['methods'],**current['methods']}
    previous_configs=previous.get('method_configurations',{m:previous['configuration'] for m in previous['methods']})
    result['method_configurations']={**previous_configs,**current['method_configurations']}
    return result


def defaults():
    return dict(schema_version=1, rules=load_rules(), tfidf=dict(training=asdict(TrainingConfig()),
                thresholds={c: 0.5 for c in CATEGORIES}, model_path='artifacts/model/model.joblib'),
                gemini=asdict(LLMConfig(batch_size=10)))


def validate_settings(settings):
    if not isinstance(settings, dict) or set(settings) != {'schema_version', 'rules', 'tfidf', 'gemini'} or settings['schema_version'] != 1:
        raise ValueError('Unsupported workbench configuration')
    load_rules(settings['rules'])
    TrainingConfig(**settings['tfidf']['training'])
    validate_threshold(settings['tfidf']['thresholds'])
    if not isinstance(settings['tfidf']['model_path'], str):
        raise ValueError('Model path must be a string')
    LLMConfig.from_dict(settings['gemini'])
    return deepcopy(settings)


def replace_json(path, value):
    """Explicit settings replacement, atomic for readers; results use exclusive writes."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix='.'+path.name, dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2)
            handle.write('\n')
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def new_id():
    return datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S') + '-' + uuid4().hex[:8]


def metric_report(emails, records, findings):
    expected = {e.email_id: set(records[e.email_id]['labels']) for e in emails}
    predicted = {e.email_id: set() for e in emails}
    for f in findings:
        predicted[f.email_id].add(f.category)
    result = score(expected, predicted)
    result.pop('limitation')
    gold = {(e.email_id, v['category'], v['start'], v['end']) for e in emails for v in records[e.email_id]['evidence']}
    pred = {(f.email_id, f.category, f.start, f.end) for f in findings}
    sources = {e.email_id: e for e in emails}
    result['evidence'] = dict(exact_source_integrity=all(sources[f.email_id].body[f.start:f.end] == f.evidence for f in findings),
                              matched_spans=len(gold & pred), predicted_spans=len(pred), reference_spans=len(gold),
                              reference_precision=len(gold & pred)/len(pred) if pred else 0.0,
                              reference_recall=len(gold & pred)/len(gold) if gold else 0.0)
    return result


class Workspace:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.store = self.root / 'outputs/workbench'
        self.settings_path = self.root / 'config/workbench.json'
        self.emails, self.manifest = load_dataset(self.root / 'data/research')
        self.records = load_annotations(self.root / 'data/annotations/annotations.json', self.emails, self.manifest)
        require_complete(self.records, [e.email_id for e in self.emails])
        self.entries = {r['email_id']: r for r in self.manifest['entries']}
        self.reference_digest = fingerprint(self.records)

    def settings(self):
        return validate_settings(read_json(self.settings_path)) if self.settings_path.exists() else defaults()

    def save_settings(self, settings):
        settings = validate_settings(settings)
        write_json(self.store / 'configurations' / (new_id()+'.json'), settings)
        replace_json(self.settings_path, settings)

    def select(self, split='validation'):
        if split not in ('train', 'validation', 'test', 'all'):
            raise ValueError('Unknown split')
        return [e for e in self.emails if split == 'all' or self.entries[e.email_id]['split'] == split]

    def model(self, settings):
        model = load_model(self.root / settings['tfidf']['model_path'])
        meta = model['metadata']
        if asdict(TrainingConfig(**meta.get('training_config',{}))) != asdict(TrainingConfig(**settings['tfidf']['training'])):
            raise ValueError('Training parameters changed. Retrain the classifier before running it.')
        if meta.get('dataset_identity') != dataset_identity(self.manifest) or meta.get('split_digest') != fingerprint(self.manifest['entries']):
            raise ValueError('Model belongs to a different dataset or split. Retrain the classifier.')
        if meta.get('train_validation_digest') != training_digest(self.select('train') + self.select('validation'), self.records):
            raise ValueError('Reference labels changed. Retrain the classifier.')
        return model

    def train(self, settings):
        settings = validate_settings(settings)
        model = train_model(self.select('train'), self.select('validation'), self.records,
                            manifest=self.manifest, rules=settings['rules'], config=settings['tfidf']['training'])
        target = self.store / 'models' / new_id() / 'model.joblib'
        save_model(model, target)
        write_json(target.with_suffix('.metadata.json'), model['metadata'])
        settings['tfidf']['model_path'] = str(target.relative_to(self.root))
        self.save_settings(settings)
        return settings, model['metadata']

    def tune_thresholds(self, settings):
        """Coordinate search on validation only; reuse one fixed probability matrix."""
        settings = validate_settings(settings)
        model = self.model(settings)
        emails = self.select('validation')
        rows, probabilities = predict_probabilities(emails, model)
        started = time.perf_counter()
        from .tuning import email_probabilities, normalize_predictions, matrix_metrics, select_thresholds
        import numpy as np
        pooled = email_probabilities(emails, rows, probabilities)
        expected = np.array([[c in self.records[e.email_id]['labels'] for c in CATEGORIES] for e in emails])
        thresholds = deepcopy(settings['tfidf']['thresholds'])
        original = matrix_metrics(expected, normalize_predictions(pooled, thresholds))
        before = (original['macro_f1'], original['micro_f1'])
        thresholds, metric, count = select_thresholds(pooled, expected, initial=thresholds, fine=True)
        best = (metric['macro_f1'], metric['micro_f1'])
        trials = [dict(evaluations=count, macro_f1=best[0], micro_f1=best[1])]
        settings['tfidf']['thresholds'] = thresholds
        report = dict(selection='Validation macro-F1 then micro-F1; multi-start coordinate search, fixed weights.',
                      before=before,after=best,thresholds=thresholds,trials=trials,
                      elapsed_seconds=round(time.perf_counter()-started,4),
                      dataset=dataset_identity(self.manifest),reference_digest=self.reference_digest,
                      model_metadata=model['metadata'])
        write_json(self.store/'threshold-searches'/(new_id()+'.json'),report)
        return settings,report

    def run_method(self, method, emails, settings, *, fresh=False, progress=None):
        started = time.perf_counter()
        findings, completed, failures = [], [], []
        info = dict(cache_hits=0)
        try:
            if method == 'rules':
                findings = analyze(emails, settings['rules'])
                completed = [e.email_id for e in emails]
            elif method == 'tfidf':
                model = self.model(settings)
                model_sha = hashlib.sha256((self.root/settings['tfidf']['model_path']).read_bytes()).hexdigest()
                info['model_sha256'] = model_sha
                model_key = fingerprint(dict(model_sha256=model_sha, corpus=[asdict(e) for e in emails]))
                cache = self.store/'probabilities'/(model_key+'.json')
                if cache.exists():
                    saved = read_json(cache)
                    by_id = {e.email_id:e for e in emails}
                    rows = [(by_id[r['email_id']],r['text'],r['start'],r['end']) for r in saved['rows']]
                    probabilities = saved['probabilities']
                    info['cache_hits'] = len(emails)
                else:
                    rows, probabilities = predict_probabilities(emails, model)
                    write_json(cache, dict(rows=[dict(email_id=e.email_id, text=t, start=a, end=b) for e,t,a,b in rows],
                                           probabilities=probabilities.tolist() if len(rows) else []))
                findings = findings_from_probabilities(emails, rows, probabilities, settings['tfidf']['thresholds'], settings['rules'])
                completed = [e.email_id for e in emails]
                info['model_metadata'] = model['metadata']
                info['probability_cache_key'] = model_key
            elif method == 'gemini':
                cfg = LLMConfig.from_dict(settings['gemini'])
                engine = LLMEngine(cfg, settings['rules'])
                info['usage'] = []
                for i in range(0,len(emails),cfg.batch_size):
                    batch = emails[i:i+cfg.batch_size]
                    key = fingerprint(dict(config=asdict(cfg), protocol=PROTOCOL, rules=settings['rules']['products'], emails=[asdict(e) for e in batch]))
                    cache = self.store/'gemini-cache'/(key+'.json')
                    try:
                        if cache.exists() and not fresh:
                            saved = read_json(cache)
                            sources={e.email_id:e for e in batch}
                            batch_findings=[]
                            for f in saved['findings']:
                                source=sources.get(f['email_id'])
                                if source is None or source.body[f['start']:f['end']]!=f['evidence'] or f['category'] not in CATEGORIES:
                                    raise ValueError('Cached evidence no longer matches its source; run fresh analysis')
                                # Provider categories may be cached; source fields always
                                # use the current shared extraction implementation.
                                batch_findings.append(make_finding(source,f['category'],f['evidence'],f['start'],f['end'],settings['rules']))
                            batch_findings=normalize_findings(batch,batch_findings,settings['rules'])
                            info['cache_hits'] += len(batch)
                        else:
                            batch_findings = engine.analyze(batch)
                            saved = dict(findings=[f.to_dict() for f in batch_findings], run=engine.last_run)
                            replace_json(cache,saved)
                        findings.extend(batch_findings)
                        completed.extend(e.email_id for e in batch)
                        info['usage'].append(saved['run'])
                    except (ValueError, ImportError) as exc:
                        failures.append(dict(email_ids=[e.email_id for e in batch], message=str(exc)))
                        # Missing credentials should not generate one error per batch.
                        if str(exc).startswith('Set '):
                            failures[-1]['email_ids'] = [e.email_id for e in emails[i:]]
                            break
                    if progress:
                        progress(min(i+len(batch),len(emails))/len(emails), f'Gemini: {min(i+len(batch),len(emails))}/{len(emails)} emails')
            else:
                raise ValueError('Unknown method')
        except (ValueError, ImportError, OSError) as exc:
            failures.append(dict(email_ids=[e.email_id for e in emails], message=str(exc)))
        return dict(findings=[f.to_dict() for f in findings], completed_ids=completed, failures=failures,
                    elapsed_seconds=round(time.perf_counter()-started,4), **info)

    def attach_metrics(self, output, emails):
        completed = set(output['completed_ids'])
        findings = [Finding(**f) for f in output['findings']]
        output['coverage'] = len(completed)/len(emails) if emails else 0
        output['metrics'] = {}
        for split in ('all','train','validation','test'):
            selected = [e for e in emails if e.email_id in completed and (split=='all' or self.entries[e.email_id]['split']==split)]
            if not selected:
                continue
            ids = {e.email_id for e in selected}
            report = metric_report(selected, self.records, [f for f in findings if f.email_id in ids])
            report['by_language'] = {}
            for lang in ('en','zh'):
                subset = [e for e in selected if self.entries[e.email_id]['language']==lang]
                if subset:
                    subset_ids = {e.email_id for e in subset}
                    report['by_language'][lang] = metric_report(subset,self.records,[f for f in findings if f.email_id in subset_ids])
            output['metrics'][split] = report

    def benchmark(self, settings, split='validation', *, methods=METHODS, fresh=False, progress=None):
        methods=validate_methods(methods)
        settings = validate_settings(settings)
        emails = self.select(split)
        run = dict(run_id=new_id(), created_at=datetime.now(timezone.utc).isoformat(), dataset=dataset_identity(self.manifest),
                   reference_digest=self.reference_digest, split_digest=fingerprint(self.manifest['entries']), split=split, email_ids=[e.email_id for e in emails],
                   configuration=settings, configuration_digest=fingerprint(settings), methods={},
                   limitation=self.manifest.get('limitation','Synthetic single-reference benchmark; no independent adjudication.'))
        for method in methods:
            if progress:
                progress(0.0, f'Running {method} on {len(emails)} emails')
            output = self.run_method(method, emails, settings, fresh=fresh, progress=progress)
            self.attach_metrics(output, emails)
            run['methods'][method] = output
        write_json(self.store/'runs'/(run['run_id']+'.json'),run)
        return run

    def history(self):
        paths = list((self.root/'artifacts/workbench/runs').glob('*.json')) + list((self.store/'runs').glob('*.json'))
        unique = {p.stem:read_json(p) for p in paths if p.is_file()}
        runs = sorted(unique.values(),key=lambda r:(r.get('created_at',''),r['run_id']),reverse=True)
        return [r for r in runs if r['dataset'] == dataset_identity(self.manifest) and r['reference_digest'] == self.reference_digest and r.get('split_digest') == fingerprint(self.manifest['entries'])]

    def latest_comparison(self, split='validation', runs=None):
        """Combine saved outputs for matching input coverage, retaining each run's provenance."""
        emails=self.select(split);required={e.email_id for e in emails}
        history=self.history() if runs is None else sorted(runs,key=lambda r:(r.get('created_at',''),r['run_id']),reverse=True)
        result=dict(kind='comparison',dataset=dataset_identity(self.manifest),reference_digest=self.reference_digest,
                    split=split,email_ids=[e.email_id for e in emails],methods={},method_sources={})
        for method in METHODS:
            source=next((r for r in history if method in r['methods'] and required<=set(r['email_ids'])
                         and r['dataset']==result['dataset'] and r['reference_digest']==self.reference_digest
                         and r.get('split_digest')==fingerprint(self.manifest['entries'])),None)
            if source is None:continue
            output=deepcopy(source['methods'][method])
            output['findings']=[f for f in output['findings'] if f['email_id'] in required]
            output['completed_ids']=[i for i in output['completed_ids'] if i in required]
            output['failures']=[dict(f,email_ids=[i for i in f['email_ids'] if i in required]) for f in output['failures'] if required&set(f['email_ids'])]
            self.attach_metrics(output,emails)
            result['methods'][method]=output
            result['method_sources'][method]=dict(run_id=source['run_id'],created_at=source['created_at'],
                email_count=len(source['email_ids']),configuration=source['configuration'],
                signature=method_signature(source['configuration'],method))
        result['run_id']='comparison-'+fingerprint({m:r['run_id'] for m,r in result['method_sources'].items()})[:12]+'-'+split
        return result

    def leaderboard(self, runs=None):
        rows=[]
        for run in self.history() if runs is None else runs:
            if run['dataset'] != dataset_identity(self.manifest) or run['reference_digest'] != self.reference_digest or run.get('split_digest') != fingerprint(self.manifest['entries']):
                continue
            for method, result in run['methods'].items():
                metric = result['metrics'].get('validation')
                required={e.email_id for e in self.select('validation')}
                if metric and required <= set(result['completed_ids']):
                    rows.append(dict(run_id=run['run_id'],method=method,macro_f1=metric['macro_f1'],micro_f1=metric['micro_f1'],
                                     precision=metric['micro_precision'],recall=metric['micro_recall'],seconds=result['elapsed_seconds']))
        return sorted(rows,key=lambda r:(r['macro_f1'],r['micro_f1']),reverse=True)

    def live(self, emails, settings, *, methods=METHODS, progress=None):
        from .data_io import validate_emails
        methods=validate_methods(methods)
        emails = validate_emails(emails)
        settings = validate_settings(settings)
        return dict(email_inputs=[asdict(e) for e in emails], configuration=settings, configuration_digest=fingerprint(settings),
                    method_configurations={method:deepcopy(settings) for method in methods},
                    methods={method:self.run_method(method,emails,settings, fresh=True,progress=progress) for method in methods})
