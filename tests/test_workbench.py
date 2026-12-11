import copy
from dataclasses import asdict
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from customerpulse.annotations import fingerprint
from customerpulse.classifier import TrainingConfig
from customerpulse.data_io import ROOT
from customerpulse.llm import RemoteProvider
from customerpulse.schemas import CATEGORIES, Email
from customerpulse.workbench import Workspace, defaults


def fake_completion(provider, payload):
    # Mechanical response fixture, not a reference for model-quality scoring.
    return json.dumps({'emails':[{'email_id':e['email_id'],'findings':[{'sentence_index':0,'categories':['regular']}]} for e in payload['emails']]}), {'input_tokens':1,'output_tokens':1}


def temporary_workspace(path):
    for rel in ['data/research','data/annotations']:
        shutil.copytree(ROOT/rel,Path(path)/rel)
    return Workspace(path)


class WorkbenchTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.workspace=temporary_workspace(self.temp.name)
        self.settings,self.metadata=self.workspace.train(defaults())

    def test_split_language_and_reference_balance(self):
        w=self.workspace
        self.assertEqual([len(w.select(s)) for s in ('train','validation','test')],[1080,540,180])
        for split in ('train','validation','test'):
            labels={c for e in w.select(split) for c in w.records[e.email_id]['labels']}
            self.assertEqual(labels,set(CATEGORIES))
        bodies=[{e.body for e in w.select(s)} for s in ('train','validation','test')]
        self.assertFalse(bodies[0]&bodies[1] or bodies[0]&bodies[2] or bodies[1]&bodies[2])

    def test_changed_split_excludes_stale_experiment_history(self):
        w=self.workspace
        run=w.benchmark(self.settings,methods=('rules',))
        self.assertTrue(w.history())
        w.manifest['entries'][0]['split']='validation'
        self.assertFalse(w.history())
        self.assertFalse(w.leaderboard([run]))

    def test_threshold_rescore_reuses_scores_without_training(self):
        w=self.workspace
        baseline=w.benchmark(self.settings,methods=('tfidf',))
        modified=copy.deepcopy(self.settings)
        modified['tfidf']['thresholds']={c:0.2 for c in CATEGORIES}
        with patch('customerpulse.workbench.train_model',side_effect=AssertionError('must not train')):
            after=w.benchmark(modified,methods=('tfidf',))
        self.assertEqual(after['methods']['tfidf']['cache_hits'],540)
        self.assertEqual(baseline['methods']['tfidf']['probability_cache_key'],after['methods']['tfidf']['probability_cache_key'])
        self.assertNotEqual(baseline['configuration_digest'],after['configuration_digest'])
        self.assertEqual(w.model(self.settings)['threshold'],0.5)

    def test_model_changes_require_retraining_and_reference_changes_reject(self):
        s=copy.deepcopy(self.settings);s['tfidf']['training']['C']=10
        with self.assertRaisesRegex(ValueError,'Retrain'):
            self.workspace.model(s)
        self.workspace.records[self.workspace.select('train')[0].email_id]['labels']=[]
        with self.assertRaisesRegex(ValueError,'Reference labels changed'):
            self.workspace.model(self.settings)

    def test_shared_settings_sdk_and_live_parity_and_failure_coverage(self):
        from customerpulse.sdk import AnalysisConfig, Analyzer
        w=self.workspace;s=self.settings
        email=Email('ADHOC','CUSTOMER-42','2026-12-10','New request','We are interested in Atlas. 请提供20套Atlas的报价。')
        with patch.object(RemoteProvider,'complete',fake_completion):
            result=w.live([email],s)
        sdk=Analyzer(AnalysisConfig(method='tfidf',model_path=w.root/s['tfidf']['model_path'],threshold=s['tfidf']['thresholds'],rules=s['rules']))
        self.assertEqual(result['methods']['tfidf']['findings'],[f.to_dict() for f in sdk.analyze([email])['findings']])
        self.assertEqual(result['configuration'],s)
        self.assertNotIn('metrics',result['methods']['gemini'])
        with patch.object(RemoteProvider,'complete',side_effect=ValueError('Model temporarily unavailable')):
            failure=w.benchmark(s,'test',methods=('gemini',),fresh=True)
        self.assertEqual(failure['methods']['gemini']['coverage'],0)
        self.assertFalse(failure['methods']['gemini']['metrics'])
        self.assertFalse(failure['methods']['gemini']['findings'])

    def test_prompt_cache_and_validation_only_ranking(self):
        w=self.workspace;s=self.settings
        with patch.object(RemoteProvider,'complete',autospec=True,side_effect=fake_completion) as call:
            first=w.benchmark(s,methods=('gemini',))
            calls=call.call_count
            cached=w.benchmark(s,methods=('gemini',))
            self.assertEqual(call.call_count,calls)
            s=copy.deepcopy(s);s['gemini']['prompt']+='\nUse all explicit supporting sentences.'
            changed=w.benchmark(s,methods=('gemini',))
            self.assertGreater(call.call_count,calls)
        self.assertEqual(cached['methods']['gemini']['cache_hits'],540)
        test=copy.deepcopy(first);test['split']='test'
        test['methods']['gemini']['metrics']={'test':first['methods']['gemini']['metrics']['validation']}
        self.assertEqual(w.leaderboard([test]),[])
        self.assertTrue(w.leaderboard([first]))
        self.assertNotEqual(first['configuration_digest'],changed['configuration_digest'])

    def test_settings_roundtrip_invalid_patterns_and_thresholds(self):
        w=self.workspace
        w.save_settings(self.settings)
        self.assertEqual(w.settings(),self.settings)
        s=copy.deepcopy(self.settings);s['rules']['categories']['complaint']['patterns']=['[']
        with self.assertRaises(ValueError):w.save_settings(s)
        s=copy.deepcopy(self.settings);s['tfidf']['thresholds']['junk']=1.0
        with self.assertRaises(ValueError):w.save_settings(s)
        self.assertEqual(w.settings(),self.settings)

    def test_threshold_search_never_reads_test_targets_or_refits(self):
        w=self.workspace
        with patch('customerpulse.workbench.train_model',side_effect=AssertionError('must not train')):
            settings,report=w.tune_thresholds(self.settings)
        for email in w.select('test'):
            w.records[email.email_id].update(labels=[],evidence=[])
        again,second=w.tune_thresholds(self.settings)
        self.assertEqual(settings['tfidf']['thresholds'],again['tfidf']['thresholds'])
        self.assertEqual(report['after'],second['after'])
        self.assertGreaterEqual(report['after'],report['before'])

    def test_single_fit_speed_metadata_and_training_config_validation(self):
        self.assertGreaterEqual(self.metadata['training_seconds'],0)
        self.assertEqual(self.metadata['training_config'],asdict(TrainingConfig()))
        for config in [{'C':0},{'min_df':0},{'char_min_ngram':5,'char_max_ngram':2},{'class_weight':'bad'}]:
            with self.assertRaises(ValueError):TrainingConfig(**config)

    def test_latest_comparison_retains_provenance_and_filters_scope(self):
        w=self.workspace
        rules=w.benchmark(self.settings,'all',methods=('rules',))
        tfidf=w.benchmark(self.settings,'validation',methods=('tfidf',))
        result=w.latest_comparison('validation')
        self.assertEqual(set(result['methods']),{'rules','tfidf'})
        self.assertEqual(result['method_sources']['rules']['run_id'],rules['run_id'])
        self.assertEqual(result['method_sources']['tfidf']['run_id'],tfidf['run_id'])
        self.assertEqual(result['methods']['rules']['metrics']['validation']['email_count'],540)
        self.assertEqual(set(w.latest_comparison('all')['methods']),{'rules'})
        self.assertEqual(len(rules['methods']['rules']['completed_ids']),1800)
        self.assertEqual(len(result['methods']['rules']['completed_ids']),540)

    def test_methods_validation_and_no_unselected_provider_call(self):
        w=self.workspace
        email=Email('NEW','C','2026-12-10','Test','Please call next week.')
        with patch.object(RemoteProvider,'complete',side_effect=AssertionError('Must not call Gemini')):
            self.assertEqual(set(w.live([email],self.settings,methods=('rules',))['methods']),{'rules'})
            self.assertEqual(set(w.benchmark(self.settings,methods=('tfidf',))['methods']),{'tfidf'})
        for methods in [(),('rules','rules'),('bad',),'rules']:
            with self.assertRaises(ValueError):w.benchmark(self.settings,methods=methods)
            with self.assertRaises(ValueError):w.live([email],self.settings,methods=methods)

    def test_fast_threshold_search_matches_real_pipeline_and_ignores_test(self):
        import numpy as np
        from customerpulse.tuning import email_probabilities,normalize_predictions,matrix_metrics,run_search
        from customerpulse.classifier import predict_probabilities,findings_from_probabilities
        from customerpulse.workbench import metric_report
        w=self.workspace;emails=w.select('validation');model=w.model(self.settings)
        rows,probabilities=predict_probabilities(emails,model)
        pooled=email_probabilities(emails,rows,probabilities)
        expected=np.array([[c in w.records[e.email_id]['labels'] for c in CATEGORIES] for e in emails])
        for value in (.1,.35,.5,.9):
            thresholds={c:value for c in CATEGORIES}
            fast=matrix_metrics(expected,normalize_predictions(pooled,thresholds))
            slow=metric_report(emails,w.records,findings_from_probabilities(emails,rows,probabilities,thresholds,self.settings['rules']))
            for key in fast:self.assertAlmostEqual(fast[key],slow[key])
        calls=[]
        original=w.select
        def restricted(split):
            calls.append(split)
            if split=='test':raise AssertionError('Optimizer must not read test examples')
            return original(split)
        with patch.object(w,'select',side_effect=restricted):
            _,report,_=run_search(w,configs=[asdict(TrainingConfig(C=.3,char_weight=2.0))])
        self.assertNotIn('test',calls)
        self.assertEqual(report['model_candidates'],1)
        self.assertGreaterEqual(report['best']['macro_f1'],report['baseline']['macro_f1'])
        self.assertEqual(w.settings(),self.settings)
