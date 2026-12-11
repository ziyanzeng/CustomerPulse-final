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
        self.assertEqual([len(w.select(s)) for s in ('train','validation','test')],[360,180,60])
        for split in ('train','validation','test'):
            labels={c for e in w.select(split) for c in w.records[e.email_id]['labels']}
            self.assertEqual(labels,set(CATEGORIES))
        bodies=[{e.body for e in w.select(s)} for s in ('train','validation','test')]
        self.assertFalse(bodies[0]&bodies[1] or bodies[0]&bodies[2] or bodies[1]&bodies[2])

    def test_threshold_rescore_reuses_scores_without_training(self):
        w=self.workspace
        baseline=w.benchmark(self.settings,methods=('tfidf',))
        modified=copy.deepcopy(self.settings)
        modified['tfidf']['thresholds']={c:0.2 for c in CATEGORIES}
        with patch('customerpulse.workbench.train_model',side_effect=AssertionError('must not train')):
            after=w.benchmark(modified,methods=('tfidf',))
        self.assertEqual(after['methods']['tfidf']['cache_hits'],180)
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
        self.assertEqual(cached['methods']['gemini']['cache_hits'],180)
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
