import tempfile
import unittest
from unittest.mock import patch
from streamlit.testing.v1 import AppTest
from customerpulse.data_io import ROOT
from customerpulse.llm import RemoteProvider
from customerpulse.workbench import defaults
from test_workbench import temporary_workspace, fake_completion


class AppTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.workspace=temporary_workspace(self.temp.name)
        self.settings,_=self.workspace.train(defaults())
        p=patch('customerpulse.workbench.Workspace',return_value=self.workspace);p.start();self.addCleanup(p.stop)
        p=patch.object(RemoteProvider,'complete',fake_completion);p.start();self.addCleanup(p.stop)

    def app(self):
        return AppTest.from_file(str(ROOT/'app.py')).run(timeout=30)

    def section(self,app,name):
        return next(r for r in app.radio if r.label=='Section').set_value(name).run(timeout=30)

    def test_entry_pages_and_full_benchmark(self):
        app=self.app()
        self.assertFalse(app.exception)
        pages=next(r for r in app.radio if r.label=='Workspace')
        self.assertEqual(pages.options,['Run on existing dataset','Live Run','Dataset'])
        next(b for b in app.button if b.key=='benchmark_run').click().run(timeout=30)
        self.assertFalse(app.exception)
        self.assertEqual(len(app.metric),3)
        self.assertTrue(self.workspace.history())
        next(c for c in app.checkbox if c.label=='Show only errors or failed analyses').uncheck().run()
        next(t for t in app.text_input if t.key=='benchmark_search').set_value('no-such-email').run()
        self.assertTrue(any('No emails match' in m.value for m in app.info))

    def test_live_input_runs_three_methods_and_preserves_source(self):
        app=self.app();next(r for r in app.radio if r.label=='Workspace').set_value('Live Run').run()
        next(t for t in app.text_input if t.label=='Subject (optional)').set_value('New order and complaint')
        app.text_area[0].set_value('We hereby place an order for 12 Atlas seats. Atlas is broken. 请回复。')
        next(b for b in app.button if b.label=='Run').click().run(timeout=30)
        self.assertFalse(app.exception)
        self.assertEqual(set(app.session_state['live_result']['methods']),{'rules','tfidf','gemini'})
        self.assertEqual(len(app.metric),0)
        self.assertTrue(any('Order Placement' in m.value for m in app.markdown))

    def test_tuning_pages_and_retrain_feedback(self):
        app=self.app()
        self.section(app,'TF-IDF tuning')
        self.assertEqual(len(app.slider),10)
        next(n for n in app.number_input if n.label.startswith('C ·')).set_value(10.0)
        next(b for b in app.button if b.label=='Save parameters and retrain').click().run(timeout=30)
        self.assertFalse(app.exception)
        self.assertEqual(self.workspace.settings()['tfidf']['training']['C'],10)
        self.assertTrue(any('Training completed' in m.value for m in app.success))
        self.section(app,'Rules tuning');self.assertFalse(app.exception)
        self.section(app,'Gemini tuning');self.assertFalse(app.exception)
        self.assertTrue(any(t.label=='Classification instructions' for t in app.text_area))

    def test_missing_model_keeps_rules_and_gemini_usable(self):
        s=self.workspace.settings();s['tfidf']['model_path']='missing.joblib';self.workspace.save_settings(s)
        app=self.app();next(b for b in app.button if b.key=='benchmark_run').click().run(timeout=30)
        self.assertFalse(app.exception)
        self.assertTrue(any('not trained' in e.value for e in app.error))
        run=self.workspace.history()[0]
        self.assertEqual(run['methods']['rules']['coverage'],1)
        self.assertEqual(run['methods']['tfidf']['coverage'],0)

    def test_individual_benchmark_buttons_keep_other_results_without_rerunning(self):
        app=self.app()
        for index,method in enumerate(('rules','tfidf','gemini'),1):
            with patch.object(self.workspace,'run_method',wraps=self.workspace.run_method) as run:
                next(b for b in app.button if b.key=='benchmark_'+method).click().run(timeout=30)
            self.assertFalse(app.exception)
            self.assertEqual([call.args[0] for call in run.call_args_list],[method])
            self.assertEqual(len(app.metric),index)
            self.assertEqual(set(self.workspace.history()[0]['methods']),{method})

    def test_live_individual_buttons_keep_same_input_and_clear_changed_input(self):
        app=self.app();next(r for r in app.radio if r.label=='Workspace').set_value('Live Run').run()
        app.text_area[0].set_value('Please send a quote for Atlas.')
        for label,method in [('Run Rules','rules'),('Run TF-IDF classifier','tfidf'),('Run Gemini','gemini')]:
            with patch.object(self.workspace,'run_method',wraps=self.workspace.run_method) as run:
                next(b for b in app.button if b.label==label).click().run(timeout=30)
            self.assertFalse(app.exception)
            self.assertEqual([call.args[0] for call in run.call_args_list],[method])
        self.assertEqual(set(app.session_state['live_result']['methods']),{'rules','tfidf','gemini'})
        app.text_area[0].set_value('This is a different message. Please call next week.')
        next(b for b in app.button if b.label=='Run Rules').click().run(timeout=30)
        self.assertEqual(set(app.session_state['live_result']['methods']),{'rules'})

    def test_threshold_button_only_runs_classifier(self):
        app=self.app();self.section(app,'TF-IDF tuning')
        with patch.object(self.workspace,'run_method',wraps=self.workspace.run_method) as run:
            next(b for b in app.button if b.label=='Apply thresholds and rescore validation').click().run(timeout=30)
        self.assertFalse(app.exception)
        self.assertEqual([call.args[0] for call in run.call_args_list],['tfidf'])

    def test_last_live_input_survives_visiting_tuning(self):
        app=self.app();next(r for r in app.radio if r.label=='Workspace').set_value('Live Run').run()
        app.text_area[0].set_value('Please send a new sample of graphite.')
        next(b for b in app.button if b.label=='Run Rules').click().run(timeout=30)
        next(r for r in app.radio if r.label=='Workspace').set_value('Run on existing dataset').run()
        self.section(app,'TF-IDF tuning')
        next(r for r in app.radio if r.label=='Workspace').set_value('Live Run').run()
        self.assertEqual(app.text_area[0].value,'Please send a new sample of graphite.')
