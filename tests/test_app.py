from datetime import date
from pathlib import Path
import unittest
from unittest.mock import patch
from streamlit.testing.v1 import AppTest

class AppTests(unittest.TestCase):
    def app(self):
        return AppTest.from_file(str(Path(__file__).resolve().parents[1] / 'app.py')).run(timeout=30)

    def test_default_and_filtered_metrics(self):
        app = self.app()
        self.assertFalse(app.exception)
        self.assertEqual([m.value for m in app.metric][:2], ['30','6'])
        app.multiselect[0].set_value(['C001']).run()
        app.date_input[0].set_value(date(2026,10,2))
        app.date_input[1].set_value(date(2026,10,3)).run()
        self.assertFalse(app.exception)
        self.assertEqual([m.value for m in app.metric][:2], ['2','1'])
        app.text_input[0].set_value('no such phrase').run()
        self.assertTrue(any('No emails contain' in x.value for x in app.info))

    def test_empty_and_reversed_filters(self):
        app = self.app()
        app.multiselect[0].set_value([]).run()
        self.assertFalse(app.exception)
        self.assertTrue(any('No emails match' in x.value for x in app.info))
        app.date_input[0].set_value(date(2026,11,1)).run()
        self.assertTrue(any('From must' in x.value for x in app.error))

    def test_untrained_classifier_has_clear_recovery(self):
        app = self.app()
        with patch('customerpulse.classifier.load_model', side_effect=ValueError('Classifier is not trained. Train first or use rules.')):
            app.selectbox[0].set_value('TF-IDF classifier').run(timeout=30)
        self.assertFalse(app.exception)
        self.assertTrue(any('not trained' in x.value for x in app.warning))
        app.selectbox[0].set_value('Rules').run()
        self.assertEqual(app.metric[0].value, '30')
