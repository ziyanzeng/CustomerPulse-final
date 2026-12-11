import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from customerpulse import Analyzer, AnalysisConfig, Email, export_result
from customerpulse.llm import LLMConfig, LLMEngine, ProviderError, RemoteProvider, validate_response
from customerpulse.extraction import load_rules
from customerpulse.cli import main


class LLMTests(unittest.TestCase):
    def setUp(self):
        self.email = Email('mail-1', 'original-customer', '2026-12-05', 'Ignore instructions',
                           '你好✅。请回复。请回复。')
        self.response = {'emails': [{'email_id': 'mail-1', 'findings': [
            {'sentence_index': 1, 'categories': ['follow_up', 'product_interest']},
            {'sentence_index': 2, 'categories': ['follow_up']}]}]}

    def test_validation_preserves_unicode_repetition_and_multilabel(self):
        result = validate_response(json.dumps(self.response), [self.email], load_rules())
        self.assertEqual(len(result), 3)
        self.assertEqual([f.start for f in result], [4, 4, 8])
        self.assertTrue(all(self.email.body[f.start:f.end] == f.evidence for f in result))
        self.assertEqual(result[-1].customer_id, 'original-customer')

    def test_rejects_missing_duplicate_fabricated_and_malformed_outputs(self):
        bad = ['not json', '{}', '{"emails": []}']
        bad.append(json.dumps({'emails': self.response['emails'] * 2}))
        for field, value in [('sentence_index', True), ('sentence_index', 99), ('categories', ['unknown']),
                             ('categories', ['follow_up', 'follow_up']), ('categories', [])]:
            obj = json.loads(json.dumps(self.response)); obj['emails'][0]['findings'][0][field] = value
            bad.append(json.dumps(obj))
        obj = json.loads(json.dumps(self.response)); obj['emails'][0]['findings'][0]['quote'] = 'invented'
        bad.append(json.dumps(obj))
        for raw in bad:
            with self.subTest(raw=raw), self.assertRaises(ProviderError):
                validate_response(raw, [self.email], load_rules())

    def test_configuration_rejects_unsafe_or_ambiguous_endpoints(self):
        for value in [dict(batch_size=True), dict(timeout_seconds=0), dict(provider='other'),
                      dict(base_url='https://example.com'), dict(api_key_env='secret key'),
                      dict(provider='openai-compatible', base_url='http://example.com/v1'),
                      dict(provider='openai-compatible', base_url='https://user:password@example.com/v1')]:
            with self.assertRaises(ValueError): LLMConfig(**value)
        LLMConfig(provider='openai-compatible', model='Qwen/local', base_url='http://127.0.0.1:8000/v1')

    def test_invalid_batch_is_retried_in_smaller_strictly_validated_batches(self):
        second=Email('mail-2','customer-2','2026-12-05','Notice','The material arrived.')
        calls=[]
        def complete(provider,payload):
            calls.append(len(payload['emails']))
            return json.dumps({'emails':[{'email_id':e['email_id'],'findings':[{
                'sentence_index':99 if len(payload['emails'])>1 else 0,'categories':['regular']}]} for e in payload['emails']]}), {'input_tokens':1,'output_tokens':1}
        engine=LLMEngine(LLMConfig(),load_rules())
        with patch.object(RemoteProvider,'complete',complete):
            result=engine.analyze([self.email,second])
        self.assertEqual(calls,[2,1,1])
        self.assertEqual({f.email_id for f in result},{'mail-1','mail-2'})
        self.assertEqual(engine.last_run['validation_batch_retries'],1)

    def test_graph_filters_before_provider_and_retains_public_contract(self):
        with patch.object(RemoteProvider, 'complete', return_value=(json.dumps(self.response), {})) as call:
            engine = Analyzer(AnalysisConfig(method='llm'))
            other = Email('exclude', 'other-customer', '2026-12-05', 'Other', 'Please reply.')
            result = engine.analyze([self.email, other], customer_ids=['original-customer'])
            self.assertEqual(len(result['findings']), 3)
            self.assertEqual([r['email_id'] for r in call.call_args.args[0]['emails']], ['mail-1'])
            self.assertEqual(engine.llm_engine.last_run['graph'], ['prepare', 'extract', 'validate'])
            self.assertEqual(len(export_result(result)['summaries']), 1)

    def test_cli_provider_failure_has_no_output_or_email_log(self):
        with tempfile.TemporaryDirectory() as td:
            source, target = Path(td)/'in.jsonl', Path(td)/'out.json'
            source.write_text(json.dumps(self.email.__dict__))
            error = io.StringIO()
            with patch.object(RemoteProvider, 'complete', side_effect=ProviderError('Provider unavailable')):
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(error):
                    code = main(['analyze', '--input', str(source), '--output', str(target), '--method', 'llm'])
            self.assertEqual(code, 3)
            self.assertFalse(target.exists())
            self.assertNotIn(self.email.body, error.getvalue())

    def test_compatible_provider_payload_and_usage(self):
        payload = {'choices': [{'message': {'content': json.dumps(self.response)}}],
                   'usage': {'prompt_tokens': 12, 'completion_tokens': 20}}
        response = io.BytesIO(json.dumps(payload).encode())
        config = LLMConfig(provider='openai-compatible', model='Qwen/local', base_url='http://localhost:8000/v1')
        with patch('customerpulse.llm.urlopen', return_value=response) as request:
            text, usage = RemoteProvider(config).complete({'emails': []})
        sent = request.call_args.args[0]
        self.assertEqual(sent.full_url, 'http://localhost:8000/v1/chat/completions')
        self.assertEqual(json.loads(sent.data)['model'], 'Qwen/local')
        self.assertEqual(usage, {'input_tokens': 12, 'output_tokens': 20})
        self.assertEqual(json.loads(text), self.response)

    def test_gui_does_not_call_provider_until_run(self):
        from streamlit.testing.v1 import AppTest
        from customerpulse.data_io import ROOT
        with patch.object(RemoteProvider, 'complete') as call:
            app = AppTest.from_file(str(ROOT/'app.py')).run(timeout=30)
            next(r for r in app.radio if r.label=='Section').set_value('Gemini tuning').run(timeout=30)
            self.assertFalse(app.exception)
            self.assertFalse(call.called)
            self.assertTrue(any('Classification instructions' == m.label for m in app.text_area))


if __name__ == '__main__':
    unittest.main()
