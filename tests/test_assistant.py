import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import requests

import config
import history
from main import metrics, run
from proxy_client import ALTERNATIVE, APIError, ProxyClient


class AssistantTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory(prefix='.history.json-test-', dir=Path(__file__).resolve().parents[1])
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / '.history.json'
        self.session = Mock()
        self.client = ProxyClient('local-test-secret', ALTERNATIVE, self.session)
        self.cfg = config.Config('local-test-secret', ALTERNATIVE, self.path)

    def response(self, body, status=200):
        response = Mock(status_code=status, headers={'X-Cost-Rub': '0.02'})
        response.json.return_value = body
        return response

    def chat(self):
        return self.response({'choices': [{'message': {'content': 'Север'}}], 'usage': {'prompt_tokens': 10, 'completion_tokens': 2}})

    def test_cli_switch_and_then_reload(self):
        self.session.post.side_effect = [self.chat(), self.response({'content': [
            {'type': 'thinking', 'thinking': 'DO NOT SAVE'}, {'type': 'redacted_thinking'},
            {'type': 'text', 'text': 'Север.'}], 'usage': {'input_tokens': 25, 'output_tokens': 80}}), self.chat()]
        out = []
        commands = iter(['Запомни слово Север.', '/mode thinking', 'Назови слово.', '/exit'])
        self.assertEqual(run(self.cfg, self.client, lambda _: next(commands), out.append), 0)
        first, second = [call.kwargs['json'] for call in self.session.post.call_args_list]
        self.assertEqual(first['messages'][0]['role'], 'system')
        self.assertEqual(first['max_completion_tokens'], 128)
        self.assertEqual(second['max_tokens'], 1280)
        self.assertEqual(second['thinking']['budget_tokens'], 1024)
        self.assertEqual([x['role'] for x in second['messages']], ['user', 'assistant', 'user'])
        self.assertIn('Фактические reasoning-токены отдельно: нет данных', '\n'.join(out))
        self.assertNotIn('DO NOT SAVE', self.path.read_text(encoding='utf-8'))
        self.assertEqual(len(history.load(self.path)), 4)
        commands = iter(['Что я спросил?', '/quit'])
        run(self.cfg, self.client, lambda _: next(commands), out.append)
        self.assertEqual(len(self.session.post.call_args.kwargs['json']['messages']), 6)
        self.assertEqual(len(history.load(self.path)), 6)

    def test_failed_requests_do_not_write_or_retry(self):
        failed = [self.response({}, n) for n in (400, 401, 402, 403, 404, 429, 500, 301)]
        bad_json = self.response({})
        bad_json.json.side_effect = ValueError('local-test-secret')
        failed += [self.response({'error': 'local-test-secret'}), bad_json,
                   self.response({'choices': []}), requests.Timeout('local-test-secret'), requests.ConnectionError('local-test-secret')]
        self.session.post.side_effect = failed
        commands = iter(['вопрос']*len(failed) + ['/exit'])
        out = []
        run(self.cfg, self.client, lambda _: next(commands), out.append)
        self.assertFalse(self.path.exists())
        self.assertEqual(self.session.post.call_count,len(failed))
        self.assertNotIn('local-test-secret','\n'.join(out))
        self.assertFalse(self.session.post.call_args.kwargs['allow_redirects'])

    def test_explicit_reasoning_zero_and_missing_text(self):
        self.session.post.return_value = self.response({'content': [{'type': 'text', 'text': 'Ответ'}],
            'usage': {'reasoning_tokens': 0, 'input_tokens': True, 'cost_rub': 0}, 'stop_reason': 'max_tokens'})
        reply = self.client.ask([], mode='thinking')
        self.assertEqual(reply.reasoning_tokens,0)
        self.assertIsNone(reply.input_tokens)
        self.assertEqual(reply.cost,0)
        self.assertTrue(reply.truncated)
        self.assertIn('отдельно: 0',metrics(reply))
        self.session.post.return_value = self.response({'content': [{'type': 'thinking'}]})
        with self.assertRaises(APIError): self.client.ask([], mode='thinking')

    def test_corrupt_history_is_left_intact(self):
        for raw in ('bad json', json.dumps([{'role': 'assistant', 'content': 'bad'}])):
            self.path.write_text(raw,encoding='utf-8')
            with self.assertRaises(history.HistoryError): history.load(self.path)
            self.assertEqual(self.path.read_text(encoding='utf-8'),raw)

    def test_context_retains_complete_pairs_and_rejects_large_input(self):
        old = [{'role':'user','content':'я'*200}, {'role':'assistant','content':'a'*200}]
        pair = [{'role':'user','content':'да'}, {'role':'assistant','content':'нет'}]
        result = history.context(old+pair,'Почему?',limit=256)
        self.assertEqual(result,[*pair,{'role':'user','content':'Почему?'}])
        with self.assertRaises(history.HistoryError): history.context([], 'я'*200, limit=256)

    def test_exit_interrupt_and_no_silent_model_replacement(self):
        commands = iter(['/mode thinking', '/exit'])
        out = []
        cfg = config.Config('local-test-secret', history_path=self.path)
        self.assertEqual(run(cfg, self.client, lambda _: next(commands), out.append),0)
        self.assertIn('не автоматическая','\n'.join(out))
        self.session.post.assert_not_called()
        self.assertEqual(run(cfg,self.client,Mock(side_effect=KeyboardInterrupt),out.append),0)
        with patch.object(config, 'load_dotenv'), patch.dict(os.environ,{},clear=True):
            with self.assertRaisesRegex(ValueError,'PROXYAPI_API_KEY'): config.load_config()