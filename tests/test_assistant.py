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
from proxy_client import APIError, ProxyClient, THINKING_MODEL

CHAT_URL = 'https://api.proxyapi.ru/v1/chat/completions'
THINKING_URL = 'https://api.proxyapi.ru/v1/messages'


class AssistantTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory(prefix='.history.json-test-', dir=Path(__file__).resolve().parents[1])
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / '.history.json'
        self.session = Mock()
        self.client = ProxyClient('local-test-secret', self.session)
        self.cfg = config.Config('local-test-secret', history_path=self.path)

    def response(self, body, status=200, headers=None):
        response = Mock(status_code=status,
                        headers=headers if headers is not None else {'X-Cost-Rub': '0.02'})
        response.json.return_value = body
        return response

    def chat(self):
        return self.response({'choices': [{'message': {'content': 'Север'}}], 'usage': {'prompt_tokens': 10, 'completion_tokens': 2}})

    def thinking(self):
        return self.response({'content': [{'type': 'text', 'text': 'Север.'}],
                              'usage': {'input_tokens': 25, 'output_tokens': 80}})

    def test_cli_switch_and_then_reload(self):
        self.session.post.side_effect = [self.chat(), self.response({'content': [
            {'type': 'thinking', 'thinking': 'DO NOT SAVE'}, {'type': 'redacted_thinking'},
            {'type': 'text', 'text': 'Север.'}], 'usage': {'input_tokens': 25, 'output_tokens': 80}}), self.chat()]
        out = []
        commands = iter(['Запомни слово Север.', '/mode thinking', 'Назови слово.', '/exit'])
        self.assertEqual(run(self.cfg, self.client, lambda _: next(commands), out.append), 0)
        calls = self.session.post.call_args_list
        first, second = [call.kwargs['json'] for call in calls]
        self.assertEqual(calls[0].args[0], CHAT_URL)
        self.assertEqual(calls[0].kwargs['headers']['Authorization'], 'Bearer local-test-secret')
        self.assertEqual(first['messages'][0]['role'], 'system')
        self.assertEqual(first['max_completion_tokens'], 128)
        self.assertNotIn('max_tokens', first)
        self.assertEqual(calls[1].args[0], THINKING_URL)
        self.assertEqual(calls[1].kwargs['headers']['X-API-Key'], 'local-test-secret')
        self.assertEqual(calls[1].kwargs['headers']['anthropic-version'], '2023-06-01')
        self.assertNotIn('Authorization', calls[1].kwargs['headers'])
        self.assertEqual(second['model'], THINKING_MODEL)
        self.assertEqual(second['model'], 'anthropic/claude-sonnet-5-5')
        self.assertEqual(second['max_tokens'], 1024)
        self.assertNotIn('max_completion_tokens', second)
        self.assertEqual(second['thinking'], {'type': 'adaptive'})
        self.assertNotIn('budget_tokens', json.dumps(second))
        self.assertEqual(second['output_config'], {'effort': 'low'})
        self.assertIn('system', second)
        self.assertEqual([x['role'] for x in second['messages']], ['user', 'assistant', 'user'])
        self.assertEqual(second['messages'][1]['content'], 'Север')
        joined = '\n'.join(out)
        self.assertIn('Thinking effort (настройка): low', joined)
        self.assertIn('Фактические reasoning-токены отдельно: нет данных', joined)
        self.assertIn('Стоимость по ответу ProxyAPI: 0.02', joined)
        self.assertNotIn('DO NOT SAVE', self.path.read_text(encoding='utf-8'))
        saved = history.load(self.path)
        self.assertEqual(saved[1], {'role': 'assistant', 'content': 'Север'})
        self.assertEqual(saved[3], {'role': 'assistant', 'content': 'Север.'})
        self.assertEqual(len(saved), 4)
        commands = iter(['Что я спросил?', '/quit'])
        run(self.cfg, self.client, lambda _: next(commands), out.append)
        self.assertEqual(calls[2].args[0], CHAT_URL)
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
        self.assertEqual({call.args[0] for call in self.session.post.call_args_list}, {CHAT_URL})
        self.assertNotIn('local-test-secret','\n'.join(out))
        self.assertFalse(self.session.post.call_args.kwargs['allow_redirects'])
        seed = [{'role': 'user', 'content': 'вопрос'}, {'role': 'assistant', 'content': 'ответ'}]
        history.save(self.path, seed)
        self.session.post.reset_mock()
        self.session.post.side_effect = [requests.Timeout('local-test-secret')]
        commands = iter(['ещё вопрос', '/exit'])
        run(self.cfg, self.client, lambda _: next(commands), out.append)
        self.assertEqual(self.session.post.call_count, 1)
        self.assertEqual(history.load(self.path), seed)

    def test_explicit_reasoning_zero_and_missing_text(self):
        self.session.post.return_value = self.response({'content': [{'type': 'text', 'text': 'Ответ'}],
            'usage': {'reasoning_tokens': 0, 'input_tokens': True, 'cost_rub': 0}, 'stop_reason': 'max_tokens'})
        reply = self.client.ask([], mode='thinking')
        self.assertEqual(reply.reasoning_tokens,0)
        self.assertIsNone(reply.input_tokens)
        self.assertEqual(reply.cost,0)
        self.assertTrue(reply.truncated)
        self.assertEqual(reply.effort, 'low')
        self.assertIn('отдельно: 0',metrics(reply))
        self.assertIn('вход нет данных', metrics(reply))
        self.session.post.return_value = self.response({'content': [{'type': 'text', 'text': 'Пусто'}],
                                                         'usage': {}}, headers={})
        report = metrics(self.client.ask([], mode='thinking'))
        self.assertIn('вход нет данных', report)
        self.assertIn('выход нет данных', report)
        self.assertIn('блоков thinking в ответе: 0', report)
        self.assertIn('отдельно: нет данных', report)
        self.assertNotIn('Стоимость', report)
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
        source = old + pair
        snapshot = json.loads(json.dumps(source))
        result = history.context(source,'Почему?',limit=256)
        self.assertEqual(result,[*pair,{'role':'user','content':'Почему?'}])
        self.assertIsNot(result, source)
        self.assertEqual(source, snapshot)
        with self.assertRaises(history.HistoryError): history.context([], 'я'*200, limit=256)

    def test_exit_interrupt_unknown_command_and_fixed_model(self):
        commands = iter(['/mode thinking', '/help', '/exit'])
        out = []
        cfg = config.Config('local-test-secret', history_path=self.path)
        self.assertEqual(run(cfg, self.client, lambda _: next(commands), out.append),0)
        joined = '\n'.join(out)
        self.assertIn(f'Режим: thinking · {THINKING_MODEL}', joined)
        self.assertIn('anthropic/claude-sonnet-5-5', joined)
        self.assertIn('Запрос не отправлен', joined)
        self.session.post.assert_not_called()
        self.assertNotIn('local-test-secret', repr(cfg))
        self.assertEqual(run(cfg,self.client,Mock(side_effect=KeyboardInterrupt),out.append),0)
        with patch.object(config, 'load_dotenv'), patch.dict(os.environ,{},clear=True):
            with self.assertRaisesRegex(ValueError,'PROXYAPI_API_KEY'): config.load_config()

    def test_paid_result_is_saved_before_output_fails(self):
        self.session.post.return_value = self.chat()
        commands = iter(['Назови слово.', '/exit'])

        def failing_output(text):
            if text.startswith('Ассистент:'):
                raise OSError('output unavailable')

        with self.assertRaises(OSError):
            run(self.cfg, self.client, lambda _: next(commands), failing_output)
        self.assertEqual(history.load(self.path)[1]['content'], 'Север')
        self.session.post.assert_called_once()

    def test_request_contract_urls_headers_and_no_input_mutation(self):
        self.assertEqual(THINKING_MODEL, 'anthropic/claude-sonnet-5-5')
        messages = [{'role': 'user', 'content': 'Привет'}, {'role': 'assistant', 'content': 'Здорово'}]
        snapshot = json.loads(json.dumps(messages))
        self.session.post.side_effect = [self.thinking(), self.chat()]
        self.client.ask(messages, mode='thinking')
        self.client.ask(messages, mode='chat')
        self.assertEqual(messages, snapshot)
        thinking_call, chat_call = self.session.post.call_args_list
        self.assertEqual(thinking_call.args[0], THINKING_URL)
        self.assertEqual(thinking_call.kwargs['headers']['X-API-Key'], 'local-test-secret')
        self.assertEqual(chat_call.args[0], CHAT_URL)
        self.assertEqual(chat_call.kwargs['headers']['Authorization'], 'Bearer local-test-secret')
        self.assertNotIn('X-API-Key', chat_call.kwargs['headers'])
        self.assertEqual(thinking_call.kwargs['timeout'], (5, 65))
        self.assertEqual(chat_call.kwargs['timeout'], (5, 65))
        self.assertFalse(thinking_call.kwargs['allow_redirects'])
        self.assertEqual(thinking_call.kwargs['json']['messages'], snapshot)
        self.assertEqual(chat_call.kwargs['json']['model'], 'openai/gpt-4.1-mini')
        self.assertEqual(chat_call.kwargs['json']['messages'][0]['role'], 'system')
        self.assertEqual(len(chat_call.kwargs['json']['messages']), 3)

    def test_save_failure_warns_and_keeps_history_unchanged(self):
        self.session.post.side_effect = [self.chat(), self.chat()]
        commands = iter(['Первый.', 'Второй.', '/exit'])
        out = []
        with patch.object(history, 'save', side_effect=history.HistoryError('отказ записи')):
            run(self.cfg, self.client, lambda _: next(commands), out.append)
        joined = '\n'.join(out)
        self.assertIn('Ответ получен, но диалог не сохранён', joined)
        self.assertIn('не повторяйте запрос ради сохранения', joined)
        self.assertEqual(joined.count('Ассистент: Север'), 2)
        payloads = [call.kwargs['json']['messages'] for call in self.session.post.call_args_list]
        self.assertEqual(len(payloads[1]), 2)
        self.assertFalse(self.path.exists())


if __name__ == '__main__':
    unittest.main()