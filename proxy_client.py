from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from time import perf_counter

import requests

BASE = 'https://api.proxyapi.ru/v1'
CHAT_MODEL = 'openai/gpt-4.1-mini'
OLD_MODEL = 'anthropic/claude-sonnet-4-5'
ALTERNATIVE = 'anthropic/claude-sonnet-4-6'
CHAT_CAP = 128
THINK_CAP = 1280
BUDGET = 1024
SYSTEM = 'Отвечай кратко и ясно на языке пользователя.'


class APIError(ValueError):
    pass


@dataclass(frozen=True)
class Reply:
    text: str
    seconds: float
    input_tokens: int | None
    output_tokens: int | None
    reasoning_tokens: int | None
    thinking_blocks: int | None
    budget: int | None
    cost: Decimal | None
    truncated: bool


def _object(value):
    return value if isinstance(value, dict) else {}


def _count(value):
    return value if type(value) is int and value >= 0 else None


def _cost(value):
    try:
        candidate = Decimal(str(value))
        return candidate if candidate.is_finite() and candidate >= 0 else None
    except InvalidOperation:
        return None


def parse_response(payload, headers, thinking, seconds):
    body = _object(payload)
    if not body or 'error' in body or body.get('type') == 'error':
        raise APIError('ProxyAPI вернул ошибку или некорректный объект ответа.')
    usage = _object(body.get('usage'))
    if thinking:
        content = body.get('content')
        if not isinstance(content, list):
            raise APIError('В Anthropic-ответе нет массива content.')
        blocks = [_object(block) for block in content]
        text = '\n'.join(block['text'] for block in blocks if block.get('type') == 'text' and isinstance(block.get('text'), str))
        count = sum(block.get('type') in ('thinking', 'redacted_thinking') for block in blocks)
        input_tokens, output_tokens = usage.get('input_tokens'), usage.get('output_tokens')
        reasoning = usage.get('reasoning_tokens')
        truncated = body.get('stop_reason') == 'max_tokens'
    else:
        choices = body.get('choices')
        choice = _object(choices[0]) if isinstance(choices, list) and choices else {}
        text = _object(choice.get('message')).get('content')
        count = None
        input_tokens, output_tokens = usage.get('prompt_tokens'), usage.get('completion_tokens')
        reasoning = _object(usage.get('completion_tokens_details')).get('reasoning_tokens')
        truncated = choice.get('finish_reason') == 'length'
    if not isinstance(text, str) or not text.strip():
        raise APIError('Модель не вернула текст ответа. История не изменена.')
    cost = _cost(usage.get('cost_rub'))
    if cost is None:
        cost = _cost(headers.get('X-Cost-Rub') or headers.get('x-cost-rub'))
    return Reply(text.strip(), seconds, _count(input_tokens), _count(output_tokens), _count(reasoning),
                 count, BUDGET if thinking else None, cost, truncated)


class ProxyClient:
    def __init__(self, key, thinking_model=OLD_MODEL, session=None):
        if thinking_model not in (OLD_MODEL, ALTERNATIVE):
            raise ValueError('VP06_THINKING_MODEL: допустимы только Sonnet 4.5 или Sonnet 4.6.')
        self.key = key
        self.thinking_model = thinking_model
        self.session = session if session is not None else requests.Session()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.session.close()

    def ask(self, messages, *, mode):
        headers = {'Authorization': f'Bearer {self.key}'}
        if mode == 'thinking':
            path = '/messages'
            headers['anthropic-version'] = '2023-06-01'
            body = {'model': self.thinking_model, 'system': SYSTEM, 'messages': messages,
                    'max_tokens': THINK_CAP, 'thinking': {'type': 'enabled', 'budget_tokens': BUDGET}}
        elif mode == 'chat':
            path = '/chat/completions'
            body = {'model': CHAT_MODEL, 'messages': [{'role': 'system', 'content': SYSTEM}, *messages],
                    'max_completion_tokens': CHAT_CAP}
        else:
            raise ValueError('Неизвестный режим.')
        start = perf_counter()
        try:
            response = self.session.post(BASE + path, headers=headers, json=body, timeout=(5, 65), allow_redirects=False)
            if response.status_code != 200:
                problem = {401: 'Ключ ProxyAPI недействителен.', 402: 'Недостаточно средств на балансе ProxyAPI.',
                           403: 'Ключу запрещён доступ к модели.', 404: 'Модель или эндпоинт недоступны.',
                           429: 'Достигнут лимит запросов; автоматического повтора нет.',
                           400: 'ProxyAPI отклонил параметры. Проверьте доступность модели и режим thinking.'}
                raise APIError(f'HTTP {response.status_code}: ' + problem.get(response.status_code, 'Ошибка ProxyAPI.'))
            try:
                payload = response.json()
            except ValueError:
                raise APIError('ProxyAPI вернул некорректный JSON.') from None
            return parse_response(payload, response.headers, mode == 'thinking', perf_counter() - start)
        except requests.Timeout:
            raise APIError('Таймаут запроса. Автоматического повтора нет; проверьте журнал ProxyAPI перед повтором.') from None
        except requests.RequestException:
            raise APIError('Сетевая ошибка ProxyAPI. Автоматического повтора нет.') from None