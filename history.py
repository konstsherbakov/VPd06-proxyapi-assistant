import json
from pathlib import Path
from tempfile import NamedTemporaryFile

MAX_FILE = 2 * 1024 * 1024


class HistoryError(ValueError):
    pass


def _validate(messages):
    if not isinstance(messages, list) or len(messages) % 2:
        raise HistoryError('История должна содержать полные пары сообщений.')
    for index, message in enumerate(messages):
        expected = 'assistant' if index % 2 else 'user'
        if (not isinstance(message, dict) or set(message) != {'role', 'content'}
                or message['role'] != expected or not isinstance(message['content'], str)
                or not message['content'].strip()):
            raise HistoryError('В истории нарушен формат сообщений.')
        try:
            message['content'].encode('utf-8')
        except UnicodeError:
            raise HistoryError('В истории есть недопустимый текст UTF-8.') from None


def load(path):
    try:
        with Path(path).open('rb') as file:
            raw = file.read(MAX_FILE + 1)
    except FileNotFoundError:
        return []
    except OSError:
        raise HistoryError('Не удалось прочитать файл истории.') from None
    if len(raw) > MAX_FILE:
        raise HistoryError('Файл истории слишком большой (максимум 2 МиБ).')
    try:
        messages = json.loads(raw.decode('utf-8'))
    except (ValueError, RecursionError):
        raise HistoryError('Файл истории повреждён; он не изменён.') from None
    _validate(messages)
    return messages


def save(path, messages):
    _validate(messages)
    target = Path(path)
    contents = json.dumps(messages, ensure_ascii=False, indent=2).encode('utf-8')
    if len(contents) > MAX_FILE:
        raise HistoryError('Лимит файла истории превышен.')
    temporary = None
    try:
        with NamedTemporaryFile(dir=target.parent, prefix=target.name + '-', delete=False) as file:
            temporary = Path(file.name)
            file.write(contents)
        temporary.replace(target)
    except OSError:
        raise HistoryError('Не удалось сохранить историю.') from None
    finally:
        if temporary is not None:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass


def _size(text):
    try:
        # Count JSON escaping as well as structural bytes; this isn't a tokenizer.
        return len(json.dumps(text, ensure_ascii=False).encode('utf-8')) + 48
    except UnicodeError:
        raise HistoryError('Сообщение содержит недопустимый текст UTF-8.') from None


def context(messages, user, limit=12000):
    used = _size(user)
    if used > limit:
        raise HistoryError('Сообщение слишком длинное для лимита контекста.')
    start = len(messages)
    for index in range(len(messages) - 2, -1, -2):
        pair = _size(messages[index]['content']) + _size(messages[index + 1]['content'])
        if used + pair > limit:
            break
        used += pair
        start = index
    return [*messages[start:], {'role': 'user', 'content': user}]