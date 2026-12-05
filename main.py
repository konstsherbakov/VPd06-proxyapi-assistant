import logging

import history
from config import load_config
from proxy_client import APIError, CHAT_MODEL, OLD_MODEL, ProxyClient

LOG = logging.getLogger('vpd06')


def metrics(reply):
    def shown(value):
        return value if value is not None else 'нет данных'

    lines = [f'Время ответа (клиент): {reply.seconds:.2f} с',
             f'Токены: вход {shown(reply.input_tokens)}; выход {shown(reply.output_tokens)}']
    if reply.budget is not None:
        lines += [f'Thinking budget (настройка): {reply.budget}; блоков thinking в ответе: {shown(reply.thinking_blocks)}',
                  f'Фактические reasoning-токены отдельно: {shown(reply.reasoning_tokens)}']
    if reply.cost is not None:
        lines.append(f'Стоимость по ответу ProxyAPI: {reply.cost} ₽')
    if reply.truncated:
        lines.append('Ответ остановлен по лимиту вывода.')
    return '\n'.join(lines)


def run(config, client, read=input, write=print):
    messages = history.load(config.history_path)
    mode = 'chat'
    LOG.info('Режим: chat; модель: %s; загружено сообщений: %s', CHAT_MODEL, len(messages))
    write('ProxyAPI · /mode chat · /mode thinking · /exit')
    while True:
        try:
            text = read('Вы: ').strip()
        except (EOFError, KeyboardInterrupt):
            write('\nВыход.')
            return 0
        if not text:
            continue
        command = text.lower().split()
        if command in (['/exit'], ['/quit'], ['exit'], ['выход']):
            write('Выход.')
            return 0
        if command[0] == '/mode':
            if len(command) == 2 and command[1] in ('chat', 'thinking'):
                if command[1] == 'thinking' and config.thinking_model == OLD_MODEL:
                    write('Sonnet 4.5 выведена из эксплуатации по документации ProxyAPI. '
                          'Смена модели не автоматическая: см. README.')
                    continue
                mode = command[1]
                write(f'Режим: {mode} · {CHAT_MODEL if mode == "chat" else config.thinking_model}')
            else:
                write(f'Сейчас: {mode}. Команды: /mode chat или /mode thinking.')
            continue
        try:
            reply = client.ask(history.context(messages, text), mode=mode)
        except (history.HistoryError, APIError) as error:
            write(str(error))
            continue
        new = [*messages, {'role': 'user', 'content': text}, {'role': 'assistant', 'content': reply.text}]
        write(f'Ассистент: {reply.text}\n{metrics(reply)}')
        try:
            history.save(config.history_path, new)
        except history.HistoryError:
            write('Ответ получен, но диалог не сохранён. История не изменена; не повторяйте запрос ради сохранения.')
            continue
        messages = new


def main():
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    try:
        config = load_config()
        with ProxyClient(config.key, config.thinking_model) as client:
            return run(config, client)
    except (ValueError, history.HistoryError) as error:
        LOG.error('%s', error)
        return 1
    except KeyboardInterrupt:
        print('\nВыход. Если запрос прерван, проверьте журнал ProxyAPI перед повтором.')
        return 0


if __name__ == '__main__':
    raise SystemExit(main())