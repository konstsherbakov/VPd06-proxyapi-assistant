import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv
from proxy_client import ALTERNATIVE, OLD_MODEL

ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Config:
    key: str = field(repr=False)
    thinking_model: str = OLD_MODEL
    history_path: Path = ROOT / '.history.json'


def load_config():
    load_dotenv(ROOT / '.env', interpolate=False, encoding='utf-8-sig')
    key = os.getenv('PROXYAPI_API_KEY', '').strip()
    if not key or not key.isascii() or any(not 33 <= ord(c) <= 126 for c in key):
        raise ValueError('Введите PROXYAPI_API_KEY в локальном .env.')
    model = os.getenv('VP06_THINKING_MODEL', '').strip() or OLD_MODEL
    if model not in (OLD_MODEL, ALTERNATIVE):
        raise ValueError('VP06_THINKING_MODEL: допустимы только Sonnet 4.5 или Sonnet 4.6.')
    return Config(key, model)