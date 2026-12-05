import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Config:
    key: str = field(repr=False)
    history_path: Path = ROOT / '.history.json'


def load_config():
    load_dotenv(ROOT / '.env', interpolate=False, encoding='utf-8-sig')
    key = os.getenv('PROXYAPI_API_KEY', '').strip()
    if not key or not key.isascii() or any(not 33 <= ord(c) <= 126 for c in key):
        raise ValueError('Введите PROXYAPI_API_KEY в локальном .env.')
    return Config(key)
