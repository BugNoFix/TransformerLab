"""Regole comuni per file locali, input e aggiornamenti atomici."""

import json
import math
import os
import re
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
WEB = ROOT / "web"
HOME = Path(os.environ.get("TL_DATA_DIR", ROOT / ".local")).expanduser().resolve()
MAX_ROWS = 10_000_000
MAX_LINE = 1_048_576


def check(test, message):
    if not test:
        raise ValueError(message)


def number(value, low, high, label, kind=int):
    try:
        result = kind(value)
    except (ValueError, TypeError, OverflowError):
        raise ValueError(f"{label} richiede un numero valido.") from None
    if kind is int and isinstance(value, float):
        check(value.is_integer(), f"{label} deve essere un intero.")
    check(math.isfinite(result) and low <= result <= high, f"{label} deve essere tra {low} e {high}.")
    return result


def choice(value, options, label):
    check(isinstance(value, str) and value in options, f"{label} non valido.")
    return value


def key(value):
    check(
        isinstance(value, str) and re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_-]{0,55}", value),
        "Identificatore non valido.",
    )
    return value


def uid(prefix):
    return prefix + uuid.uuid4().hex[:12]


def now():
    return round(time.time(), 3)


def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix("." + uuid.uuid4().hex + ".tmp")
    try:
        tmp.write_text(
            json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")),
            encoding="utf-8",
        )
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def list_meta(folder):
    if not folder.exists():
        return []
    items = []
    for f in folder.glob("*/meta.json"):
        try:
            items.append(read_json(f))
        except (OSError, ValueError):
            continue
    return sorted(items, key=lambda d: d.get("time", 0), reverse=True)
