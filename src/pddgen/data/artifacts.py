"""Exclusive publication and content digests shared by model and data adapters."""
from pathlib import Path
import hashlib
import json

from ..evaluation.validation import digest


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for piece in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(piece)
    return h.hexdigest()


def source_hash(*paths):
    root = Path(__file__).resolve().parents[1]
    return digest({rel: file_hash(root / rel) for rel in paths})


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as stream:
        json.dump(obj, stream, sort_keys=True, separators=(',', ':'), allow_nan=False, ensure_ascii=False)
