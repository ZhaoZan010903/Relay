"""Canonical panel serialization."""

import hashlib
import json

SPLITS = ("train", "dev", "test")


def compact(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def fingerprint(obj):
    return hashlib.sha256(compact(obj).encode()).hexdigest()


def write(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    staged = path.with_suffix(".part")
    staged.write_text(compact(data) + "\n")
    staged.replace(path)
