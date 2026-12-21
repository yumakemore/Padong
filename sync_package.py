#!/usr/bin/env python3
"""Synchronize the installable padong/ subpackage from root modules."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PKG = ROOT / "padong"
PKG.mkdir(exist_ok=True)

MAPPING = {
    "padong_interference.py": "interference.py",
    "padong_layer.py": "layer.py",
    "padong_models.py": "models.py",
    "padong_comparators.py": "comparators.py",
}

IMPORT_REWRITES = [
    (r"\bfrom padong_interference import\b", "from .interference import"),
    (r"\bfrom padong_layer import\b", "from .layer import"),
    (r"\bfrom padong_models import\b", "from .models import"),
    (r"\bfrom padong_comparators import\b", "from .comparators import"),
]

HEADER = "# AUTO-GENERATED from root module by sync_package.py — do not edit directly.\n"

for src_name, dst_name in MAPPING.items():
    src = ROOT / src_name
    if not src.exists():
        continue
    text = src.read_text()
    for pat, repl in IMPORT_REWRITES:
        text = re.sub(pat, repl, text)
    if not text.startswith(HEADER):
        text = HEADER + text
    (PKG / dst_name).write_text(text)

ds_store = PKG / ".DS_Store"
if ds_store.exists():
    ds_store.unlink()

print("Synchronized padong/ from root modules.")
