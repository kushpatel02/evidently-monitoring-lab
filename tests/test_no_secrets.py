"""The original lab notebook committed an Evidently Cloud token. Make sure nothing like that comes back."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOKEN_PATTERNS = [
    re.compile(r"dG9rbg[A-Za-z0-9+/=]{20,}"),  # base64 "tokn..." - the format of Evidently Cloud keys
    re.compile(r"""token\s*=\s*["'][^"']{12,}["']"""),
]


def test_no_hardcoded_tokens():
    files = [p for p in ROOT.rglob("*") if p.suffix in {".py", ".ipynb", ".md", ".yml", ".yaml", ".toml", ".txt"}]
    files = [p for p in files if not any(part in {".venv", "workspace", "reports"} for part in p.parts)]
    leaks = [
        str(p.relative_to(ROOT)) for p in files for pat in TOKEN_PATTERNS if pat.search(p.read_text(errors="ignore"))
    ]
    assert leaks == [], f"possible hardcoded token in: {leaks}"
