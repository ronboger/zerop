"""Public search assets are linked, readable, and valid JavaScript."""

import re
import shutil
import subprocess
from pathlib import Path

import pytest


STATIC = Path(__file__).resolve().parents[1] / "webapp" / "static"


def test_public_search_assets():
    index = (STATIC / "index.html").read_text(encoding="utf-8")
    references = re.findall(r'''\b(?:href|src)=["']([^"']+)["']''', index)
    assert {"app.js", "style.css"}.issubset(references)
    for name in ("index.html", "app.js", "style.css"):
        content = (STATIC / name).read_text(encoding="utf-8")
        assert content.strip(), name
        assert "gpu" not in content.lower(), name


def test_public_search_javascript_syntax():
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required for JavaScript syntax checking")
    subprocess.run([node, "--check", str(STATIC / "app.js")], check=True)
