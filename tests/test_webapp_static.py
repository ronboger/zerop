"""Public search assets are linked, readable, and valid JavaScript."""

import re
import shutil
import subprocess
import sys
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


def test_seo_metadata_and_assets():
    import json

    index = (STATIC / "index.html").read_text(encoding="utf-8")
    assert '<link rel="canonical" href="https://0psearch.com/">' in index
    assert '<meta name="robots" content="index, follow' in index
    assert 'property="og:url" content="https://0psearch.com/"' in index
    assert 'property="og:image" content="https://0psearch.com/og-image.png"' in index
    assert 'name="twitter:card" content="summary_large_image"' in index
    assert 'name="twitter:image" content="https://0psearch.com/og-image.png"' in index
    assert "<title>0p — Ultrafast Protein Structure Search &amp; Alignment</title>" in index
    assert "<h1>Ultrafast, sensitive protein structure search</h1>" in index
    assert 'href="/docs/"' in index
    assert '<h2 class="sr-only">Databases and data privacy</h2>' in index
    assert "<noscript>" in index

    m = re.search(r'<script type="application/ld\+json">\s*(\{.*?\})\s*</script>', index, re.S)
    assert m, "JSON-LD structured data block missing"
    ld = json.loads(m.group(1))
    graph = ld["@graph"]
    assert len(graph) == 5
    assert {item["@type"] for item in graph} == {
        "WebSite", "WebApplication", "SoftwareSourceCode", "Dataset", "ScholarlyArticle"
    }
    article = next(item for item in graph if item["@type"] == "ScholarlyArticle")
    assert article["datePublished"] == "2026-12-07"

    for name in (
        "favicon.ico",
        "favicon.svg",
        "apple-touch-icon.png",
        "icon-192.png",
        "icon-512.png",
        "og-image.png",
        "site.webmanifest",
    ):
        p = STATIC / name
        assert p.is_file() and p.stat().st_size > 0, name
    manifest = json.loads((STATIC / "site.webmanifest").read_text(encoding="utf-8"))
    assert manifest["start_url"] == "/" and len(manifest["icons"]) >= 2


@pytest.mark.parametrize("name", ("index.html", "docs/index.html", "docs/validation/index.html"))
def test_seo_page_taglines_and_llms_link(name):
    html = (STATIC / name).read_text(encoding="utf-8")
    assert "Cα protein structure search" not in html
    assert "Protein structure search" in html
    assert '<link rel="describedby" href="/llms.txt" type="text/plain">' in html


def test_docs_static_and_build_parity():
    builder = STATIC.parent / "build_docs.py"
    if builder.is_file():
        subprocess.run([sys.executable, str(builder), "--check"], check=True, cwd=STATIC.parent.parent)

    competitor = re.compile(r"\b(?:foldseek|dali|tm[- ]?align|us[- ]?align|lolalign|mican|fatcat|cealign)\b", re.I)
    for name in ("docs/index.html", "docs/validation/index.html", "docs/guide.css", "llms-full.txt"):
        path = STATIC / name
        assert path.is_file(), name
        content = path.read_text(encoding="utf-8")
        assert content.strip(), name
        assert not competitor.search(content), name
        assert "gpu" not in content.lower(), name


def test_public_search_javascript_syntax():
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required for JavaScript syntax checking")
    subprocess.run([node, "--check", str(STATIC / "app.js")], check=True)


def _score_mode_source() -> str:
    src = (STATIC / "app.js").read_text(encoding="utf-8")
    m = re.search(r"^const scoreModeFor = \(info\) => \{\n.*?^\};\n", src, re.M | re.S)
    assert m, "scoreModeFor() not found in app.js"
    return m.group(0)


@pytest.mark.parametrize("info, expected", [
    ({"has_tmalign": False, "has_rescore3d": True}, "3d"),    # default MIT build
    ({"has_tmalign": False, "has_rescore3d": False}, "1d"),   # no 3D rescoring at all
    ({"has_tmalign": True, "has_rescore3d": True}, "3d"),     # TM-align build
    ({"has_tmalign": False}, "1d"),                           # older server, no has_rescore3d
    ({"has_tmalign": True}, "3d"),                            # older server with TM-align
    (None, "3d"),                                             # capabilities not loaded yet
])
def test_score_mode_follows_has_rescore3d(info, expected):
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required to evaluate scoreModeFor()")
    import json
    script = _score_mode_source() + f"process.stdout.write(scoreModeFor({json.dumps(info)}));\n"
    out = subprocess.run([node, "-e", script], check=True, capture_output=True, text=True).stdout
    assert out == expected
