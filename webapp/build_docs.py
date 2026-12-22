#!/usr/bin/env python3
"""Build the static 0p documentation pages and LLM text bundle.

The generator intentionally uses only the Python standard library. Run it from anywhere:

    python3 webapp/build_docs.py          # write generated files
    python3 webapp/build_docs.py --check  # verify generated files and invariants
"""
import argparse
import html
import json
import re
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CONTENT_DIR = ROOT / "docs_content"
STATIC_DIR = ROOT / "static"
DOCS_STATIC_DIR = STATIC_DIR / "docs"
BASE_URL = "https://0psearch.com"
ATLAS_URL = "https://atlas.0psearch.com/"
PAPER_URL = "https://doi.org/10.64898/2026.12.03.771265"
PAPER_TITLE = "A zero-parameter biophysical model outperforms learned protein structural alignments"
GITHUB_URL = "https://github.com/ronboger/zerop"
ZENODO_URL = "https://doi.org/10.5281/zenodo.25293491"
FONT_URL = (
    "https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700"
    "&family=JetBrains+Mono:wght@400;500;600"
    "&family=Source+Serif+4:opsz,wght@8..60,600;8..60,700&display=swap"
)

PAGES = [
    {
        "key": "guide",
        "source": "guide.md",
        "output": DOCS_STATIC_DIR / "index.html",
        "url": "/docs/",
        "nav": "guide",
        "title": "Search and alignment guide — 0p",
        "headline": "Protein structure search and alignment",
        "description": (
            "Learn how to search 5M+ protein structures, choose the right 0p database, "
            "read calibrated hit probabilities, and inspect 3D alignments."
        ),
        "breadcrumb": [("Guide", "/docs/")],
    },
    {
        "key": "validation",
        "source": "validation.md",
        "output": DOCS_STATIC_DIR / "validation" / "index.html",
        "url": "/docs/validation/",
        "nav": "validation",
        "title": "Validation benchmarks — 0p",
        "headline": "How 0p was evaluated",
        "description": (
            "Benchmarks for 0p search speed, distant fold sensitivity, and residue alignment "
            "accuracy on SCOPe40, CATH S40, HOMSTRAD, MALIDUP, and MALISAM."
        ),
        "breadcrumb": [("Guide", "/docs/"), ("Validation", "/docs/validation/")],
    },
]

FORBIDDEN_TERMS = (
    "cα protein structure search", "foldseek", "3di", "dali", "reseek",
    "gtalign", "tm-align", "mmseqs", "gpu",
)
INLINE_TOKEN_RE = re.compile(
    r"(`[^`]+`|\[[^\]]+\]\((?:https?://|/)[^)\s]+\)|\*\*[^*]+\*\*)"
)
LINK_TOKEN_RE = re.compile(r"^\[([^\]]+)\]\(((?:https?://|/)[^)\s]+)\)$")
ANCHOR_RE = re.compile(r"\s*\{#([A-Za-z0-9_-]+)\}\s*$")
HEADING_RE = re.compile(r"^(#{1,3})\s+(.+?)\s*$")


class BuildError(Exception):
    """Raised when source Markdown or generated output fails a documentation invariant."""


def render_inline(text):
    """Render the small inline Markdown subset used by the documentation."""
    pieces = []
    for part in INLINE_TOKEN_RE.split(text):
        if not part:
            continue
        if part.startswith("`") and part.endswith("`"):
            pieces.append("<code>%s</code>" % html.escape(part[1:-1], quote=False))
            continue
        link = LINK_TOKEN_RE.match(part)
        if link:
            label, url = link.groups()
            pieces.append(
                '<a href="%s">%s</a>' % (html.escape(url, quote=True), render_inline(label))
            )
            continue
        if part.startswith("**") and part.endswith("**"):
            pieces.append("<strong>%s</strong>" % render_inline(part[2:-2]))
            continue
        pieces.append(html.escape(part, quote=False))
    return "".join(pieces)


def plain_text_for_slug(text):
    return re.sub(r"[`*]", "", text)


def slugify(text):
    """Make a deterministic ASCII slug for a heading."""
    value = unicodedata.normalize("NFKC", plain_text_for_slug(text)).lower()
    value = value.replace("cα", "c-alpha").replace("α", "alpha").replace("β", "beta")
    value = unicodedata.normalize("NFKD", value).encode("ascii", "ignore").decode("ascii")
    value = re.sub(r"[^a-z0-9\s-]", "", value)
    value = re.sub(r"[\s_-]+", "-", value).strip("-")
    return value or "section"


def unique_anchor(base, used, source_line):
    if base in used:
        raise BuildError("duplicate heading anchor '%s' at %s" % (base, source_line))
    used.add(base)
    return base


def split_table_row(line):
    value = line.strip()
    if value.startswith("|"):
        value = value[1:]
    if value.endswith("|"):
        value = value[:-1]
    return [cell.strip() for cell in value.split("|")]


def is_table_separator(line):
    if "|" not in line:
        return False
    cells = split_table_row(line)
    return bool(cells) and all(re.fullmatch(r":?-{3,}:?", cell or "") for cell in cells)


def table_alignments(separator):
    aligns = []
    for cell in split_table_row(separator):
        left = cell.startswith(":")
        right = cell.endswith(":")
        if left and right:
            aligns.append("center")
        elif right:
            aligns.append("right")
        else:
            aligns.append("left")
    return aligns


def table_class(align):
    if align == "right":
        return ' class="num"'
    if align == "center":
        return ' class="center"'
    return ""


def render_table(header_line, separator_line, row_lines):
    headers = split_table_row(header_line)
    aligns = table_alignments(separator_line)
    if len(aligns) != len(headers):
        raise BuildError("table separator column count does not match header")
    rows = []
    for line in row_lines:
        row = split_table_row(line)
        if len(row) != len(headers):
            raise BuildError("table row has %d cells; expected %d: %s" % (len(row), len(headers), line))
        rows.append(row)

    out = ['<div class="table-scroll" role="region" aria-label="Scrollable data table" tabindex="0"><table>', "<thead><tr>"]
    for index, header in enumerate(headers):
        out.append(
            '<th scope="col"%s>%s</th>' % (table_class(aligns[index]), render_inline(header))
        )
    out.append("</tr></thead>")
    out.append("<tbody>")
    for row in rows:
        out.append("<tr>")
        for index, cell in enumerate(row):
            out.append("<td%s>%s</td>" % (table_class(aligns[index]), render_inline(cell)))
        out.append("</tr>")
    out.append("</tbody></table></div>")
    return "".join(out)


def is_special_block_start(lines, index):
    line = lines[index]
    if HEADING_RE.match(line) or line.startswith("- "):
        return True
    if line.lstrip().startswith("|") and index + 1 < len(lines) and is_table_separator(lines[index + 1]):
        return True
    return False


def render_heading(line, used_anchors):
    match = HEADING_RE.match(line)
    if not match:
        raise BuildError("internal parser error: not a heading: %s" % line)
    hashes, raw_title = match.groups()
    level = len(hashes)
    anchor_match = ANCHOR_RE.search(raw_title)
    if anchor_match:
        anchor = anchor_match.group(1)
        raw_title = raw_title[: anchor_match.start()].rstrip()
    else:
        anchor = slugify(raw_title)
    anchor = unique_anchor(anchor, used_anchors, line)
    return '<h%d id="%s">%s</h%d>' % (
        level,
        html.escape(anchor, quote=True),
        render_inline(raw_title),
        level,
    )


def render_list(lines, start):
    items = []
    index = start
    while index < len(lines) and lines[index].startswith("- "):
        item = lines[index][2:].strip()
        index += 1
        while (
            index < len(lines)
            and lines[index].startswith("  ")
            and lines[index].strip()
            and not lines[index].startswith("  - ")
        ):
            item += " " + lines[index].strip()
            index += 1
        items.append(item)
    rendered = "<ul>" + "".join("<li>%s</li>" % render_inline(item) for item in items) + "</ul>"
    return rendered, index


def render_markdown(markdown_text):
    """Render headings, paragraphs, bullet lists, and pipe tables to HTML."""
    lines = markdown_text.strip().splitlines()
    output = []
    used_anchors = set()
    index = 0

    while index < len(lines):
        line = lines[index]
        if not line.strip():
            index += 1
            continue

        if HEADING_RE.match(line):
            output.append(render_heading(line, used_anchors))
            index += 1
            continue

        if line.startswith("- "):
            rendered, index = render_list(lines, index)
            output.append(rendered)
            continue

        if (
            line.lstrip().startswith("|")
            and index + 1 < len(lines)
            and is_table_separator(lines[index + 1])
        ):
            header_line = line
            separator_line = lines[index + 1]
            index += 2
            row_lines = []
            while index < len(lines) and lines[index].strip() and lines[index].lstrip().startswith("|"):
                row_lines.append(lines[index])
                index += 1
            output.append(render_table(header_line, separator_line, row_lines))
            continue

        paragraph_lines = [line.strip()]
        index += 1
        while (
            index < len(lines)
            and lines[index].strip()
            and not is_special_block_start(lines, index)
        ):
            paragraph_lines.append(lines[index].strip())
            index += 1
        output.append("<p>%s</p>" % render_inline(" ".join(paragraph_lines)))

    return "\n".join(output)


def strip_anchor_annotations(text):
    """Remove explicit heading anchors for the plain-text LLM bundle."""
    return re.sub(r"[ \t]*\{#[A-Za-z0-9_-]+\}[ \t]*(?=\n|$)", "", text)


def page_json_ld(page):
    canonical = BASE_URL + page["url"]
    author = [
        {"@type": "Person", "name": "Ron S. Boger"},
        {"@type": "Person", "name": "Jennifer A. Doudna"},
    ]
    breadcrumb_items = [
        {
            "@type": "ListItem",
            "position": 1,
            "name": "0p",
            "item": BASE_URL + "/",
        }
    ]
    for position, (name, path) in enumerate(page["breadcrumb"], start=2):
        breadcrumb_items.append(
            {
                "@type": "ListItem",
                "position": position,
                "name": name,
                "item": BASE_URL + path,
            }
        )

    data = {
        "@context": "https://schema.org",
        "@graph": [
            {
                "@type": "TechArticle",
                "@id": canonical + "#article",
                "headline": page["headline"],
                "name": page["title"],
                "description": page["description"],
                "url": canonical,
                "inLanguage": "en",
                "isAccessibleForFree": True,
                "image": BASE_URL + "/og-image.png",
                "author": author,
                "publisher": {
                    "@type": "Organization",
                    "name": "0p",
                    "url": BASE_URL + "/",
                },
                "isPartOf": {
                    "@type": "WebSite",
                    "@id": BASE_URL + "/#website",
                    "name": "0p",
                    "url": BASE_URL + "/",
                },
                "about": {"@id": BASE_URL + "/#app"},
                "citation": {
                    "@type": "ScholarlyArticle",
                    "@id": BASE_URL + "/#paper",
                    "headline": PAPER_TITLE,
                    "url": PAPER_URL,
                    "datePublished": "2026-12-07",
                    "author": author,
                },
            },
            {
                "@type": "BreadcrumbList",
                "@id": canonical + "#breadcrumb",
                "itemListElement": breadcrumb_items,
            },
        ],
    }
    return json.dumps(data, ensure_ascii=False, indent=2).replace("</", "<\\/")


def nav_html(active_key, *, footer=False):
    entries = [
        ("/", "Search", "search"),
        ("/docs/", "Docs", "guide"),
        ("/docs/validation/", "Validation", "validation"),
    ]
    whats_new = ("/#whats-new", "What's new", "whats-new")
    links = [
        (ATLAS_URL, "Atlas", "atlas"),
        (PAPER_URL, "Paper", "paper"),
        (GITHUB_URL, "GitHub", "github"),
    ]
    # Same order as the homepage header and footer.
    entries.extend([whats_new] + links if footer else links + [whats_new])
    rendered = []
    for href, label, key in entries:
        current = ' aria-current="page"' if key == active_key else ""
        external = ' class="accent"' if key == "paper" and not footer else ""
        if href.startswith("https://"):
            external += ' target="_blank" rel="noopener"'
            label += ' <span class="ext" aria-hidden="true">↗</span>'
        rendered.append('<a href="%s"%s%s>%s</a>' % (html.escape(href, quote=True), current, external, label))
    return "\n      ".join(rendered)


def render_page(page, article_html):
    canonical = BASE_URL + page["url"]
    title = html.escape(page["title"], quote=False)
    title_attr = html.escape(page["title"], quote=True)
    description_attr = html.escape(page["description"], quote=True)
    json_ld = page_json_ld(page)
    nav = nav_html(page["nav"])
    footer_nav = nav_html(page["nav"], footer=True)
    image_alt = (
        "0p (zerop) protein structure search and 3D alignment across "
        "5M+ AlphaFold, ESM, BFVD, PDB, CATH, and SCOPe structures"
    )

    return """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<meta name="description" content="{description_attr}">
<meta name="robots" content="index, follow, max-image-preview:large, max-snippet:-1">
<link rel="canonical" href="{canonical}">
<meta property="og:site_name" content="0p (zerop)">
<meta property="og:title" content="{title_attr}">
<meta property="og:description" content="{description_attr}">
<meta property="og:type" content="article">
<meta property="og:url" content="{canonical}">
<meta property="og:locale" content="en_US">
<meta property="og:image" content="{base}/og-image.png">
<meta property="og:image:type" content="image/png">
<meta property="og:image:width" content="1200">
<meta property="og:image:height" content="630">
<meta property="og:image:alt" content="{image_alt}">
<meta name="twitter:card" content="summary_large_image">
<meta name="twitter:title" content="{title_attr}">
<meta name="twitter:description" content="{description_attr}">
<meta name="twitter:image" content="{base}/og-image.png">
<meta name="twitter:image:alt" content="{image_alt}">
<meta name="theme-color" content="#FAF8F4">
<link rel="icon" href="/favicon.ico" sizes="any">
<link rel="icon" href="/favicon.svg" type="image/svg+xml">
<link rel="apple-touch-icon" href="/apple-touch-icon.png">
<link rel="manifest" href="/site.webmanifest">
<link rel="describedby" href="/llms.txt" type="text/plain">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="{font_url}" rel="stylesheet">
<link rel="stylesheet" href="/docs/guide.css">
<script type="application/ld+json">
{json_ld}
</script>
</head>
<body>
<a class="skip-link" href="#main-content">Skip to content</a>
<header class="site-header">
  <div class="header-inner">
    <a class="brand" href="/" aria-label="0p home">
      <span class="mark">0p</span>
      <span class="brand-text">
        <span class="wordmark">0p</span>
        <span class="tagline">Protein structure search</span>
      </span>
    </a>
    <nav class="site-nav" aria-label="Documentation navigation">
      {nav}
    </nav>
  </div>
</header>
<main class="docs-main" id="main-content" tabindex="-1">
  <article class="docs-article">
{article_html}
  </article>
</main>
<footer class="site-footer">
  <div class="footer-inner">
    <span class="footer-brand"><strong>0p</strong> · Protein structure search</span>
    <nav class="footer-nav" aria-label="Footer navigation">
      {footer_nav}
    </nav>
  </div>
  <p class="footer-cite">Cite: Boger &amp; Doudna, <a href="{paper_url}"><i>bioRxiv</i> 2026</a> · Databases: <a href="{zenodo_url}">Zenodo</a></p>
</footer>
</body>
</html>
""".format(
        title=title,
        title_attr=title_attr,
        description_attr=description_attr,
        canonical=canonical,
        base=BASE_URL,
        image_alt=html.escape(image_alt, quote=True),
        font_url=FONT_URL,
        json_ld=json_ld,
        nav=nav,
        footer_nav=footer_nav,
        article_html=article_html,
        paper_url=PAPER_URL,
        zenodo_url=ZENODO_URL,
    )


GUIDE_CSS = """
/* 0p documentation: warm editorial pages matching the search interface. */
:root {
  --bg: #faf8f4;
  --bg2: #f3efe7;
  --card: #ffffff;
  --ink: #16181d;
  --ink2: #474c57;
  --muted: #636978;
  --line: #e6e1d7;
  --line2: #f0ece4;
  --orange: #d95f02;
  --orange-soft: #fcebdd;
  --orange-ink: #a84802;
  --orange-btn: #b84d00;
  --orange-btn-hover: #993f00;
  --teal: #1b9e77;
  --teal-soft: #e1f3ec;
  --teal-ink: #137a5b;
  --shadow: 0 1px 2px rgba(40, 30, 10, .04), 0 2px 8px rgba(40, 30, 10, .04);
  --shadow-lg: 0 14px 38px rgba(40, 30, 10, .09);
  --radius: 16px;
  --mono: "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, monospace;
  --serif: "Source Serif 4", Georgia, "Times New Roman", serif;
}

* { box-sizing: border-box; }
html {
  margin: 0;
  scroll-behavior: smooth;
}
body {
  margin: 0;
  background: var(--bg);
  color: var(--ink);
  font: 15px/1.65 Inter, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  -webkit-font-smoothing: antialiased;
  text-rendering: optimizeLegibility;
}

a {
  color: var(--orange-ink);
  text-decoration-thickness: .08em;
  text-underline-offset: .18em;
}
a:hover { color: var(--orange-btn-hover); }
code {
  font-family: var(--mono);
  font-size: .88em;
  background: var(--bg2);
  border: 1px solid var(--line2);
  border-radius: 5px;
  padding: .08em .32em;
  overflow-wrap: anywhere;
}

:focus-visible {
  outline: 2px solid var(--orange-ink);
  outline-offset: 2px;
}
.skip-link {
  position: absolute;
  z-index: 100;
  left: 16px;
  top: -64px;
  padding: 9px 14px;
  border-radius: 10px;
  background: var(--ink);
  color: #fff;
  font-weight: 600;
  text-decoration: none;
  transition: top .15s ease;
}
.skip-link:focus-visible {
  top: 12px;
  color: #fff;
}

/* Header */
.site-header {
  position: sticky;
  top: 0;
  z-index: 30;
  background: rgba(250, 248, 244, .9);
  border-bottom: 1px solid var(--line);
  backdrop-filter: saturate(1.35) blur(12px);
  -webkit-backdrop-filter: saturate(1.35) blur(12px);
}
.header-inner,
.site-footer {
  max-width: 1480px;
  margin: 0 auto;
  padding-inline: 24px;
}
.header-inner {
  padding-block: 10px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px 20px;
  flex-wrap: wrap;
}
.brand {
  display: flex;
  align-items: center;
  gap: 12px;
  min-width: 0;
  color: var(--ink);
  text-decoration: none;
}
.brand:hover { color: var(--ink); }
.mark {
  display: grid;
  place-items: center;
  width: 36px;
  height: 36px;
  flex: none;
  border-radius: 10px;
  background: var(--orange-btn);
  color: #fff;
  font-size: 16px;
  font-weight: 700;
  letter-spacing: -.04em;
  box-shadow: inset 0 -2px 0 rgba(0, 0, 0, .12);
}
.brand-text {
  display: flex;
  align-items: baseline;
  gap: 10px;
  min-width: 0;
}
.wordmark {
  font-family: var(--serif);
  font-size: 22px;
  font-weight: 700;
  line-height: 1;
  letter-spacing: -.02em;
}
.tagline {
  color: var(--ink2);
  font-size: 13.5px;
  white-space: nowrap;
}
.site-nav {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
}
.site-nav a {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  padding: 5px 12px;
  border: 1px solid var(--line);
  border-radius: 999px;
  background: var(--card);
  color: var(--ink2);
  font-size: 13px;
  font-weight: 500;
  line-height: 1.5;
  text-decoration: none;
  white-space: nowrap;
}
.site-nav a:hover {
  border-color: var(--ink2);
  color: var(--ink);
}
.site-nav a.accent {
  border-color: var(--orange-btn);
  background: var(--orange-btn);
  color: #fff;
}
.site-nav a.accent:hover {
  border-color: var(--orange-btn-hover);
  background: var(--orange-btn-hover);
}
.site-nav a[aria-current="page"] {
  border-color: #bfe4d5;
  background: var(--teal-soft);
  color: var(--teal-ink);
}
.ext { font-size: 11px; }

/* Article layout */
#main-content:focus { outline: none; }
#main-content,
h1,
h2,
h3 {
  scroll-margin-top: 76px;
}
.docs-main {
  max-width: 1120px;
  margin: 0 auto;
  padding: 34px 24px 52px;
}
.docs-article {
  max-width: 860px;
  margin: 0 auto;
  padding: clamp(28px, 5vw, 58px) clamp(20px, 5.5vw, 66px);
  background: var(--card);
  border: 1px solid var(--line);
  border-radius: 22px;
  box-shadow: var(--shadow-lg);
}
.docs-article h1,
.docs-article h2,
.docs-article h3 {
  color: var(--ink);
  font-family: var(--serif);
  font-weight: 700;
  letter-spacing: -.022em;
  text-wrap: balance;
}
.docs-article h1 {
  margin: 0 0 20px;
  font-size: clamp(2rem, 4.6vw, 2.9rem);
  line-height: 1.08;
}
.docs-article h2 {
  margin: 2.65rem 0 .85rem;
  padding-top: 1.25rem;
  border-top: 1px solid var(--line2);
  font-size: clamp(1.55rem, 3vw, 2.05rem);
  line-height: 1.16;
}
.docs-article h3 {
  margin: 2rem 0 .55rem;
  font-size: clamp(1.14rem, 2vw, 1.38rem);
  line-height: 1.25;
}
.docs-article p {
  margin: .82rem 0 1.15rem;
  color: var(--ink2);
}
.docs-article > h1 + p {
  color: var(--ink2);
  font-size: clamp(1.04rem, 1.8vw, 1.18rem);
  line-height: 1.62;
}
.docs-article strong {
  color: var(--ink);
  font-weight: 600;
}
.docs-article ul {
  margin: .85rem 0 1.35rem;
  padding-left: 1.35rem;
  color: var(--ink2);
}
.docs-article li {
  margin: .52rem 0;
  padding-left: .18rem;
}
.docs-article li::marker {
  color: var(--orange);
  font-weight: 700;
}

/* Tables stay inside the card; only the wrapper scrolls on narrow screens. */
.table-scroll {
  max-width: 100%;
  margin: 1.1rem 0 1.55rem;
  overflow-x: auto;
  border: 1px solid var(--line);
  border-radius: 14px;
  background: var(--card);
  box-shadow: var(--shadow);
  -webkit-overflow-scrolling: touch;
}
table {
  width: 100%;
  min-width: 720px;
  border-collapse: separate;
  border-spacing: 0;
  color: var(--ink2);
  font-size: 13.5px;
  line-height: 1.5;
}
th,
td {
  padding: 11px 13px;
  border-bottom: 1px solid var(--line2);
  vertical-align: top;
  text-align: left;
}
th {
  background: var(--bg);
  color: var(--muted);
  font-size: 11px;
  font-weight: 700;
  letter-spacing: .055em;
  text-transform: uppercase;
  white-space: nowrap;
}
th:first-child { border-top-left-radius: 13px; }
th:last-child { border-top-right-radius: 13px; }
tbody tr:last-child td { border-bottom: 0; }
tbody tr:hover { background: #fbf9f5; }
td strong { color: var(--ink); }
.num {
  text-align: right;
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
}
.center { text-align: center; }

/* Footer */
.site-footer {
  padding-bottom: 34px;
  color: var(--muted);
  font-size: 13px;
}
.footer-inner {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px 18px;
  flex-wrap: wrap;
  padding-top: 20px;
  border-top: 1px solid var(--line);
}
.footer-brand { color: var(--ink2); }
.footer-brand strong {
  color: var(--orange-ink);
  font-family: var(--serif);
  font-size: 17px;
}
.footer-nav {
  display: flex;
  align-items: center;
  gap: 4px 14px;
  flex-wrap: wrap;
}
.footer-nav a,
.footer-cite a { font-weight: 500; }
.footer-nav a[aria-current="page"] { font-weight: 700; }
.footer-cite {
  margin: 8px 0 0;
  font-size: 12.5px;
}

@media (max-width: 720px) {
  /* The wrapped header scrolls away, as on the homepage. */
  .site-header { position: static; }
  #main-content,
  h1,
  h2,
  h3 { scroll-margin-top: 16px; }
  .header-inner,
  .site-footer {
    padding-inline: 14px;
  }
  .docs-main {
    padding: 18px 10px 38px;
  }
  .docs-article {
    border-radius: 16px;
    padding: 26px 18px 34px;
  }
  .docs-article h1 {
    font-size: clamp(1.8rem, 8vw, 2.4rem);
  }
  table {
    min-width: 660px;
    font-size: 13px;
  }
}

@media (max-width: 420px) {
  .site-nav a { padding: 4px 9px; font-size: 12px; }
  .docs-main { padding-top: 12px; }
  .docs-article { padding-right: 15px; padding-left: 15px; }
}

@media (prefers-reduced-motion: reduce) {
  *,
  *::before,
  *::after {
    scroll-behavior: auto !important;
    transition: none !important;
  }
}
""".strip() + "\n"


def build_sources():
    """Read Markdown and return generated outputs as {relative path: text}."""
    outputs = {}
    for page in PAGES:
        source_path = CONTENT_DIR / page["source"]
        markdown_text = source_path.read_text(encoding="utf-8")
        article = render_markdown(markdown_text)
        outputs[page["output"]] = render_page(page, article)

    outputs[DOCS_STATIC_DIR / "guide.css"] = GUIDE_CSS

    guide_text = (CONTENT_DIR / "guide.md").read_text(encoding="utf-8").strip()
    validation_text = (CONTENT_DIR / "validation.md").read_text(encoding="utf-8").strip()
    llms_text = (
        strip_anchor_annotations(guide_text)
        + "\n\n---\n\n"
        + strip_anchor_annotations(validation_text)
        + "\n"
    )
    outputs[STATIC_DIR / "llms-full.txt"] = llms_text
    return outputs


def write_outputs(outputs):
    for path, text in outputs.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


def script_type(attributes):
    match = re.search(r'type\s*=\s*(["\'])(.*?)\1', attributes, flags=re.IGNORECASE)
    return (match.group(2).strip().lower() if match else "")


def validate_json_ld(path, text, errors):
    scripts = list(re.finditer(r"<script\b([^>]*)>(.*?)</script>", text, flags=re.IGNORECASE | re.DOTALL))
    for script in scripts:
        if script_type(script.group(1)) != "application/ld+json":
            errors.append("%s contains an executable or non-JSON-LD script tag" % path)
    json_scripts = [script.group(2).strip() for script in scripts if script_type(script.group(1)) == "application/ld+json"]
    if not json_scripts:
        errors.append("%s has no JSON-LD script" % path)
    for payload in json_scripts:
        try:
            json.loads(payload)
        except ValueError as exc:
            errors.append("%s has invalid JSON-LD: %s" % (path, exc))


def static_file_exists(href):
    clean = href.split("?", 1)[0].split("#", 1)[0]
    if not clean or clean.endswith("/") or ".." in Path(clean).parts:
        return False
    return (STATIC_DIR / clean.lstrip("/")).is_file()


def validate_local_href(href, html_path, ids_by_prefix, errors):
    # The homepage handles its dialog fragment and the server renders /llms.txt.
    allowed_exact = {"/", "/#whats-new", "/docs/", "/docs/validation/", "/docs/guide.css", "/llms.txt"}
    if href in allowed_exact:
        return

    if href.startswith("/docs/#"):
        anchor = href[len("/docs/#") :]
        if anchor not in ids_by_prefix["/docs/"]:
            errors.append("%s links to missing guide anchor %s" % (html_path, href))
        return
    if href.startswith("/docs/validation/#"):
        anchor = href[len("/docs/validation/#") :]
        if anchor not in ids_by_prefix["/docs/validation/"]:
            errors.append("%s links to missing validation anchor %s" % (html_path, href))
        return

    if static_file_exists(href):
        return
    errors.append("%s has unresolved local href %s" % (html_path, href))


def validate_outputs(outputs):
    errors = []
    expected_paths = set(outputs)
    for path in expected_paths:
        if not path.exists():
            errors.append("missing generated file %s" % path)
        elif path.read_text(encoding="utf-8") != outputs[path]:
            errors.append("generated file differs from source rebuild: %s" % path)

    ids_by_prefix = {}
    for page in PAGES:
        path = page["output"]
        text = outputs[path]
        h1_count = len(re.findall(r"<h1\b", text, flags=re.IGNORECASE))
        if h1_count != 1:
            errors.append("%s has %d <h1> elements; expected 1" % (path, h1_count))
        ids_by_prefix[page["url"]] = set(re.findall(r'id="([^"]+)"', text))
        validate_json_ld(path, text, errors)

    for path, text in outputs.items():
        lower = text.casefold()
        for term in FORBIDDEN_TERMS:
            if term in lower:
                errors.append("%s contains forbidden term '%s'" % (path, term))
        if path.suffix == ".html":
            for leaked in ("](", "**", "{#"):
                if leaked in text:
                    errors.append("%s contains unrendered Markdown fragment '%s'" % (path, leaked))
        if path.name == "llms-full.txt" and "{#" in text:
            errors.append("%s contains a heading anchor annotation" % path)

    for page in PAGES:
        path = page["output"]
        text = outputs[path]
        for href in re.findall(r'href="([^"]+)"', text):
            if href.startswith("/"):
                validate_local_href(href, path, ids_by_prefix, errors)

    return errors


def main(argv=None):
    parser = argparse.ArgumentParser(description="Build or verify the static 0p documentation pages.")
    parser.add_argument("--check", action="store_true", help="verify generated files without writing them")
    args = parser.parse_args(argv)

    try:
        outputs = build_sources()
        if args.check:
            errors = validate_outputs(outputs)
            if errors:
                for error in errors:
                    print("ERROR: " + error, file=sys.stderr)
                return 1
            print("docs check passed: %d generated files are current" % len(outputs))
            return 0
        write_outputs(outputs)
        print("built %d documentation files" % len(outputs))
        return 0
    except (OSError, BuildError) as exc:
        print("ERROR: %s" % exc, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
