"""Public webapp UI guards for unified virome hits and database info overlays."""
from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "webapp" / "static"


@pytest.mark.parametrize("sid", ["A0A1234567", "BFVD_X00001", "NV_EUK_000001", "NV_ARC_000001", "NV_PHG_000001"])
def test_server_id_safe_accepts_unified_virome_hybrid_ids(sid):
    from webapp.server import _ID_SAFE as SERVER_ID_SAFE

    assert SERVER_ID_SAFE.match(sid)


def test_server_id_safe_still_rejects_punctuation():
    from webapp.server import _ID_SAFE as SERVER_ID_SAFE

    assert not SERVER_ID_SAFE.match("archaea|bad")


def test_virome_unified_ui_static_assertions():
    js = (STATIC / "app.js").read_text(encoding="utf-8")
    node = shutil.which("node")
    if node is not None:
        subprocess.run([node, "--check", str(STATIC / "app.js")], check=True)

    for needle in (
        "const NOMBURG_VIRUS_ID_RE = /^NV_(EUK|ARC|PHG)_/",
        "const BFVD_INTERNAL_ID_RE = /^BFVD_X/",
        "function nomburgViromeInfo(h)",
        "function bfvdClusterHitId(h, acc = '')",
        "Nomburg virome",
        "Original ID:",
        "Closest cellular fold:",
        "Viral-only fold (no cellular AFDB match ≥ 0.50)",
        "encodeURIComponent(best)",
        "${esc(best)}",
        "if (id) links.push(`<a href=\"https://bfvd.foldseek.com/cluster/${encodeURIComponent(id)}",
    ):
        assert needle in js

    assert "https://bfvd.foldseek.com/cluster/${id}" not in js
    assert "https://bfvd.foldseek.com/cluster/${acc" not in js
    assert re.search(r"const id = bfvdClusterHitId\(h, acc\);\s+if \(id\) links\.push", js)
    assert re.search(r"const bfvdId = bfvdClusterHitId\(h, acc\);\s+const bv = bfvdId \?", js)
    assert "const cellularBridge = dbKind === 'bfvd' ? cellularBridgeHtml(h) : '';" in js


def test_virome_unified_ui_link_behavior_with_node():
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required for JavaScript UI behavior checks")
    js = (STATIC / "app.js").read_text(encoding="utf-8")
    esc_line = next(line for line in js.splitlines() if line.startswith("const esc ="))
    hitpdb = js[js.index("function hitPdb"):js.index("\nconst xl =")]
    helpers = js[js.index("const NOMBURG_VIRUS_ID_RE"):js.index("\n\nfunction visibleHits")]
    external = js[js.index("function externalLinks"):js.index("\n\nasync function selectHit")]
    script = "\n".join((esc_line, hitpdb, helpers, external)) + r'''

function assert(condition, message) {
  if (!condition) throw new Error(message);
}
const nomburgHit = { sid: 'NV_EUK_000001', source: 'jason', realm: 'Eukaryotic virus', original_id: 'original<>&"' };
const nomburgLinks = externalLinks(nomburgHit, 'bfvd', '');
assert(nomburgLinks === '', 'Nomburg hit must not link to BFVD or UniProt');
const tag = nomburgViromeTagHtml(nomburgHit);
assert(tag.includes('Nomburg virome · Eukaryotic virus'), 'Nomburg tag missing realm');
assert(tag.includes('original&lt;&gt;&amp;&quot;'), 'Nomburg original ID is not escaped');
assert(!tag.includes('original<>'), 'Nomburg original ID leaked raw angle brackets');

assert(externalLinks({ sid: 'BFVD_X00001', source: 'bfvd' }, 'bfvd', '') === '', 'internal BFVD_X ID must not link out');
const clean = externalLinks({ sid: 'A0A1234567', source: 'bfvd' }, 'bfvd', 'A0A1234567');
assert(clean.includes('https://bfvd.foldseek.com/cluster/A0A1234567'), 'clean BFVD hit lost its BFVD link');
assert(clean.includes('https://www.uniprot.org/uniprotkb/A0A1234567/entry'), 'clean BFVD hit lost its UniProt link');
const legacy = externalLinks({ sid: 'A0A1234567' }, 'bfvd', 'A0A1234567');
assert(legacy === clean, 'legacy BFVD30 link rendering changed');
const noAcc = externalLinks({ sid: 'A0A1234567', source: 'bfvd' }, 'bfvd', '');
assert(noAcc.includes('BFVD') && !noAcc.includes('UniProt'), 'UniProt link rendered without a parsed accession');

const high = cellularBridgeHtml({ best_afdb: 'P12345', best_afdb_tm: 0.5 });
assert(high.includes('Closest cellular fold:'), 'high-TM cellular bridge missing');
assert(high.includes('https://alphafold.ebi.ac.uk/entry/P12345'), 'AlphaFold URL missing or unencoded');
assert(high.includes('(TM 0.50)'), 'cellular bridge TM formatting wrong');
assert(cellularBridgeHtml({ best_afdb: 'P12345', best_afdb_tm: 0.499 }).includes('Viral-only fold (no cellular AFDB match ≥ 0.50)'), 'low-TM viral-only label missing');
assert(cellularBridgeHtml({ best_afdb: 'P12345' }) === '', 'legacy hit without best_afdb_tm changed');
const evil = cellularBridgeHtml({ best_afdb: 'P<>&"123', best_afdb_tm: 0.7 });
assert(!evil.includes('<>&'), 'best_afdb leaked raw HTML metacharacters');
assert(evil.includes('P%3C%3E%26%22123'), 'best_afdb URL segment is not percent-encoded');
'''
    subprocess.run([node, "-e", script], check=True)


def test_database_information_markup_and_styles():
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    docs = (STATIC / "docs" / "index.html").read_text(encoding="utf-8")
    css = (STATIC / "style.css").read_text(encoding="utf-8")
    assert "6 databases (5M+ structures)" not in html
    assert "7 databases (5.6M+ structures)" in html
    assert re.search(r'<button\b[^>]*id="db-which-btn"[^>]*popovertarget="db-popout"', html)
    assert re.search(r'<button\b[^>]*id="db-info-btn"[^>]*popovertarget="db-popout"', html)
    assert re.search(r'<div\b[^>]*id="db-popout"[^>]*popover="auto"', html)
    assert 'href="/docs/#databases"' in html
    assert "Virome-Clusters" in html
    assert "Virome-Clusters" in docs and "602,592" in docs
    dialog = re.search(r'<dialog\b[^>]*id="db-details-dialog"[^>]*>', html).group()
    assert 'closedby="any"' in dialog and 'aria-labelledby="db-details-title"' in dialog
    assert 'role="dialog"' not in dialog and 'aria-modal' not in dialog
    for selector in ("dialog:modal", "dialog::backdrop"):
        assert re.search(re.escape(selector) + r"\s*\{[^}]*overscroll-behavior:\s*contain", css)
    assert "@supports (position-area: block-end)" in css
    assert "@supports not (position-area: block-end)" in css
    assert "@supports not selector(:popover-open)" in css


def test_database_information_catalog_and_behavior():
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required for JavaScript UI behavior checks")
    js = (STATIC / "app.js").read_text(encoding="utf-8")
    subprocess.run([node, "--check", str(STATIC / "app.js")], check=True)
    assert "!('closedBy' in HTMLDialogElement.prototype)" in js
    assert "dialog.showModal()" in js
    assert "$('#db-select').onchange = () => setMode(state.mode)" in js
    catalog = js[js.index("const DB_DETAILS ="):js.index("\nfunction setMode(mode)")]
    script = r'''
const elements = Object.fromEntries(['#db-info-btn', '#db-which-btn', '#db-popout-content', '#db-details-content'].map(id => [id, {classList: {toggle() {}}, hidden: false}]));
const $ = id => elements[id];
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;', '<':'&lt;', '>':'&gt;', '"':'&quot;', "'":'&#39;'}[c]));
const fmtCount1 = n => (n / 1000).toFixed(1) + 'k';
const dbNoun = () => 'structures';
let active;
const activeDbInfo = () => active;
const state = {info: {databases: []}};
''' + catalog + r'''
function assert(v, m) { if (!v) throw Error(m); }
for (const id of ['scope40', 'cath_s40', 'pdb50', 'bfvd_v3_30', 'virome_unified', 'esm_clusters_1p6m', 'afdb_clusters_2m']) assert(DB_DETAILS[id], id);
active = {id:'virome_unified', label:'Virome', kind:'bfvd', n_domains:602592, description:'Live description'};
state.info.databases = [active, {id:'future', label:'Future <DB>', description:'New source', n_domains:12}];
renderDbHint();
let text = elements['#db-popout-content'].innerHTML;
for (const term of ['BFVD v3', 'Nomburg', '602,592', '1,292,479', 'Live description']) assert(text.includes(term), term);
assert(elements['#db-details-content'].innerHTML.includes('data-select-db="future"'), 'select control');
active = state.info.databases[1];
renderDbHint();
text = elements['#db-popout-content'].innerHTML;
assert(text.includes('Future &lt;DB&gt;') && text.includes('New source') && text.includes('12 structures'), 'future database fallback');
'''
    subprocess.run([node, "-e", script], check=True)


def test_viewer_styles_ca_only_structures_with_node():
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required for JavaScript UI behavior checks")
    js = (STATIC / "app.js").read_text(encoding="utf-8")
    helpers = js[js.index("function pale("):js.index("\nfunction draw(refit)")]
    styles = js[js.index("function styleModels("):js.index("\n// Query / Hit legend")]
    script = r'''
const state = { pair: { res: { path: [[0, 1], [2, 3]] } }, showQ: true, showT: true, hlAligned: true, style: 'cartoon' };
const css = () => '';
''' + helpers + '\n' + styles + r'''
function assert(condition, message) { if (!condition) throw Error(message); }
const ca = 'ATOM      1  CA  ALA A   1      12.000  13.000  14.000  1.00  0.00           C\n' +
           'ATOM      2  CA  GLY A   2      13.000  14.000  15.000  1.00  0.00           C\n';
const full = 'ATOM      1  N   ALA A   1      12.000  13.000  14.000  1.00  0.00           N\n' + ca +
             'ATOM      3  C   ALA A   1      14.000  15.000  16.000  1.00  0.00           C\n' +
             'ATOM      4  O   ALA A   1      15.000  16.000  17.000  1.00  0.00           O\n';
assert(isCaOnlyPdb(ca), 'CA-only PDB was not detected');
assert(!isCaOnlyPdb(full), 'full-atom PDB was detected as CA-only');
assert(!isCaOnlyPdb(''), 'empty PDB was detected as CA-only');
assert(!isCaOnlyPdb('HETATM    1  CA  CA  A   1\n'), 'HETATM is not an ATOM record');
function model() { return { calls: [], setStyle(selection, style) { this.calls.push({ selection, style: style.cartoon }); } }; }
function run(qpdb, tpdb, style, highlighted = true) {
  Object.assign(state.pair, { qpdb, tpdb });
  Object.assign(state, { style, hlAligned: highlighted });
  const q = model(), t = model();
  styleModels(q, t);
  return [q.calls, t.calls];
}
let [q, t] = run(full, ca, 'cartoon');
assert(q.length === 2 && q.every(c => c.style.arrows === true && !c.style.style), 'query must use classic cartoon');
assert(t.length === 2 && t.every(c => c.style.style === 'trace'), 'hit must use trace for base and highlight');
assert(t[0].style.thickness === 0.25 && t[1].style.thickness === 0.45, 'highlight trace thickness');
assert(JSON.stringify(t[1].selection.resi) === '[2,4]', 'hit aligned residues');
assert(t[0].style.color !== t[1].style.color, 'unaligned hit should be faded');
[q, t] = run(full, full, 'cartoon');
assert([...q, ...t].every(c => c.style.arrows === true && !c.style.style), 'full-atom models must use classic cartoon');
[q, t] = run(full, full, 'trace');
assert([...q, ...t].every(c => c.style.style === 'trace'), 'trace mode must apply to both models');
[q, t] = run(ca, full, 'cartoon', false);
assert(q.length === 1 && q[0].style.style === 'trace' && q[0].style.thickness === 0.4, 'unhighlighted CA-only query');
'''
    subprocess.run([node, "-e", script], check=True)
