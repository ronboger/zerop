'use strict';
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const isActivationKey = e => e.key === 'Enter' || e.key === ' ';
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const css = v => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const fmtMs = ms => ms == null ? '-' : ms < 10 ? ms.toFixed(1) : Math.round(ms).toLocaleString();
// 2,026,453 -> "2.0M", 30,744 -> "31k", 1,234 -> "1.2k"
const fmtCount = n => n == null || !isFinite(n) ? '-' : n >= 1e6 ? `${(n / 1e6).toFixed(1)}M`
  : n >= 1e4 ? `${Math.round(n / 1e3)}k` : n >= 1e3 ? `${(n / 1e3).toFixed(1)}k` : String(n);
const sleep = ms => new Promise(r => setTimeout(r, ms));
// 11,202 -> "11.2k", 2,026,453 -> "2.0M" (one decimal, for the database size cue)
const fmtCount1 = n => n == null || !isFinite(n) ? '-' : n >= 1e6 ? `${(n / 1e6).toFixed(1)}M` : n >= 1e3 ? `${(n / 1e3).toFixed(1)}k` : String(n);
// Calibrated probabilities: honest at the ends, so 0.997 and 0.993 both read ">99%" (never "100%").
const fmtProb = p => p == null || !isFinite(p) ? '-' : p >= 0.99 ? '>99%' : p < 0.01 ? '<1%' : `${Math.round(p * 100)}%`;
const fmtRangePct = (lo, hi) => {
  if (lo == null || hi == null || !isFinite(lo) || !isFinite(hi)) return '';
  const f = v => {
    const pct = Math.max(0, Math.min(100, v * 100));
    return (pct >= 99 && pct < 100) || (pct > 0 && pct < 1) ? pct.toFixed(1) : String(Math.round(pct));
  };
  return `${f(lo)}–${f(hi)}%`;
};
// "AFDB-Clusters (2.0M)" -> "AFDB-Clusters"
const dbShort = d => String((d && d.label) || '').replace(/\s*\([^)]*\)\s*$/, '') || (d && d.id) || 'database';
// AlphaFold DB, ESM-Clusters, BFVD, PDB, and other very large collections hold whole structures; SCOPe and CATH hold domains.
const isBigDb = d => !!d && (d.kind === 'afdb' || d.kind === 'bfvd' || d.kind === 'esm' || d.kind === 'pdb' || (d.n_domains || 0) >= 1e6);
const dbNoun = d => isBigDb(d) ? 'structures' : 'domains';

// Supports same-origin hosting and configured split frontends (window.ZEROP_API_BASE).
// Query-string ?api= overrides are restricted to same-origin, localhost, or explicit window.ZEROP_ALLOWED_API_ORIGINS
// so untrusted links cannot redirect requests or access tokens to an arbitrary host.
const API_BASE = (() => {
  const allowed = new Set(
    (Array.isArray(window.ZEROP_ALLOWED_API_ORIGINS) ? window.ZEROP_ALLOWED_API_ORIGINS : [])
      .map(u => { try { return new URL(String(u)).origin; } catch (e) { return ''; } })
      .filter(Boolean)
  );
  if (window.ZEROP_API_BASE) {
    try { allowed.add(new URL(String(window.ZEROP_API_BASE), location.origin).origin); } catch (e) {}
  }
  const qp = new URLSearchParams(location.search).get('api');
  if (qp) {
    try {
      const u = new URL(qp, location.origin);
      const isLocal = u.hostname === 'localhost' || u.hostname === '127.0.0.1';
      if ((u.protocol === 'https:' || (isLocal && u.protocol === 'http:')) &&
          (u.origin === location.origin || isLocal || allowed.has(u.origin))) {
        return u.href.replace(/\/+$/, '');
      }
    } catch (e) {}
  }
  if (window.ZEROP_API_BASE) return String(window.ZEROP_API_BASE).replace(/\/+$/, '');
  return '';
})();

const API_ORIGIN = (() => {
  try { return API_BASE ? new URL(API_BASE, location.origin).origin : location.origin; }
  catch (e) { return location.origin; }
})();
const TOKEN_KEY = 'zerop_token:' + API_ORIGIN;

// Presets: real RCSB PDB / AlphaFold DB IDs. A click only fills the input (and lists its chains);
// the user picks the database and conformal FNR, then presses Search, so no search runs by surprise.
const EXAMPLES = {
  search: [
    { label: 'LbuCas13a', sub: 'CRISPR ribonuclease', value: '5XWY' },
    { label: 'Cas13an13', sub: 'ancestral CRISPR ribonuclease (AlphaFold)', value: 'A0A7C5SD50' },
    { label: 'EsCas13d', sub: 'CRISPR ribonuclease', value: '6E9E' },
    { label: 'dCas9', sub: 'RNA-guided DNA endonuclease', value: '4OO8' },
    { label: 'Myoglobin', sub: 'classic all-α globin fold', value: '1MBA' },
  ],
  align: [
    { label: 'LbuCas13a vs Cas13an13', sub: 'PDB vs AlphaFold', a: '5XWY', b: 'A0A7C5SD50' },
    { label: 'Cas13an13 vs EsCas13d', sub: 'AlphaFold vs PDB', a: 'A0A7C5SD50', b: '6E9E' },
    { label: 'Myoglobin vs hemoglobin α', sub: 'two globin folds', a: '1MBA', b: '4HHB:A' },
  ],
};

const state = {
  mode: 'search',
  alpha: '0.10',
  slots: {},
  result: null,
  hits: [],
  sel: null,
  viewer: null,
  style: 'cartoon',
  hlAligned: true,
  spin: false,
  info: null,
  busy: false,
  reqSeq: 0,
  sort: { key: 'rank', dir: 1 },
  pair: null,
  showQ: true,
  showT: true,
  lastSearch: null,   // { key, resp, rt } of the last /api/search, for instant FNR switching
  pmin: 0,            // client-side Min P(Fold) filter (0 = All)
  ctrl: null,         // AbortController of the running search / alignment (Search button becomes Cancel)
  prefetch: null,     // AbortController of the background top-hit structure prefetch
};

// Small bounded cache of hit coordinates, so re-selecting a hit (or switching FNR) is instant.
const STRUCT_CACHE = new Map();
function cacheStruct(key, text) {
  STRUCT_CACHE.delete(key); STRUCT_CACHE.set(key, text);
  while (STRUCT_CACHE.size > 64) STRUCT_CACHE.delete(STRUCT_CACHE.keys().next().value);
}

let token = '';
try { token = localStorage.getItem(TOKEN_KEY) || ''; } catch (e) { /* storage blocked */ }

class ApiError extends Error {
  constructor(message, status) { super(message); this.status = status; }
}

// Turn any failed response into one plain sentence: FastAPI string or 422 list `detail`,
// or a non-JSON proxy page (502/504 HTML), which would otherwise show as an empty line.
function errorText(status, data) {
  const d = data && typeof data === 'object' ? data.detail : null;
  if (Array.isArray(d)) {
    const msgs = d.map(x => x && (x.msg || x.message)).filter(Boolean);
    return msgs.length ? `The request was not valid: ${msgs.join('; ')}.` : `The request was not valid (HTTP ${status}).`;
  }
  if (typeof d === 'string' && d.trim()) return d.trim();
  if (d && typeof d === 'object' && d.message) return String(d.message);
  if (status === 429) return 'Too many requests. Please wait a moment and retry.';
  if (status === 503) return 'The server is busy. Please retry in a few seconds.';
  if (status === 413) return 'That file is too large (limit 20 MB).';
  if (status === 401) return 'This server needs an access key.';
  if (status === 502 || status === 504) return `The server is restarting or took too long (HTTP ${status}). Please retry.`;
  return `The server had an error (HTTP ${status}). Please retry.`;
}

// Fetch wrapper: never throws raw "Failed to fetch"; retries once on 503 / 429 (honouring a short Retry-After).
async function api(path, body, { retries = 1, onRetry = null, signal = null } = {}) {
  const opt = { method: body ? 'POST' : 'GET', headers: {} };
  if (signal) opt.signal = signal;
  const targetOrigin = new URL(API_BASE + path, location.origin).origin;
  if (token && targetOrigin === API_ORIGIN) opt.headers['X-Access-Token'] = token;
  if (body) opt.body = body;
  for (let attempt = 0; ; attempt++) {
    let r;
    try { r = await fetch(API_BASE + path, opt); }
    catch (e) {
      if (e && e.name === 'AbortError') { const a = new ApiError('Cancelled.', 0); a.aborted = true; throw a; }
      throw new ApiError('Cannot reach the server. Check your connection and retry.', 0);
    }
    const ct = r.headers.get('content-type') || '';
    let data = null;
    try { data = ct.includes('json') ? await r.json() : await r.text(); } catch (e) { data = null; }
    if (signal && signal.aborted) { const a = new ApiError('Cancelled.', 0); a.aborted = true; throw a; }
    if (r.ok) {
      if (data == null) throw new ApiError('The server response was interrupted. Please retry.', 0);
      return data;
    }
    if ((r.status === 503 || r.status === 429) && attempt < retries) {
      const ra = parseFloat(r.headers.get('retry-after'));
      const wait = isFinite(ra) && ra > 0 ? ra * 1000 : 1500;
      if (wait <= 8000) {
        if (onRetry) onRetry(wait, r.status);
        await sleep(wait);
        if (signal && signal.aborted) { const a = new ApiError('Cancelled.', 0); a.aborted = true; throw a; }
        continue;
      }
    }
    throw new ApiError(errorText(r.status, data), r.status);
  }
}

// Probabilities need 3D rescoring. Current servers report has_rescore3d (true on default MIT
// builds); older servers only report has_tmalign, so fall back to it when has_rescore3d is absent.
const scoreModeFor = (info) => {
  if (!info) return '3d';
  if (info.has_rescore3d !== undefined) return info.has_rescore3d === false ? '1d' : '3d';
  return info.has_tmalign === false ? '1d' : '3d';
};
const scoreMode = () => scoreModeFor(state.info);

function activeDb() {
  return ($('#db-select') && $('#db-select').value) || (state.info && state.info.default_db) || 'scope40';
}

function activeDbInfo() {
  if (!state.info || !state.info.databases) return null;
  const id = activeDb();
  return state.info.databases.find(d => d.id === id) || state.info.databases[0];
}

function hasDb(id) {
  return !!(state.info && (state.info.databases || []).some(d => d.id === id));
}

// Unified ID box. Mirrors normalize_structure_id() / classify_structure_id() in webapp/engine.py:
//   PDB:       5XWY, 5xwy, 6E9E:A, 6E9E_A, 6E9E-A, "6E9E A"
//   AlphaFold: A0A7C5SD50, P02185, AF-A0A7C5SD50-F1, AF-A0A7C5SD50-F1-model_v4
//   Links:     https://www.rcsb.org/structure/5XWY, https://alphafold.ebi.ac.uk/entry/P02185
const PDB_RE = /^([0-9][A-Za-z0-9]{3})(?:(?:\s*[:_.\-]\s*|\s+)([A-Za-z0-9]{1,4}))?$/;
const UNIPROT = '(?:[OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})';
const AF_RE = new RegExp(`^(?:AF-)?(${UNIPROT})(?:-F(\\d+))?(?:-model_v\\d+)?(?:\\.(?:cif|pdb|bcif))?$`, 'i');

function normalizeId(value) {
  let v = String(value || '').trim().slice(0, 200);
  if (!v.includes('/')) return v;
  v = v.split(/[?#]/)[0].trim();
  const segs = v.split('/').filter(Boolean);
  for (let i = segs.length - 1; i >= 0; i--) {
    let seg = segs[i];
    try { seg = decodeURIComponent(seg); } catch (e) { /* keep raw */ }
    seg = seg.trim().replace(/\.(?:cif|mmcif|pdb|ent|bcif)(?:\.gz)?$/i, '');
    if (PDB_RE.test(seg) || AF_RE.test(seg)) return seg;
  }
  return segs.length ? segs[segs.length - 1] : '';
}

function parseStructureId(value) {
  const v = normalizeId(value);
  let m = v.match(PDB_RE);
  if (m) return { kind: 'pdb', id: m[1].toUpperCase(), chain: m[2] || '', key: `pdb:${m[1].toUpperCase()}` };
  m = v.match(AF_RE);
  if (m) {
    const frag = m[2] && m[2] !== '1' ? `-F${m[2]}` : '';
    return { kind: 'afdb', id: m[1].toUpperCase(), chain: '', key: `afdb:${m[1].toUpperCase()}${frag}`, raw: frag ? `AF-${m[1].toUpperCase()}${frag}` : m[1].toUpperCase() };
  }
  return null;
}

function setDb(id) {
  if (!id || !hasDb(id) || activeDb() === id) return;
  $('#db-select').value = id;
  setMode(state.mode);
}

const ALPHA_NAME = { '0.10': 'FNR ≤ 0.10 (~90% recall)', '0.20': 'FNR ≤ 0.20 (~80% recall)' };

function setAlpha(a, fromUser = false) {
  const ok = (state.info && state.info.conformal && state.info.conformal.alphas) || [0.1, 0.2];
  const v = ok.find(x => Math.abs(x - parseFloat(a)) < 1e-6);
  if (v == null) return;
  state.alpha = v.toFixed(2);
  $$('#alpha-seg button').forEach(b => {
    const on = b.dataset.alpha === state.alpha;
    b.classList.toggle('on', on); b.setAttribute('aria-checked', on);
  });
  if (!fromUser || state.result?.request?.alpha === state.alpha || state.busy || state.mode !== 'search' || $('#results').hidden) return;
  // Results for this exact query and database are on screen: switch client-side when the last
  // response carries every alpha's hit list, else rerun (the server answers from its cache).
  const last = state.lastSearch;
  if (last && last.key === searchKey() && applyAlphaLocal(last, state.alpha)) return;
  if (last && last.key === searchKey() && !$('#run').disabled) run();
}

// Identity of the current search inputs (database, scoring mode, structure, chain).
function searchKey() {
  const s = state.slots['slot-a'];
  if (!s) return '';
  const src = s.src === 'file' && s.file ? `file:${s.file.name}:${s.file.size}:${s.file.lastModified}` : `id:${slotIdValue(s)}`;
  return [activeDb(), scoreMode(), src, $('.chain', s.el).value || ''].join('|');
}

// Rebuild the hit list for another alpha from a response that holds every alpha's selection.
function responseForAlpha(resp, a) {
  const cp = resp.conformal || {};
  const sel = cp.by_alpha && cp.by_alpha[a];
  if (!sel || !Array.isArray(sel.sids)) return null;
  const pool = new Map();
  for (const h of [...(resp.hits || []), ...(resp.extra_hits || [])]) pool.set(h.sid, h);
  if (!sel.sids.every(sid => pool.has(sid))) return null;
  const hits = sel.sids.map((sid, i) => {
    const h = pool.get(sid);
    const pass = h.conformal_pass_by_alpha && h.conformal_pass_by_alpha[a];
    return Object.assign({}, h, { rank: i + 1, conformal_pass: pass != null ? pass : h.conformal_pass });
  });
  const { sids, ...rest } = sel;
  return Object.assign({}, resp, { hits, stage1_topk: sel.n_stage1, conformal: Object.assign({}, cp, rest, { n_shown: hits.length }) });
}

function applyAlphaLocal(last, a) {
  const t0 = performance.now();
  const r = responseForAlpha(last.resp, a);
  if (!r) return false;
  r.request = { ...last.resp.request, alpha: a };
  const keep = state.sel ? state.sel.sid : null;
  showSearch(r, last.rt, keep);
  const ms = performance.now() - t0;
  const st = $('#status'); st.classList.remove('err');
  st.innerHTML = `Switched to conformal <b>${esc(ALPHA_NAME[a] || a)}</b> in <b>${fmtMs(ms)} ms</b> <span class="muted">(no new search)</span>.`;
  syncUrl();
  return true;
}

// ---------------------------------------------------------------- structure slots
function selectedChain(s) {
  const v = $('.chain', s.el).value;
  return s.chains.find(c => c.id === v) || s.chains[0] || null;
}

function chainTooLong(s) {
  const max = state.info && state.info.max_residues;
  const c = selectedChain(s);
  return !!(max && c && c.n > max);
}

// Slot note for the selected chain, including the friendly residue-limit pre-check.
function chainNote(s) {
  const c = selectedChain(s);
  if (!c) { s.note('No protein chain found', 'err'); return; }
  const max = state.info && state.info.max_residues;
  if (max && c.n > max) {
    s.note(`Chain ${c.id} has ${c.n.toLocaleString()} residues. The limit is ${max.toLocaleString()}. ` +
      (s.chains.length > 1 ? 'Pick another chain or upload a single domain.' : 'Upload a single domain instead.'), 'err');
    return;
  }
  const n = s.chains.length;
  s.note(`${s.prefix || ''}${n} protein chain${n > 1 ? 's' : ''} · chain ${c.id}: ${c.n.toLocaleString()} residues`, 'ok');
}

function makeSlot(id, title) {
  const el = $('#' + id);
  el.replaceChildren($('#slot-tpl').content.cloneNode(true));
  $('.slot-title', el).textContent = title;
  const s = { el, src: 'id', file: null, chains: [], chainsFor: null, loadedKey: null, key: id, seq: 0, prefix: '' };
  state.slots[id] = s;
  const note = (t, kind) => {
    const n = $('.slot-note', el);
    n.textContent = t || '';
    n.classList.toggle('err', kind === true || kind === 'err');
    n.classList.toggle('ok', kind === 'ok');
  };
  s.note = note;

  const idIn = $('.struct-id', el);
  s.idValue = () => idIn.value;
  const reset = () => { s.seq++; s.chains = []; s.chainsFor = null; s.loadedKey = null; $('.chain-row', el).hidden = true; };

  s.setSrc = src => {
    if (s.src === src) return;
    s.src = src;
    $$('.seg button', el).forEach(x => { const on = x.dataset.src === src; x.classList.toggle('on', on); x.setAttribute('aria-pressed', on); });
    $$('.src', el).forEach(x => x.hidden = !x.classList.contains('src-' + src));
    reset();
    note('');
    refreshRun();
  };
  // Switching tabs reloads whatever that tab already holds, so the Search button stays honest.
  $$('.seg button', el).forEach(b => b.onclick = () => {
    if (s.src === b.dataset.src) return;
    s.setSrc(b.dataset.src);
    if (b.dataset.src === 'id') {
      idIn.focus();
      const parsed = parseStructureId(idIn.value);
      if (parsed) fetchId(parsed);
    } else if (s.file) {
      const fd = new FormData(); fd.append('file', s.file);
      loadChains(s, fd, 'file', 'file:' + s.file.name);
    }
  });

  const drop = $('.drop', el), fileIn = $('input[type=file]', el);
  const setFile = async f => {
    if (!f) return;
    s.file = f;
    drop.classList.remove('has');
    $('.drop-text', el).innerHTML = `<b>${esc(f.name)}</b> · ${(f.size / 1024).toFixed(0)} KB<br><small class="muted">click to replace</small>`;
    const fd = new FormData(); fd.append('file', f);
    await loadChains(s, fd, 'file', 'file:' + f.name);
    // Only look "loaded" once the server actually found a protein chain.
    drop.classList.toggle('has', s.file === f && s.chainsFor === 'file' && s.chains.length > 0);
  };
  s.loadFile = async f => { s.setSrc('file'); await setFile(f); return slotReady(s); };
  fileIn.onchange = () => setFile(fileIn.files[0]);
  drop.ondragover = e => { e.preventDefault(); drop.classList.add('over'); };
  drop.ondragleave = () => drop.classList.remove('over');
  drop.ondrop = e => { e.preventDefault(); drop.classList.remove('over'); setFile(e.dataTransfer.files[0]); };

  let idTimer;
  const fetchId = parsed => {
    const fd = new FormData();
    fd.append('structure_id', parsed.kind === 'pdb' ? parsed.id : (parsed.raw || parsed.id));
    if (parsed.chain) fd.append('chain', parsed.chain);
    return loadChains(s, fd, 'id', parsed.key, parsed);
  };
  const pickChain = want => {
    const hit = s.chains.find(c => c.id === want) || s.chains.find(c => c.id.toLowerCase() === String(want).toLowerCase());
    if (hit) { $('.chain', el).value = hit.id; chainNote(s); }
    return !!hit;
  };
  idIn.oninput = () => {
    clearTimeout(idTimer);
    // A pasted RCSB / AlphaFold link collapses to its ID, so the box and share links stay clean.
    if (idIn.value.includes('/')) {
      const norm = normalizeId(idIn.value);
      if (norm && parseStructureId(norm)) idIn.value = norm;
    }
    const parsed = parseStructureId(idIn.value);
    if (parsed && parsed.key === s.loadedKey && s.chainsFor === 'id') {
      // Same structure, maybe a different :chain suffix -> just switch chain locally.
      if (parsed.chain) pickChain(parsed.chain);
      refreshRun();
      return;
    }
    reset(); refreshRun();
    const v = idIn.value.trim();
    if (!parsed) {
      note(v ? (v.length < 4 ? '' : 'Enter a 4-character PDB ID (5XWY, 6E9E:A), a UniProt / AlphaFold accession (A0A7C5SD50, P02185), or paste an RCSB / AlphaFold DB link') : '');
      return;
    }
    note(`${parsed.kind === 'pdb' ? 'PDB ID' : 'AlphaFold / UniProt'} ${parsed.id} detected`);
    idTimer = setTimeout(() => fetchId(parsed), 350);
  };
  idIn.addEventListener('keydown', e => {
    if (e.key !== 'Enter') return;
    e.preventDefault();
    if (!$('#run').disabled) { run(); return; }
    // Enter before the debounce fired: fetch now, then run.
    const parsed = parseStructureId(idIn.value);
    if (!parsed || state.busy) return;
    clearTimeout(idTimer);
    fetchId(parsed).then(() => { if (slotReady(s) && !$('#run').disabled) run(); });
  });

  // Programmatic loader used by presets, share links and the swap button. Resolves to true when ready.
  s.loadId = async value => {
    s.setSrc('id');
    clearTimeout(idTimer);
    const parsed = parseStructureId(value);
    idIn.value = parsed ? normalizeId(value) : value;
    if (!parsed) { note('Not a PDB or AlphaFold ID: ' + value, true); return false; }
    if (!(parsed.key === s.loadedKey && s.chainsFor === 'id')) await fetchId(parsed);
    else if (parsed.chain) pickChain(parsed.chain);
    return slotReady(s);
  };
  s.snapshot = () => ({ src: s.src, id: idIn.value, file: s.file, chain: $('.chain', el).value });
  s.restore = async snap => {
    if (snap.src === 'file' && snap.file) await s.loadFile(snap.file);
    else if (snap.id.trim()) await s.loadId(snap.id);
    else { s.setSrc('id'); clearTimeout(idTimer); idIn.value = ''; reset(); note(''); refreshRun(); return; }
    if (snap.chain) pickChain(snap.chain);
    refreshRun();
  };
  $('.chain', el).onchange = () => {
    chainNote(s);
    refreshRun();
    // Switching chain after a result is on screen reruns the same search or alignment.
    if (!$('#results').hidden && !state.busy && !$('#run').disabled) run();
  };
  return s;
}

async function loadChains(s, fd, src, key, parsed) {
  const my = ++s.seq;
  const where = src === 'file' ? '' : parsed && parsed.kind === 'pdb' ? 'RCSB PDB' : 'AlphaFold DB';
  s.note(src === 'file' ? 'Reading chains...' : `Fetching ${parsed ? parsed.id : ''} from ${where}...`);
  s.chains = []; s.chainsFor = null; s.loadedKey = null;
  refreshRun();
  try {
    const r = await api('/api/chains', fd, {
      onRetry: () => { if (my === s.seq) s.note('Server is busy, retrying...'); },
    });
    if (my !== s.seq) return;
    s.chains = r.chains || []; s.chainsFor = src; s.loadedKey = key;
    const sel = $('.chain', s.el);
    sel.innerHTML = s.chains.map(c => `<option value="${esc(c.id)}">${esc(c.id)} · ${c.n.toLocaleString()} residues</option>`).join('');
    // The server defaults to the longest protein chain (or the one named in the ID, e.g. 6E9E:A).
    const selected = r.selected_chain && s.chains.some(c => c.id === r.selected_chain) ? r.selected_chain : (s.chains[0] && s.chains[0].id);
    if (selected) sel.value = selected;
    $('.chain-row', s.el).hidden = s.chains.length <= 1;
    s.prefix = src === 'file' ? '' : `${r.label || (parsed ? parsed.id : '')} (${where}) · `;
    chainNote(s);
  } catch (e) { if (my === s.seq) s.note(e.message, true); }
  refreshRun();
}

function slotReady(s) {
  if (!s.chains.length || s.chainsFor !== s.src || chainTooLong(s)) return false;
  if (s.src === 'file') return !!s.file;
  const parsed = parseStructureId(s.idValue());
  return !!parsed && parsed.key === s.loadedKey;
}

function slotIdValue(s) {
  const parsed = parseStructureId(s.idValue());
  return parsed ? (parsed.kind === 'pdb' ? parsed.id : (parsed.raw || parsed.id)) : normalizeId(s.idValue());
}

function appendSlot(fd, s, suffix) {
  const k = n => suffix ? `${n}_${suffix}` : n;
  let embeddedChain = '';
  if (s.src === 'file') fd.append(k('file'), s.file);
  else {
    const parsed = parseStructureId(s.idValue());
    fd.append(k('structure_id'), slotIdValue(s));
    embeddedChain = parsed ? parsed.chain : '';
  }
  fd.append(k('chain'), $('.chain', s.el).value || embeddedChain || '');
}

function refreshRun() {
  const a = state.slots['slot-a'], b = state.slots['slot-b'];
  if (!a || !b) return;
  const ok = state.mode === 'search' ? slotReady(a) : slotReady(a) && slotReady(b);
  const btn = $('#run');
  const running = !!state.ctrl;
  btn.disabled = running ? false : !ok || state.busy;
  btn.classList.toggle('cancel', running);
  btn.setAttribute('aria-label', running ? 'Cancel the running request' : '');
  if (!running) btn.removeAttribute('aria-label');
  $('#run-label').textContent = running ? 'Cancel' : runLabel();
  btn.title = running ? 'Cancel this request' : state.busy ? 'Working...' : ok ? ''
    : state.mode === 'search' ? 'Enter an ID or drop a file to search.' : 'Load both structures to align.';
  $$('.chip').forEach(c => c.disabled = state.busy);
  const sw = $('#swap'); if (sw) sw.disabled = state.busy;
}

function runLabel() {
  const dbi = activeDbInfo();
  return state.mode === 'search' ? `Search ${dbi ? dbShort(dbi) : 'database'}` : 'Align';
}

// Additional descriptions complement the live catalog returned by /api/info and /api/databases.
const DB_DETAILS = {
  scope40: { source: 'SCOPe structural domains', bullets: ['SCOPe domains filtered at 40% sequence identity.', 'Structural classification describes evolutionary and fold relationships.'], links: [['SCOPe', 'https://scop.berkeley.edu/']] },
  cath_s40: { source: 'CATH structural domains', bullets: ['CATH S40 non-redundant domain set, filtered at 40% sequence identity.', 'CATH supplies structural and evolutionary classifications.'], links: [['CATH', 'https://www.cathdb.info/']] },
  pdb50: { source: 'RCSB Protein Data Bank', bullets: ['Experimental structures from the Protein Data Bank, clustered at 50% sequence identity.'], links: [['RCSB PDB', 'https://www.rcsb.org/']] },
  bfvd_v3_30: { source: 'BFVD v3 viral structures', bullets: ['Predicted viral structures from the Big Fantastic Virus Database.', 'BFVD30 is a non-redundant clustered viral structure set.'], links: [['BFVD', 'https://bfvd.foldseek.com/']] },
  virome_unified: { source: 'BFVD v3 and Nomburg et al. viral structures', bullets: [
    'Combines 1,163,400 BFVD v3 viral structures and 129,079 Nomburg et al. eukaryotic, archaeal and phage structures: 1,292,479 viral structures in total.',
    'Clustered using 0p bidirectional structural TM ≥ 0.50 and coverage ≥ 0.90 into 602,592 non-redundant representatives: 474,462 BFVD-only, 99,965 Nomburg-only and 28,165 merged BFVD+Nomburg clusters.',
    'Includes source and host-domain labels and closest cellular fold annotations from AlphaFold DB (best_afdb and TM); available confidence metadata includes pLDDT and pTM.'
  ], links: [['BFVD', 'https://bfvd.foldseek.com/'], ['AlphaFold DB', 'https://alphafold.ebi.ac.uk/'], ['0p source and documentation', 'https://github.com/ronboger/zerop']] },
  esm_clusters_1p6m: { source: 'ESM Metagenomic Atlas', bullets: ['Predicted metagenomic protein structures from the ESM Metagenomic Atlas, grouped into non-redundant clusters.'], links: [['ESM Atlas', 'https://esmatlas.com/']] },
  afdb_clusters_2m: { source: 'AlphaFold Protein Structure Database', bullets: ['Predicted protein structures from AlphaFold DB, grouped into non-redundant clusters.', 'Model confidence is described by pLDDT where available.'], links: [['AlphaFold DB', 'https://alphafold.ebi.ac.uk/']] },
};

function dbDetails(d) {
  return DB_DETAILS[d.id] || { source: d.label || d.id, bullets: [], links: [] };
}

// One-line size and typical-latency cue next to the database picker.
function dbLatency(d) {
  const n = d.n_domains || 0;
  if (d.kind === 'scope') return { text: '~30 ms', slow: false };
  if (d.kind === 'cath') return { text: '~40 ms', slow: false };
  if (d.kind === 'afdb' || d.kind === 'bfvd' || d.kind === 'esm' || n >= 1e6) return { text: '~5–15 s', slow: true };
  if (d.kind === 'pdb') return { text: '~2–8 s', slow: true };
  if (d.backend === 'remote' || n >= 2e5) return { text: '~1–3 s', slow: true };
  return { text: n >= 5e4 ? '~1–3 s' : '~50 ms', slow: n >= 5e4 };
}
function renderDbHint() {
  const el = $('#db-info-btn'), d = activeDbInfo();
  if (!el) return;
  if (!d) { el.hidden = true; return; }
  const lat = dbLatency(d);
  const count = d.n_domains != null ? `${fmtCount1(d.n_domains)} ${dbNoun(d)}` : 'Database information';
  el.textContent = `${count} · ${lat.text} ⓘ`;
  el.classList.toggle('slow', lat.slow);
  el.title = `About ${d.label || d.id}; typical search time ${lat.text.replace('~', 'about ')}`;
  el.hidden = false;
  renderDbInformation(d);
}

function renderDbInformation(d) {
  const details = dbDetails(d);
  const count = d.n_domains != null ? `${Number(d.n_domains).toLocaleString()} ${dbNoun(d)}` : 'Count unavailable';
  const description = d.description || details.source;
  const bullets = details.bullets.map(item => `<li>${esc(item)}</li>`).join('');
  const content = `<p class="db-meta">${esc(count)} · typical search ${esc(dbLatency(d).text)}</p><div class="db-copy"><p>${esc(description)}</p>${bullets ? `<ul>${bullets}</ul>` : ''}</div>`;
  $('#db-popout-content').innerHTML = `<h2 id="db-popout-title">${esc(d.label || d.id)}</h2>${content}`;
  const links = [...details.links, ['0p documentation', 'https://github.com/ronboger/zerop']];
  const comparison = (state.info.databases || []).map(item => {
    const size = item.n_domains != null ? `${Number(item.n_domains).toLocaleString()} ${dbNoun(item)}` : 'Count unavailable';
    return `<div class="db-comparison-item"><div><strong>${esc(item.label || item.id)}</strong><p>${esc(size)} · ${esc(dbDetails(item).source)}</p></div><button type="button" data-select-db="${esc(item.id)}"${item.id === d.id ? ' disabled' : ''}>${item.id === d.id ? 'Selected' : 'Select'}</button></div>`;
  }).join('');
  const metadata = [d.backend ? `Backend: ${d.backend}` : '', d.conformal ? 'Conformal calibration available' : 'Conformal calibration not listed'].filter(Boolean).join(' · ');
  $('#db-details-content').innerHTML = `<h3>${esc(d.label || d.id)}</h3>${content}<p class="small muted">${esc(metadata)}</p><p>${links.map(([label, url]) => `<a href="${esc(url)}" target="_blank" rel="noopener">${esc(label)} ↗</a>`).join(' · ')}</p><h3>Compare databases</h3><div class="db-comparison">${comparison}</div>`;
}

function setupDbInformation() {
  const popout = $('#db-popout'), button = $('#db-info-btn'), whichBtn = $('#db-which-btn'), dialog = $('#db-details-dialog');
  if (!popout || !button || !dialog) return;
  const triggers = [button, whichBtn].filter(Boolean);
  const nativePopover = Object.hasOwn(HTMLElement.prototype, 'popover');
  const closePopout = () => {
    if (nativePopover) { if (popout.matches(':popover-open')) popout.hidePopover(); }
    else { popout.classList.remove(':popover-open'); popout.hidden = true; triggers.forEach(t => t.setAttribute('aria-expanded', 'false')); }
  };
  if (!nativePopover) {
    popout.hidden = true;
    triggers.forEach(t => {
      t.setAttribute('aria-expanded', 'false');
      t.addEventListener('click', () => {
        const open = popout.hidden;
        popout.hidden = !open;
        popout.classList.toggle(':popover-open', open);
        triggers.forEach(btn => btn.setAttribute('aria-expanded', String(open)));
      });
    });
    document.addEventListener('click', e => { if (!popout.hidden && !popout.contains(e.target) && !triggers.some(t => t.contains(e.target))) closePopout(); });
    document.addEventListener('keydown', e => { if (e.key === 'Escape' && !popout.hidden) { closePopout(); button.focus(); } });
  }
  $('#db-popout-close').addEventListener('click', () => { closePopout(); button.focus(); });
  $('#db-more-details').addEventListener('click', () => { closePopout(); dialog.showModal(); });
  $('#db-details-content').addEventListener('click', e => {
    const select = e.target.closest('[data-select-db]');
    if (select) { setDb(select.dataset.selectDb); dialog.close(); button.focus(); }
  });
  if (!('closedBy' in HTMLDialogElement.prototype)) {
    const outside = e => { const r = dialog.getBoundingClientRect(); return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom; };
    let downOutside = false;
    dialog.addEventListener('pointerdown', e => { downOutside = outside(e); });
    dialog.addEventListener('pointerup', e => { if (downOutside && outside(e)) dialog.close(); downOutside = false; });
  }
}

function setMode(mode) {
  const changed = state.mode !== mode;
  state.mode = mode;
  $$('.tab').forEach(t => { const on = t.dataset.mode === mode; t.classList.toggle('active', on); t.setAttribute('aria-selected', on); });
  $('#slot-b').hidden = mode !== 'align';
  // Database and recall target only apply to search.
  $('#search-opts').hidden = mode !== 'search';
  $('#swap').hidden = mode !== 'align';
  $('.slot-title', $('#slot-a')).textContent = mode === 'search' ? 'Query structure' : 'Structure A';
  $('#share-pair').hidden = mode !== 'align';
  renderDbHint();
  if (changed) {
    state.reqSeq++;
    if (state.ctrl) {
      cancelRun();
      state.ctrl = null;
      state.busy = false;
    }
    if (state.prefetch) { state.prefetch.abort(); state.prefetch = null; }
    state.result = null;
    state.lastSearch = null;
    state.sel = null;
    state.pair = null;
    disableDetailDownloads();
    const results = $('#results');
    results.hidden = true;
    results.inert = false;
    results.classList.remove('stale');
    $('#status').textContent = '';
    $('#status').classList.remove('err');
  }
  renderExamples();
  refreshRun();
}

// ---------------------------------------------------------------- examples
function renderExamples() {
  const list = EXAMPLES[state.mode] || [];
  $('#examples').hidden = !list.length;
  const tagOf = v => { const p = parseStructureId(v); return p && p.kind === 'afdb' ? 'afdb' : 'pdb'; };
  $('#example-chips').innerHTML = list.map((ex, i) => {
    const id = ex.value || `${ex.a} / ${ex.b}`;
    const cls = ex.value ? tagOf(ex.value) : (tagOf(ex.a) === tagOf(ex.b) ? tagOf(ex.a) : 'mixed');
    const action = state.mode === 'align' ? 'Fill in both structures (then press Align)' : `Fill in this ${cls === 'afdb' ? 'AlphaFold DB' : 'RCSB PDB'} ID (then press Search)`;
    const tip = `${ex.label} · ${id}: ${action}`;
    return `<button type="button" class="chip" data-i="${i}" title="${esc(tip)}"><span class="tag ${cls}">${esc(id)}</span><span class="chip-label">${esc(ex.label)}</span><small class="chip-sub">${esc(ex.sub || '')}</small></button>`;
  }).join('');
  $$('#example-chips .chip').forEach(c => c.onclick = () => runExample(list[+c.dataset.i]));
  refreshRun();
}

// Fills the ID box(es) and lists chains (/api/chains only). It never starts a search or an
// alignment: the user first picks the database and conformal FNR, then presses the button.
// Holds state.busy for the whole fetch so a second click cannot race the first one.
async function runExample(ex) {
  if (state.busy) return;
  const seq = state.reqSeq;
  state.busy = true; refreshRun();
  const st = $('#status'); st.classList.remove('err');
  let ok = false, failed = '';
  try {
    if (state.mode === 'align') {
      st.innerHTML = `<span class="spinner"></span>Loading ${esc(ex.a)} and ${esc(ex.b)}...`;
      const [okA, okB] = await Promise.all([
        state.slots['slot-a'].loadId(ex.a),
        state.slots['slot-b'].loadId(ex.b),
      ]);
      ok = okA && okB;
      if (!ok) failed = !okA ? ex.a : ex.b;
    } else {
      const p = parseStructureId(ex.value);
      st.innerHTML = `<span class="spinner"></span>Loading ${esc(ex.value)} from ${p && p.kind === 'afdb' ? 'AlphaFold DB' : 'RCSB PDB'}...`;
      ok = await state.slots['slot-a'].loadId(ex.value);
      if (!ok) failed = ex.value;
    }
  } finally {
    state.busy = false; refreshRun();
  }
  if (seq !== state.reqSeq) return;
  if (!ok) {
    st.textContent = `Could not load ${failed}. See the message under the input and retry.`;
    st.classList.add('err');
    return;
  }
  st.innerHTML = state.mode === 'align'
    ? `Loaded <b>${esc(ex.a)}</b> and <b>${esc(ex.b)}</b>. Press <b>Align</b> to compare them.`
    : `Loaded <b>${esc(ex.value)}</b>. Choose a database and conformal FNR, then press <b>Search</b>.`;
  pulseRun();
}

function pulseRun() {
  const btn = $('#run');
  if (btn.disabled) return;
  btn.focus({ preventScroll: true });
  btn.classList.remove('pulse'); void btn.offsetWidth; btn.classList.add('pulse');
  setTimeout(() => btn.classList.remove('pulse'), 2400);
}

// ---------------------------------------------------------------- share links
function requestForm(mode) {
  const fd = new FormData();
  const a = state.slots['slot-a'];
  if (mode === 'align') {
    appendSlot(fd, a, 'a');
    appendSlot(fd, state.slots['slot-b'], 'b');
  } else {
    appendSlot(fd, a);
    fd.append('db', activeDb());
    fd.append('alpha', state.alpha);
  }
  fd.append('mode', scoreMode());
  return fd;
}

function requestDescriptor(mode, fd) {
  if (mode === 'align') {
    return { mode, a: fd.get('structure_id_a'), chainA: fd.get('chain_a'), b: fd.get('structure_id_b'), chainB: fd.get('chain_b') };
  }
  return { mode, db: fd.get('db'), id: fd.get('structure_id'), chain: fd.get('chain'), alpha: fd.get('alpha') };
}

function shareUrl() {
  const mode = state.mode;
  const request = (mode === 'align' ? state.pair?.request : state.result?.request)
    ?? requestDescriptor(mode, requestForm(mode));
  const p = new URLSearchParams();
  const keep = new URLSearchParams(location.search).get('api');
  if (keep) p.set('api', keep);
  if (request.mode === 'align') {
    if (!request.a || !request.b || !parseStructureId(request.a) || !parseStructureId(request.b)) return null;
    p.set('a', request.a);
    p.set('b', request.b);
    if (request.chainA) p.set('chain_a', request.chainA);
    if (request.chainB) p.set('chain_b', request.chainB);
  } else {
    if (!request.id || !parseStructureId(request.id)) return null;
    p.set('id', request.id);
    if (request.chain) p.set('chain', request.chain);
    p.set('db', request.db);
    p.set('alpha', request.alpha);
  }
  return location.origin + location.pathname + '?' + p.toString();
}

// Keep the address bar in sync with the last successful ID-based run (uploads clear it).
function syncUrl() {
  const apiOverride = new URLSearchParams(location.search).get('api');
  const url = shareUrl() ?? location.pathname + (apiOverride ? '?' + new URLSearchParams({ api: apiOverride }) : '');
  try { history.replaceState(null, '', url); } catch (e) { /* sandboxed */ }
}

async function applyUrlQuery() {
  const p = new URLSearchParams(location.search);
  const pick = (s, chain) => {
    if (!chain) return;
    const hit = s.chains.find(c => c.id === chain) || s.chains.find(c => c.id.toLowerCase() === chain.toLowerCase());
    if (hit) { $('.chain', s.el).value = hit.id; chainNote(s); }
  };
  const va = (p.get('a') || '').trim().slice(0, 200), vb = (p.get('b') || '').trim().slice(0, 200);
  if (va && vb && parseStructureId(va) && parseStructureId(vb)) {
    setMode('align');
    const seq = state.reqSeq;
    const A = state.slots['slot-a'], B = state.slots['slot-b'];
    const [okA, okB] = await Promise.all([A.loadId(va), B.loadId(vb)]);
    if (seq !== state.reqSeq) return;
    pick(A, p.get('chain_a')); pick(B, p.get('chain_b'));
    refreshRun();
    if (okA && okB && slotReady(A) && slotReady(B)) run();
    return;
  }
  if (p.get('alpha')) setAlpha(p.get('alpha'));
  const value = (p.get('id') || p.get('pdb') || p.get('af') || '').trim().slice(0, 200);
  if (!value || !parseStructureId(value)) return;
  if (p.get('db')) setDb(p.get('db'));
  const s = state.slots['slot-a'];
  const seq = state.reqSeq;
  await s.loadId(value);
  if (seq !== state.reqSeq) return;
  pick(s, p.get('chain'));
  refreshRun();
  if (slotReady(s)) run();
}

// ---------------------------------------------------------------- run
function cancelRun() {
  if (state.ctrl) state.ctrl.abort();
}

async function run() {
  if (state.busy) return;
  const seq = ++state.reqSeq;
  const mode = state.mode;
  if (state.prefetch) { state.prefetch.abort(); state.prefetch = null; }
  const ctrl = new AbortController();
  state.ctrl = ctrl;
  state.busy = true; refreshRun();
  const st = $('#status'); st.classList.remove('err');
  const results = $('#results');
  results.classList.add('stale');
  results.inert = true;
  const dbi = activeDbInfo();
  const lat = dbi ? dbLatency(dbi) : { text: '', slow: false };
  const big = mode === 'search' && dbi && (dbi.backend === 'remote' || lat.slow);
  const label = mode === 'search' ? `Searching ${dbi ? dbi.label : activeDb()}` : 'Aligning';
  const t0 = performance.now();
  let retryMsg = '';
  const tick = () => {
    if (seq !== state.reqSeq) return;
    const sec = ((performance.now() - t0) / 1000).toFixed(1);
    st.innerHTML = `<span class="spinner"></span>${esc(retryMsg || label + '...')} <span class="elapsed">${sec} s</span>` +
      (big ? `<span class="muted slow-note"> · ${esc(fmtCount1(dbi.n_domains))}-structure searches typically take ${esc(lat.text.replace(/^~/, ''))}.</span>` : '');
  };
  tick();
  const timer = setInterval(tick, 100);
  if (window.innerWidth <= 600) st.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  const onRetry = () => { retryMsg = 'Server is busy, retrying...'; tick(); };
  const signal = ctrl.signal;
  try {
    const fd = requestForm(mode);
    const request = requestDescriptor(mode, fd);
    const key = mode === 'search' ? searchKey() : null;
    const r = await api(mode === 'search' ? '/api/search' : '/api/align', fd, { onRetry, signal });
    if (seq !== state.reqSeq) return;
    if (signal.aborted) throw signal.reason;
    clearInterval(timer);
    r.request = request;
    if (mode === 'search') {
      const rt = performance.now() - t0;
      state.lastSearch = { key, resp: r, rt };
      showSearch(r, rt);
      const tm = r.timing_ms || {};
      const kern = tm.kernel != null ? tm.kernel : (r.seconds != null ? r.seconds * 1000 : rt);
      const rdb = (state.info?.databases || []).find(d => d.id === r.db) || dbi;
      const searched = r.searched ?? (rdb && rdb.n_domains) ?? 0;
      st.innerHTML = `Searched <b>${searched.toLocaleString()}</b> ${dbNoun(rdb)} in <b>${fmtMs(kern)} ms</b>.` +
        (r.cached ? ' <span class="muted">(cached result)</span>' : '') +
        (big ? ` <span class="muted">Round trip ${(rt / 1000).toFixed(1)} s.</span>` : '');
      // The FNR target can change mid-search: show that hit list, or put the control back to match the results.
      if (state.alpha !== request.alpha && !applyAlphaLocal(state.lastSearch, state.alpha)) setAlpha(request.alpha);
    } else {
      showPair(r);
      const ms = r.total_ms != null ? r.total_ms : r.seconds * 1000;
      st.innerHTML = `Aligned in <b>${fmtMs(ms)} ms</b>.`;
    }
    syncUrl();
    revealResults();
  } catch (e) {
    if (seq !== state.reqSeq) return;
    if (signal.aborted || e?.aborted) { st.innerHTML = 'Cancelled.' + (results.hidden ? '' : ' <span class="muted">The previous results are still shown.</span>'); }
    else { st.textContent = e.message; st.classList.add('err'); }
  } finally {
    clearInterval(timer);
    if (seq === state.reqSeq) {
      results.classList.remove('stale');
      results.inert = false;
      state.ctrl = null;
      state.busy = false; refreshRun();
    }
  }
  if (state.mode === 'search' && state.result && state.result.hits && !state.ctrl) prefetchTop(state.result);
}

// ---------------------------------------------------------------- hit structures (cache, in-flight, prefetch)
const INFLIGHT = new Map();
function fetchStruct(dbId, sid, signal = null) {
  const key = `${dbId}/${sid}`;
  if (STRUCT_CACHE.has(key)) return Promise.resolve(STRUCT_CACHE.get(key));
  if (INFLIGHT.has(key)) return INFLIGHT.get(key);
  const pr = api(`/api/structure/${encodeURIComponent(dbId)}/${encodeURIComponent(sid)}`, null, { signal })
    .then(t => { if (t) cacheStruct(key, t); return t; })
    .finally(() => { if (INFLIGHT.get(key) === pr) INFLIGHT.delete(key); });
  INFLIGHT.set(key, pr);
  return pr;
}

// After results render, quietly fetch the top 3 hit structures one at a time, so clicking down
// the list is instant. A new search aborts it.
async function prefetchTop(r) {
  if (state.prefetch) state.prefetch.abort();
  const ctrl = new AbortController();
  state.prefetch = ctrl;
  const dbId = r.db;
  const todo = (r.hits || []).slice(0, 3).filter(h => !STRUCT_CACHE.has(`${dbId}/${h.sid}`));
  await sleep(250);
  for (const h of todo) {
    if (ctrl.signal.aborted) return;
    try { await fetchStruct(dbId, h.sid, ctrl.signal); } catch (e) { if (ctrl.signal.aborted) return; }
  }
  if (state.prefetch === ctrl) state.prefetch = null;
}

function revealResults() {
  const el = $('#results');
  const top = el.getBoundingClientRect().top;
  if (top > window.innerHeight * 0.75) el.scrollIntoView({ behavior: 'smooth', block: 'start' });
}

// ---------------------------------------------------------------- search results
function pbar(v, cls) {
  if (v == null || !isFinite(v)) return '<span class="na">-</span>';
  const w = Math.max(0, Math.min(1, v)) * 100;
  return `<span class="pbar ${cls}"><span class="track"><span class="fill" style="width:${w.toFixed(1)}%"></span></span><span class="v">`;
}
const probCell = p => p == null ? '<span class="na">-</span>'
  : pbar(p, p >= 0.5 ? 'p-hi' : p >= 0.2 ? 'p-mid' : 'p-lo') + `${fmtProb(p)}</span></span>`;
const tmCell = tm => tm == null ? '<span class="na">-</span>' : pbar(tm, 'tm' + (tm >= 0.5 ? ' hi' : '')) + `${tm.toFixed(2)}</span></span>`;

const SHIELD = '<svg class="shield" width="14" height="14" viewBox="0 0 16 16" aria-hidden="true"><path d="M8 1.2l5.5 2v4.3c0 3.4-2.3 6-5.5 7.3C4.8 13.5 2.5 10.9 2.5 7.5V3.2z" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linejoin="round"/><path d="M5.5 8.1l1.7 1.7 3.3-3.4" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/></svg>';

// Conformal recall target and explanation of how the hit list was chosen.
function renderConformal(r) {
  const cp = r.conformal, wrap = $('#cp-wrap'), badge = $('#cp-badge'), note = $('#cp-note');
  note.hidden = true; note.className = 'cp-note'; badge.classList.remove('warn');
  if (!cp) {
    const total = r.n_hits_total;
    wrap.hidden = !total;
    if (total) badge.innerHTML = `${SHIELD}<span>Showing top <b>${r.hits.length}</b> of <b>${total.toLocaleString()}</b> hits returned by ${esc(r.db_label)}</span>`;
    return;
  }
  wrap.hidden = false;
  const a = Number(cp.alpha).toFixed(2), lvl = cp.level === 'Topology' ? 'topology' : 'fold';
  const pLab = cp.level === 'Topology' ? 'P(Topology)' : 'P(Fold)';
  const parts = [
    `<b>Conformal FNR ≤ ${a}</b> (nominal target of ~${Math.round((1 - Number(cp.alpha)) * 100)}% expected ${lvl} recall)`,
    cp.n_conformal != null ? `<b>${cp.n_conformal.toLocaleString()}</b>${r.searched != null ? ` of ${r.searched.toLocaleString()}` : ''} ${dbNoun(resultDbInfo(r))} pass the Stage-1 cutoff${cp.stage1_lambda != null ? ` λ = ${Number(cp.stage1_lambda).toFixed(3)}` : ''}` : null,
    cp.n_confident != null ? `<b>${cp.n_confident.toLocaleString()}</b> hit${cp.n_confident === 1 ? '' : 's'} with ${pLab} ≥ ${Number(cp.p_min).toFixed(2)}` : null,
    cp.p_min != null ? 'Venn–Abers probabilities with [lo–hi%] bounds' : null,
    '<a href="/docs/#results" target="_blank" rel="noopener" class="cp-learn">How confidence works ↗</a>',
  ].filter(Boolean);
  badge.innerHTML = SHIELD + parts.map(x => `<span>${x}</span>`).join('<span class="sep">·</span>');
  badge.title = `Nominal false-negative rate target ≤ ${a} for same-${lvl} relatives (held-out cFNR ${cp.heldout_cfnr}; ${cp.calibrated_on}${cp.transferred ? ' cutoff, transferred' : ''}). ${cp.reference}.`;
  let msg = '', warn = false;
  if (cp.selection === 'confident' && cp.n_confident > cp.n_shown) {
    msg = `Showing top ${cp.n_shown} of ${cp.n_confident.toLocaleString()} conformal hits with ${pLab} ≥ ${Number(cp.p_min).toFixed(2)}.`;
  } else if (cp.selection === 'confident_borderline') {
    const nb = cp.n_shown - (cp.n_high_confidence ?? cp.n_confident ?? 0);
    msg = `Few hits reach ${pLab} ≥ ${Number(cp.p_min).toFixed(2)}, so the next ${nb} conformal candidates (twilight zone) are also listed. Use Min ${pLab} to hide them.`;
  } else if (cp.selection === 'conformal_top') {
    msg = `No high-confidence hits (${pLab} ≥ ${Number(cp.p_min).toFixed(2)}); showing the top ${cp.n_shown} conformal candidates.`; warn = true;
  } else if (cp.selection === 'uncalibrated') {
    msg = `Calibrated probabilities need 3D rescoring; showing the top ${cp.n_shown} conformal candidates by 0p score.`; warn = true;
  } else if (cp.selection === 'nearest') {
    msg = `No candidate passed the recall filter. Showing the ${cp.n_shown} nearest structures as fallback hits.`; warn = true;
  }
  if (cp.transferred) msg += (msg ? ' ' : '') + `The Stage-1 cutoff was calibrated on ${cp.calibrated_on} and transferred to this database.`;
  if (msg) { note.textContent = msg; note.hidden = false; if (!warn) note.classList.add('info'); }
  if (warn) badge.classList.add('warn');
}

function resultDbInfo(r) {
  return ((state.info && state.info.databases) || []).find(d => d.id === r.db) || { kind: r.db_kind };
}

function searchDbKind(r) {
  return r.db_kind || resultDbInfo(r).kind || (activeDb() === r.db ? activeDbInfo()?.kind : undefined);
}

function clearDetail(title, desc) {
  state.pair = null; state.sel = null;
  $('#detail-title').textContent = title;
  $('#detail-desc').textContent = desc;
  $('#metrics').innerHTML = ''; $('#aln').innerHTML = ''; $('#aln-overview').innerHTML = '';
  $('#lg-q').textContent = 'Query'; $('#lg-t').textContent = 'Hit';
  if (state.viewer) { state.viewer.removeAllModels(); state.viewer.removeAllLabels(); state.viewer.render(); }
  $('#viewer-wrap').classList.remove('loading');
  viewerMsg('');
  disableDetailDownloads();
}

function showSearch(r, rt, keepSid = null) {
  r.hits = Array.isArray(r.hits) ? r.hits : [];
  // Remote backends may send calibrated probabilities without the flag; derive it the same way.
  r.hits.forEach(h => { if (h.high_confidence == null && typeof h.p_fold === 'number') h.high_confidence = h.p_fold >= 0.5; });
  state.result = r; state.hits = r.hits; state.query = r.query;
  $('#results').hidden = false; $('#results').classList.remove('single');
  const dbk = state.searchDbKind = searchDbKind(r);
  const cath = dbk === 'cath';
  const dbi = resultDbInfo(r);
  $('#hits-sub').textContent = `${r.db_label || dbShort(dbi)}` + (r.searched != null ? ` · ${r.searched >= 1e6 ? fmtCount(r.searched) : r.searched.toLocaleString()} ${dbNoun(dbi)}` : '') + (r.scoring_profile?.conf_weight ? ' · pLDDT-weighted' : '');
  renderConformal(r);
  const tm = r.timing_ms || {};
  const kern = tm.kernel != null ? tm.kernel : r.seconds != null ? r.seconds * 1000 : null;
  const lat = $('#latency');
  lat.hidden = false;
  lat.textContent = kern != null && isFinite(kern) ? `${fmtMs(kern)} ms` : `${(rt / 1000).toFixed(1)} s`;
  lat.title = `Search kernel ${fmtMs(kern)} ms (Stage 1 ${fmtMs(tm.stage1)} ms, Stage 2 ${fmtMs(tm.stage2)} ms). Server total ${fmtMs(tm.total)} ms, round trip ${fmtMs(rt)} ms.`;
  $('#th-prob').textContent = cath ? 'P(Topology)' : 'P(Fold)';
  $('#th-prob2').textContent = cath ? 'P(Homology)' : 'P(Superfam)';
  $('#tip-prob').dataset.tip = `Calibrated probability that the hit has the same ${cath ? 'CATH topology' : 'fold'} as your query.`;
  $('#tip-prob2').dataset.tip = `Calibrated probability that the hit is in the same ${cath ? 'CATH homologous superfamily' : 'superfamily'} (likely homologous).`;
  $('#tip-prob').setAttribute('aria-label', `What is ${$('#th-prob').textContent}?`);
  $('#tip-prob2').setAttribute('aria-label', `What is ${$('#th-prob2').textContent}?`);
  const hasProb = r.hits.some(h => h.p_fold != null);
  $('#hits-card table').classList.toggle('no-prob', !hasProb);
  $('#pmin-wrap').hidden = !hasProb;
  $('#pmin-label').textContent = cath ? 'Min P(Topology)' : 'Min P(Fold)';
  const afdb = dbk === 'afdb';
  const bfvd = dbk === 'bfvd';
  const esm = dbk === 'esm';
  $('#th-cls').textContent = afdb || bfvd || esm || dbk === 'pdb' ? 'Description' : 'Classification';
  $('#hits-card table').classList.toggle('kind-afdb', afdb || bfvd || esm);
  $('#filter').value = '';
  state.sel = null;
  state.sort = { key: 'rank', dir: 1 };
  renderHits();
  if (afdb) {
    const topAccs = [...new Set(r.hits.map(h => extractUniprotAcc(h.sid)).filter(Boolean))].slice(0, UNIPROT_BATCH_SIZE);
    if (topAccs.length) fetchUniprotBatch(topAccs).then(() => updateUniprotRows(r));
  }
  const keep = keepSid && r.hits.find(h => h.sid === keepSid);
  if (r.hits.length) selectHit(keep || r.hits[0]);
  else {
    const alt = r.request?.alpha === '0.20' ? ` or conformal ${ALPHA_NAME['0.10']}` : '';
    clearDetail('No hits', `No similar structures found in ${r.db_label || dbShort(dbi)}. Try another database${alt}.`);
  }
}

// Click-to-sort columns; missing values always sort last.
const SORTERS = {
  rank: h => h.rank, p_fold: h => h.p_fold, p_sfam: h => h.p_sfam, score: h => h.score,
  tm: h => (h.superposition ? h.superposition.tm_query : null), lddt: h => h.lddt,
  identity: h => h.identity, aligned: h => h.aligned,
};
function sortHits(rows) {
  const { key, dir } = state.sort, get = SORTERS[key] || SORTERS.rank;
  return rows.map((h, i) => [h, i]).sort(([a, i], [b, j]) => {
    const x = get(a), y = get(b);
    const xn = x == null || !isFinite(x), yn = y == null || !isFinite(y);
    if (xn || yn) return xn === yn ? i - j : xn ? 1 : -1;
    return x === y ? i - j : (x - y) * dir;
  }).map(([h]) => h);
}
function setSort(key) {
  if (!SORTERS[key]) return;
  state.sort = state.sort.key === key ? { key, dir: -state.sort.dir } : { key, dir: key === 'rank' ? 1 : -1 };
  renderHits();
}

// UniProt annotations are shared by the table and the selected hit for the lifetime of the page.
const UNIPROT_RE = new RegExp(`^${UNIPROT}$`, 'i');
const UNIPROT_BATCH_SIZE = 50;
const UNIPROT_FIELDS = 'accession,protein_name,organism_name,gene_names,cc_function,xref_pfam,xref_interpro';
const uniprotCache = new Map();
const uniprotInflight = new Map();

function extractUniprotAcc(sid) {
  const acc = String(sid ?? '').trim().replace(/^AF-/i, '').replace(/-F\d+.*$|-model_v\d+$/i, '');
  return UNIPROT_RE.test(acc) ? acc.toUpperCase() : '';
}

function normalizeUniprotEntry(entry, acc) {
  const desc = entry.proteinDescription;
  const domains = { Pfam: [], InterPro: [] };
  for (const { database, id, properties } of entry.uniProtKBCrossReferences || []) {
    if (database !== 'Pfam' && database !== 'InterPro') continue;
    const entries = domains[database];
    const pattern = database === 'Pfam' ? /^PF\d+$/ : /^IPR\d+$/;
    if (entries.length >= 6 || !pattern.test(id) || entries.some(d => d.id === id)) continue;
    entries.push({ id, name: properties?.find(p => p.key === 'EntryName')?.value || '' });
  }
  return {
    acc,
    reviewed: /\breviewed\b|Swiss-Prot/i.test(entry.entryType || ''),
    name: desc?.recommendedName?.fullName?.value || desc?.submissionNames?.[0]?.fullName?.value ||
      desc?.alternativeNames?.[0]?.fullName?.value || '',
    organism: entry.organism?.scientificName || '',
    gene: entry.genes?.[0]?.geneName?.value || '',
    func: (entry.comments || []).filter(c => c.commentType === 'FUNCTION')
      .flatMap(c => (c.texts || []).map(t => t.value)).filter(Boolean).join(' '),
    pfam: domains.Pfam,
    interpro: domains.InterPro,
  };
}

async function requestUniprot(batch) {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), 6000);
  try {
    const url = `https://rest.uniprot.org/uniprotkb/accessions?accessions=${batch.join(',')}&fields=${UNIPROT_FIELDS}`;
    const response = await fetch(url, { signal: ctrl.signal, credentials: 'omit' });
    if (!response.ok) return null;
    const { results } = await response.json();
    if (!Array.isArray(results)) return null;
    const entries = new Map();
    for (const entry of results) {
      const acc = extractUniprotAcc(entry?.primaryAccession);
      if (batch.includes(acc)) entries.set(acc, normalizeUniprotEntry(entry, acc));
    }
    return entries;
  } catch {
    return null;
  } finally {
    clearTimeout(timer);
  }
}

async function fetchUniprotBatch(accs) {
  const unique = [...new Set(accs.map(extractUniprotAcc).filter(Boolean))];
  const pending = unique.filter(acc => !uniprotCache.has(acc) && !uniprotInflight.has(acc));
  for (let i = 0; i < pending.length; i += UNIPROT_BATCH_SIZE) {
    const batch = pending.slice(i, i + UNIPROT_BATCH_SIZE);
    const request = requestUniprot(batch).then(entries => {
      for (const acc of batch) {
        uniprotCache.set(acc, entries?.get(acc) ?? null);
        uniprotInflight.delete(acc);
      }
    });
    for (const acc of batch) uniprotInflight.set(acc, request);
  }
  await Promise.all(new Set(unique.map(acc => uniprotInflight.get(acc)).filter(Boolean)));
  const entries = unique.map(acc => uniprotCache.get(acc)).filter(Boolean);
  return entries.length ? entries : null;
}

function uniprotRowHtml(meta) {
  if (!meta || (!meta.name && !meta.organism)) return '';
  const title = [meta.name, meta.organism].filter(Boolean).join(' · ');
  const name = meta.name ? `<span class="fam-line">${esc(meta.name)}</span>` : '';
  const organism = meta.organism ? `<small>${esc(meta.organism)}</small>` : '';
  return `<div class="uniprot-row" title="${esc(title)}">${name}${organism}</div>`;
}

function updateUniprotRows(result) {
  if (state.result !== result) return;
  for (const cell of $$('#hits [data-uniprot-acc]')) {
    if ($('.uniprot-row', cell)) continue;
    const html = uniprotRowHtml(uniprotCache.get(cell.dataset.uniprotAcc));
    if (html) cell.insertAdjacentHTML('afterbegin', html);
  }
}

function uniprotDetailHtml(meta) {
  if (!meta) return '';
  const name = meta.name ? `<span class="uniprot-name">${esc(meta.name)}</span>` : '';
  const reviewed = meta.reviewed ? '<span class="uniprot-reviewed">Swiss-Prot</span>' : '';
  const heading = name || reviewed ? `<span class="uniprot-heading">${name}${reviewed}</span>` : '';
  const organism = meta.organism ? `<i>${esc(meta.organism)}</i>` : '';
  const gene = meta.gene ? `gene: ${esc(meta.gene)}` : '';
  const source = [organism, gene].filter(Boolean).join(' · ');
  const domainLink = (kind, { id, name }) =>
    `<a class="xl" href="${esc(`https://www.ebi.ac.uk/interpro/entry/${kind}/${encodeURIComponent(id)}/`)}" target="_blank" rel="noopener" title="${esc(name ? `${name} (${id})` : id)}">${esc(name || id)}</a>`;
  const domains = [...meta.pfam.map(d => domainLink('pfam', d)),
    ...meta.interpro.slice(0, 6 - meta.pfam.length).map(d => domainLink('InterPro', d))].join('');
  const summary = meta.func.length > 220 ? `${meta.func.slice(0, 220).replace(/\s+\S*$/, '')}…` : meta.func;
  return heading + (source ? `<span class="uniprot-source">${source}</span>` : '') +
    (domains ? `<span class="uniprot-domains">${domains}</span>` : '') +
    (summary ? `<span class="uniprot-function" title="${esc(meta.func)}">${esc(summary)}</span>` : '');
}

function annotateSelectedHit(result, h, acc) {
  const card = document.createElement('span');
  card.className = 'uniprot-meta';
  $('#detail-desc').append(card);
  const show = meta => {
    const html = uniprotDetailHtml(meta);
    card.innerHTML = html;
    card.hidden = !html;
  };
  if (uniprotCache.has(acc)) {
    show(uniprotCache.get(acc));
    return;
  }
  card.innerHTML = '<span class="muted">Loading UniProt annotation…</span>';
  fetchUniprotBatch([acc]).then(entries => {
    updateUniprotRows(result);
    if (state.result === result && state.sel?.sid === h.sid && card.isConnected) show(entries?.[0]);
  });
}

// External-link helper for SCOPe / CATH / PDB hits.
function hitPdb(h) {
  if (h.pdb && /^[0-9][A-Za-z0-9]{3}$/.test(h.pdb)) return h.pdb.toUpperCase();
  const sid = String(h.sid || '');
  const m = sid.match(/^[deg]([0-9][a-z0-9]{3})[a-z0-9._]/i) || sid.match(/^([0-9][a-z0-9]{3})(?:$|[A-Za-z0-9_.:\-])/i);
  return m ? m[1].toUpperCase() : '';
}
const xl = (href, text, title) => `<a class="xl" href="${esc(href)}" target="_blank" rel="noopener" title="${esc(title)}">${esc(text)} ↗</a>`;
const rcsbLink = pdb => pdb ? xl(`https://www.rcsb.org/structure/${encodeURIComponent(pdb)}`, 'RCSB', `Open ${pdb} at RCSB PDB`) : '';

const NOMBURG_VIRUS_ID_RE = /^NV_(EUK|ARC|PHG)_/;
const BFVD_INTERNAL_ID_RE = /^BFVD_X/;
const NOMBURG_REALM_LABELS = { EUK: 'Eukaryotic virus', ARC: 'Archaeal virus', PHG: 'Phage' };

function nomburgViromeInfo(h) {
  const sid = String(h?.sid || '');
  const prefix = (sid.match(NOMBURG_VIRUS_ID_RE) || [])[1] || '';
  const source = String(h?.source || '').trim().toLowerCase();
  if (source !== 'jason' && !prefix) return null;
  const rawRealm = String(h?.realm || '').trim();
  const normalizedRealm = rawRealm.toLowerCase();
  let realm = prefix ? NOMBURG_REALM_LABELS[prefix] : '';
  if (!realm) {
    if (/eukary/.test(normalizedRealm)) realm = NOMBURG_REALM_LABELS.EUK;
    else if (/archae/.test(normalizedRealm)) realm = NOMBURG_REALM_LABELS.ARC;
    else if (/phage|bacteriophage/.test(normalizedRealm)) realm = NOMBURG_REALM_LABELS.PHG;
    else realm = rawRealm;
  }
  return { label: 'Nomburg virome', realm };
}

function bfvdClusterHitId(h, acc = '') {
  const sid = String(h?.sid || '').trim();
  if (!sid || BFVD_INTERNAL_ID_RE.test(sid) || nomburgViromeInfo(h)) return '';
  const source = String(h?.source || '').trim().toLowerCase();
  if (source && source !== 'bfvd') return '';
  return acc || sid;
}

function nomburgViromeTagHtml(h) {
  const info = nomburgViromeInfo(h);
  if (!info) return '';
  const label = info.realm ? `${info.label} · ${info.realm}` : info.label;
  const title = h.original_id ? `${label}; original ID ${h.original_id}` : label;
  return `<span class="muted virome-tag" title="${esc(title)}">${esc(label)}</span>`;
}

function cellularBridgeHtml(h) {
  if (!h || h.best_afdb_tm == null) return '';
  const tm = Number(h.best_afdb_tm);
  if (!isFinite(tm)) return '';
  const best = String(h.best_afdb || '').trim();
  if (best && tm >= 0.50) {
    return `<span class="muted">Closest cellular fold: <a href="https://alphafold.ebi.ac.uk/entry/${encodeURIComponent(best)}" target="_blank" rel="noopener">${esc(best)} ↗</a> (TM ${tm.toFixed(2)})</span>`;
  }
  return '<span class="muted">Viral-only fold (no cellular AFDB match ≥ 0.50)</span>';
}

function visibleHits() {
  const f = $('#filter').value.trim().toLowerCase();
  const pmin = state.pmin || 0;
  return sortHits(state.hits.filter(h => (!pmin || (h.p_fold != null && h.p_fold >= pmin)) &&
    (!f || [h.sid, h.sccs, h.fold, h.superfamily, h.family, h.protein, h.species, h.cl].join(' ').toLowerCase().includes(f))));
}

function setPmin(v) {
  state.pmin = parseFloat(v) || 0;
  $$('#pmin-seg button').forEach(b => {
    const on = (parseFloat(b.dataset.pmin) || 0) === state.pmin;
    b.classList.toggle('on', on); b.setAttribute('aria-checked', on);
  });
  if (state.mode === 'search' && state.result && state.hits) renderHits();
}

function renderHits() {
  const r = state.result || {};
  const rows = visibleHits();
  const total = state.hits.length, n = rows.length;
  const q = state.query || {};
  $('#hits-title').textContent = (n === total ? `${total} hit${total === 1 ? '' : 's'}` : `${n} of ${total} hits`) + ` for ${q.label} (${q.L} aa)`;
  const kind = searchDbKind(r);
  const plab = kind === 'cath' ? 'P(Topology)' : 'P(Fold)';
  $$('#pmin-seg button').forEach(b => {
    const t = parseFloat(b.dataset.pmin) || 0;
    const k = t ? state.hits.filter(h => h.p_fold != null && h.p_fold >= t).length : total;
    b.title = t ? `Show only hits with ${plab} ≥ ${Math.round(t * 100)}% (${k} of ${total})` : `Show all ${total} conformal hits`;
  });
  $$('#hits-card th[data-sort]').forEach(th => {
    const on = th.dataset.sort === state.sort.key;
    th.classList.toggle('sorted', on);
    th.classList.toggle('asc', on && state.sort.dir > 0);
    th.setAttribute('aria-sort', on ? (state.sort.dir > 0 ? 'ascending' : 'descending') : 'none');
  });
  const mixed = rows.some(h => h.high_confidence === true) && rows.some(h => h.high_confidence === false);
  $('#hits').innerHTML = rows.length ? rows.map(h => {
    const tm = h.superposition ? h.superposition.tm_query : null;
    const sub = h.family ? [h.superfamily, h.fold].filter(Boolean).join(' · ') : (h.cl || '');
    const acc = kind === 'afdb' || kind === 'bfvd' ? extractUniprotAcc(h.sid) : '';
    let clsHtml;
    if (kind === 'bfvd') {
      const bfvdId = bfvdClusterHitId(h, acc);
      const bv = bfvdId ? xl(`https://bfvd.foldseek.com/cluster/${encodeURIComponent(bfvdId)}`, 'BFVD', `Open ${bfvdId} in BFVD`) : '';
      const up = acc ? xl(`https://www.uniprot.org/uniprotkb/${encodeURIComponent(acc)}/entry`, 'UniProt', `Open ${acc} in UniProt`) : '';
      const viromeTag = nomburgViromeTagHtml(h);
      const title = h.protein && h.protein !== h.sid ? h.protein : '';
      const metaBits = [
        h.species || '',
        h.host_cat ? `host: ${h.host_cat}` : '',
        h.plddt != null ? `pLDDT ${Math.round(h.plddt)}` : '',
      ].filter(Boolean).join(' · ');
      const rowTitle = [title, metaBits].filter(Boolean).join(' · ');
      const info = title || metaBits
        ? `<div class="uniprot-row" title="${esc(rowTitle)}">${title ? `<span class="fam-line">${esc(title)}</span>` : ''}${metaBits ? `<small>${esc(metaBits)}</small>` : ''}</div>`
        : '';
      clsHtml = `${info}<span class="links">${viromeTag}${bv}${up}</span>`;
    } else if (kind === 'esm') {
      const encoded = encodeURIComponent(h.sid);
      const ea = xl(`https://esmatlas.com/explore/detail/${encoded}`, 'ESM Atlas', `Open ${h.sid} in ESM Metagenomic Atlas`);
      const afc = xl(`https://afesm.foldseek.com/cluster/${encoded}`, 'AFESM', `Open ${h.sid} in AFESM Clusters`);
      const title = h.protein && h.protein !== h.sid ? h.protein : '';
      const metaBits = [
        h.host || h.host_cat || '',
        h.species || '',
        h.plddt != null ? `pLDDT ${Math.round(h.plddt)}` : '',
      ].filter(Boolean).join(' · ');
      const rowTitle = [title, metaBits].filter(Boolean).join(' · ');
      const info = title || metaBits
        ? `<div class="uniprot-row" title="${esc(rowTitle)}">${title ? `<span class="fam-line">${esc(title)}</span>` : ''}${metaBits ? `<small>${esc(metaBits)}</small>` : ''}</div>`
        : '';
      clsHtml = `${info}<span class="links">${ea}${afc}</span>`;
    } else if (acc) {
      const encoded = encodeURIComponent(acc);
      const af = xl(`https://alphafold.ebi.ac.uk/entry/${encoded}`, 'AlphaFold', `Open ${acc} in AlphaFold DB`);
      const up = xl(`https://www.uniprot.org/uniprotkb/${encoded}/entry`, 'UniProt', `Open ${acc} in UniProt`);
      clsHtml = `${uniprotRowHtml(uniprotCache.get(acc))}<span class="links">${af}${up}</span>`;
    } else if (kind === 'afdb') {
      clsHtml = '<span class="na">-</span>';
    } else if (kind === 'pdb' || (!h.family && !h.superfamily && !h.sccs)) {
      const title = h.title || h.description || (h.protein && h.protein !== h.sid ? h.protein : '') || '';
      const pdb = hitPdb(h);
      clsHtml = `<span class="fam-line" title="${esc(title)}"><span class="fam">${esc(title || '-')}</span></span><small>${rcsbLink(pdb)}${esc(h.cl || '')}</small>`;
    } else {
      const rc = rcsbLink(hitPdb(h));
      clsHtml = h.family || h.superfamily
        ? `<span class="fam-line" title="${esc(h.family || h.superfamily)}"><span class="sccs">${esc(h.sccs)}</span><span class="fam">${esc(h.family || h.superfamily)}</span></span><small title="${esc(sub)}">${rc}${esc(sub)}</small>`
        : `<span class="fam-line"><span class="sccs">${esc(h.sccs || '-')}</span></span><small title="${esc(sub)}">${rc}${esc(sub)}</small>`;
    }
    const species = kind === 'bfvd' || kind === 'esm' ? '' : (h.species || '').replace(/\s*\[TaxId.*\]/, '');
    const prot = kind === 'pdb' || kind === 'bfvd' || kind === 'esm' ? '' : (h.protein && h.protein !== h.sid ? h.protein : '');
    const cls = [state.sel && state.sel.sid === h.sid ? 'sel' : '', h.high_confidence === false && mixed ? 'borderline-row' : ''].filter(Boolean).join(' ');
    return `<tr data-sid="${esc(h.sid)}" class="${cls}" tabindex="0"${state.sel && state.sel.sid === h.sid ? ' aria-current="true"' : ''}>
      <td class="num muted">${h.rank}${h.conformal_pass === false ? '<span class="cp-out" title="Below the conformal Stage-1 cutoff">†</span>' : ''}</td>
      <td class="dom"><span class="mono">${esc(h.sid)}</span>${prot ? `<small class="prot" title="${esc(prot)}">${esc(prot)}</small>` : ''}${species ? `<small title="${esc(species)}">${esc(species)}</small>` : ''}</td>
      <td class="cls col-cls"${acc ? ` data-uniprot-acc="${esc(acc)}"` : ''}>${clsHtml}</td>
      <td class="col-p1">${probCell(h.p_fold)}</td>
      <td class="col-p2">${probCell(h.p_sfam)}</td>
      <td class="num col-score">${h.score != null ? h.score.toFixed(1) : '-'}</td>
      <td>${tmCell(tm)}</td>
      <td class="num col-lddt">${h.lddt != null ? h.lddt.toFixed(2) : '-'}</td>
      <td class="num col-id">${Math.round(100 * h.identity)}</td>
      <td class="num col-aln" title="${h.aligned} aligned of ${h.L} target residues">${h.aligned}<span class="muted">/${h.L}</span></td></tr>`;
  }).join('') : `<tr><td colspan="10" class="empty">No hits match ${state.pmin ? `Min ${plab} ≥ ${Math.round(state.pmin * 100)}%` : ''}${state.pmin && $('#filter').value.trim() ? ' and ' : ''}${$('#filter').value.trim() ? 'the filter' : ''}.</td></tr>`;
  $$('#hits tr[data-sid]').forEach(tr => {
    const select = () => selectHit(state.hits.find(h => h.sid === tr.dataset.sid));
    tr.onclick = e => { if (!e.target.closest('a')) select(); };
    tr.onkeydown = e => {
      if (e.target !== tr || !isActivationKey(e)) return;
      e.preventDefault();
      if (!e.repeat) select();
    };
  });
}

function externalLinks(h, dbKind, acc) {
  const links = [];
  if (dbKind === 'scope') links.push(`<a href="https://scop.berkeley.edu/sid=${encodeURIComponent(h.sid)}" target="_blank" rel="noopener">SCOPe</a>`);
  if (dbKind === 'cath') links.push(`<a href="https://www.cathdb.info/version/latest/domain/${encodeURIComponent(h.sid)}" target="_blank" rel="noopener">CATH</a>`);
  if (dbKind === 'bfvd') {
    const id = bfvdClusterHitId(h, acc);
    if (id) links.push(`<a href="https://bfvd.foldseek.com/cluster/${encodeURIComponent(id)}" target="_blank" rel="noopener">BFVD ↗</a>`);
    if (acc) links.push(`<a href="https://www.uniprot.org/uniprotkb/${encodeURIComponent(acc)}/entry" target="_blank" rel="noopener">UniProt ↗</a>`);
  } else if (dbKind === 'esm') {
    const id = encodeURIComponent(h.sid);
    links.push(`<a href="https://esmatlas.com/explore/detail/${id}" target="_blank" rel="noopener">ESM Atlas ↗</a>`);
    links.push(`<a href="https://afesm.foldseek.com/cluster/${id}" target="_blank" rel="noopener">AFESM ↗</a>`);
  } else if (acc) {
    links.push(`<a href="https://alphafold.ebi.ac.uk/entry/${encodeURIComponent(acc)}" target="_blank" rel="noopener">AlphaFold DB ↗</a>`);
    links.push(`<a href="https://www.uniprot.org/uniprotkb/${encodeURIComponent(acc)}/entry" target="_blank" rel="noopener">UniProt ↗</a>`);
  }
  const pdb = dbKind !== 'afdb' && dbKind !== 'bfvd' && dbKind !== 'esm' ? hitPdb(h) : '';
  if (pdb) links.push(`<a href="https://www.rcsb.org/structure/${encodeURIComponent(pdb)}" target="_blank" rel="noopener">RCSB ${esc(pdb)} ↗</a>`);
  return links.join(' · ');
}

function disableDetailDownloads() {
  $('#dl-pdb').disabled = true;
  $('#dl-fasta').disabled = true;
  $('#png-view').disabled = true;
}

async function selectHit(h) {
  if (!h) return;
  state.sel = h;
  state.pair = null;
  disableDetailDownloads();
  const result = state.result;
  const isCurrent = () => state.result === result && state.sel === h;
  const dbId = result.db;
  const dbKind = searchDbKind(result);
  const acc = dbKind === 'afdb' || dbKind === 'bfvd' ? extractUniprotAcc(h.sid) : '';
  $$('#hits tr').forEach(tr => {
    const on = tr.dataset.sid === h.sid;
    tr.classList.toggle('sel', on);
    if (on) tr.setAttribute('aria-current', 'true'); else tr.removeAttribute('aria-current');
  });
  $('#detail-title').textContent = `${state.query.label} ↔ ${h.sid}`;
  const lineage = [h.cl, h.fold, h.superfamily, h.family].filter(Boolean).join(' › ');
  const nomburg = dbKind === 'bfvd' ? nomburgViromeInfo(h) : null;
  const viralMeta = dbKind === 'bfvd' ? [
    nomburg ? `Source: ${nomburg.label}${nomburg.realm ? ` (${nomburg.realm})` : ''}` : '',
    h.original_id && h.original_id !== h.sid ? `Original ID: ${h.original_id}` : '',
    h.host ? `Host: ${h.host}` : (h.host_cat ? `Host: ${h.host_cat}` : ''),
    h.plddt != null ? `pLDDT ${h.plddt.toFixed(1)}` : '',
    h.ptm != null ? `pTM ${h.ptm.toFixed(2)}` : '',
    h.cluster_size > 1 ? `cluster of ${h.cluster_size}` : '',
  ].filter(Boolean).join(' · ') : (dbKind === 'esm' ? [
    h.host ? `Biome: ${h.host}` : (h.host_cat ? `Biome: ${h.host_cat}` : ''),
    h.plddt != null ? `pLDDT ${h.plddt.toFixed(1)}` : '',
    h.cluster_size > 1 ? `cluster of ${h.cluster_size}` : '',
  ].filter(Boolean).join(' · ') : '');
  const ext = externalLinks(h, dbKind, acc);
  const cellularBridge = dbKind === 'bfvd' ? cellularBridgeHtml(h) : '';
  const sub = [lineage ? `<span class="muted">${esc(lineage)}</span>` : '', viralMeta ? `<span class="muted">${esc(viralMeta)}</span>` : '', cellularBridge, ext].filter(Boolean).join(' · ');
  $('#detail-desc').innerHTML = `<b>${esc(h.protein || h.sid)}</b>${h.species ? ' · ' + esc(h.species) : ''}${sub ? '<br>' + sub : ''}`;
  if (acc) annotateSelectedHit(result, h, acc);
  // Dim the viewer until the hit's coordinates arrive, so title and 3D model never disagree.
  const wrap = $('#viewer-wrap');
  wrap.classList.add('loading'); viewerMsg('');
  let tpdb = '', err = '';
  try { tpdb = await fetchStruct(dbId, h.sid); }
  catch (e) {
    if (!isCurrent()) return;
    // A prefetch of this structure was aborted by a newer search: fetch it again on its own.
    if (e && e.aborted) { try { tpdb = await fetchStruct(dbId, h.sid); } catch (e2) { err = e2.message; } }
    else err = e.message;
  }
  if (!isCurrent()) return;
  wrap.classList.remove('loading');
  renderMetrics(h, state.query.L, h.L, false, dbKind);
  state.pair = { kind: 'search', qLabel: state.query.label, tLabel: h.sid, qpdb: state.query.pdb, tpdb, res: h };
  $('#dl-pdb').disabled = !tpdb; $('#dl-fasta').disabled = !h.aln?.q;
  draw(true);
  if (err) viewerMsg(`Could not load the 3D structure of ${h.sid}: ${err}`);
}

function viewerMsg(text) {
  const m = $('#viewer-msg');
  m.textContent = text || '';
  m.hidden = !text;
}

// ---------------------------------------------------------------- pair result
function showPair(r) {
  state.result = r; state.sel = null;
  $('#results').hidden = false; $('#results').classList.add('single');
  $('#detail-title').textContent = `${r.query.label} ↔ ${r.target.label}`;
  $('#detail-desc').innerHTML = `<b>${esc(r.query.label)}</b>: ${r.query.L} residues · <b>${esc(r.target.label)}</b>: ${r.target.L} residues${r.scoring_profile?.conf_weight ? ' · pLDDT-weighted' : ''}`;
  renderMetrics(r, r.query.L, r.target.L, true, null);
  state.pair = { kind: 'pair', qLabel: r.query.label, tLabel: r.target.label, qpdb: r.query.pdb, tpdb: r.target.pdb, res: r, request: r.request };
  $('#viewer-wrap').classList.remove('loading'); viewerMsg('');
  $('#dl-pdb').disabled = !r.target.pdb; $('#dl-fasta').disabled = !r.aln?.q;
  draw(true);
}

function renderMetrics(h, qL, tL, pair, dbKind) {
  const s = h.superposition;
  const m = [];
  if (h.p_fold != null) {
    const flab = dbKind === 'cath' ? 'P(Topology)' : 'P(Fold)';
    const slab = dbKind === 'cath' ? 'P(Homology)' : 'P(Superfam)';
    const fRng = fmtRangePct(h.p_fold_lo, h.p_fold_hi);
    const sRng = fmtRangePct(h.p_sfam_lo, h.p_sfam_hi);
    m.push([
      flab,
      fmtProb(h.p_fold),
      `Calibrated probability of the same ${dbKind === 'cath' ? 'topology' : 'fold'}${fRng ? ` (Venn–Abers interval: ${fRng})` : ''}`,
      'prob',
      fRng ? `[${fRng}]` : '',
    ]);
    if (h.p_sfam != null) {
      m.push([
        slab,
        fmtProb(h.p_sfam),
        `Calibrated probability of the same ${dbKind === 'cath' ? 'homologous superfamily' : 'superfamily'}${sRng ? ` (Venn–Abers interval: ${sRng})` : ''}`,
        'prob',
        sRng ? `[${sRng}]` : '',
      ]);
    }
  }
  m.push(
    ['0p score', h.score != null ? h.score.toFixed(1) : '-', 'The 0p alignment score, rescored by 3D agreement. Higher is more similar.', 'key-m'],
    [pair ? 'TM (by A)' : 'TM (query)', s ? s.tm_query.toFixed(3) : '-', 'TM-score normalized by query length. 0p leaves the chain termini (residues 1 and L) unencoded, so an exact self-hit scores (L−2)/L.'],
    [pair ? 'TM (by B)' : 'TM (hit)', s ? s.tm_target.toFixed(3) : '-', 'TM-score normalized by target length'],
    ['lDDT', h.lddt != null ? h.lddt.toFixed(3) : '-', 'Local distance agreement of aligned residues, 0 to 1'],
    ['RMSD Å', s ? s.rmsd.toFixed(2) : '-', 'over all aligned pairs'],
    ['Core', s ? `${s.n_core}` : '-', 'aligned pairs within 5 Å after superposition'],
    ['Aligned', `${h.aligned}`, `of ${qL} / ${tL} residues`],
    ['Identity', `${Math.round(100 * h.identity)}%`],
  );
  $('#metrics').innerHTML = m.map(([k, v, t, c, sub]) => `<div class="metric ${c || ''}" title="${esc(t || '')}"><b>${esc(v)}</b>${sub ? `<small class="prob-iv">${esc(sub)}</small>` : ''}<span>${esc(k)}</span></div>`).join('');
}

// ---------------------------------------------------------------- 3D + alignment
function transformPdb(pdb, R, t) {
  return pdb.split('\n').map(l => {
    if (!l.startsWith('ATOM') && !l.startsWith('HETATM')) return l;
    const x = +l.slice(30, 38), y = +l.slice(38, 46), z = +l.slice(46, 54);
    const nx = R[0][0] * x + R[0][1] * y + R[0][2] * z + t[0];
    const ny = R[1][0] * x + R[1][1] * y + R[1][2] * z + t[1];
    const nz = R[2][0] * x + R[2][1] * y + R[2][2] * z + t[2];
    return l.slice(0, 30) + nx.toFixed(3).padStart(8) + ny.toFixed(3).padStart(8) + nz.toFixed(3).padStart(8) + l.slice(54);
  }).join('\n');
}

function pale(hex, f) {
  const n = parseInt(hex.replace('#', ''), 16), r = n >> 16, g = (n >> 8) & 255, b = n & 255;
  const m = 0xffffff;
  const mix = (a, c) => Math.round(a * (1 - f) + c * f);
  return '#' + [mix(r, m >> 16), mix(g, (m >> 8) & 255), mix(b, m & 255)].map(v => v.toString(16).padStart(2, '0')).join('');
}

function isCaOnlyPdb(pdb) {
  let hasAtom = false;
  for (const line of (pdb || '').split('\n')) {
    if (line.slice(0, 6).trim() !== 'ATOM') continue;
    hasAtom = true;
    if (['N', 'C', 'O'].includes(line.slice(12, 16).trim())) return false;
  }
  return hasAtom;
}

function draw(refit) {
  const p = state.pair; if (!p) return;
  const r = p.res, sup = r.superposition;
  const tpdb = sup && p.tpdb ? transformPdb(p.tpdb, sup.R, sup.t) : p.tpdb;
  p.tpdbFit = tpdb;
  const pairMode = p.kind === 'pair';
  $('#lg-q').textContent = `${pairMode ? 'A' : 'Query'} · ${p.qLabel}`;
  $('#lg-t').textContent = `${pairMode ? 'B' : 'Hit'} · ${p.tLabel}`;
  if (!window.$3Dmol) { $('#viewer').innerHTML = '<p class="empty">3D viewer did not load.</p>'; renderAln(); return; }
  if (!state.viewer) state.viewer = $3Dmol.createViewer($('#viewer'), { backgroundColor: 'white', antialias: true });
  const v = state.viewer;
  v.resize();
  const view = refit ? null : v.getView();
  v.removeAllModels(); v.removeAllLabels();
  v.addModel(p.qpdb || '', 'pdb'); v.addModel(tpdb || '', 'pdb');
  applyVisibility(false);
  const visibleModels = [];
  if (state.showQ && p.qpdb) visibleModels.push(0);
  if (state.showT && tpdb) visibleModels.push(1);
  if (view) v.setView(view); else if (visibleModels.length) v.zoomTo({ model: visibleModels });
  v.render();
  $('#png-view').disabled = !tpdb;
  v.spin(state.spin ? 'y' : false);
  renderAln();
}

// Ribbon styles. With both structures shown, the query (0.78) and hit (0.90) are translucent, so a
// self-hit or close homolog (RMSD ~0 Å) stays readable; a soloed structure is drawn opaque.
function styleModels(mq, mt) {
  const r = state.pair.res;
  const both = state.showQ && state.showT;
  const oq = both ? 0.78 : 1.0, ot = both ? 0.90 : 1.0;
  const qa = r.path.map(x => x[0] + 1), ta = r.path.map(x => x[1] + 1);
  const qc = css('--q') || '#1b9e77', tc = css('--t') || '#d95f02';
  const hl = state.hlAligned && qa.length > 0;
  const fade = c => hl ? pale(c, .75) : c;
  const qCaOnly = isCaOnlyPdb(state.pair.qpdb), tCaOnly = isCaOnlyPdb(state.pair.tpdb);
  function applyModelStyle(model, caOnly, color, opacity, alignedResi) {
    const trace = state.style === 'trace' || caOnly;
    const st = (c, aligned) => trace
      ? { cartoon: { style: 'trace', color: c, thickness: hl ? (aligned ? 0.45 : 0.25) : 0.4, opacity } }
      : { cartoon: { color: c, thickness: 0.5, arrows: true, opacity } };
    model.setStyle({}, st(fade(color), false));
    if (hl) model.setStyle({ resi: alignedResi }, st(color, true));
  }
  applyModelStyle(mq, qCaOnly, qc, oq, qa);
  applyModelStyle(mt, tCaOnly, tc, ot, ta);
}

// Query / Hit legend toggles: show or hide each 3D model in place (no refetch, no camera change).
function applyVisibility(render = true) {
  $$('.lg-btn').forEach(b => b.setAttribute('aria-pressed', String(b.dataset.which === 'q' ? state.showQ : state.showT)));
  const v = state.viewer;
  if (!v || !state.pair) return;
  const mq = v.getModel(0), mt = v.getModel(1);
  if (mq && mt) styleModels(mq, mt);
  if (mq) { if (state.showQ) mq.show(); else mq.hide(); }
  if (mt) { if (state.showT) mt.show(); else mt.hide(); }
  if (render) v.render();
}

// Round the alignment block width down to a multiple of 10 (min 10, max 120).
function alnWidth() {
  const el = $('#aln');
  if (!el || !el.clientWidth) return 60;
  const probe = document.createElement('span');
  probe.className = 'c'; probe.style.cssText = 'position:absolute;visibility:hidden;width:auto';
  probe.textContent = 'MMMMMMMMMM';
  el.appendChild(probe);
  const cw = probe.getBoundingClientRect().width / 10 || 7.5;
  probe.remove();
  const cs = getComputedStyle(el);
  const inner = el.clientWidth - parseFloat(cs.paddingLeft || 0) - parseFloat(cs.paddingRight || 0);
  const lab = window.innerWidth <= 600 ? 52 : 76;
  const n = Math.floor((inner - lab - cw * 6 - 4) / cw / 10) * 10;
  return Math.max(10, Math.min(120, n));
}

function renderAln() {
  const p = state.pair; if (!p) return;
  const r = p.res, a = r.aln, d = r.superposition ? r.superposition.dist : null;
  if (!a || !a.q) { $('#aln').innerHTML = '<p class="empty">No aligned region.</p>'; $('#aln-overview').innerHTML = ''; return; }
  const cols = [];
  let qi = a.q_start, ti = a.t_start, k = 0;
  for (let c = 0; c < a.q.length; c++) {
    const qg = a.q[c] === '-', tg = a.t[c] === '-';
    const col = { q: a.q[c], t: a.t[c], qi: qg ? null : qi, ti: tg ? null : ti, id: a.mid[c] === '|' };
    if (!qg && !tg) { col.k = k; col.dist = d ? d[k] : null; k++; }
    if (!qg) qi++;
    if (!tg) ti++;
    cols.push(col);
  }
  const cls = x => x == null ? '' : x < 2 ? 'd1' : x < 4 ? 'd2' : x < 8 ? 'd3' : 'd4';
  const W = alnWidth(), out = [];
  state.alnW = W;
  const short = s => s.length > 10 ? s.slice(0, 10) : s;
  for (let s = 0; s < cols.length; s += W) {
    const blk = cols.slice(s, s + W);
    const fq = blk.find(c => c.qi != null), ft = blk.find(c => c.ti != null);
    const row = (key, lab, first) => `<div><span class="lab ${key}" title="${esc(lab)}">${esc(short(lab))}</span><span class="pos">${String(first ? first[key + 'i'] + 1 : '').padStart(5)} </span>` +
      blk.map(c => `<span class="c ${c[key] === '-' ? 'gap' : c.id ? 'id' : ''}" data-k="${c.k ?? ''}" title="${c.k != null ? `${c.q}${c.qi + 1} ↔ ${c.t}${c.ti + 1}${c.dist != null ? ` · ${c.dist.toFixed(1)} Å` : ''}` : ''}">${esc(c[key])}</span>`).join('') + '</div>';
    const bar = `<div class="bar-row"><span class="lab"></span><span class="pos">${' '.repeat(6)}</span>` + blk.map(c => `<span class="c ${cls(c.dist)}"></span>`).join('') + '</div>';
    out.push(`<div class="blk" data-b="${s / W}">${row('q', p.qLabel, fq)}${bar}${row('t', p.tLabel, ft)}</div>`);
  }
  $('#aln').innerHTML = out.join('');
  $('#aln').scrollTop = 0;

  // Compact overview strip: one cell per alignment column, colored by post-superposition Cα distance.
  $('#aln-overview').innerHTML = cols.map(c => `<span class="${c.k == null ? 'gp' : cls(c.dist)}"></span>`).join('');
  $('#aln-overview').onclick = e => {
    const box = e.currentTarget.getBoundingClientRect();
    const col = Math.floor((e.clientX - box.left) / box.width * cols.length);
    const b = $(`#aln .blk[data-b="${Math.max(0, Math.floor(col / W))}"]`);
    if (!b) return;
    const aln = $('#aln');
    aln.scrollTop = b.offsetTop - aln.offsetTop;
    b.classList.remove('flash'); void b.offsetWidth; b.classList.add('flash');
  };

  $$('#aln .c[data-k]').forEach(el => {
    if (el.dataset.k === '') return;
    el.onmouseenter = () => {
      const k = +el.dataset.k, [i, j] = r.path[k];
      $$(`#aln .c[data-k="${k}"]`).forEach(x => x.classList.add('hov'));
      const v = state.viewer; if (!v) return;
      v.removeAllLabels();
      const m = v.getModel(0), n = v.getModel(1);
      const qa = m.selectedAtoms({ resi: i + 1, atom: 'CA' })[0], ta = n.selectedAtoms({ resi: j + 1, atom: 'CA' })[0];
      if (qa) v.addLabel(`${qa.resn}${i + 1}`, { position: qa, backgroundColor: css('--q'), fontColor: 'white', fontSize: 11, backgroundOpacity: .92, borderRadius: 4 });
      if (ta) v.addLabel(`${ta.resn}${j + 1}`, { position: ta, backgroundColor: css('--t'), fontColor: 'white', fontSize: 11, backgroundOpacity: .92, borderRadius: 4 });
      v.render();
    };
    el.onmouseleave = () => { $$('#aln .c.hov').forEach(x => x.classList.remove('hov')); if (state.viewer) { state.viewer.removeAllLabels(); state.viewer.render(); } };
  });
}

// ---------------------------------------------------------------- downloads
function download(name, text, type = 'text/plain') {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([text], { type })); a.download = name; a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}
const safe = s => String(s).replace(/[^A-Za-z0-9._-]+/g, '_');

function hitExportRows() {
  const isCath = state.searchDbKind === 'cath';
  const head = isCath
    ? ['rank', 'sid', 'cath_code', 'class', 'architecture', 'topology', 'homology', 'protein', 'species', 'length', 'score', 'p_topology', 'p_homology', 'p_s35', 'tm_query', 'tm_hit', 'lddt', 'approx_tm', 'rmsd', 'identity', 'aligned', 'stage1_cos', 'conformal_pass']
    : ['rank', 'sid', 'sccs', 'class', 'fold', 'superfamily', 'family', 'protein', 'species', 'length', 'score', 'p_fold', 'p_sfam', 'tm_query', 'tm_hit', 'lddt', 'approx_tm', 'rmsd', 'identity', 'aligned', 'stage1_cos', 'conformal_pass'];
  const rows = state.hits.map(h => {
    const commonTail = [
      h.superposition ? h.superposition.tm_query.toFixed(4) : '',
      h.superposition ? h.superposition.tm_target.toFixed(4) : '',
      h.lddt, h.approx_tm,
      h.superposition ? h.superposition.rmsd.toFixed(3) : '',
      h.identity, h.aligned,
      h.stage1_cos ?? '', h.conformal_pass ?? '',
    ];
    if (isCath) {
      const parts = (h.sccs || '').split('.').filter(Boolean);
      const arch = parts.length >= 2 ? parts.slice(0, 2).join('.') : '';
      const topo = h.fold || (parts.length >= 3 ? parts.slice(0, 3).join('.') : '');
      const hom = h.superfamily || h.sccs || '';
      return [
        h.rank, h.sid, h.sccs, h.cl, arch, topo, hom, h.protein, h.species, h.L, h.score,
        h.p_fold ?? '', h.p_sfam ?? '', h.p_fam ?? '',
        ...commonTail,
      ];
    }
    return [
      h.rank, h.sid, h.sccs, h.cl, h.fold, h.superfamily, h.family, h.protein, h.species, h.L, h.score,
      h.p_fold ?? '', h.p_sfam ?? '',
      ...commonTail,
    ];
  });
  return { head, rows };
}

function setupDownloads() {
  $('#dl-hits-tsv').onclick = () => {
    const { head, rows } = hitExportRows();
    const cell = v => String(v ?? '').replace(/[\t\r\n]+/g, ' ');
    const text = [head.join('\t'), ...rows.map(r => r.map(cell).join('\t'))].join('\n');
    download(`0p_search_${safe(state.query.label)}.tsv`, text, 'text/tab-separated-values');
  };
  $('#dl-hits-json').onclick = () => {
    const { head, rows } = hitExportRows();
    const q = state.query || {};
    const r = state.result || {};
    const payload = {
      query: { id: q.id, kind: q.kind, label: q.label, chain: q.chain, length: q.L, sequence: q.seq },
      database: { id: r.db, label: r.db_label, kind: r.db_kind, searched: r.searched },
      conformal: r.conformal || null,
      mode: r.mode,
      scoring_profile: r.scoring_profile,
      timing_ms: r.timing_ms,
      hits: rows.map(row => Object.fromEntries(head.map((k, i) => [k, row[i]]))),
    };
    download(`0p_search_${safe(state.query.label)}.json`, JSON.stringify(payload, null, 2) + '\n', 'application/json');
  };
  $('#dl-pdb').onclick = () => {
    const p = state.pair; if (!p) return;
    // One model, two chains (A = query, B = hit superposed onto it), so PyMOL / ChimeraX show the overlay.
    let serial = 0;
    const chainOf = (pdb, ch) => (pdb || '').split('\n').filter(l => l.startsWith('ATOM'))
      .map(l => 'ATOM  ' + String(++serial % 100000).padStart(5) + l.slice(11, 21) + ch + l.slice(22)).join('\n');
    const a = chainOf(p.qpdb, 'A');
    const ter1 = `TER   ${String(++serial % 100000).padStart(5)}`;
    const b = chainOf(p.tpdbFit || p.tpdb, 'B');
    const ter2 = `TER   ${String(++serial % 100000).padStart(5)}`;
    const head = `REMARK   0p superposition: chain A = ${p.qLabel}, chain B = ${p.tLabel} (superposed onto A)`;
    download(`0p_${safe(p.qLabel)}_${safe(p.tLabel)}.pdb`, `${head}\n${a}\n${ter1}\n${b}\n${ter2}\nEND\n`);
  };
  $('#dl-fasta').onclick = () => {
    const p = state.pair; if (!p) return;
    const a = p.res.aln;
    if (!a || !a.q) return;
    const span = (seq, start) => `${start + 1}-${start + seq.replace(/-/g, '').length}`;
    download(`0p_${safe(p.qLabel)}_${safe(p.tLabel)}.fasta`, `>${p.qLabel} ${span(a.q, a.q_start)}\n${a.q}\n>${p.tLabel} ${span(a.t, a.t_start)}\n${a.t}\n`);
  };
  const share = async e => {
    const url = shareUrl();
    if (!url) { toast('Uploaded files cannot be shared as a link'); return; }
    e.currentTarget.blur();
    try { await navigator.clipboard.writeText(url); toast('Link copied'); }
    catch (err) { window.prompt('Copy this link', url); }
    try { history.replaceState(null, '', url); } catch (err) { /* sandboxed */ }
  };
  $('#share').onclick = share;
  $('#share-pair').onclick = share;
}

let toastT;
function toast(text) {
  const t = $('#toast');
  t.textContent = text; t.hidden = false;
  t.style.animation = 'none'; void t.offsetWidth; t.style.animation = '';
  clearTimeout(toastT); toastT = setTimeout(() => { t.hidden = true; }, 1800);
}

// ---------------------------------------------------------------- viewer controls
function setupViewer() {
  $$('.view-btns [data-style]').forEach(b => b.onclick = () => {
    state.style = b.dataset.style;
    $$('.view-btns [data-style]').forEach(x => { x.classList.toggle('on', x === b); x.setAttribute('aria-pressed', x === b); });
    draw(false);
  });
  $('#aligned-toggle').onclick = e => {
    state.hlAligned = !state.hlAligned;
    e.currentTarget.classList.toggle('on', state.hlAligned);
    e.currentTarget.setAttribute('aria-pressed', state.hlAligned);
    draw(false);
  };
  $('#spin').onclick = e => {
    state.spin = !state.spin;
    e.currentTarget.classList.toggle('on', state.spin);
    e.currentTarget.setAttribute('aria-pressed', state.spin);
    if (state.viewer) state.viewer.spin(state.spin ? 'y' : false);
  };
  $$('.lg-btn').forEach(b => b.onclick = () => {
    if (b.dataset.which === 'q') state.showQ = !state.showQ; else state.showT = !state.showT;
    applyVisibility(true);
  });
  $('#reset-view').onclick = () => { if (state.viewer) { state.viewer.zoomTo(); state.viewer.render(); } };
  $('#png-view').onclick = () => {
    const v = state.viewer, p = state.pair;
    if (!v || !p) return;
    v.render();
    const a = document.createElement('a');
    a.href = v.pngURI();
    a.download = `0p_${safe(p.qLabel)}_${safe(p.tLabel)}.png`;
    document.body.appendChild(a); a.click(); a.remove();
  };
  const fsBtn = $('#fs-view'), vw = $('#viewer-wrap');
  if (!vw.requestFullscreen) fsBtn.hidden = true;
  fsBtn.onclick = () => {
    if (document.fullscreenElement) document.exitFullscreen().catch(() => {});
    else vw.requestFullscreen().catch(() => {});
  };
  document.addEventListener('fullscreenchange', () => {
    const on = document.fullscreenElement === vw;
    fsBtn.textContent = on ? 'Exit fullscreen' : 'Fullscreen';
    fsBtn.title = on ? 'Leave full screen (Esc)' : 'Show the 3D viewer full screen';
    requestAnimationFrame(() => { if (state.viewer) { state.viewer.resize(); state.viewer.render(); } });
  });
  let rt;
  window.addEventListener('resize', () => {
    clearTimeout(rt);
    rt = setTimeout(() => {
      if (state.viewer) { state.viewer.resize(); state.viewer.render(); }
      if (state.pair && alnWidth() !== state.alnW) renderAln();
    }, 150);
  });

  // Wheel zoom only after a click in the viewer, or with Ctrl / pinch, so scrolling the page never
  // gets trapped by the 3D canvas. The capture listener on the wrapper runs before 3Dmol's handlers.
  const wrap = $('#viewer-wrap'), hint = $('#viewer-hint');
  let armed = false, hintT;
  wrap.addEventListener('wheel', e => {
    if (armed || e.ctrlKey || e.metaKey || !e.target.closest('#viewer')) return;
    e.stopPropagation();
    hint.classList.add('show');
    clearTimeout(hintT); hintT = setTimeout(() => hint.classList.remove('show'), 1200);
  }, { capture: true, passive: true });
  $('#viewer').addEventListener('pointerdown', () => { armed = true; hint.classList.remove('show'); });
  wrap.addEventListener('mouseleave', () => { armed = false; });
}

// "?" column help: one floating popover that works on hover, keyboard focus and tap.
function setupTips() {
  const box = $('#tipbox');
  let cur = null;
  const show = el => {
    cur = el;
    box.textContent = el.dataset.tip || '';
    box.hidden = false;
    // Measure at the left edge first (a fixed box near the right edge would shrink-wrap narrower),
    // then clamp so the whole box stays inside [12, innerWidth - 12].
    const vw = document.documentElement.clientWidth || window.innerWidth;
    const r = el.getBoundingClientRect(), bw = Math.min(280, vw - 24);
    box.style.maxWidth = bw + 'px';
    box.style.left = '0px'; box.style.top = '0px';
    const w = Math.min(box.offsetWidth, bw), hgt = box.offsetHeight;
    box.style.left = Math.max(12, Math.min(vw - 12 - w, r.left + r.width / 2 - w / 2)) + 'px';
    const below = r.bottom + 6;
    box.style.top = (below + hgt > window.innerHeight - 8 && r.top - 6 - hgt > 8 ? r.top - 6 - hgt : below) + 'px';
  };
  const hide = el => { if (!el || el === cur) { box.hidden = true; cur = null; } };
  $$('.tip').forEach(el => {
    el.addEventListener('mouseenter', () => show(el));
    el.addEventListener('mouseleave', () => { if (document.activeElement !== el) hide(el); });
    el.addEventListener('focus', () => show(el));
    el.addEventListener('blur', () => hide(el));
    el.addEventListener('click', e => { e.stopPropagation(); show(el); });
    el.addEventListener('keydown', e => {
      if (e.key === 'Escape') el.blur();
      if (isActivationKey(e)) { e.preventDefault(); show(el); }
    });
  });
  window.addEventListener('scroll', () => hide(), { passive: true, capture: true });
  window.addEventListener('resize', () => hide());
  state.hideTip = () => { if (cur) cur.blur(); hide(); };
}

// "What's new" pop-out: opens from the header pill, the footer link, or #whats-new;
// closes on the x button, Escape, or a click on the backdrop outside the card.
function setupWhatsNew() {
  const dlg = $('#whats-new');
  if (!dlg) return;
  const clearHash = () => {
    if (location.hash === '#whats-new') history.replaceState(null, '', location.pathname + location.search);
  };
  const open = () => {
    if (dlg.open) return;
    if (state.hideTip) state.hideTip();
    if (typeof dlg.showModal === 'function') dlg.showModal(); else dlg.setAttribute('open', '');
    document.documentElement.classList.add('modal-open');
    const btn = $('#whats-new-close');
    if (btn) btn.focus();
  };
  const close = () => {
    if (!dlg.open) return;
    if (typeof dlg.close === 'function') dlg.close(); else { dlg.removeAttribute('open'); dlg.dispatchEvent(new Event('close')); }
  };
  dlg.addEventListener('close', () => {
    document.documentElement.classList.remove('modal-open');
    clearHash();
  });
  // A click whose target is the dialog itself landed on the backdrop, outside .wn-card.
  // Track where the press began so a text selection dragged out of the card does not close it.
  let downOnBackdrop = false;
  dlg.addEventListener('pointerdown', e => { downOnBackdrop = e.target === dlg; });
  dlg.addEventListener('click', e => { if (e.target === dlg && downOnBackdrop) close(); downOnBackdrop = false; });
  dlg.addEventListener('keydown', e => {
    if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); close(); }
  });
  const btn = $('#whats-new-close');
  if (btn) btn.onclick = close;
  ['#whats-new-link', '#whats-new-foot'].forEach(sel => {
    const a = $(sel);
    if (a) a.onclick = e => { e.preventDefault(); open(); };
  });
  window.addEventListener('hashchange', () => { if (location.hash === '#whats-new') open(); });
  if (location.hash === '#whats-new') open();
}

// Keyboard: ArrowUp / ArrowDown move through hit rows, "/" focuses the hit filter,
// Escape closes tooltips and clears the filter.
function setupKeys() {
  const editable = el => !!el && (el.isContentEditable || /^(INPUT|SELECT|TEXTAREA)$/.test(el.tagName));
  document.addEventListener('keydown', e => {
    if (e.defaultPrevented || e.altKey || e.ctrlKey || e.metaKey) return;
    const wn = $('#whats-new');
    if (wn && wn.open) return;
    const ae = document.activeElement;
    if (e.key === 'Escape') {
      if (state.hideTip) state.hideTip();
      const f = $('#filter');
      if (ae === f || (!editable(ae) && f.value)) {
        if (f.value) { f.value = ''; renderHits(); }
        f.blur();
      }
      return;
    }
    const results = $('#results');
    const searchOn = state.mode === 'search' && !results.hidden && !results.inert && state.hits.length;
    if (e.key === '/' && !editable(ae) && searchOn) {
      e.preventDefault(); $('#filter').focus(); return;
    }
    if ((e.key === 'ArrowDown' || e.key === 'ArrowUp') && searchOn) {
      const inHits = ae && ae.closest && ae.closest('#hits-card');
      if (editable(ae) && ae !== $('#filter')) return;
      if (!inHits && ae !== document.body && ae !== document.documentElement) return;
      if (ae && ae.closest && ae.closest('.seg, .head-tools button, th')) return;
      const trs = $$('#hits tr[data-sid]');
      if (!trs.length) return;
      e.preventDefault();
      let i = trs.findIndex(tr => state.sel && tr.dataset.sid === state.sel.sid);
      i = i < 0 ? 0 : Math.max(0, Math.min(trs.length - 1, i + (e.key === 'ArrowDown' ? 1 : -1)));
      const tr = trs[i];
      selectHit(state.hits.find(h => h.sid === tr.dataset.sid));
      tr.focus({ preventScroll: true });
      tr.scrollIntoView({ block: 'nearest' });
    }
  });
}

async function swapAB() {
  if (state.busy) return;
  const A = state.slots['slot-a'], B = state.slots['slot-b'];
  const sa = A.snapshot(), sb = B.snapshot();
  const rerun = !$('#results').hidden && state.mode === 'align';
  state.busy = true; refreshRun();
  try { await Promise.all([A.restore(sb), B.restore(sa)]); }
  finally { state.busy = false; refreshRun(); }
  if (rerun && state.mode === 'align' && !$('#results').hidden && !$('#run').disabled) run();
}

// ---------------------------------------------------------------- init
window.addEventListener('DOMContentLoaded', async () => {
  makeSlot('slot-a', 'Query structure');
  makeSlot('slot-b', 'Structure B');
  $$('.tab').forEach(t => t.onclick = () => setMode(t.dataset.mode));
  $('#db-select').onchange = () => setMode(state.mode);
  setupDbInformation();
  $('#run').onclick = () => { if (state.ctrl) cancelRun(); else run(); };
  $$('#alpha-seg button').forEach(b => b.onclick = () => setAlpha(b.dataset.alpha, true));
  $('#filter').oninput = renderHits;
  $$('#pmin-seg button').forEach(b => b.onclick = () => setPmin(b.dataset.pmin));
  $$('#hits-card th[data-sort]').forEach(th => {
    th.onclick = e => { if (!e.target.closest('.tip')) setSort(th.dataset.sort); };
    th.onkeydown = e => {
      if (e.target.closest('.tip') || !isActivationKey(e)) return;
      e.preventDefault();
      if (!e.repeat) setSort(th.dataset.sort);
    };
  });
  $('#swap').onclick = swapAB;
  // A file dropped anywhere on the page goes to structure A instead of replacing the page.
  window.addEventListener('dragover', e => { if (e.dataTransfer && [...e.dataTransfer.types].includes('Files')) e.preventDefault(); });
  window.addEventListener('drop', e => {
    if (e.defaultPrevented || !e.dataTransfer || !e.dataTransfer.files.length) return;
    e.preventDefault();
    if (!state.busy) state.slots['slot-a'].loadFile(e.dataTransfer.files[0]);
  });
  setupTips();
  setupKeys();
  setupWhatsNew();
  const how = $('#how');
  const openHow = () => { if (how) how.open = true; };
  if ($('#cov-link')) $('#cov-link').onclick = openHow;
  if ($('#privacy-link')) $('#privacy-link').onclick = openHow;
  document.addEventListener('click', e => { if (e.target.closest('.open-privacy')) openHow(); });
  if (['#how', '#db-coverage', '#privacy'].includes(location.hash)) openHow();
  setupViewer();
  setupDownloads();
  renderExamples();

  const tokIn = $('#token');
  tokIn.value = token;
  tokIn.oninput = () => {
    token = tokIn.value.trim();
    try { localStorage.setItem(TOKEN_KEY, token); } catch (e) {}
  };

  try {
    state.info = await api('/api/info');
    document.body.classList.toggle('auth-required', !!state.info.auth);
    const dbs = state.info.databases || [];
    $('#db-select').innerHTML = dbs.map(d =>
      `<option value="${esc(d.id)}"${d.id === state.info.default_db ? ' selected' : ''}>${esc(d.label)}</option>`
    ).join('');
    const dbSummary = dbs.map(d => `${dbShort(d)}: ${(d.n_domains || 0).toLocaleString()} ${dbNoun(d)}`).join(' · ');
    $('#assets-line').textContent = `Databases: ${dbSummary}`;
    setMode(state.mode);
    if (state.reqSeq === 0 && (!state.info.auth || token)) applyUrlQuery();
  } catch (e) {
    $('#status').textContent = `Could not load the 0p server${API_BASE ? ' (' + API_BASE + ')' : ''}. ${e.message}`;
    $('#status').classList.add('err');
  }
});
