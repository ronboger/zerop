"""Exact-parity gate for the GPU diag Stage-1 engine.

Runs the current sw_fast_0p_gpu and a reference build of an earlier release on a
synthetic 55D database and requires byte-identical output for every path the exact
speedups touch: raw and z-normalized scores, 1-bit and ternary queries, Gaussian and
empirical nulls, --stage1-thresh compaction (with and without rank bounds),
reverse-orientation scoring, confidence weighting (DIAGIDX2), streamed target tiles,
saved indices and the serve daemon (SEARCH, DETACH, REOPEN).

Environment:
  ZEROP_GPU_BASELINE_BIN  reference sw_fast_0p_gpu (required; the tests skip without it)
  ZEROP_BIN               directory holding the current sw_fast_0p_gpu and sw_fast_0p_mmap
                          (default <repo>/bin)
  ZEROP_CUDA_TOOLCHAIN    CUDA toolkit whose libraries the binaries need (optional)
  ZEROP_PARITY_GPU        CUDA device index (default 0)
"""
from __future__ import annotations

import os
import select
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

BIN_DIR = Path(os.environ.get("ZEROP_BIN", ROOT / "bin"))
GPU_BIN = BIN_DIR / "sw_fast_0p_gpu"
MMAP_BIN = BIN_DIR / "sw_fast_0p_mmap"
BASE_BIN = os.environ.get("ZEROP_GPU_BASELINE_BIN", "")
GPU = os.environ.get("ZEROP_PARITY_GPU", "0")
ENV = dict(os.environ)
if os.environ.get("ZEROP_CUDA_TOOLCHAIN"):
    lib = Path(os.environ["ZEROP_CUDA_TOOLCHAIN"]) / "targets" / "x86_64-linux" / "lib"
    ENV["LD_LIBRARY_PATH"] = os.pathsep.join(x for x in (str(lib), ENV.get("LD_LIBRARY_PATH", "")) if x)

EMP = ["--diag-null", "empirical"]
TER = ["--diag-query-mode", "ternary"]


def run(cmd, **kw):
    return subprocess.run([str(x) for x in cmd], text=True, capture_output=True, env=ENV, **kw)


@pytest.fixture(scope="module")
def binaries():
    if not BASE_BIN:
        pytest.skip("set ZEROP_GPU_BASELINE_BIN to a reference sw_fast_0p_gpu build")
    for b in (GPU_BIN, MMAP_BIN, Path(BASE_BIN)):
        if not b.exists():
            pytest.skip(f"missing binary {b}")
    probe = run(["nvidia-smi", "-i", GPU, "--query-gpu=name", "--format=csv,noheader"])
    if probe.returncode != 0:
        pytest.skip(f"CUDA device {GPU} unavailable")
    return Path(BASE_BIN), GPU_BIN


def _walk(rng, n):
    """Smooth unit-norm 55D feature rows, so related chains share diagonals."""
    x = np.cumsum(rng.normal(size=(n, 55)), axis=0)
    x += 3.0 * rng.normal(size=(n, 55))
    return (x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-6)).astype(np.float32)


def _entries(seed):
    from zerop.io import Entry

    rng = np.random.default_rng(seed)
    letters = "ARNDCQEGHILKMFPSTWYV"

    def entry(name, feat):
        L = len(feat)
        ca = np.cumsum(rng.normal(size=(L, 3)), axis=0).astype(np.float32)
        seq = "".join(letters[i] for i in rng.integers(0, 20, size=L))
        return Entry(name, ca, seq, feat, np.ones(L, dtype=np.int32), None)

    queries, targets = [], []
    lengths = [9, 23, 57, 96, 131, 170, 222, 260, 318, 404, 640, 1300]
    for f, L in enumerate(lengths):
        base = _walk(rng, L)
        queries.append(entry(f"q{f:02d}", base))
        for v in range(3):
            a = int(rng.integers(0, max(1, L // 4)))
            b = L - int(rng.integers(0, max(1, L // 4)))
            noisy = base[a:b] + (0.15 + 0.2 * v) * rng.normal(size=(b - a, 55)).astype(np.float32)
            noisy /= np.maximum(np.linalg.norm(noisy, axis=1, keepdims=True), 1e-6)
            targets.append(entry(f"t{f:02d}_{v}", noisy.astype(np.float32)))
    for d in range(140):
        targets.append(entry(f"d{d:03d}", _walk(rng, int(rng.integers(12, 420)))))
    targets.append(entry("empty_ok", _walk(rng, 8)))
    return queries, targets


def _createdb(prefix: Path, entries, conf=False):
    from zerop.io import write_conf_bin, write_coords_bin, write_feat_bin

    coords, feat = Path(f"{prefix}.coords.bin"), Path(f"{prefix}.feat.bin")
    write_coords_bin(coords, entries)
    write_feat_bin(feat, entries)
    extra = []
    if conf:
        extra = ["--conf-u8", Path(f"{prefix}.conf.bin")]
        write_conf_bin(extra[1], entries)
    r = run([MMAP_BIN, "createdb", coords, feat, "none", prefix, *extra])
    assert r.returncode == 0, r.stderr[-2000:]


@pytest.fixture(scope="module")
def dbs(binaries, tmp_path_factory):
    work = tmp_path_factory.mktemp("gpu_exact_parity")
    queries, targets = _entries(20261220)
    qdb, tdb = work / "query", work / "target"
    _createdb(qdb, queries)
    _createdb(tdb, targets)
    # Confidence-weighted copy of the target DB: same rows plus a .conf_u8 sidecar.
    rng = np.random.default_rng(7)
    for e in targets:
        c = rng.integers(30, 256, size=len(e.ca))
        c[rng.random(len(e.ca)) < 0.4] = 255
        e.conf = c.astype(np.uint8)
    cdb = work / "target_conf"
    _createdb(cdb, targets, conf=True)
    return work, qdb, tdb, cdb


def _search(exe, out: Path, qdb, tdb, *flags):
    args = [exe, "search", qdb, tdb, out, "--stage1-mode", "diag", "--gpu", GPU]
    flags = [str(f) for f in flags]
    if "--stage1-only" in flags:
        args += ["--out-bin", out.with_suffix("")]
    r = run(args + flags)
    assert r.returncode == 0, f"{exe}: {r.stderr[-3000:]}"
    return out.read_bytes()


S1 = ["--stage1-only"]
CASES = {
    "raw_1bit": [*S1, "--topk", 25, *EMP],
    "raw_ternary": [*S1, "--topk", 25, *EMP, *TER],
    "gaussian": [*S1, "--topk", 25],
    "znorm_1bit": [*S1, "--topk", 25, "--diag-znorm", *EMP],
    "znorm_ternary": [*S1, "--topk", 25, "--diag-znorm", *EMP, *TER],
    "znorm_gaussian": [*S1, "--topk", 25, "--diag-znorm"],
    "znorm_topk1": [*S1, "--topk", 1, "--diag-znorm", *EMP],
    "raw_thresh": [*S1, "--stage1-thresh", 4, *EMP],
    "znorm_thresh": [*S1, "--stage1-thresh", 1.5, "--diag-znorm", *EMP],
    "znorm_thresh_bounds": [*S1, "--stage1-thresh", 1.0, "--stage1-min-k", 3, "--stage1-max-k", 9,
                            "--diag-znorm", *EMP, *TER],
    "reverse": [*S1, "--topk", 25, "--diag-rev", 1, *EMP, *TER],
    "bits8_top3": [*S1, "--topk", 25, "--diag-bits", 8, "--diag-reducer", "top3"],
    "band": [*S1, "--topk", 25, "--diag-band", 16, *EMP],
    "streamed_znorm": [*S1, "--topk", 25, "--max-block-bytes", 300000, "--diag-znorm", *EMP, *TER],
    "streamed_thresh": [*S1, "--max-block-bytes", 300000, "--stage1-thresh", 4, *EMP],
    "batch2": [*S1, "--topk", 25, "--batch-q", 2, "--diag-znorm", *EMP],
    "stage2": ["--topk", 40, *EMP, *TER],
}


@pytest.mark.parametrize("case", sorted(CASES))
def test_search_byte_identical(binaries, dbs, case):
    base, new = binaries
    work, qdb, tdb, _ = dbs
    flags = CASES[case]
    a = _search(base, work / f"{case}.base.tsv", qdb, tdb, *flags)
    b = _search(new, work / f"{case}.new.tsv", qdb, tdb, *flags)
    assert a and a == b


@pytest.mark.parametrize("case", ["conf_1bit", "conf_ternary_znorm", "conf_streamed"])
def test_confidence_weighted_byte_identical(binaries, dbs, case):
    base, new = binaries
    work, qdb, _, cdb = dbs
    flags = {"conf_1bit": [*S1, "--topk", 25, *EMP],
             "conf_ternary_znorm": [*S1, "--topk", 25, "--diag-znorm", *EMP, *TER],
             "conf_streamed": [*S1, "--topk", 25, "--max-block-bytes", 300000, *EMP]}[case]
    a = _search(base, work / f"{case}.base.tsv", qdb, cdb, "--conf-weight", *flags)
    b = _search(new, work / f"{case}.new.tsv", qdb, cdb, "--conf-weight", *flags)
    assert a and a == b


@pytest.fixture(scope="module")
def indices(binaries, dbs):
    base, new = binaries
    work, _, tdb, cdb = dbs
    out = {}
    for name, db, extra in (("unit", tdb, []), ("conf", cdb, ["--conf-weight"])):
        paths = []
        for tag, exe in (("base", base), ("new", new)):
            path = work / f"{name}.{tag}.diag"
            r = run([exe, "build-diag-index", db, path, "--gpu", GPU, *extra])
            assert r.returncode == 0, r.stderr[-2000:]
            paths.append(path)
        assert paths[0].read_bytes() == paths[1].read_bytes(), f"{name} index bytes differ"
        out[name] = paths[1]
    return out


@pytest.mark.parametrize("weighted", [False, True])
def test_loaded_index_byte_identical(binaries, dbs, indices, weighted):
    base, new = binaries
    work, qdb, tdb, cdb = dbs
    db, extra = (cdb, ["--conf-weight"]) if weighted else (tdb, [])
    idx = indices["conf" if weighted else "unit"]
    for label, flags in (("resident", [*S1, "--topk", 25, "--diag-znorm", *EMP]),
                         ("streamed", [*S1, "--topk", 25, "--max-block-bytes", 300000, *EMP, *TER])):
        tag = f"load_{'conf' if weighted else 'unit'}_{label}"
        a = _search(base, work / f"{tag}.base.tsv", qdb, db, "--diag-load-index", idx, *extra, *flags)
        b = _search(new, work / f"{tag}.new.tsv", qdb, db, "--diag-load-index", idx, *extra, *flags)
        assert a and a == b, label


class _Daemon:
    def __init__(self, exe, args, log: Path):
        self.err = open(log, "w")
        self.p = subprocess.Popen([str(exe), "serve", *map(str, args)], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=self.err, text=True, bufsize=1, env=ENV)
        assert self.readline() == "READY", log.read_text()[-2000:]

    def readline(self, timeout=600):
        ready, _, _ = select.select([self.p.stdout], [], [], timeout)
        assert ready, "daemon reply timed out"
        line = self.p.stdout.readline()
        assert line, f"daemon exited rc={self.p.wait()}"
        return line.rstrip("\n")

    def cmd(self, *fields):
        self.p.stdin.write("\t".join(map(str, fields)) + "\n")
        self.p.stdin.flush()
        return self.readline()

    def close(self):
        try:
            assert self.cmd("QUIT") == "OK"
            assert self.p.wait(timeout=120) == 0
        finally:
            if self.p.poll() is None:
                self.p.kill()
            self.err.close()


@pytest.mark.parametrize("weighted", [False, True])
def test_serve_daemon_byte_identical(binaries, dbs, indices, weighted):
    base, new = binaries
    work, qdb, tdb, cdb = dbs
    db, extra = (cdb, ["--conf-weight"]) if weighted else (tdb, [])
    idx = indices["conf" if weighted else "unit"]
    flags = ["--stage1-mode", "diag", "--diag-load-index", idx, *extra, *EMP, "--rev", "--comp-bias",
             "--no-exclude-self", "--gpu", GPU, "--batch-q", 8, "--low-host-ram"]
    tag = "conf" if weighted else "unit"
    d = _Daemon(new, [db, *flags], work / f"serve_{tag}.log")
    try:
        first, after = work / f"serve_{tag}_1.tsv", work / f"serve_{tag}_2.tsv"
        assert d.cmd("SEARCH", qdb, first, "-", 30, 20, 0).startswith("OK")
        assert d.cmd("DETACH") == "OK"
        assert d.cmd("REOPEN") == "OK"
        assert d.cmd("SEARCH", qdb, after, "-", 30, 20, 0).startswith("OK")
    finally:
        d.close()
    ref = work / f"serve_{tag}_base.tsv"
    r = run([base, "search", qdb, db, ref, *flags, "--topk", 30, "--max-out", 20])
    assert r.returncode == 0, r.stderr[-2000:]
    assert first.read_bytes() == ref.read_bytes() == after.read_bytes()
