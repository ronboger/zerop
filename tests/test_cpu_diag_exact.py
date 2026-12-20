"""CPU diag Stage-1: every exact schedule and popcount kernel gives byte-identical output.

The engine picks a query-parallel or target-parallel OpenMP schedule, may replay recorded
empirical-null hits instead of rescanning null targets, and dispatches a scalar, AVX2 or
AVX-512 VPOPCNTDQ Hamming kernel. None of these choices may change a single output byte.

Set ZEROP_DIAG_BASELINE_BIN to another sw_fast_0p_mmap (for example a build of an earlier
release) to also require byte-identical output against it.
"""
import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from zerop.features import featurize
from zerop.io import Entry, write_coords_bin, write_feat_bin
from zerop.kernels import KernelNotFound, find_kernel

ROOT = Path(__file__).resolve().parents[1]
MODES = [("ternary", "empirical"), ("1bit", "gaussian"), ("1bit", "empirical"), ("ternary", "gaussian")]
QUERY_IDS = (14, 21, 35, 56, 77)


@pytest.fixture(scope="module")
def mmap_bin():
    try:
        return find_kernel("sw_fast_0p_mmap")
    except KernelNotFound as exc:
        pytest.skip(str(exc))


def run(exe, *args, check=True, env=None):
    result = subprocess.run([str(exe), *map(str, args)], capture_output=True, text=True, env=env)
    if check:
        assert result.returncode == 0, result.stderr
    return result


def _cpu_has_vpopcntdq():
    try:
        flags = Path("/proc/cpuinfo").read_text()
    except OSError:
        return False
    return all(f" {flag}" in flags for flag in ("avx512f", "avx512bw", "avx512vl", "avx512_vpopcntdq"))


def _make_db(exe, root, name, entries, confidence=None):
    coords, features = root / f"{name}.coords", root / f"{name}.features"
    write_coords_bin(coords, entries)
    write_feat_bin(features, entries)
    extra = []
    if confidence is not None:
        conf = root / f"{name}.conf_in"
        confidence.tofile(conf)
        extra = ["--conf-u8", conf]
    run(exe, "createdb", coords, features, "none", root / name, *extra)
    return root / name


@pytest.fixture(scope="module")
def gallery(mmap_bin, tmp_path_factory):
    """96 synthetic domains (3-300 residues) with d256/d512 indexes, plus a query DB with confidence."""
    root = tmp_path_factory.mktemp("diag_exact")
    rng = np.random.default_rng(20261220)
    lengths = np.concatenate([[3, 5, 8, 9, 11], rng.integers(12, 300, size=91)])
    motif = rng.uniform(-1.0, 1.0, (60, 3))
    entries = []
    for k, length in enumerate(lengths):
        ca = rng.uniform(-0.8, 0.8, (length, 3))
        ca[:, 0] += 3.7 * np.arange(length)
        if k % 7 == 0 and length > 80:
            # Shared local motif so some targets carry strong diagonals.
            start = int(rng.integers(0, length - 60))
            ca[start:start + 60] += motif
        ca = (ca * 0.99).round(3).astype(np.float32)
        seg = np.ones(length, dtype=np.int32)
        bb = np.zeros((length, 3, 3), dtype=np.float32)
        bb[:, 1] = ca
        seq = "".join(rng.choice(list("ARNDCQEG"), length))
        entries.append(Entry(f"t{k:03}", ca, seq, featurize(bb, seg), seg))
    prefix = _make_db(mmap_bin, root, "db", entries)
    queries = [entries[k] for k in QUERY_IDS]
    n_res = sum(len(e.seq) for e in queries)
    confidence = rng.integers(40, 256, n_res).astype(np.uint8)
    confidence[rng.random(n_res) < 0.3] = 255
    conf_db = _make_db(mmap_bin, root, "qconf", queries, confidence)
    indexes = {}
    for width in (256, 512):
        indexes[width] = root / f"db.{width}.diagidx"
        run(mmap_bin, "builddiag", prefix, indexes[width], "--diag-d", width, "--diag-null-n", 256, "--threads", 2)
    names = root / "queries.txt"
    names.write_text("".join(f"t{k:03}\n" for k in QUERY_IDS))
    many = root / "queries_many.txt"
    many.write_text("".join(f"t{k:03}\n" for k in range(5, 96, 3)))
    return {"prefix": prefix, "indexes": indexes, "queries": names, "many": many, "conf_db": conf_db}


def search(exe, gallery, out, *flags, width=256, threads=3, queries=None, check=True):
    return run(exe, "search", queries or gallery["queries"], gallery["prefix"], out, "--stage1-only",
               "--stage1-mode", "diag", "--threads", threads, "--diag-index", gallery["indexes"][width],
               "--diag-d", width, "--diag-null-n", 256, *flags, check=check,
               env={**os.environ, "OMP_NUM_THREADS": str(threads)})


def rows(path):
    return [line.split("\t") for line in Path(path).read_text().splitlines()]


def check_baseline(gallery, data, tmp_path, *flags, **kw):
    baseline = os.environ.get("ZEROP_DIAG_BASELINE_BIN")
    if baseline:
        out = tmp_path / "baseline.tsv"
        search(baseline, gallery, out, *flags, **kw)
        assert out.read_bytes() == data, "differs from the ZEROP_DIAG_BASELINE_BIN binary"


VARIANTS = {
    "target_parallel": ["--diag-target-parallel", 1],
    "no_null_reuse": ["--diag-null-reuse", 0],
    "scalar": ["--diag-popcount", "scalar"],
    "tp_scalar_noreuse": ["--diag-target-parallel", 1, "--diag-popcount", "scalar", "--diag-null-reuse", 0],
}


@pytest.mark.parametrize("width", [256, 512])
@pytest.mark.parametrize("query_mode,null", MODES)
@pytest.mark.parametrize("rev", ["0", "1"])
def test_schedules_and_kernels_bit_identical(mmap_bin, gallery, tmp_path, width, query_mode, null, rev):
    flags = ["--topk", 60, "--diag-query-mode", query_mode, "--diag-null", null, "--diag-rev", rev]
    reference = tmp_path / "qp.tsv"
    search(mmap_bin, gallery, reference, *flags, "--diag-target-parallel", 0, width=width)
    data = reference.read_bytes()
    assert len(rows(reference)) == len(QUERY_IDS) * 60
    for name, extra in VARIANTS.items():
        out = tmp_path / f"{name}.tsv"
        search(mmap_bin, gallery, out, *flags, *extra, width=width)
        assert out.read_bytes() == data, name
    for threads in (1, 5):
        out = tmp_path / f"t{threads}.tsv"
        search(mmap_bin, gallery, out, *flags, width=width, threads=threads)
        assert out.read_bytes() == data, threads
    check_baseline(gallery, data, tmp_path, *flags, width=width)


@pytest.mark.parametrize("width", [256, 512])
def test_many_queries_and_threshold(mmap_bin, gallery, tmp_path, width):
    flags = ["--diag-query-mode", "ternary", "--diag-null", "empirical", "--stage1-thresh", 1.5,
             "--stage1-min-k", 3, "--stage1-max-k", 40]
    a, b = tmp_path / "qp.tsv", tmp_path / "tp.tsv"
    search(mmap_bin, gallery, a, *flags, "--diag-target-parallel", 0, queries=gallery["many"], threads=4, width=width)
    search(mmap_bin, gallery, b, *flags, "--diag-target-parallel", 1, queries=gallery["many"], threads=4, width=width)
    assert a.read_bytes() == b.read_bytes()
    check_baseline(gallery, a.read_bytes(), tmp_path, *flags, queries=gallery["many"], threads=4, width=width)


@pytest.mark.parametrize("width", [256, 512])
@pytest.mark.parametrize("query_mode,null", [("ternary", "empirical"), ("1bit", "gaussian")])
def test_confidence_weighted_queries(mmap_bin, gallery, tmp_path, width, query_mode, null):
    """Per-residue query confidence (--conf-weight) takes the per-hit weight path; still exact."""
    flags = ["--topk", 40, "--diag-query-mode", query_mode, "--diag-null", null, "--conf-weight"]
    conf_db = gallery["conf_db"]
    reference = tmp_path / "qp.tsv"
    search(mmap_bin, gallery, reference, *flags, "--diag-target-parallel", 0, width=width, queries=conf_db)
    data = reference.read_bytes()
    plain = tmp_path / "plain.tsv"
    search(mmap_bin, gallery, plain, "--topk", 40, "--diag-query-mode", query_mode, "--diag-null", null,
           width=width, queries=conf_db)
    assert plain.read_bytes() != data, "confidence weighting had no effect"
    for name, extra in VARIANTS.items():
        out = tmp_path / f"{name}.tsv"
        search(mmap_bin, gallery, out, *flags, *extra, width=width, queries=conf_db)
        assert out.read_bytes() == data, name
    check_baseline(gallery, data, tmp_path, *flags, width=width, queries=conf_db)


@pytest.mark.parametrize("width,query_mode", [(256, "ternary"), (512, "1bit"), (512, "ternary")])
def test_avx512_runtime_dispatch(mmap_bin, gallery, tmp_path, width, query_mode):
    """--diag-popcount avx512 runs (bit-exact with scalar) only on a VPOPCNTDQ CPU; else it fails cleanly."""
    base = ("--diag-query-mode", query_mode, "--diag-null", "empirical", "--topk", 20)
    scalar, avx512, auto = tmp_path / "scalar.tsv", tmp_path / "avx512.tsv", tmp_path / "auto.tsv"
    search(mmap_bin, gallery, scalar, *base, "--diag-popcount", "scalar", width=width)
    res = search(mmap_bin, gallery, avx512, *base, "--diag-popcount", "avx512", width=width, check=False)
    timing = tmp_path / "auto.json"
    search(mmap_bin, gallery, auto, *base, "--timing-json", timing, width=width)
    kernel = json.loads(timing.read_text())["diag_kernel"]
    if _cpu_has_vpopcntdq():
        assert res.returncode == 0, res.stderr
        assert avx512.read_bytes() == scalar.read_bytes()
        assert kernel == "avx512_vpopcntdq"
    else:
        assert res.returncode != 0 and "avx512_vpopcntdq" in res.stderr
        assert kernel != "avx512_vpopcntdq"
    assert auto.read_bytes() == scalar.read_bytes()


def test_flag_validation_and_timing_json(mmap_bin, gallery, tmp_path):
    out = tmp_path / "x.tsv"
    for flags in (["--diag-target-parallel", 2], ["--diag-null-reuse", "yes"], ["--diag-popcount", "sse"]):
        result = search(mmap_bin, gallery, out, *flags, check=False)
        assert result.returncode != 0, flags
    timing = tmp_path / "timing.json"
    search(mmap_bin, gallery, out, "--diag-query-mode", "ternary", "--diag-null", "empirical", "--topk", 10,
           "--timing-json", timing)
    data = json.loads(timing.read_text())
    assert data["diag_schedule"] == "target_parallel"  # 5 queries < 2 x 3 threads
    assert data["diag_threads"] == 3 and data["diag_null_reuse"] is True
    assert data["diag_targets_replayed"] > 0 and data["diag_record_fallbacks"] == 0
    assert set(data["diag_phase_seconds"]) == {"project", "null", "weights", "score", "rank"}
    search(mmap_bin, gallery, out, "--diag-query-mode", "ternary", "--diag-null", "empirical", "--topk", 10,
           "--diag-target-parallel", 0, "--diag-null-reuse", 0, "--timing-json", timing)
    data = json.loads(timing.read_text())
    assert data["diag_schedule"] == "query_parallel" and data["diag_targets_replayed"] == 0


def test_noavx2_probe_compiles_and_runs(tmp_path):
    cxx = shutil.which("g++") or shutil.which("c++")
    if not cxx:
        pytest.skip("no C++ compiler")
    exe = tmp_path / "probe"
    subprocess.run([cxx, "-O1", "-std=c++17", "-fopenmp", "-fsigned-char", "-include", "cstdint", "-mavx", "-mno-avx2",
                    "-Wall", "-Wextra", "-Werror", f"-I{ROOT / 'cpp'}", str(ROOT / "tests/diag_noavx2_probe.cpp"),
                    "-o", str(exe)], check=True, capture_output=True)
    assert subprocess.run([str(exe)]).returncode == 0
