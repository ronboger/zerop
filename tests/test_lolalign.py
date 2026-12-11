"""LoL-align protocol, CLI, and optional live-backend tests."""

from __future__ import annotations

import csv
import ctypes
import gzip
import json
import math
import os
import struct
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

from zerop import LolAlignHit, LolAlignNotFound, cli, lolalign_hits
from zerop import constants as K
from zerop import kernels
from zerop import lolalign as lol
from zerop.io import Entry, write_set
from zerop.search import Hit, createdb, featurize_files

DATA = Path(__file__).with_name("data")
QUERY = "d1abaa_"
RELATED = "d1egra_"
UNRELATED = "d1afia_"
QUERY_PATH = DATA / f"{QUERY}.ent"
TARGET_PATHS = [DATA / f"{name}.ent" for name in (RELATED, UNRELATED)]
HITS = [Hit(QUERY, UNRELATED, 20.0, 0.1, 0.2), Hit(QUERY, RELATED, 10.0, 0.3, 0.4)]
HEADER = ("query target lol_score lol_prob zerop_score zerop_lddt zerop_tm alnlen fident "
          "qstart qend tstart tend lddt tm_score qaln taln").split()


def _have_mmap_kernel():
    try:
        kernels.find_kernel("sw_fast_0p_mmap")
        return True
    except kernels.KernelNotFound:
        return False


needs_mmap = pytest.mark.skipif(not _have_mmap_kernel(), reason="sw_fast_0p_mmap not built")


def _tsv(text):
    return list(csv.DictReader(text.splitlines(), delimiter="\t"))


def _write_headers(prefix, entries):
    offset = 0
    with Path(f"{prefix}_h").open("wb") as blob, Path(f"{prefix}_h.index").open("w") as index:
        for key, header in entries:
            data = f"{header}\n\0".encode()
            index.write(f"{key}\t{offset}\t{len(data)}\n")
            blob.write(data)
            offset += len(data)


@pytest.fixture
def no_backend(monkeypatch):
    monkeypatch.delenv("ZEROP_FOLDSEEK_BIN", raising=False)
    monkeypatch.delenv("ZEROP_LOLALIGN_LIB", raising=False)
    monkeypatch.setattr(lol.shutil, "which", lambda name: None)


@pytest.fixture
def mock_foldseek(tmp_path, monkeypatch, no_backend):
    script = tmp_path / "mock-foldseek"
    events = tmp_path / "foldseek.jsonl"
    monkeypatch.setenv("MOCK_FOLDSEEK_LOG", str(events))
    script.write_text(f"#!{sys.executable}\n" + textwrap.dedent(r'''
        import json
        import os
        import sys
        from pathlib import Path

        command, *args = sys.argv[1:]
        event = {"command": command, "args": args}
        if command == "lolalign" and args == ["-h"]:
            print("usage: foldseek lolalign --lolalign-multidomain --candidate-seeds --refine-seeds")
        elif command == "createdb":
            stage, db = map(Path, args[:2])
            files = sorted(stage.iterdir())
            event["files"] = {p.name: p.read_text() for p in files}
            # Assign keys independent of order or filename to test the header join.
            offset = 0
            with Path(f"{db}_h").open("wb") as blob, Path(f"{db}_h.index").open("w") as index:
                names = [p.stem for p in reversed(files)]
                if os.environ.get("MOCK_FOLDSEEK_CHAINS") and stage.name == "q_stage":
                    names = [f"{name}_{chain}" for name in names for chain in ("A", "B")]
                for i, name in enumerate(names, 7):
                    data = (name + "\n\0").encode()
                    index.write(f"{i}\t{offset}\t{len(data)}\n")
                    blob.write(data)
                    offset += len(data)
        elif command == "lolalign":
            if "-a" not in args:
                raise SystemExit("lolalign requires -a to write a backtrace")
            if os.environ.get("MOCK_FOLDSEEK_FAIL"):
                print("failed to align the shortlist", file=sys.stderr)
                raise SystemExit(7)
            pref = Path(args[2])
            event["data"] = pref.read_bytes().decode()
            event["index"] = Path(f"{pref}.index").read_text()
            event["dbtype"] = list(Path(f"{pref}.dbtype").read_bytes())
        elif command == "convertalis":
            qdb, tdb, aln, output = map(Path, args[:4])
            columns = args[args.index("--format-output") + 1].split(",")
            seqs = "\tA-DE\tACDE" if columns[-2:] == ["qaln", "taln"] else ""
            qnames, tnames = {}, {}
            for db, names in [(qdb, qnames), (tdb, tnames)]:
                blob = Path(f"{db}_h").read_bytes()
                for line in Path(f"{db}_h.index").read_text().splitlines():
                    key, offset, size = map(int, line.split())
                    names[key] = blob[offset:offset+size].decode().split()[0].strip("\0")
            pref = aln.with_name("pref")
            data = pref.read_bytes()
            with output.open("w") as f:
                for line in Path(f"{pref}.index").read_text().splitlines():
                    qkey, offset, size = map(int, line.split())
                    for match in data[offset:offset+size-1].decode().splitlines():
                        tkey = int(match.split()[0])
                        # Emit duplicate results and give the weaker 0p hit a stronger LoL score.
                        score, prob = (0.6254, 0.9588) if tnames[tkey] == "t1" else (0.4, 0.0214)
                        for s in [0.1, score]:
                            f.write(f"{qnames[qkey]}\t{tnames[tkey]}\t{s:.3E}\t{prob:.4f}\t4\t0.75"
                                    f"\t1\t3\t2\t5\t0.7\t0.6{seqs}\n")
        else:
            raise SystemExit(f"unexpected command: {command}")
        with open(os.environ["MOCK_FOLDSEEK_LOG"], "a") as log:
            print(json.dumps(event), file=log)
    ''').lstrip())
    script.chmod(0o755)
    monkeypatch.setenv("ZEROP_FOLDSEEK_BIN", str(script))

    def read_events():
        return [json.loads(line) for line in events.read_text().splitlines()]

    return script, read_events


@pytest.fixture(scope="module")
def dbs(tmp_path_factory):
    if not _have_mmap_kernel():
        pytest.skip("sw_fast_0p_mmap not built")
    folder = tmp_path_factory.mktemp("lolalign-dbs")
    entries = featurize_files([QUERY_PATH, *TARGET_PATHS], workers=1)
    db = createdb(entries, folder / "raw")
    compressed = createdb(entries, folder / "compressed")
    kernels.run("sw_fast_0p_mmap", ["compressca", compressed, "--verify"])
    Path(f"{compressed}.ca").unlink()
    return db, compressed, entries


@pytest.fixture
def hits_tsv(tmp_path):
    path = tmp_path / "hits.tsv"
    path.write_text(f"query\ttarget\tscore\tlddt\ttm\n{QUERY}\t{UNRELATED}\t20\t0.1\t0.2\n"
                    f"{QUERY}\t{RELATED}\t10\t0.3\t0.4\n")
    return path


def test_foldseek_discovery(mock_foldseek, monkeypatch, tmp_path):
    script, _ = mock_foldseek
    assert lol.find_foldseek_lolalign() == script
    monkeypatch.delenv("ZEROP_FOLDSEEK_BIN")
    monkeypatch.setattr(lol.shutil, "which", lambda name: str(script))
    assert lol.resolve_backend().path == script

    old = tmp_path / "old"
    old.write_text("#!/bin/sh\nprintf 'Unknown command lolalign\\n' >&2\n")
    old.chmod(0o755)
    with pytest.raises(LolAlignNotFound, match="does not support lolalign"):
        lol.find_foldseek_lolalign(old)
    old.write_text("#!/bin/sh\nprintf '%s\\n' '--lolalign-multidomain' >&2\nexit 1\n")
    assert lol.find_foldseek_lolalign(old) == old


def test_foldseek_probe_uses_timeout(monkeypatch, tmp_path):
    exe = tmp_path / "foldseek"

    def timeout(args, *, timeout, **kwargs):
        assert args == [str(exe), "lolalign", "-h"]
        assert timeout == 10
        raise subprocess.TimeoutExpired(args, timeout)

    monkeypatch.setattr(lol.subprocess, "run", timeout)
    with pytest.raises(LolAlignNotFound, match="Could not probe.*timed out"):
        lol.find_foldseek_lolalign(exe)


def test_foldseek_probe_rejects_true():
    with pytest.raises(LolAlignNotFound, match="does not support lolalign"):
        lol.find_foldseek_lolalign("/bin/true")


@pytest.mark.parametrize("command", ("search", "easy-search"))
@pytest.mark.parametrize("args", [
    ["--lolalign-top", "0"], ["--lolalign-multidomain", "0"], ["--lolalign-backend", "auto"],
    ["--foldseek-bin", "executable"], ["--lolalign-lib", "library"],
    ["--lolalign-candidate-seeds", "10"], ["--lolalign-refine-seeds", "0"],
    ["--lolalign-keep-zerop", "raw.tsv"], ["--no-aln-seq"],
])
def test_search_flags_require_lolalign(command, args, capsys):
    with pytest.raises(SystemExit) as exit_info:
        cli.main([command, "q", "t", *args])
    assert exit_info.value.code == 2
    assert f"{args[0]} requires --lolalign" in capsys.readouterr().err


@pytest.mark.parametrize("flag,value", [("top", "-1"), ("candidate-seeds", "0"), ("refine-seeds", "-1")])
@pytest.mark.parametrize("integrated", (True, False))
def test_seed_and_top_validation(flag, value, integrated, capsys):
    if integrated:
        argv = ["search", "q", "t", "--lolalign"]
        flag = f"lolalign-{flag}"
    else:
        argv = ["lolalign", "hits.tsv", "-o", "out.tsv", "--query-db", "q"]
    with pytest.raises(SystemExit) as exit_info:
        cli.main([*argv, f"--{flag}", value])
    assert exit_info.value.code == 2
    assert f"--{flag} must be" in capsys.readouterr().err


@pytest.mark.parametrize("command", ("search", "easy-search"))
@pytest.mark.parametrize("flags,message", [
    ([], "Alternatively, pass --lolalign-lib"),
    (["--lolalign-backend", "foldseek", "--foldseek-bin", "missing"], "Could not probe Foldseek"),
    (["--lolalign-backend", "0p-lib", "--lolalign-lib", "missing"], "shared library does not exist"),
])
def test_unavailable_backend_stops_before_search(command, flags, message, monkeypatch, no_backend, capsys):
    def unexpected(_):
        pytest.fail("search started before LoL-align discovery")

    monkeypatch.setattr(cli, "cmd_search", unexpected)
    monkeypatch.setattr(cli, "cmd_easy_search", unexpected)
    with pytest.raises(SystemExit) as exit_info:
        cli.main([command, "q", "t", "--lolalign", *flags])
    assert exit_info.value.code == 2
    assert message in capsys.readouterr().err


@pytest.mark.parametrize("flags,message", [
    ([], "choose one LoL-align query source"),
    (["--query-db", "q", "--query", "q.pdb"], "choose one LoL-align query source"),
    (["--query-db", "q", "--target", "t.pdb"], "--target requires --query"),
    (["--query", "q.pdb", "--target-fsdb", "tdb"], "--target-fsdb requires --query-fsdb"),
    (["--query-fsdb", "q", "--backend", "0p-lib"], "--query-fsdb requires the foldseek backend"),
])
def test_dedicated_sources_validation(flags, message, capsys):
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["lolalign", "hits.tsv", "-o", "out.tsv", *flags])
    assert exit_info.value.code == 2
    assert message in capsys.readouterr().err


def test_keep_zerop_requires_distinct_output(capsys):
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["search", "q", "t", "--lolalign", "-o", "-", "--lolalign-keep-zerop", "/dev/stdout"])
    assert exit_info.value.code == 2
    assert "must be different destinations" in capsys.readouterr().err


def test_prefilter_layout(tmp_path):
    pref = tmp_path / "pref"
    lol._write_prefilter_db(pref, {8: [100], 3: [9, 12]})
    first, second = b"9\t100\t0\n12\t100\t0\n\0", b"100\t100\t0\n\0"
    assert pref.read_bytes() == first + second
    assert Path(f"{pref}.index").read_text() == f"3\t0\t{len(first)}\n8\t{len(first)}\t{len(second)}\n"
    assert Path(f"{pref}.dbtype").read_bytes() == struct.pack("<I", 7)


def test_read_foldseek_headers(tmp_path):
    db = tmp_path / "fs"
    _write_headers(db, [(9, "second.cif.gz annotated"), (1, "first.pdb")])
    assert lol._read_foldseek_headers(db) == {9: "second.cif.gz", 1: "first.pdb"}
    Path(f"{db}_h.index").write_text("0\t0\t1000\n")
    with pytest.raises(ValueError, match="Invalid Foldseek header record"):
        lol._read_foldseek_headers(db)


def test_mmap_raw_and_d16(dbs):
    raw, compressed, entries = dbs
    with lol.MmapDbReader(raw) as raw_reader, lol.MmapDbReader(compressed) as d16_reader:
        for entry in entries:
            seq, ca = raw_reader.get_seq_ca(entry.name)
            assert seq == entry.seq
            np.testing.assert_array_equal(ca, entry.ca)
            assert ca.dtype == np.float32
            raw_entry = raw_reader.get_entry(entry.name)
            d16_entry = d16_reader.get_entry(entry.name)
            np.testing.assert_array_equal(d16_entry.ca.view(np.uint32), raw_entry.ca.view(np.uint32))
            np.testing.assert_array_equal(d16_entry.feat, raw_entry.feat)
            np.testing.assert_allclose(d16_entry.feat, entry.feat, atol=0.006)
        with pytest.raises(ValueError, match="missing from 0p database"):
            raw_reader.get_seq_ca("missing")


@needs_mmap
def test_mmap_hash_lookup(tmp_path):
    # The first two names have the same 32-bit FNV-1a hash.
    names = ["costarring", "liquid", "d1abaa_", "1abc_A", "1abc_B"]
    entries = []
    for i, name in enumerate(names, 1):
        ca = np.arange(i * 3, dtype=np.float32).reshape(i, 3)
        entries.append(Entry(name, ca, "A" * i, np.ones((i, K.DIM), np.float32),
                             np.zeros(i, np.int32), np.ones(K.TIER0_DIM, np.float32)))
    db = createdb(entries, tmp_path / "db")
    with lol.MmapDbReader(db) as reader:
        assert [reader.find_name(name) for name in names] == list(range(len(entries)))
        assert reader.find_name("missing") is None
        for entry in entries:
            seq, ca = reader.get_seq_ca(entry.name)
            assert seq == entry.seq
            np.testing.assert_array_equal(ca, entry.ca)
        with pytest.raises(ValueError, match="missing from 0p database.*--target-db"):
            reader.get_entry("missing")


@needs_mmap
def test_mmap_d16_jumps_and_crc(tmp_path):
    ca = np.array([[np.nan, 0, 0], [2, 3, 4], [41.23, 42, 43], [41.231, 42.002, 43.003]], dtype=np.float32)
    entry = Entry("edge", ca, "ACDE", np.ones((4, K.DIM), np.float32),
                  np.zeros(4, np.int32), np.ones(K.TIER0_DIM, np.float32))
    db = createdb([entry], tmp_path / "db")
    kernels.run("sw_fast_0p_mmap", ["compressca", db, "--verify"])
    with lol.MmapDbReader(db) as reader:
        seq, decoded = reader.get_seq_ca(entry.name)
        assert seq == entry.seq
        np.testing.assert_array_equal(decoded.view(np.uint32), ca.view(np.uint32))
    meta = Path(f"{db}.meta")
    record = bytearray(meta.read_bytes())
    record[64 + 16] ^= 1
    meta.write_bytes(record)
    with pytest.raises(ValueError, match="DomRec CRC32 mismatch"):
        lol.MmapDbReader(db)


def test_mock_rank_join_cap_stage_and_dedup(mock_foldseek, tmp_path):
    _, events = mock_foldseek
    compressed = tmp_path / f"{UNRELATED}.pdb.gz"
    with gzip.open(compressed, "wt") as f:
        f.write(TARGET_PATHS[1].read_text())
    cif = tmp_path / f"{RELATED}.cif.gz"
    with gzip.open(cif, "wt") as f:
        f.write("data_test\n#\n")
    hits = [HITS[0], Hit(QUERY, UNRELATED, 1.0), HITS[1], Hit(QUERY, "not-staged", 1.0)]
    result = lolalign_hits(hits, query_paths=QUERY_PATH, target_paths=tmp_path, top=2,
                           multidomain=0, candidate_seeds=12, refine_seeds=0, threads=2)
    assert [r.target for r in result] == [RELATED, UNRELATED]
    assert all(isinstance(r, LolAlignHit) for r in result)
    assert [(r.lol_score, r.lol_prob, r.zerop_score, r.zerop_lddt, r.zerop_tm) for r in result] == [
        (0.6254, 0.9588, 10.0, 0.3, 0.4), (0.4, 0.0214, 20.0, 0.1, 0.2),
    ]
    _, query, target, align, convert = events()
    assert query["files"] == {"q0.pdb": QUERY_PATH.read_text()}
    assert target["files"] == {"t0.pdb": TARGET_PATHS[1].read_text(), "t1.cif": "data_test\n#\n"}
    assert align["args"][4:] == ["--lolalign-multidomain", "0", "--candidate-seeds", "12",
                                 "--refine-seeds", "0", "-a", "--threads", "2", "-v", "1"]
    assert align["dbtype"] == [7, 0, 0, 0]
    assert align["data"] == "8\t100\t0\n7\t100\t0\n\0"
    assert convert["args"][4:6] == ["--format-output",
                                   "query,target,evalue,bits,alnlen,fident,qstart,qend,tstart,tend,lddt,alntmscore,qaln,taln"]


def test_foldseek_db_source_warns_and_defaults_target(mock_foldseek, hits_tsv, tmp_path, capsys):
    _, events = mock_foldseek
    prefix = tmp_path / "prebuilt"
    _write_headers(prefix, [(52, f"{QUERY}.ent.gz original query"), (14, f"{RELATED}.CIF")])
    cli.main(["lolalign", str(hits_tsv), "-o", "-", "--query-fsdb", str(prefix), "--threads", "2"])
    captured = capsys.readouterr()
    rows = _tsv(captured.out)
    assert len(rows) == 1 and rows[0]["target"] == RELATED
    assert list(rows[0]) == HEADER
    assert rows[0]["zerop_lddt"] == "0.3"
    assert UNRELATED in captured.err and "missing" in captured.err and "--target-fsdb" in captured.err
    assert [evt["command"] for evt in events()] == ["lolalign", "lolalign", "convertalis"]
    assert events()[1]["index"] == "52\t0\t10\n"
    with pytest.raises(ValueError, match=f"Zero shortlisted pairs.*{UNRELATED}.*--target-fsdb"):
        lolalign_hits([HITS[0]], query_fsdb=prefix)


def test_foldseek_joins_chain_keys_to_one_structure(mock_foldseek, monkeypatch):
    _, events = mock_foldseek
    monkeypatch.setenv("MOCK_FOLDSEEK_CHAINS", "1")
    hit, = lolalign_hits([HITS[0]], query_paths=QUERY_PATH, target_paths=TARGET_PATHS)
    assert (hit.query, hit.target, hit.lol_score) == (QUERY, UNRELATED, 0.4)
    assert events()[3]["index"] == "7\t0\t9\n8\t9\t9\n"


def test_prebuilt_matches_exact_before_stripped_and_breaks_ties(mock_foldseek, tmp_path):
    prefix = tmp_path / "prebuilt"
    _write_headers(prefix, [(11, "q"), (14, "t"), (3, "t.pdb"), (42, "b.gz")])
    hits = [Hit("q", "t", 1.0), Hit("q", "b", 2.0), Hit("q", "t", 0.5), Hit("b", "q", 3)]
    rows = lolalign_hits(hits, query_fsdb=prefix, top=0)
    assert [(r.query, r.target, r.zerop_score) for r in rows] == [("q", "b", 2.0), ("q", "t", 1.0), ("b", "q", 3)]


def test_prebuilt_groups_chain_headers(mock_foldseek, tmp_path):
    _, events = mock_foldseek
    qdb, tdb = tmp_path / "qdb", tmp_path / "tdb"
    _write_headers(qdb, [(10, "1abc_A"), (20, "1abc_B"), (30, "1abc2_A")])
    _write_headers(tdb, [(3, "d1abaa_"), (5, "d1abaa__A"), (6, "with_underscore_A"),
                         (8, "with_underscore_B"), (9, "with_other_A")])
    hits = [Hit("1abc", "with_underscore", 1.0), Hit("1abc", "d1abaa_", 2.0)]
    rows = lolalign_hits(hits, query_fsdb=qdb, target_fsdb=tdb)
    assert [(r.query, r.target) for r in rows] == [("1abc", "d1abaa_"), ("1abc", "with_underscore")]
    assert events()[1]["data"].split("\0") == ["6\t100\t0\n8\t100\t0\n3\t100\t0\n"] * 2 + [""]


def test_foldseek_nonzero_exit_reaches_cli(mock_foldseek, hits_tsv, monkeypatch, capsys):
    monkeypatch.setenv("MOCK_FOLDSEEK_FAIL", "1")
    with pytest.raises(SystemExit, match="LoL-align: Foldseek lolalign failed \\(exit 7\\): failed to align the shortlist"):
        cli.main(["lolalign", str(hits_tsv), "--query", str(DATA), "-o", "-"])
    assert capsys.readouterr().out == ""


def test_no_aln_seq_omits_foldseek_columns(mock_foldseek, hits_tsv, capsys):
    _, events = mock_foldseek
    cli.main(["lolalign", str(hits_tsv), "--query", str(DATA), "--no-aln-seq", "-o", "-"])
    args = events()[-1]["args"]
    assert args[args.index("--format-output") + 1] == (
        "query,target,evalue,bits,alnlen,fident,qstart,qend,tstart,tend,lddt,alntmscore"
    )
    rows = _tsv(capsys.readouterr().out)
    assert len(rows) == 2
    assert list(rows[0]) == HEADER[:-2]


@needs_mmap
def test_dedicated_cli_mmap(mock_foldseek, dbs, hits_tsv, capsys):
    _, events = mock_foldseek
    cli.main(["lolalign", str(hits_tsv), "-o", "/dev/stdout", "--query-db", str(dbs[1]),
              "--no-aln-seq", "--top", "1", "--threads", "2"])
    rows = _tsv(capsys.readouterr().out)
    assert list(rows[0]) == HEADER[:-2]
    assert [r["target"] for r in rows] == [UNRELATED]
    assert [evt["command"] for evt in events()] == ["lolalign", "createdb", "createdb", "lolalign", "convertalis"]
    for event in events()[1:3]:
        assert len(event["files"]) == 1
        pdb = next(iter(event["files"].values()))
        assert pdb.endswith("TER\nEND\n")
        assert {line[12:16].strip() for line in pdb.splitlines() if line.startswith("ATOM")} == {"CA"}


def test_dedicated_cli_raw(mock_foldseek, hits_tsv, tmp_path):
    out = tmp_path / "out.tsv"
    cli.main(["lolalign", str(hits_tsv), "-o", str(out), "--query", str(DATA), "--top", "0"])
    assert {row["target"] for row in _tsv(out.read_text())} == {RELATED, UNRELATED}


def test_missing_raw_target_has_source_hint(mock_foldseek):
    with pytest.raises(ValueError, match="missing from the supplied source.*unknown.*--target"):
        lolalign_hits([Hit(QUERY, "unknown", 1)], query_paths=QUERY_PATH, target_paths=DATA)


@needs_mmap
def test_search_cli_lolalign_keeps_original(mock_foldseek, dbs, tmp_path, capsys):
    out = tmp_path / "original" / "hits.tsv"
    cli.main(["search", str(dbs[0]), str(dbs[1]), "--lolalign", "--topk", "3", "--threads", "2",
              "--rescore3d", "off", "--lolalign-top", "1", "--lolalign-keep-zerop", str(out),
              "--no-aln-seq", "-o", "-"])
    rows = _tsv(capsys.readouterr().out)
    original = [line.split("\t") for line in out.read_text().splitlines()]
    originals = {(q, t): float(score) for q, t, score in original}
    assert len(original) > len(rows) == 3
    assert list(rows[0]) == HEADER[:-2]
    assert all(r["zerop_lddt"] == r["zerop_tm"] == "" for r in rows)
    assert all(float(r["zerop_score"]) == originals[r["query"], r["target"]] for r in rows)


@needs_mmap
def test_easy_search_cli_stages_full_atoms(mock_foldseek, tmp_path):
    _, events = mock_foldseek
    output = tmp_path / "lol.tsv"
    cli.main(["easy-search", str(QUERY_PATH), *map(str, TARGET_PATHS), "--lolalign", "-o", str(output),
              "--rescore3d", "on", "--workers", "1", "--threads", "2", "--tmp", str(tmp_path)])
    rows = _tsv(output.read_text())
    assert len(rows) == 2 and all(r["zerop_lddt"] and r["zerop_tm"] for r in rows)
    qstage = events()[1]
    assert list(qstage["files"].values()) == [QUERY_PATH.read_text()]
    assert Path(qstage["args"][0]).parent.parent == tmp_path
    assert not Path(qstage["args"][0]).exists()


def test_info_reports_backends(mock_foldseek, capsys, monkeypatch):
    script, _ = mock_foldseek
    cli.main(["info"])
    assert json.loads(capsys.readouterr().out)["lolalign"] == {
        "foldseek": str(script), "foldseek_has_lolalign": True,
        "lolalign_lib": None, "available_backends": ["foldseek"],
    }
    monkeypatch.setenv("ZEROP_FOLDSEEK_BIN", str(script.with_name("missing")))
    assert not lol.detect_lolalign()["foldseek_has_lolalign"]


def test_empty_shortlist_writes_header(mock_foldseek, tmp_path):
    _, events = mock_foldseek
    out = tmp_path / "out"
    assert lolalign_hits([], out, query_paths="unused.pdb") == []
    assert out.read_text().split() == HEADER
    assert len(events()) == 1


def _lib_entry(name, ca, seq):
    feat = np.zeros((len(seq), K.DIM), dtype=np.float32)
    feat[:, 0] = 1
    return Entry(name, np.array(ca, np.float32), seq, feat, np.zeros(len(seq), np.int32))


def _array_at(address, ctype, length):
    return np.ctypeslib.as_array((ctype * length).from_address(address))


@pytest.fixture
def fake_library(tmp_path, monkeypatch, no_backend):
    library = tmp_path / "liblol.so"
    library.touch()
    fns = {}

    def load(path):
        assert path == str(library)
        from types import SimpleNamespace
        return SimpleNamespace(**fns)

    monkeypatch.setattr(lol.ctypes, "CDLL", load)
    return library, fns


def test_library_discovery(fake_library, monkeypatch):
    library, symbols = fake_library
    monkeypatch.setenv("ZEROP_LOLALIGN_LIB", str(library))
    with pytest.raises(LolAlignNotFound, match="must export"):
        lol.find_lolalign_lib()
    symbols[lol._SCORE_SYMBOL] = lambda *args: None
    assert lol.find_lolalign_lib() == library
    assert lol.resolve_backend().name == "0p-lib"
    assert lol.detect_lolalign()["available_backends"] == ["0p-lib"]
    with pytest.raises(LolAlignNotFound, match="does not exist"):
        lol.find_lolalign_lib(library.with_name("missing"))


def test_scores_only_abi_and_feature_prefix(fake_library, tmp_path):
    library, symbols = fake_library
    prefix = tmp_path / "features"
    q = _lib_entry("q", [[0, 0, 0], [2, 1, 0], [4, 0, 0]], "ARN")
    t = _lib_entry("t", [[0, 0, 0], [2, 0, 0]], "DC")
    write_set(prefix, [q, t])

    def score(nqueries, qids, offsets, tids, xp, yp, zp, aap, gp, lengths, b62,
              p_pos, q_neg, mode, p1, p2, p3, seeds, refine, csls, orient, aa_weight, md, scores):
        assert nqueries == 2
        intview = lambda p, n: _array_at(p, ctypes.c_int, n)
        floatview = lambda p, n: _array_at(p, ctypes.c_float, n)
        assert intview(qids, 2).tolist() == [0, 1]
        assert intview(offsets, 3).tolist() == [0, 1, 2]
        assert intview(tids, 2).tolist() == [1, 0]
        assert intview(lengths, 2).tolist() == [3, 2]
        assert (p_pos, q_neg, mode, p1, p2, p3, seeds, refine, csls, orient, aa_weight, md) == (
            55, 1, 0, 0.0, 0.0, 0.0, 5, 0, 0.0, 0.0, 0.75, 0,
        )
        assert floatview(xp[0], 3).tolist() == [0, 2, 4]
        assert floatview(yp[0], 3).tolist() == [0, 1, 0]
        assert floatview(zp[0], 3).tolist() == [0, 0, 0]
        assert intview(aap[1], 2).tolist() == [3, 4]
        expected = np.stack([np.full(2, math.sqrt(55)), np.full(2, math.sqrt(20))], axis=1)
        np.testing.assert_allclose(floatview(gp[1], 112).reshape(2, 56)[:, [0, 55]], expected)
        inc = Path(__file__).resolve().parents[1] / "cpp" / "blosum62.inc"
        matrix = [int(x) for line in inc.read_text().splitlines()[1:]
                  for x in line.strip().strip("{},").split(",")]
        np.testing.assert_array_equal(floatview(b62, 400), matrix)
        floatview(scores, 2)[:] = [0.625, 0.375]

    symbols[lol._SCORE_SYMBOL] = score
    output = tmp_path / "scores.tsv"
    result = lolalign_hits([Hit("q", "t", 20), Hit("t", "q", 10)], output, query_paths=prefix,
                           lolalign_lib=library, candidate_seeds=5, refine_seeds=0, multidomain=0, aa_weight=0.75)
    assert [r.lol_score for r in result] == [0.625, 0.375]
    assert _tsv(output.read_text())[0] == dict(zip(HEADER, ["q", "t", "0.625", "", "20"] + [""] * 12))


def test_path_abi_reconstructs_gaps_and_exact_geometry(fake_library, tmp_path):
    library, symbols = fake_library
    q = _lib_entry("q", [[30, 1, 2], [0, 0, 0], [25, 0, 0], [4, 0, 0], [4, 3, 0]], "GARCD")
    t = _lib_entry("t", [[1, 3, 2], [1, 7, 2], [1, 8, 2], [-2, 7, 2]], "ACEF")

    def align(*args):
        scores, offsets, qpath, tpath, lengths = args[-5:]
        assert _array_at(offsets, ctypes.c_int, 2).tolist() == [0, 4]
        _array_at(scores, ctypes.c_float, 1)[0] = 0.5
        _array_at(qpath, ctypes.c_int, 4)[:3] = [1, 3, 4]
        _array_at(tpath, ctypes.c_int, 4)[:3] = [0, 1, 3]
        _array_at(lengths, ctypes.c_int, 1)[0] = 3

    symbols[lol._PATH_SYMBOL] = align
    output = tmp_path / "path.tsv"
    hit, = lolalign_hits([Hit("q", "t", 20)], output, query_entries=[q], target_entries=[t],
                         backend="0p-lib", lolalign_lib=library)
    assert (hit.qaln, hit.taln, hit.alnlen, hit.fident) == ("ARC-D", "A-CEF", 5, 0.4)
    assert (hit.qstart, hit.qend, hit.tstart, hit.tend) == (2, 5, 1, 4)
    assert hit.lddt == 1.0
    assert hit.tm_score == pytest.approx(3 / len(q.seq))


def test_lddt_thresholds_and_unaligned_query_neighbor():
    query = np.array([[0, 0, 0], [2, 0, 0], [1, 0, 0]], dtype=np.float32)
    target = np.array([[0, 0, 0], [3, 0, 0]], dtype=np.float32)
    path = np.array([0, 1])
    lddt, _ = lol._lddt_and_tm(query, target, path, path)
    assert lddt == 0.25  # Two of the four thresholds pass, and one of two neighbors is aligned.


@pytest.mark.parametrize("shared_source", [True, False], ids=["shared", "separate"])
@pytest.mark.parametrize("all_skipped", [False, True], ids=["mixed", "all-skipped"])
def test_library_skips_oversized_pairs(fake_library, capsys, tmp_path, shared_source, all_skipped):
    library, symbols = fake_library
    q = _lib_entry("q", [[0, 0, 0]], "A")
    t = _lib_entry("t", np.zeros((2048, 3)), "A" * 2048)
    long_q = _lib_entry("long-q", np.zeros((2049, 3)), "A" * 2049)
    long_t = _lib_entry("long-t", np.zeros((2049, 3)), "A" * 2049)
    sources = (dict(query_entries=[q, t, long_q, long_t]) if shared_source
               else dict(query_entries=[q, long_q], target_entries=[t, long_t]))
    hits = [Hit("long-q", "t", 1), Hit("q", "long-t", 2), Hit("long-q", "long-t", 3)]
    if not all_skipped:
        hits.append(Hit("q", "t", 4))

    def score(nqueries, qids, offsets, tids, xp, yp, zp, aap, gp, lengths, *args):
        assert not all_skipped
        assert nqueries == 1
        assert _array_at(qids, ctypes.c_int, 1).tolist() == [0]
        assert _array_at(offsets, ctypes.c_int, 2).tolist() == [0, 1]
        assert _array_at(tids, ctypes.c_int, 1).tolist() == [1]
        assert _array_at(lengths, ctypes.c_int, 2).tolist() == [1, 2048]
        _array_at(args[-1], ctypes.c_float, 1)[0] = 0.625

    symbols[lol._SCORE_SYMBOL] = score
    output = tmp_path / "out.tsv"
    result = lolalign_hits(hits, output, **sources, lolalign_lib=library)
    warning = capsys.readouterr().err
    assert "skipped 3 pair(s) involving chains over 2048 residues" in warning
    assert "1 oversized query chain(s), 1 oversized target chain(s)" in warning
    if all_skipped:
        assert result == []
        assert output.read_text().split() == HEADER
    else:
        assert [(h.query, h.target, h.lol_score) for h in result] == [("q", "t", 0.625)]


@pytest.mark.parametrize("cpu_count,threads,expected", [(8, None, 8), (None, None, 1), (8, 2, 2)])
def test_library_thread_count(fake_library, monkeypatch, cpu_count, threads, expected):
    library, symbols = fake_library
    monkeypatch.setattr(lol.os, "cpu_count", lambda: cpu_count)
    calls = []
    symbols["omp_get_max_threads"] = lambda: 4

    def set_threads(count):
        calls.append(count)

    symbols["omp_set_num_threads"] = set_threads
    symbols[lol._SCORE_SYMBOL] = lambda *args: None
    q = _lib_entry("q", [[0, 0, 0]], "A")
    lolalign_hits([Hit("q", "q", 1)], query_entries=[q], lolalign_lib=library, threads=threads)
    assert calls == [expected, 4]


@needs_mmap
def test_easy_search_lib_reuses_entries(fake_library, monkeypatch, tmp_path):
    library, symbols = fake_library
    symbols[lol._SCORE_SYMBOL] = lambda *args: None

    def unexpected(*args, **kwargs):
        pytest.fail("LoL-align featurized structures again")

    monkeypatch.setattr(lol, "featurize_files", unexpected)
    out = tmp_path / "out.tsv"
    cli.main(["easy-search", str(QUERY_PATH), *map(str, TARGET_PATHS), "--lolalign",
              "--lolalign-lib", str(library), "--threads", "2", "--workers", "1", "-o", str(out)])
    assert {r["target"] for r in _tsv(out.read_text())} == {RELATED, UNRELATED}


@pytest.mark.parametrize("backend,env", [("foldseek", "ZEROP_FOLDSEEK_BIN"), ("0p-lib", "ZEROP_LOLALIGN_LIB")])
@pytest.mark.parametrize("multidomain", [0, 1], ids=["md0", "md1"])
@pytest.mark.parametrize("source", ["raw-ent", pytest.param("ca-d16", marks=needs_mmap)])
def test_live_lolalign(backend, env, multidomain, source, request, tmp_path, monkeypatch):
    if not os.environ.get(env):
        pytest.skip(f"set {env} to run the live {backend} integration tests")
    if source == "raw-ent":
        sources = dict(query_paths=[QUERY_PATH], target_paths=TARGET_PATHS)
    else:
        _, compressed, _ = request.getfixturevalue("dbs")
        sources = dict(query_db=compressed, target_db=compressed)
    calls = []
    if backend == "foldseek":
        run_foldseek = lol._run_foldseek

        def record_command(exe, command, *args):
            calls.append((command, args))
            run_foldseek(exe, command, *args)

        monkeypatch.setattr(lol, "_run_foldseek", record_command)
    output = tmp_path / "aligned.tsv"
    results = lolalign_hits(HITS, output, **sources, backend=backend, multidomain=multidomain,
                            threads=2, workers=1, tmp=tmp_path)
    assert [r.target for r in results] == [RELATED, UNRELATED]
    assert results[0].lol_score > results[1].lol_score
    if backend == "foldseek":
        args, = (args for command, args in calls if command == "lolalign")
        assert "-a" in args
        assert any(h.query != h.target and 0.0 < h.lol_prob < 1.0 and h.qaln and h.taln for h in results)
    for hit in results:
        assert math.isfinite(hit.lol_score)
        assert hit.qaln and hit.taln and ("-" in hit.qaln or "-" in hit.taln)
        assert len(hit.qaln) == len(hit.taln) == hit.alnlen
        assert 0.0 <= hit.fident <= 1.0
        assert math.isfinite(hit.lddt) and 0.0 <= hit.lddt <= 1.05
        assert math.isfinite(hit.tm_score) and 0.0 <= hit.tm_score <= 1.05
        if backend == "foldseek":
            assert 0.0 <= hit.lol_prob <= 1.0
        else:
            assert hit.lol_prob is None
    assert output.read_text().splitlines()[0].split("\t") == HEADER
