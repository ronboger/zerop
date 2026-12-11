# zerop: zero-parameter protein structure search (0p)

**Live web search:** [**https://0psearch.com**](https://0psearch.com) (SCOPe40, CATH S40, PDB50, and AFDB-Clusters 2.0M in the browser)
**Preprint:** Boger & Doudna, *bioRxiv* (2026), [doi:10.64898/2026.12.03.771265](https://doi.org/10.64898/2026.12.03.771265)

![Overview of 0p zero-parameter protein structure search](docs/fig1_overview.png)

`zerop` searches protein structures using a closed-form, zero-parameter biophysical model with zero learned neural weights, zero discrete structural codebooks, and zero corpus-fitted descriptor statistics:

1. **55D per-residue descriptor** (`ca_reflect`). Gaussian-weighted invariants of the 4 nearest
   non-adjacent residues, selected by reflecting each residue's two Cα neighbors' midpoint through Cαᵢ,
   `2*CA[i] - 0.5*(CA[i-1] + CA[i+1])`. The invariants are standardized against an unstructured
   3D Gaussian-polymer null (Jacobson-Stockmayer loop closure, with numerical radial moments
   evaluated on a fixed 2,049-point grid).
2. **512D domain vector.** Fixed, untrained chain pooling (mean, lag covariances, Fourier
   position moments, quadratic kernel) with seed-77 deterministic random projections. Cosine
   similarity on these vectors is the Stage-1 prefilter (exact inner product by default, or
   optional gallery-trained FAISS IVF with `e-means` centroids).
3. **Affine-gap Smith-Waterman** with fixed constants: substitution `55*cos - 20`
   (+ `1.4*BLOSUM62` in the primary configuration), gap open `21.0`, extend `2.1`, `csls = 0.0`,
   window-40 amino-acid composition bias, and reverse-query decoy subtraction (`fwd - rev`).
   Optionally the score is multiplied by `sqrt(LDDT * TM)` on the alignment (`--rescore3d`,
   the paper's primary configuration).
4. **Optional calibration.** Conformal risk control (`fnr_crc_threshold`), Learn-then-Test FDR
   thresholds, exact point-wise (`venn_abers_point`) and interpolated (`SVALookup`) Simplified
   Venn-Abers (SVA) calibration, with shipped SCOPe40 and CATH S40 lookup tables.
5. **Multimer and multi-domain scoring.** Standalone Foldseek-free Hungarian matched-subunit
   density scoring (`zerop multimer`) and two-pass mask-and-realign Smith-Waterman
   (`sw_gotoh_iter2`).

The C++ kernels use AVX2/FMA/F16C SIMD (`fp16` Stage-1 512D vectors, `int8` on-disk gallery
descriptors, Farrar striped `int16` SW, `mmap` databases, plus optional `--vec3d` AVX2+FMA
vectorized LDDT/TM rescoring).

## What "zero-parameter" means

The 55D residue descriptor, 512D domain vector, and base Smith-Waterman alignment score contain
**zero trained neural-network weights, zero learned structural codebooks, and zero empirical
corpus standardization moments**. Discrete architectural choices (`K = 4` neighbors, the 55D
basis, and the 512D pooling layout) were selected on SCOPe40 development panels (250 and 999
queries; the 999-query `q1000` split) and CATH S40 (1,000 queries), leaving 10,203 held-out
SCOPe40 queries strictly unseen during development. Two optional downstream modules fit to external data when enabled:
(i) FAISS IVF centroids (`zerop index --kind ivf`), trained unsupervised on the target gallery's
512D vectors, and (ii) optional calibration layers: Stage-1 conformal risk-control cutoffs
fitted on fold-disjoint calibration clusters, and Stage-2 Simplified Venn-Abers (SVA) lookup
tables (`src/zerop/data/sva/`), fitted on `ca_reflect` scores from the SCOPe40 `q1000` and CATH S40
development panels and evaluated at query time by linear interpolation (`zerop calibrate`).
Each panel has tables for amino-acid weights 1.4 (`*_aa14`) and 0.0 (`*_aa00`).

## Requirements

* Linux x86-64 with AVX2, FMA, and F16C (Intel Haswell/Broadwell or newer, AMD Zen or newer)
* C++17 compiler with OpenMP (GCC >= 9 or Clang >= 10), CMake >= 3.16
* Python >= 3.9 with NumPy. Optional extras: `faiss-cpu >= 1.16` (indexing, `e-means`),
  `scipy` (Hungarian matching), `gemmi` (mmCIF input).

## Build and install

```bash
cmake -S . -B build              # add -DZEROP_ARCH=native to tune for the local CPU
cmake --build build -j           # kernels are written to ./bin
pip install -e ".[test]"         # or ".[all]" for FAISS, SciPy, gemmi
python -m pytest                 # smoke test (about 3 s)
```

The Python package finds the kernels in `$ZEROP_BIN`, then in `<repo>/bin`, then on `PATH`.
`zerop info` shows which kernels it found and whether 3D rescoring is available (always true for
these builds).

### 3D rescoring (`--rescore3d`)

The paper's primary score multiplies by `sqrt(LDDT * TM)`. Both metrics are built into every
CPU and GPU binary, with no external dependency. TM-score (`cpp/zerop_tm_mit.h`, and its CUDA
counterpart in `cpp/sw_fast_0p_gpu.cu`) is an independent MIT implementation of Horn (1987)
quaternion superposition and the Zhang & Skolnick (2004, 2005) TM-score search over the fixed
Smith-Waterman alignment. It contains no TM-align or Foldseek code. `zerop search` (default
`--rescore3d auto`) uses it automatically. The shipped SVA calibration tables apply to the
default 2-pass `--rescore3d` scores (not `--vec3d` or `--tm-fast1`).

## Quick start

```bash
# all-vs-all over a folder of PDB/mmCIF files
zerop easy-search my_structs/ my_structs/ -o hits.tsv

# reusable databases (use --rescore3d on for paper primary scores and calibration)
zerop createdb gallery/ -o db/gallery
zerop createdb queries/ -o db/queries
zerop search db/queries db/gallery -o hits.tsv --topk 1000 --rescore3d on

# optional operating modes: structure-only, fast 1-pass TM, forward-only SW, or conformal Stage-1 cutoff
zerop search db/queries db/gallery -o hits_struct.tsv --aa-weight 0.0 --rescore3d on
zerop search db/queries db/gallery -o hits_fast.tsv --topk 500 --rescore3d on --tm-fast1
zerop search db/queries db/gallery -o hits_fwd.tsv --no-rev --rescore3d off
zerop search db/queries db/gallery -o hits_crc.tsv --stage1-thresh 0.25 --rescore3d on

# calibrated probabilities (requires hits scored with --rescore3d on)
zerop calibrate hits.tsv -o hits.calibrated.tsv --table scope_aa14

# optional FAISS index of the 512D vectors (exact flat, or gallery-trained IVF with e-means)
zerop featurize gallery/ -o feats/gallery
zerop index feats/gallery -o gallery.ivf.faiss --kind ivf --nlist 256

# complexes: standalone Foldseek-free Hungarian matched-subunit density score
zerop multimer query_complex.pdb target1.pdb target2.pdb
```

`zerop multimer` computes a standalone Foldseek-free length-normalized Hungarian matched-subunit
density score (requires `scipy`). To reproduce the rigid-body `scoremultimer` rows in
Supplementary Table S6a (Block A stock `avgTM` and Block B matched-subunit rescoring over rigid
assignments), use `benchmarks/paper_repro/core/run_0p_via_scoremultimer.py` and
`benchmarks/paper_repro/multimer_v2/` with Foldseek installed.

Hit TSV columns: `query  target  score  [lddt  tm]` (formatted directly by `sw_fast_0p_mmap`
using `%.6g`). The last two appear only with `--rescore3d`.
For each query, the engine skips the target with the **same name** (the benchmark convention for
all-vs-all runs). Pass `--no-exclude-self` to `sw_fast_0p_mmap` or give query entries distinct
names if you want self-hits.

Rebuild feature sets and search databases generated before the `ca_reflect` port from their
source structures with `zerop featurize` or `zerop createdb`.

### LoL-align on top of 0p

Add `--lolalign` to `easy-search` or `search` to re-rank the first 100 hits per
query by LoL score. Set `--lolalign-top 0` to align every reported hit and
`--lolalign-keep-zerop` to save the original hits TSV. Foldseek uses the original
structures in `easy-search` and Cα traces when given 0p mmap databases. If
Foldseek splits a structure into chains, the highest-scoring chain pair is reported.

```bash
zerop easy-search tests/data/d1abaa_.ent tests/data/ --lolalign \
  --lolalign-backend foldseek --lolalign-keep-zerop hits.tsv -o aligned.tsv

zerop createdb tests/data/ -o scope
zerop search scope scope --lolalign --lolalign-top 20 -o scope-aligned.tsv

# Re-rank an existing 0p shortlist. The target source defaults to the query source.
zerop lolalign hits.tsv --query tests/data/ --backend foldseek --top 0 -o -
```

Use `--lolalign-fnr` to select pairs by a conformal false-negative rate (FNR)
target on Stage-2 scores. The default `sfam_excl` targets pairs in the same
superfamily but different families. `fold_excl` targets pairs in the same fold
but different superfamilies. On CATH, these correspond to same Homology across
S35 groups and same Topology across Homology groups, respectively. The inclusive
levels `superfamily` and `fold` include all pairs at the selected level.

```bash
zerop easy-search tests/data/d1abaa_.ent tests/data/ --rescore3d on --lolalign \
  --lolalign-fnr 0.20 -o sfam-aligned.tsv
zerop easy-search tests/data/d1abaa_.ent tests/data/ --rescore3d on --lolalign \
  --lolalign-fnr 0.30 --lolalign-level fold_excl -o fold-aligned.tsv
zerop easy-search tests/data/d1abaa_.ent tests/data/ --rescore3d on --lolalign \
  --lolalign-min-prob 0.25 -o sva-aligned.tsv
zerop easy-search tests/data/d1abaa_.ent tests/data/ --rescore3d on --lolalign \
  --lolalign-min-score 175 -o score-aligned.tsv
```

FNR selection uses the largest certified grid point at or below the requested
target. It defaults Stage 1 to `--topk 4096` to match the calibration runs. An
explicit `--topk` or `--stage1-thresh` changes that search regime. The default
SCOPe calibration table follows `--aa-weight` (1.4 or 0.0). Use
`--lolalign-table cath_aa14` or `cath_aa00` for the corresponding CATH table.

`--lolalign-min-prob` applies an inclusive Venn-Abers (SVA) probability floor.
It defaults to `fold`. The `fold_excl` and `sfam_excl` spellings use the same
inclusive probabilities as `fold` and `superfamily`, respectively. FNR and SVA
selection expect hits from `--rescore3d on`. Use `--lolalign-min-score` to apply
your own Stage-2 score cutoff. Choose one of these selectors or `--lolalign-top`.
For cutoff selection, `--lolalign-min-k` can fill the shortlist with the highest
scoring hits. `--lolalign-max-k` caps the shortlist per query and relaxes the
unclipped CRC bound if it removes hits. For `zerop lolalign`, use the same flags
without the `lolalign-` prefix (with `--force` in place of `--lolalign-force-cal`).

Foldseek with `lolalign` is an optional external GPL-3.0 tool. Install it separately
from MIT-licensed `zerop`. Put Foldseek on `PATH`, set `ZEROP_FOLDSEEK_BIN`, or pass
`--foldseek-bin`. Use `--query-fsdb` and
`--target-fsdb` with the standalone command to reuse prebuilt Foldseek databases.

Choose `--lolalign-backend 0p-lib` in search or `--backend 0p-lib` in
`zerop lolalign` to use the optional advanced backend for continuous 55D 0p
descriptors. Compile a shared library separately that exposes the continuous
55D 0p unary C ABI. See [the ctypes signature](src/zerop/lolalign.py) in
`_lib_hits` for `run_lol_var_lorentz_t548_path_omp` (scores and paths) and
`run_lol_var_lorentz_t548_omp` (scores only). Pass its path with
`--lolalign-lib` or set `ZEROP_LOLALIGN_LIB`. The `auto` backend selects
`0p-lib` when either is set and selects Foldseek otherwise. Run `zerop info`
to see the available backends.

```bash
zerop lolalign hits.tsv --query-db scope --backend 0p-lib \
  --lolalign-lib /path/to/your/library.so --multidomain 1 -o continuous.tsv
```

The TSV keeps the original `zerop_score`, `zerop_lddt` and `zerop_tm`. It also
reports the LoL score, alignment metrics and gapped sequences when available.
With Foldseek, `tm_score` is Foldseek's `alntmscore`, and `lol_prob` is the LoL
probability. With `0p-lib`, `tm_score` is a query-normalized, single-pass Kabsch
TM-score when the library returns an alignment path. The `--aa-weight` option
forwards its BLOSUM62 weight to `0p-lib`. This backend skips pairs involving
chains longer than 2048 residues. Use `--no-aln-seq` to omit the two gapped
sequence columns.

### GPU search (optional CUDA)

Build the standalone CUDA Stage-1 + fused Stage-2 SW engine (`sw_fast_0p_gpu`) with CMake or `make gpu` (MIT-licensed, zero Foldseek dependency; CPU-only builds do not require CUDA):

```bash
# CMake (default architectures: sm_75, sm_86, sm_90)
cmake -S . -B build -DZEROP_WITH_CUDA=ON && cmake --build build --target sw_fast_0p_gpu

# Or direct nvcc convenience target
make gpu                           # override CUDA_HOME=/path/to/cuda if needed

# Search existing 0PDBv4 databases directly (top-k or --dense)
bin/sw_fast_0p_gpu search db/queries db/gallery hits_gpu.tsv \
  --topk 1000 --max-out 1000 --aa-weight 1.4 --rev --comp-bias --csls 0.0 --gpu 0
```

- **Residency vs. streaming:** Reads existing `0PDBv4` prefixes directly. Automatically keeps the gallery fully resident in VRAM when it fits (e.g. AFDB Cluster 2M, `2.03M` proteins / `39.5 GB`, loads warm in `1.5 s` via async double-buffered staging and runs at **`213–238 GCUPS`** on 1× H200 using fused `mma.sync.m16n8k32` INT8 Tensor Core + Hopper DPX `s16x2` SW, with `0.8 ms/query` Stage-1) and streams unique admitted targets on smaller GPUs (11–24 GB, `37.6 GCUPS` on RTX 2080 Ti).
- **Multi-GPU & all-vs-all flags:** Supports `--dense` (batched, Stage-1-free when `--sort-hits 1`), `--shard-id I --num-shards S` for linear multi-GPU sharding, `--prune-rev` (exact reverse pruning when `--max-out M > 0`), and `--kernel auto|v1|v2`.
- **Exact parity:** Uses FP16-input, FP32-accumulated `cublasGemmEx` by default; pass `--exact-stage1` to reproduce CPU AVX2 horizontal reduction order for strict boundary-tie parity. Verify byte-identical TSV parity with `tests/verify_gpu_parity.py --strict-exact` (and Hopper MMA/DPX unit tests with `tests/test_v2_mma_dpx.cu`).

### Python API

```python
from zerop import read_structure, featurize, domain_vector
b = read_structure("1abc.pdb")          # N/CA/C backbone, sequence, segment ids
X = featurize(b.bb, b.seg)              # (L, 55) float32, unit rows (zero at chain termini)
v = domain_vector(X, b.seg)             # (512,) float32 unit vector

from zerop.search import featurize_files, createdb, search
ents = featurize_files(["a.pdb", "b.pdb"])
db = createdb(ents, "db/ab")
hits = search(db, db)                    # list of Hit(query, target, score, lddt, tm)

from zerop.calibrate import venn_abers_point, fnr_crc_threshold, ltt_fdr_threshold, SVALookup
# Primary paper conformal risk control uses fold-cluster units with no k clipping:
# fnr_crc_threshold(scores_cal, labels_cal, alpha=0.10, cluster_ids_cal=fold_ids, k_min=0, k_max=gallery_size)
```

## Parsing rules

The parser reads `ATOM` records in the first model and keeps residues that have `CA`. Missing
`N` and `C` coordinates are stored as NaN. Full backbones and CA-only traces with the same
CA coordinates produce bit-identical descriptors. A new segment starts at a chain change or
where consecutive `CA`-`CA` distance falls outside `(2.5, 4.5)` Å. Virtual centers use `CA`
at segment ends or when a reflection is non-finite. Neighbors exclude same-segment adjacent residues (`|j - i| < 2`)
while permitting interior residues across segment breaks. For alternate locations, the
highest-occupancy atom is kept. Non-standard residues are written as `A` on the BLOSUM62 track
by the Python package (direct C++ binary inputs containing unknown byte codes map to `V` on the
raw BLOSUM62 track to preserve byte-identical parity with the paper binaries).

## Reproducing the paper

* `tests/test_smoke.py` checks the 55D and 512D outputs for five SCOPe/ASTRAL test domains
  (`tests/data/*.ent`, sourced from SCOPe/ASTRAL; Chandonia et al., *Nucleic Acids Res.* 2019)
  against frozen rows from the paper's `ca_reflect` feature stores (`tests/data/paper_reference_rows.npz`).
* `tests/test_parity.py` (opt-in) compares SCOPe domains directly against the full `ca_reflect`
  feature stores. Set `ZEROP_PARITY_DATA`, and optionally `ZEROP_SCOPE_PDBSTYLE` to check domains
  beyond the bundled fixtures.
* `benchmarks/paper_repro/` holds the original benchmark drivers with every absolute path routed
  through environment variables. Receipt verification requires the versioned Zenodo data deposit
  (`zerop_zenodo_v1`, DOI to be added upon deposit); see `benchmarks/paper_repro/README.md`.

## Repository layout

```
cpp/                     SIMD kernels + zerop_tm_mit.h (MIT TM-score) + blosum62.inc
src/zerop/               Python package (structure, features, pool, io, search, index, calibrate, complexes, cli)
src/zerop/data/          tier0_p48_seed77.npy (frozen 88x48 QR projector), sva/*.csv (Venn-Abers tables)
webapp/                  Portable CPU FastAPI web server, static UI, Dockerfile, Cloud Run / Compose configs
docs/index.html          Interactive 0p biophysics explainer page (GitHub Pages ready)
tests/                   smoke test, opt-in parity test, 5 SCOPe test domains
benchmarks/paper_repro/  paper benchmark drivers (require Zenodo data deposit)
```

| Kernel | Role |
| --- | --- |
| `sw_fast_0p_mmap` | primary engine: `createdb` + `search` (`fp16` Stage-1 512D, `int8` gallery descriptors, `int16` striped SW, `mmap` DB, optional `--vec3d`) |
| `sw_fast_0p_gpu` | optional CUDA GPU engine (`-DZEROP_WITH_CUDA=ON`): exhaustive FP16->FP32 GEMM Stage-1 + fused warp-striped `int16`/`fp32` SW with automatic VRAM resident/streaming modes and `--dense` |
| `sw_fast_0p` | in-memory engine used for the speed benchmarks |
| `sw_gotoh_t548_aln` | reference `fp32` Gotoh SW over explicit pairs, with `--dump-aln` |
| `sw_gotoh_mm_aln` | chain-vs-chain SW with alignment dumps for multimer rescoring |
| `sw_gotoh_iter2` | multi-domain SW (`--iter2` second-domain pass) |
| `cplx_lddt_rescore` | complex-level LDDT over matched chains |

All kernels print usage when called without arguments or with invalid flags, and the two SIMD
engines support `--self-test`.

## Citation

Boger, R. S. & Doudna, J. A. A zero-parameter biophysical model outperforms learned protein
structural alignments. *bioRxiv* (2026). https://doi.org/10.64898/2026.12.03.771265

Preprint: https://www.biorxiv.org/content/10.64898/2026.12.03.771265v1

```bibtex
@article{boger2026zerop,
  title   = {A zero-parameter biophysical model outperforms learned protein structural alignments},
  author  = {Boger, Ron S. and Doudna, Jennifer A.},
  journal = {bioRxiv},
  year    = {2026},
  doi     = {10.64898/2026.12.03.771265},
  url     = {https://www.biorxiv.org/content/10.64898/2026.12.03.771265v1}
}
```

## License

MIT (see `LICENSE` and `THIRD_PARTY_LICENSES.md`).
