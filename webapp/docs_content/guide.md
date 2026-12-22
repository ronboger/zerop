# Protein structure search and alignment

[0p (zerop)](https://0psearch.com/) is a free, open-source tool for ultrafast, sensitive protein structure search and accurate 3D alignments. Search in the browser across 5M+ structures or run the [command-line software](https://github.com/ronboger/zerop#readme) locally.

## How to search or align a structure {#start}

Open [0p search](https://0psearch.com/) and use the **Database search** tab. The input accepts:

- A **PDB ID**, with an optional chain, such as `5XWY` or `6E9E:A`.
- An **AlphaFold / UniProt accession**, such as `A0A7C5SD50` or `P02185`.
- An **RCSB PDB or AlphaFold DB link**.

To search a structure on your computer, choose **Upload file** in the input panel and drop or select a `.pdb`, `.cif`, `.mmcif`, or `.ent` file. Files compressed with `.gz` are accepted, up to 20 MB. When an uploaded structure contains several chains, 0p shows a chain menu so you can pick the chain to search.

Choose one of the six databases and a recall setting. **FNR ≤ 0.10** targets 90% expected fold recall (topology recall on CATH S40) and admits more candidates. **FNR ≤ 0.20** targets 80% expected recall and usually gives a tighter hit list. Then click **Search**.

The built-in examples are a quick way to inspect the interface. The five search presets are **LbuCas13a**, **Cas13an13**, **EsCas13d**, **dCas9**, and **Myoglobin**. Each one loads a real PDB ID or AlphaFold accession directly into the input box; it does not run until you choose the settings and press **Search**.

Use the **Align two structures** tab to compare any two structures pairwise. Each side can be a PDB ID, an AlphaFold accession, or an uploaded file. The three pairwise examples, **LbuCas13a vs Cas13an13**, **Cas13an13 vs EsCas13d**, and **Myoglobin vs hemoglobin α**, load both inputs directly. Press **Align** to compare them, then inspect the 3D superposition and the residue-by-residue pairing.

## Which database should I choose? {#databases}

Start with the biological question. Large predicted collections give the widest coverage. PDB50 contains experimentally determined chains. SCOPe40 and CATH S40 are smaller domain classifications with native calibration.

| Database | Size | Contents | Best use |
|---|---:|---|---|
| **AFDB-Clusters** | 2,026,453 structures | AlphaFold DB cluster representatives (pLDDT-weighted, SCOPe40-transferred probabilities). | Best default for finding distant homologs across predicted proteomes. |
| **ESM-Clusters** | 1,583,999 structures | AFESM metagenomic-only structural clusters from ESMAtlas30 (pTM/pLDDT ≥ 0.7, with biome & CATH annotations, CC-BY 4.0). | Best for uncultured microbial and environmental dark matter. |
| **BFVD30** | 1,291,880 structures | BFVD v3 viral protein structures clustered at 30% sequence identity (from 5.78M models, CC-BY 4.0). | Best for viral and phage protein discovery. |
| **PDB50** | 76,080 structures | Experimentally determined RCSB PDB chains clustered at 50% sequence identity (80% coverage, from 1.54M chains). | Best for finding experimentally solved structures with curated annotations and ligands. |
| **CATH S40** | 30,744 domains | Non-redundant CATH domains (native CATH calibration). | Best for domain-level Topology and Homology classification. |
| **SCOPe40** | 11,202 domains | SCOPe 2.01 40% sequence-identity domains (native SCOPe40 calibration). | Best for fast fold and superfamily classification. |

- For an unknown predicted protein, start with **AFDB-Clusters**. Choose **PDB50** when you need experimentally solved structures and their annotations.
- For a phage or viral query, choose **BFVD30**. For a metagenomic protein or a possibly novel environmental fold, choose **ESM-Clusters**.
- For fold or superfamily assignment, choose **SCOPe40**. Choose **CATH S40** when the CATH Topology and Homology levels are the classification you need.

You can search more than one database when the first answer is empty or difficult to interpret. A close hit in a small curated set and a distant hit in a large predicted set answer different questions.

## How to read your results and 3D alignment {#results}

The hit list ranks structures that resemble your query. The most useful evidence is the combination of calibrated probability, structural similarity, alignment length, and the actual 3D superposition.

### Calibrated probabilities

For SCOPe40, PDB50, and the large predicted databases, the columns are **P(Fold)** and **P(Superfam)**. On CATH S40, the corresponding columns are **P(Topology)** and **P(Homology)**. These are simplified Venn–Abers calibrated probability estimates, shown with uncertainty intervals, that the hit shares the same structural fold or topology, or the same superfamily or homologous family. Probabilities on PDB50, AFDB-Clusters, ESM-Clusters, and BFVD30 are transferred from the SCOPe40 calibration.

Use the **Min P(Fold)** filter (**Min P(Topology)** on CATH S40) to hide lower-probability rows and focus on high-confidence hits. The filter changes the display; it does not change the underlying alignment.

### Conformal recall control

Instead of an arbitrary fixed top-N cutoff, Stage 1 admits candidates above a fold-disjoint calibrated cutoff chosen so the expected false-negative rate is at most **0.10** or **0.20**. In plain terms, FNR ≤ 0.10 targets 90% expected fold recall (topology recall on CATH S40); FNR ≤ 0.20 targets 80% expected recall with a tighter hit list. Switching between the two settings re-filters the results immediately in the browser.

When few or no candidates pass the recall filter, the absence of hits is itself useful evidence. It can mean that the database does not contain a close structural relative, although it cannot prove that none exists anywhere.

### What the columns mean

- **0p score**: the structural alignment score after 3D superposition rescoring. Higher values mean stronger overall agreement, and hits are ranked by this score.
- **TM-score**: global structural similarity from 0 to 1, normalized by query length. A TM-score above 0.5 generally indicates the same fold.
- **lDDT**: local distance agreement from 0 to 1. Higher values mean corresponding local atomic distances agree more closely.
- **Seq. id**: the percentage of aligned residue pairs with the same amino acid. Low sequence identity does not rule out a strong structural relationship.
- **Aligned**: aligned residue pairs divided by hit length. A low value can mean a partial match, such as one conserved domain inside proteins with different surrounding structure.

Inspect both the scores and the aligned fraction. Two proteins can share a conserved domain even when the rest of their structures differ. A high score over a small region has a different biological meaning from a high score over most of both proteins.

### 3D viewer and residue alignment

Open a hit to inspect the superposed structures. Use **Cartoon** for secondary structure or **Cα trace** for the backbone path. **Highlight aligned** fades residues outside the alignment so you can focus on the paired region. You can download the superposed coordinates as a PDB file or the pairwise sequence alignment as FASTA.

The residue alignment colors each pair by superposed Cα distance: `<2 Å`, `2–4 Å`, `4–8 Å`, or `>8 Å`. Short conserved motifs can appear as isolated tight blocks. Long aligned regions with mostly small distances usually indicate a more extensive structural correspondence.

A close structural match can suggest a relationship even when sequences differ. Shape alone cannot establish a shared function or common ancestry.

## How does 0p work? {#how-it-works}

0p converts local backbone geometry into numerical descriptors, uses those descriptors to find candidate structures, and then aligns the best candidates in detail. The model has no trained neural network weights and no discrete structural alphabet.

### 55D local Cα geometry, zero parameters

For each residue, 0p reflects the midpoint of its two adjacent Cα atoms through Cα_i. These centers select 4 nearby non-adjacent spatial neighbors. It then computes 10 local geometric measurements (distances, angles, sequence separations, and chirality) plus their 45 pairwise products. The resulting 55-dimensional vector is standardized against an analytical 3D Gaussian-polymer null model. This uses no learned weights, no discrete structural alphabet, and no corpus-fitted descriptor statistics.

### Two-stage search

A fast Stage-1 prefilter screens the database without running a full alignment on every entry. Stage 2 runs continuous Smith–Waterman alignment on the shortlisted candidates, followed by 3D superposition rescoring. In the default pure-MIT engine, the 3D rescore is `sqrt(lrLDDT × TM_ms)`. This division of labor makes large-database search fast while preserving detailed local alignments for the plausible hits.

### Confidence weighting for predicted structures

On predicted databases (AFDB-Clusters, ESM-Clusters, and BFVD30) and for AlphaFold or ModelCIF queries, residues are continuously weighted by pLDDT. The weight rises linearly from pLDDT 50 to 80. This down-weights low-confidence disordered regions instead of treating every predicted position as equally reliable.

The name "zero-parameter" refers to the structural model. It uses geometry without learning weights from training structures. Search settings still matter, and some configurations also use amino acid sequence information.

## Data privacy for unpublished structures {#privacy}

Uploaded `.pdb` / `.cif` files are processed in memory and in temporary files that are deleted by the end of the request. We never retain uploaded coordinates or sequences in persistent storage, log them, or use them to train models.

Results for uploaded files are not cached on our servers. Switching the FNR target re-filters results locally in your browser. For remote large-database searches (AFDB-Clusters, ESM-Clusters, and BFVD30) with an upload, the parsed query chain is sent over HTTPS to the remote search backend and discarded when the search completes. Searches by public PDB or AlphaFold ID can reuse results from volatile server RAM for up to 24 hours. The remote search cache has a default 128 MB compressed cap and is cleared on restart or when the backend reports a database update.

Aggregate, cookie-free counters monitor server health. Query IDs, sequences, and coordinates are never tracked. For strict offline privacy on confidential unpublished structures, [run 0p locally](https://github.com/ronboger/zerop).

## Benchmarks, code, databases, and paper {#resources}

- [Validation results](https://0psearch.com/docs/validation/): benchmark conditions, retrieval sensitivity, and residue-alignment accuracy.
- [Source code and command-line software](https://github.com/ronboger/zerop): installation, local search, and alignment documentation.
- [Prebuilt databases on Zenodo](https://doi.org/10.5281/zenodo.25293491): compact searchable database files.
- [Boger and Doudna bioRxiv preprint](https://doi.org/10.64898/2026.12.03.771265): methods, experiments, and benchmark details.
