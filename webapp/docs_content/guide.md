# Protein structure search and alignment

[0p (zerop)](https://0psearch.com/) is a free, open-source tool for ultrafast, sensitive protein structure search and accurate 3D alignments. Search in the browser across 5M+ structures or run the [command-line software](https://github.com/ronboger/zerop#quick-start) locally.

## How to search or align a structure {#start}

Open [0p search](https://0psearch.com/) and use the **Database search** tab. The input accepts:

- A **PDB ID**, with an optional chain, such as `5XWY` or `6E9E:A`.
- An **AlphaFold / UniProt accession**, such as `A0A7C5SD50` or `P02185`, or an AlphaFold model ID such as `AF-P02185-F1` or `AF-P02185-F1-model_v4`. 0p accepts model version suffixes and uses the current EBI AlphaFold DB prediction API to resolve the model.
- An **RCSB PDB or AlphaFold DB link**.

To search a structure on your computer, choose **Upload file** in the input panel and drop or select a `.pdb`, `.cif`, `.mmcif`, or `.ent` file. The upload limit is **20 MB**, including the uncompressed size of `.gz` files. Each query chain must have **5 to 2,500 residues**. For structures with multiple protein chains, 0p selects the **longest protein chain** by default. If several chains tie, it selects the first in file order. Use the chain menu to switch chains.

Choose one of the six databases and a recall setting. **FNR ≤ 0.10** is the nominal 90% recall target and admits more candidates. **FNR ≤ 0.20** is the nominal 80% target and usually gives a shorter hit list. Then click **Search**.

The built-in examples are a quick way to inspect the interface. The five search presets are **LbuCas13a**, **Cas13an13**, **EsCas13d**, **dCas9**, and **Myoglobin**. Each one loads a real PDB ID or AlphaFold accession directly into the input box. Choose the settings and press **Search** to run it.

Use the **Align two structures** tab to compare any two protein chains pairwise (each 5 to 2,500 residues). Each side can be a PDB ID, an AlphaFold accession, or an uploaded file. The three pairwise examples, **LbuCas13a vs Cas13an13**, **Cas13an13 vs EsCas13d**, and **Myoglobin vs hemoglobin α**, load both inputs directly. Press **Align** to compare them, then inspect the 3D superposition and the residue-by-residue pairing.

## Which database should I choose? {#databases}

Start with the biological question. Large predicted collections give the widest coverage. PDB50 contains experimentally determined chains. SCOPe40 and CATH S40 are smaller domain classifications with native calibration.

| Database | Size | Contents | Typical use |
|---|---:|---|---|
| **AFDB-Clusters** | 2,026,453 structures | AlphaFold DB cluster representatives (pLDDT-weighted, SCOPe40-transferred probabilities). | Find distant homologs across predicted proteomes. |
| **ESM-Clusters** | 1,583,999 structures | AFESM metagenomic-only structural clusters from ESMAtlas30 (pTM/pLDDT ≥ 0.7, with biome & CATH annotations, CC-BY 4.0). | Find structural relatives of proteins from environmental samples and uncultured microbes. |
| **BFVD30** | 1,291,880 structures | BFVD v3 viral protein structures clustered at 30% sequence identity (from 5.78M models, CC-BY 4.0). | Find structural matches for viral and phage proteins. |
| **PDB50** | 76,080 structures | Experimentally determined RCSB PDB chains clustered at 50% sequence identity (80% coverage, from 1.54M chains). | Find experimental structures and inspect their annotations and ligands. |
| **CATH S40** | 30,744 domains | Non-redundant CATH domains (native CATH calibration). | Assign CATH topology and homologous superfamily. |
| **SCOPe40** | 11,202 domains | SCOPe 2.01 40% sequence-identity domains (native SCOPe40 calibration). | Assign SCOPe fold and superfamily. |

- For an unknown predicted protein, start with **AFDB-Clusters**. Choose **PDB50** when you need experimentally solved structures and their annotations.
- For a phage or viral query, choose **BFVD30**. For a metagenomic protein or a possibly novel environmental fold, choose **ESM-Clusters**.
- For fold or superfamily assignment, choose **SCOPe40**. Choose **CATH S40** when the CATH Topology and Homology levels are the classification you need.

You can search more than one database when the first answer is empty or difficult to interpret. A close hit in a small curated set and a distant hit in a large predicted set answer different questions.

## How to read your results and 3D alignment {#results}

The hit list ranks structures that resemble your query. The most useful evidence is the combination of calibrated probability, structural similarity, alignment length, and the actual 3D superposition.

### Calibrated probabilities

For SCOPe40, PDB50, and the large predicted databases, the columns are **P(Fold)** and **P(Superfam)**. On CATH S40, the corresponding columns are **P(Topology)** and **P(Homology)**. These simplified Venn–Abers estimates describe how likely the hit is to share the query's fold, topology, or superfamily at the corresponding classification level. The hit details panel shows Venn–Abers uncertainty intervals as `[lo–hi%]` when available. Probabilities on PDB50, AFDB-Clusters, ESM-Clusters, and BFVD30 are transferred from the SCOPe40 calibration.

The hit list shows up to **200 rows**. Among hits that pass the Stage-1 recall cutoff, those with a calibrated **P(Fold)** or **P(Topology)** of **50% or higher** appear first. If fewer than 50 passing hits reach that threshold, passing hits below it fill the list up to 50 rows. If no candidates pass the cutoff, 0p shows up to 50 nearest Stage-1 candidates and marks them with `†` to indicate they fall outside the recall cutoff.

Use the **Min P(Fold)** filter (**Min P(Topology)** on CATH S40) to hide lower-probability rows while keeping the same alignments.

### Conformal recall control

The Stage-1 settings **FNR ≤ 0.10** and **FNR ≤ 0.20** are nominal targets for 90% and 80% expected recall, respectively. They target fold recall on SCOPe40 and topology recall on CATH S40 across exchangeable clusters. 0p transfers the SCOPe40 cutoffs to PDB50 and the large predicted databases.

Switching between the two settings re-filters results immediately in the browser whenever the server returns both hit lists. Otherwise, 0p reruns the search.

### What the columns mean

- The **0p score** measures overall structural agreement after 3D superposition rescoring. By default, 0p ranks hits within each group by this score, highest first.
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

Stage 1 screens SCOPe40, CATH S40, and PDB50 with whole-chain 512D pooling. It screens the large predicted databases (AFDB-Clusters, ESM-Clusters, and BFVD30) with fast index-backed screening. Stage 2 runs continuous Smith–Waterman alignment on shortlisted candidates. After 3D superposition, the default engine rescales the Smith–Waterman score as `SW × sqrt(TM_ms × lrLDDT)`.

### Confidence weighting for predicted structures

0p applies continuous pLDDT weighting for predicted databases (AFDB-Clusters, ESM-Clusters, and BFVD30) and for predicted queries with pLDDT in the B-factor field or ModelCIF metadata. The weight rises linearly from pLDDT 50 to 80, reducing the influence of low-confidence residues. In local searches, any pLDDT weighting applies during alignment. Whole-chain prefiltering uses unweighted descriptors.

The name "zero-parameter" refers to the structural model. It uses geometry without learning weights from training structures. Search settings still matter, and some configurations also use amino acid sequence information.

## Data privacy for unpublished structures {#privacy}

0p processes uploads in memory and deletes any temporary files by the end of the request. We never persist or log uploaded coordinates or sequences, cache uploads or their results on our servers, or use uploads for training.

For upload searches against AFDB-Clusters, ESM-Clusters, or BFVD30, 0p sends the parsed query chain to the remote search backend over HTTPS with `no_cache` requested. The backend discards the chain when the search completes.

Searches by public PDB or AlphaFold ID can reuse results from volatile RAM caches for up to 1 hour on local databases (SCOPe40, CATH S40, and PDB50) and up to 24 hours on remote databases (AFDB-Clusters, ESM-Clusters, and BFVD30). Each remote database has a default 128 MB cap on compressed search results. Caches clear on restart or database updates.

Aggregate, cookie-free counters monitor server health. Query IDs, sequences, and coordinates are never tracked. For offline use with confidential structures, [run 0p locally](https://github.com/ronboger/zerop#quick-start).

## Benchmarks, code, databases, and paper {#resources}

- [0p-Atlas](https://atlas.0psearch.com/): interactive fold map, structural phylogeny, and MSAs across 2.03M AlphaFold DB structures.
- [Validation results](https://0psearch.com/docs/validation/): benchmark conditions, retrieval sensitivity, and residue-alignment accuracy.
- [Source code and command-line quick start](https://github.com/ronboger/zerop#quick-start) for installation, local search, and alignment.
- [Prebuilt databases on Zenodo](https://doi.org/10.5281/zenodo.25293491): compact searchable database files.
- [Boger and Doudna bioRxiv preprint](https://doi.org/10.64898/2026.12.03.771265): methods, experiments, and benchmark details.
