# How 0p was evaluated

A search can find the right protein and still align the wrong residues. The 0p study evaluated three questions separately. How fast is a search? How early do relevant structures appear? How closely do the aligned residues match expert annotations?

## Search speed {#speed}

In the disk-backed benchmark, 0p averaged **22.96 ms per query on SCOPe40** and **25.53 ms on CATH S40**. The search kept up to 1,000 candidates for alignment. The researchers timed repeated runs after warm-up on 16 threads of an Intel Xeon Silver 4210.

These figures exclude feature extraction from raw PDB files. A browser search also depends on the database size, upload time and server load. See Figure 4c and Supplementary Table S8b.

## Sensitivity to distant structural matches {#sensitivity}

On **10,203 held-out SCOPe40 queries**, 0p scored **0.194** on the Fold ROC5 metric. On **1,000 CATH S40 development queries**, it scored **0.160** on Topology ROC5. These results used the two-stage search with sequence scoring and 3D rescoring at matched candidate counts.

Both tests ask whether the search can recover proteins with a similar overall shape from different evolutionary groups. ROC5 measures how many relevant matches appear early in the results. It averages the fraction recovered before the first, second, third, fourth and fifth false hits. Higher scores mean more relevant matches appeared early. See Figure 2a–b and Supplementary Table S1d.

## Accuracy of residue alignments {#alignment}

The authors also tested whether 0p paired the same residues as human curators. They scored structure-only local alignments with exact residue-pair F1, a measure that balances correct predictions against missed pairs. A score of 1 means a perfect match to the reference.

- **HOMSTRAD**: 0.870 across 800 homologous pairs
- **MALIDUP**: 0.668 across 241 internal duplications
- **MALISAM**: 0.429 across 130 structural analogs

The lower scores on structural analogs show why a similar overall shape can leave individual residue matches uncertain. See Figure 2c–e and Supplementary Tables S3a–c.

## Source {#source}

Ron S. Boger and Jennifer A. Doudna, [A zero-parameter biophysical model outperforms learned protein structural alignments](https://doi.org/10.64898/2026.12.03.771265). bioRxiv preprint, version 1, posted December 7, 2026. These results describe the paper's benchmark configurations. The authors reported them before peer review.

Return to the [Search and alignment guide](https://0psearch.com/docs/) or run a search on the [0p web server](https://0psearch.com/).
