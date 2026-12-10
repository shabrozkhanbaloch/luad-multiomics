# LUAD multi-omics integration

[![License: MIT](https://img.shields.io/badge/license-MIT-0072B2.svg)](LICENSE)
[![Data DOI](https://img.shields.io/badge/data-10.5281%2Fzenodo.24509337-009E73.svg)](https://doi.org/10.5281/zenodo.24509337)
[![Python 3.13](https://img.shields.io/badge/python-3.13-52514e.svg)](docs/reproduce.md)
[![Reproduced](https://img.shields.io/badge/reproduced-26%2F26%20tables-D55E00.svg)](docs/reproduce.md)

**Does a tumour's molecular profile predict how soon lung cancer comes back better than the information a doctor already has? Mostly, no. But if you do use it, the way you combine the data decides whether it helps or hurts.**

![Overview of the study and its answer](results/figures/fig0_overview.png)

*a. 440 lung adenocarcinoma patients, each with four kinds of data. b. Adding molecular data to the clinical model (dotted line) does not raise the score, and putting everything in one table lowers it. c. MOFA, which first compresses the molecular data into a few summary factors, stays above the clinical model even when a test is missing. d. In 1,066 patients from three other studies, late fusion and MOFA beat the clinical model in about half the comparisons and are never worse.*

## Why this is worth your time

Many studies report that adding genomic data to cancer prognosis models makes them better. This project tests that claim under three conditions that are often skipped:

- **A strong baseline.** The molecular data have to beat ten clinical facts such as stage, age, sex and smoking, not an empty model.
- **Rules fixed in advance.** All 34 comparisons were written into [config/config.yaml](config/config.yaml) before any model was run, so no result could be picked after the fact.
- **Real-world gaps.** In a clinic, some tests are missing. Every method is tested with each data type removed, and in three outside patient groups where two of the four data types do not exist.

## Quick results

1. **Molecular data do not beat clinical data in TCGA.** Clinical data alone score 0.598 on a scale where 0.5 is a coin toss. Adding gene activity, mutations or methylation changes this by −0.031 to +0.008, and no addition is a clear gain.
2. **Putting everything into one table makes it worse.** With the Cox model, this method (early fusion) scores 0.023 below clinical data alone.
3. **MOFA is the best way to combine the data.** It beats early fusion under both models (by 0.036 and 0.037), and with the Cox model it hardly changes when a test is missing: 0.607 to 0.611, against 0.611 with nothing missing.
4. **In other patient groups, combining helps.** Late fusion beats the clinical model in 6 of 10 comparisons and MOFA in 5 of 10. Neither is ever worse.
5. **Two kinds of biology.** Genes linked to risk on their own control cell division (CDK1, CCNA2). The genes the model chooses mark mature lung cells and mucus (MUC21, MUC5B, CLDN2). The one MOFA factor linked to outcome measures how fast the tumour divides.

The score is Uno's C: the share of patient pairs a model puts in the right order of risk. The outcome is the time until the cancer progresses (176 events in 440 patients). Every figure is explained in plain English in [docs/figures.md](docs/figures.md).

## Workflow

![Analysis workflow](results/figures/fig1_workflow.svg)

From top to bottom: the four data blocks; models built and tested by cross-validation, where a model is never tested on a patient it was trained on; 2,000 resamples of the patients for the error bars; the three questions; and the checks. The grey labels on the right are the scripts that run each step.

## Key figures

**Combining the data, with and without a missing block.** Top: the score of each method when the test patient is missing nothing, one data block, or all molecular data; the dotted line is the clinical model. Bottom: the gain of late fusion (vermillion) and MOFA (green) over early fusion (blue). Filled markers are clear differences. MOFA stays high whichever block is missing.

![Integration methods with and without a missing block](results/figures/fig3_integration_pfi.png)

**What a score of 0.60 means for patients.** Each model split the patients into three equal groups by predicted risk. The curves show the share of each group still free of progression. Every model finds a clear high-risk group: at three years about a third of it is progression-free, against about 60% of the low-risk group.

![Survival by predicted risk](results/figures/fig9_survival_pfi.png)

<details>
<summary><b>More figures, each with a short explanation</b> (click to open)</summary>

<br>

### From 509 patients to the 440 analysed

![Cohort flow](results/figures/figS_cohort_flow.png)

509 patients have a usable follow-up record. Patients missing any of the four data types are removed, most of them (56) for missing methylation. All analyses use the same 440 patients.

### Molecular data against clinical data (Figure 2)

![Prediction](results/figures/fig2_prediction_pfi.png)

Each row is one set of data; the dot is its score and the line its 95% interval. Clinical data alone reach about 0.60. Each molecular block alone is close to a coin toss (0.48 to 0.55), and adding one to the clinical data never lifts the score above the clinical line.

### All 34 planned comparisons (Figure 4)

![All comparisons](results/figures/fig4_contrasts_pfi.png)

Each row is "first method minus second method"; right of zero favours the first. 11 of 34 are clear (black), against about 2 expected by chance. All 9 clear wins are MOFA or late fusion beating another way of combining the data, and both clear losses are a molecular block added to clinical data.

### Other patient groups (Figure 5)

![External validation](results/figures/fig5_external.png)

The models trained on TCGA, applied unchanged to three patient groups from Japan and the United States. Each point is the gain over the clinical model; right of zero is better. Late fusion and MOFA are often better and never worse. These groups have only four clinical facts instead of ten, so part of the gain comes from a weaker clinical model.

### The ten MOFA factors (Figure 6)

![MOFA factors](results/figures/fig6_mofa_factors.png)

MOFA turns thousands of measurements per patient into ten numbers. (a) How much of each data type each factor captures. (b) How strongly each is linked to progression: only factor 2 passes the dotted line. (c) How each relates to patient characteristics; factor 2 goes with a lower mutation count.

### Prognostic genes against model genes (Figure 7)

![Gene lists](results/figures/fig7_biology.png)

Genes linked to risk on their own sit in the cell-division modules (M1, M3) and are highly connected. The genes the model keeps sit in the lung-differentiation and mucin modules (M4, M7) and have few partners. The two lists share genes, but have far fewer protein links between them than chance would give (51 against 427).

### Protein network, drawn in Cytoscape (Figure 8)

![Network](results/figures/network_cytoscape_lists.png)

Each shape is a gene and each line a known protein interaction. Vermillion circles are risk genes, green squares the genes the model keeps, blue diamonds protective genes. The cell-division modules are dense and full of risk genes; the model genes sit in sparse modules elsewhere.

### Checks (Figure 9)

![Checks](results/figures/fig8_checks.png)

(a) With the outcomes shuffled between patients, every model falls to a coin toss, so no information leaks from test patients. (b) Fixing the number of genes at 50, 500 or 2,000 never puts molecular data above clinical. (c) A second scoring rule, Harrell's C, mostly agrees (r = 0.91).

### What MOFA factor 2 is (Figure 11)

![Factor 2](results/figures/fig10_factor_biology.png)

(a) Factor 2 follows the cell-division programme (r = −0.82), with mature lung cells at the other end. (b) Remove the cell-division part and its link to outcome disappears (z from −3.3 to −0.7); remove the mutation count and it stays. Factor 2 predicts outcome because it measures how fast the tumour divides.

The same figures for overall survival: [prediction](results/figures/fig2_prediction_os.png), [integration](results/figures/fig3_integration_os.png), [comparisons](results/figures/figS_contrasts_os.png), [survival curves](results/figures/fig9_survival_os.png). Every figure also has a vector PDF in [results/figures/](results/figures/).

</details>

## Limits

- The effects are small (0.01 to 0.04 in Uno's C); 176 events is what limits them.
- MOFA scores above the clinical model (0.611 against 0.598), but the gap, +0.012 (−0.003, 0.028), could be zero.
- The external gains mix two things: the method, and a weaker external clinical model.
- It is one run with one random seed. 27 of 34 verdicts agree under a second score, Harrell's C; 5 change sign.

## Read more

- [docs/figures.md](docs/figures.md): every figure explained in plain English.
- [results/REPORT.md](results/REPORT.md): the full write-up, with every figure, table and caption.
- [docs/methods.md](docs/methods.md): glossary, design, the steps and the code layout.
- [docs/reproduce.md](docs/reproduce.md): how to rerun everything, and the record of reproductions.
- [RESULTS.md](RESULTS.md): every number, generated from the tables.

## How to run it

You need Linux, Python 3.13, `make`, 4 GB of disk and about 3 hours.

```bash
git clone https://github.com/shabrozkhanbaloch/luad-multiomics.git
cd luad-multiomics
make setup     # create .venv with the pinned packages
make data      # download the prepared data from Zenodo (1.5 GB) and check it
make all       # the whole analysis, about 3 hours with 12 workers
```

`make all` ends by comparing your 26 result tables with the published ones and prints `All 26 tables agree with the published run.` when they match. Shorter test runs and how to rebuild the data from the raw sources are in [docs/reproduce.md](docs/reproduce.md).

## Data and citation

The prepared data are archived on Zenodo: [doi:10.5281/zenodo.24509337](https://doi.org/10.5281/zenodo.24509337). They come from public, open-access sources: TCGA-LUAD (Genomic Data Commons, TCGA Clinical Data Resource, MC3 mutation calls) and the GEO series GSE72094, GSE31210 and GSE68465. To cite this work, use [CITATION.cff](CITATION.cff).

## Relation to my MSc dissertation

This project asks the question of my MSc Bioinformatics dissertation (University of West London, 2026) again, with a new design fixed in advance. It reuses the dissertation's processed data and three of its methods; the cohort, the models and the numbers are different. Both reach the same main answer. The comparison is in [section 11 of the report](results/REPORT.md#11-relation-to-my-msc-dissertation).

## License

MIT. See [LICENSE](LICENSE).
