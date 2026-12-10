# Methods and code guide

New to the project? Read the glossary below, then `config/config.yaml` (the whole plan, with comments), then the scripts in the order of the steps table. Each script starts with what it is for, what it reads, what it writes and how long it takes.

## Glossary

| Word | Meaning |
|---|---|
| Block | One kind of data about a patient: clinical, expression (`rna`), mutation or methylation |
| Arm | One way of using the blocks to predict, for example `clinical`, `clinical+rna`, `early`, `late`, `mofa` |
| Early fusion | All blocks joined into one wide table, one model |
| Late fusion | One model per block; their risk scores are averaged |
| MOFA | Multi-Omics Factor Analysis: summarises the omics blocks as a few shared factors, which the survival model then uses |
| Scenario | What the test patient is missing: nothing, one omics block, or all omics. Written after `@`, as in `mofa@no_rna` |
| Endpoint | The outcome predicted. PFI, progression-free interval: time until the cancer progresses. OS: overall survival |
| Censored | A patient whose follow-up ended before the event; we know only that it had not happened yet |
| Uno's C | How often the model ranks two patients in the right order, corrected for censoring. 0.5 is a coin toss, 1.0 is perfect |
| Fold | Cross-validation splits the patients into 5 parts; each part in turn is held out for testing. Repeated 5 times: 25 folds |
| Nested | Model settings are chosen by a second cross-validation inside the training part only, so test patients never influence them |
| Bootstrap | Patients are redrawn with replacement 2,000 times to see how much a number would move with other patients; this gives the 95% intervals |
| Contrast | A planned comparison, "arm A minus arm B" in Uno's C |
| Resolved | The 95% interval of a contrast does not include zero |
| Leakage | Information from test patients reaching the model during training, which makes results look better than they are |

## Design

The plan was fixed in `config/config.yaml` before anything was run. It has three parts.

| Part | Question | Methods |
|---|---|---|
| 1. Prediction | Does expression, mutation or methylation add to clinical covariates? | Penalised Cox, random survival forest, nested cross-validation |
| 2. Integration | Early fusion, late fusion or MOFA: which is best, and which survives a missing block? | The three methods on identical folds, five missing-block scenarios, external GEO cohorts |
| 3. Biology | What are the genes and factors behind the models? | MOFA factors, gene lists, STRING network, modules, enrichment, Cytoscape export |

Data. TCGA-LUAD, four blocks: clinical (10 covariates), expression (19,499 protein-coding genes as within-sample ranks), somatic mutation (recurrent genes, tumour mutation burden, ten pathway indicators) and methylation (450k beta values). A patient enters the cohort only with an endpoint and all four blocks, so every arm is compared on the same 440 patients. Primary endpoint: progression-free interval, censored at 60 months (176 events). Sensitivity endpoint: overall survival. External cohorts: GSE72094, GSE31210, GSE68465.

Arms.

- `clinical`, `rna`, `mutation`, `methylation`: one block.
- `clinical+rna`, `clinical+mutation`, `clinical+methylation`: one block added to clinical.
- `early`: all four blocks concatenated into one model.
- `late`: one model per block; the risks are standardised and averaged, weighted by each block's inner-CV concordance above 0.5.
- `mofa`: MOFA factors learned from the three omics blocks, plus the clinical covariates, in one model.

Scenarios. Models are always trained on complete data. At test time a patient may be missing expression, methylation, mutation, or all three omics blocks. `early` fills a missing block with training means; `late` drops that block's model; `mofa` computes the patient's factors from the blocks that are present. External GEO patients have no mutation or methylation data, so they are a real case of two blocks missing (`@geo`), not a simulated one.

Inference. 5-fold cross-validation repeated 5 times, with hyperparameters and block widths (50 or 500 features) tuned in an inner 5-fold loop. Uno's C is the primary metric; Harrell's C is reported beside it. Intervals come from a paired bootstrap that resamples patients once per replicate for the whole cohort, shared by every fold and arm. The 34 contrasts are the list in `config/config.yaml` and nothing else.

Leakage. Anything learned from data (genes, probes, mutated genes, the imputer, the scaler, the MOFA factors, the hyperparameters) is fitted on training rows only. This lives in `src/luad/transforms.py`. `tests/test_leakage.py` checks it by corrupting every test row and requiring that nothing fitted changes.

Checks. Y-linked genes match recorded sex (r = 0.96). A shuffled outcome scores 0.49 to 0.53 across 22 arms. The pairing control is exactly zero on both endpoints. No fixed block width puts omics above clinical.

## Steps

Each step is one script in `scripts/`, numbered in the order it runs.

| Step | Script | Writes |
|---|---|---|
| 1 | `01_cv.py` | `cv_<endpoint>_predictions.parquet`: one risk per fold, model, arm and test patient |
| 2 | `02_bootstrap.py` | `arms_<endpoint>.csv`, `contrasts_<endpoint>.csv`, a forest plot |
| 3 | `03_external.py` | `external_arms.csv`, `external_contrasts.csv`, a figure |
| 4 | `04_biology.py` | `biology_*.csv` (factors, gene lists, modules, enrichment, network statistics), `network.png`, `results/network/network.graphml` |
| 4b | `04b_cytoscape.py` | Optional. Loads the network into Cytoscape, styles it and checks step 4's network statistics against Cytoscape's own; `network_cytoscape_*.png` and `.pdf`, `results/network/network.cys` |
| 5 | `05_checks.py` | `checks.csv`, `width_sweep.csv` |
| 6 | `06_report.py` | `RESULTS.md`, generated from the tables and never edited by hand |
| 7 | `07_figures.py` | The figures in `results/figures/` and the numbers behind every panel in `results/source_data/` |
| 8 | `08_cohort_table.py` | `cohort_characteristics.csv` and `.md`; `cohort_flow.csv`: how 509 patients become 440 |
| 9 | `09_verify.py` | Nothing: compares this run's tables with `tests/reference_tables/` |
| 10 | `10_survival_curves.py` | Added after the first run. Kaplan-Meier curves of patients in thirds of out-of-fold predicted risk |
| 11 | `11_factor_biology.py` | Added after the first run. What MOFA factor 2 follows, and whether its link to outcome survives removing a simpler variable |

`results/REPORT.md` is the one hand-written results document. Its numbers were checked against the tables of the 22 November 2026 run, which later reruns reproduced. After a rerun, regenerate `RESULTS.md` and the figures, then update the report's text.

## Added after the first run

The seven findings come from the plan. Two analyses were added on 24 November 2026, after the results were known. They are kept apart, under `added_after_first_run` in the configuration and in section 10 of the report, so that a reader can tell planned from unplanned work.

| Addition | What it is | Why | What it does not do |
|---|---|---|---|
| Step 10, survival curves | Kaplan-Meier curves by thirds of out-of-fold risk, for the clinical model and MOFA | A concordance of 0.60 is hard to picture | It compares no arms and adds no contrast |
| Step 11, factor 2 | Correlation of the outcome-linked MOFA factor with marker-gene programmes, driver mutations and clinical covariates | "One factor tracks outcome" said nothing about what the factor is | It is exploratory: programmes and factor come from the same expression data |

Nothing else was added. The 34 contrasts, the models, the blocks and the checks are the ones declared in advance.

## Notes on the methods

MOFA uses a Gaussian likelihood for every view, including the 0/1 mutation features. This is an approximation; it keeps the projection of a new patient onto the factors in closed form.

New patients are projected onto the factors, not included in the MOFA fit: `Z = (I + sum W'TW)^-1 sum W'T x` over the views the patient has. Training patients go through the same projection, so the model is trained on what it will see.

Step 4 uses the STRING protein-interaction database, but not over the internet. STRING's answers for this analysis are saved in `results/network/string_edges.tsv` and `string_enrichment.tsv`, so the network is the same for every reader whatever STRING publishes later. `--refresh` asks STRING again (only gene symbols are sent); `--offline` forbids any request.

The "kept by the Cox model" gene list is the 150 genes the penalised Cox model selected most often across the 25 folds. That is all 140 genes selected in at least 7 folds, plus 10 of the 67 genes selected in exactly 6 folds, taken in the order they appear in the table. The cut at 150 is therefore partly arbitrary among the 6-fold genes.

DIABLO is not included. It is a classifier, and using it here would mean turning survival into a yes/no label at one time point. MOFA covers the latent-factor family without that step.

`prep/` was carried over from the earlier project and tested here on 24 November 2026: from the raw files it rebuilds all 15 prepared files with identical content (see [reproduce.md](reproduce.md#data)).

## Figures

Figures follow Nature's guide: 183 mm (two columns) or 89 mm (one column) wide, Arial 5 to 8 pt, bold lowercase panel letters, and a vector PDF with editable text beside every 300 dpi PNG. Colours are the Okabe-Ito palette, which stays distinct under the common forms of colour-vision deficiency; it is the palette of the Bacteroidota hybrid-assembly project's figures. Early fusion, late fusion and MOFA are always blue, vermillion and green, and each also has its own marker shape, so the figures read in greyscale. The workflow PDF is written only where Chrome or Chromium is installed; the SVG is always written. Each figure is explained in plain English in [figures.md](figures.md).

## Layout

```
config/config.yaml     the whole plan: blocks, models, scenarios, contrasts
src/luad/              the library
  data.py              load and align the four blocks
  transforms.py        fold-internal feature selection and imputation
  models.py            penalised Cox and random survival forest, tuned by inner CV
  integrate.py         late fusion and MOFA (fit, and project new patients)
  cv.py                one outer fold: every arm, every scenario
  bootstrap.py         paired patient-level bootstrap
  external.py          stack TCGA and a GEO cohort into one train/test problem
  biology.py           Cox scores, STRING, network modules, export
scripts/               the steps
tests/                 unit tests on a synthetic cohort; reference_tables/ for make verify
prep/                  rebuild data/processed from raw downloads (R and Python)
docs/                  this guide and the reproduction notes
results/
  REPORT.md            the explained results, with figures
  figures/             figures (PNG, PDF) and the workflow (SVG, PDF)
  source_data/         the numbers behind every figure panel, one CSV per panel
  tables/              every number, as CSV and parquet
  network/             Cytoscape session, GraphML, node and edge tables
```
