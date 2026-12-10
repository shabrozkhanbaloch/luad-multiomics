# Reproducing the results

## Requirements

Python 3.13, `make`, about 4 GB of free disk and about 3 hours. The pipeline was run and tested on Linux only. The internet is needed for `make setup` and `make data`, and not after that. R and Cytoscape are not needed.

## Commands

```bash
git clone https://github.com/shabrozkhanbaloch/luad-multiomics.git
cd luad-multiomics
make setup     # once: create .venv and install the pinned packages (about a minute)
               # if your python3 is not 3.13: make setup PYTHON=/path/to/python3.13
make data      # once: download the prepared data from Zenodo and check it (1.5 GB)
make test      # 10 seconds, synthetic data: is the installation sound?
make quick     # 1 minute, real data, tiny settings: does the pipeline run here?
make all       # everything, in order: about 3 hours with 12 workers
make verify    # a second: do your tables match the published ones?
make help      # the individual steps and what they cost
```

`make all` ends with `make verify`. It compares the 26 result tables of your run with the published ones in `tests/reference_tables/` and prints PASS or the difference for each. A successful run ends with:

```
All 26 tables agree with the published run.
```

To keep a log: `make all 2>&1 | tee make_all.log`. The steps run at the lowest priority and leave a quarter of the processor free, so the computer stays usable.

If a step fails, the run stops there. Fix the cause and run the remaining steps, for example `make biology cytoscape permute checks survival factor report cohort figures verify`. Finished steps do not need to be repeated.

## What changes from run to run

Tables, `RESULTS.md` (apart from its date line) and the figures drawn by Python are the same on every run, byte for byte. Two things are not: the creation date stored inside each PDF, and the two network pictures exported by Cytoscape (step 4b), which differ in a small fraction of their pixels. After a full run, `git status` shows only those files as changed.

Step 4b is optional. If Cytoscape is installed it opens a window for about a minute; leave it open. If it is not installed, the step prints a message and the run continues. The network statistics come from step 4 either way, and the Cytoscape pictures are already in the repository. Some Cytoscape sessions refuse an image width in pixels; the script then makes the PNG from Cytoscape's PDF at the same width.

## Record of reproductions

- 23 November 2026: `make all` rerun in a clean copy with a newly built environment gave the same numbers.
- 24 November 2026: the repository was cloned into an empty folder, its results deleted, the environment built from the pinned versions and the data taken from the archive. `make all` ran from start to finish in 3 hours with 12 workers.
- 24 November 2026, evening: the commands above were typed by hand into a fresh clone from GitHub, with the data downloaded from Zenodo. All 26 tables passed `make verify`, and every table and figure came out identical to the published ones.
- 10 December 2026: the figures were redrawn in a new style (Okabe-Ito palette, Nature figure sizes). The biology steps (4, 10, 11) were rerun before and after; all 26 tables still pass `make verify`. Drawing the figures twice gives identical files. The same day a four-panel overview (`fig0_overview`) was added for the top of the README; it is drawn from the same tables.

## Data

The analysis reads the 14 files of `data/processed` and `data/interim/endpoints.parquet` (1.5 GB together). `data/` is ignored by git because the files are large. All of it is derived from public, open-access sources: TCGA-LUAD from the Genomic Data Commons, the TCGA Clinical Data Resource, the MC3 mutation calls, and the GEO series GSE72094, GSE31210 and GSE68465.

### Route 1: download the prepared data

```bash
make data
```

This downloads the Zenodo record [doi:10.5281/zenodo.24509337](https://doi.org/10.5281/zenodo.24509337) (`luad-multiomics-data-v1.tar`, 1.5 GB), checks it against `config/data_bundle.sha256` and unpacks it into `data/`. To use a copy kept elsewhere: `make data DATA_URL=<address>`. Use this route to reproduce the reported numbers exactly.

### Route 2: rebuild from the sources (R and Python)

`make download` and `make download-methylation` fetch about 10 GB of raw files; `make prep` then builds the 15 files in about 6 minutes. The R packages are installed by `Rscript prep/00_setup_r.R`.

Tested on 24 November 2026: `make prep`, in an empty copy of the repository, from raw files downloaded in August 2026. All 15 files had the same content as the archive (every value, label and column type). Twelve of them differ byte for byte, because a newer version of the R package that writes them (arrow 26) lays out the same table differently on disk; the three files written by Python are byte-identical. So this route gives the same data, but not an archive with the same checksum.

`renv.lock` records the R 4.3.3 packages the files were first made with, in the earlier project. The 24 November test used R 4.6 with newer packages (arrow 26.0.1, maftools 2.28.0) and gave identical content; `renv.lock` is kept as a record, not as a requirement.

Not tested: the downloads themselves. They were not repeated, and the sources change with new data releases, so a download made today may differ from the one made in August 2026.
