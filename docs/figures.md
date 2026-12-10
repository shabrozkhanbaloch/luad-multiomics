# The figures, explained

This page goes through every figure in the project and says, in plain English, what it shows. You do not need a background in cancer biology or statistics to follow it. The figures with their full technical captions are in [results/REPORT.md](../results/REPORT.md).

## Before you start: six ideas

**The patients.** 440 people with lung adenocarcinoma, the most common type of lung cancer, from The Cancer Genome Atlas (TCGA). For each of them we know how long it was before the cancer came back or grew. That time is called the progression-free interval. In 176 of the 440 patients the cancer progressed within five years. The other patients were followed for a while without progression.

**The four kinds of data, called blocks.**
- Clinical: ten facts a doctor already has, such as tumour stage, age, sex and smoking.
- Expression: how active each of about 19,500 genes is in the tumour.
- Mutation: which important genes carry a mutation, and how many mutations the tumour has.
- Methylation: chemical tags on the DNA that switch genes on and off.

Expression, mutation and methylation together are called the *omics* blocks.

**The score: Uno's C.** Take any two patients. The model says which of the two is at higher risk. Uno's C is how often the model gets that order right. A score of 0.5 is a coin toss, and 1.0 means the model always gets it right. In cancer prognosis, 0.60 to 0.70 is typical. Most differences in this project are a few hundredths, for example 0.598 against 0.611.

**Three ways to combine the blocks.**
- Early fusion (blue circles): put all the data into one big table and fit one model.
- Late fusion (vermillion squares): fit one model per block, then average their predictions.
- MOFA (green diamonds): first compress the three omics blocks into ten summary numbers per patient, called factors, then fit a model on the factors and the clinical data.

These colours and shapes are the same in every figure.

**Two kinds of model.** Penalised Cox is the standard survival model of medical statistics, with a penalty that stops it from using too many genes. The random survival forest is a machine-learning model made of many decision trees. Every question is answered with both models, so that a result does not depend on one model.

**Error bars, and filled or open markers.** Each score was recomputed on 2,000 random resamples of the patients, which gives a 95% interval: the range the true value probably lies in. When two methods are compared, a **filled** marker means the interval of the difference does not include zero, so the difference is clear. The report calls that *resolved*. An **open** marker means the difference could be zero.

---

## The overview figure at the top of the README

![Overview](../results/figures/fig0_overview.png)

**What it is.** The whole study in four small panels, made for a first look. Every number in it is taken from the figures below.

**How to read it.**
- (a) The data: 440 patients, each with four kinds of data.
- (b) The score of the clinical model (black, dotted line), of the clinical model with one molecular block added (grey triangles), and of all four blocks in one table (blue). None is above the dotted line.
- (c) The score of the three ways to combine the data, with nothing missing and then with one block removed. MOFA (green) stays above the clinical line; the other two stay below it.
- (d) In the three outside patient groups: in how many of 10 comparisons each method is clearly better than the clinical model (coloured part). The grey part is "no clear difference". None of the three is ever clearly worse.

**Keep in mind.** Panels b and c use the Cox model only. The full picture, with both models and all error bars, is in Figures 2, 3 and 5.

---

## Figure 1. The workflow

![Workflow](../results/figures/fig1_workflow.svg)

**What it is.** The plan of the whole analysis, from top to bottom.

**How to read it.**
1. Data: the four blocks for each patient. 440 patients have all four.
2. Estimation: every model is built and tested by cross-validation. The patients are split into five groups. The model is trained on four groups and tested on the fifth, and this is done for each group in turn. The whole thing is then repeated five times with different splits. A model is never tested on a patient it was trained on.
3. Inference: the 2,000 resamples that give the error bars.
4. Three questions: Part 1 asks whether omics helps, Part 2 compares the integration methods, and Part 3 looks at the biology.
5. Checks and report.

**Why it matters.** The 34 comparisons that decide the answers were written down in [config/config.yaml](../config/config.yaml) before any model was run. That way the questions could not be changed after the results were known.

## Supplementary figure. From all patients to the 440 analysed

![Cohort flow](../results/figures/figS_cohort_flow.png)

**What it shows.** 509 TCGA lung adenocarcinoma patients have a usable follow-up record. 5 have no expression data, 8 more have no mutation data and 56 more have no methylation data. That leaves 440 patients, who have all four blocks.

**Keep in mind.** Most of the patients lost are lost because methylation is missing. Requiring all four blocks makes the comparison fair, but the cohort is smaller.

## Figure 2. Does molecular data predict better than clinical data?

![Prediction](../results/figures/fig2_prediction_pfi.png)

**The question.** If you know a patient's clinical details, does adding their gene activity, mutations or methylation help you predict how soon the cancer will progress?

**How to read it.** Each row is one set of data. The dot is its score and the line is its 95% interval. The dotted vertical line marks the clinical model's score, and the grey line marks a coin toss (0.5). The left panel uses the Cox model and the right panel the forest.

**What it shows.**
- Clinical data alone score about 0.60.
- Each omics block alone is weak: between 0.48 and 0.55, close to a coin toss.
- Adding a block to the clinical data does not move the score above the clinical line. Adding everything at once (early fusion, the bottom row) makes it worse.

**In one sentence.** In these patients, routine clinical information already captures what the molecular data could add to prediction.

**Keep in mind.** The single-row intervals overlap a lot. The firm comparisons are the paired ones in Figures 3 and 4, because there both models are scored on the same patients.

## Figure 3. Which way of combining the data is best, and what if a block is missing?

![Integration](../results/figures/fig3_integration_pfi.png)

**The question.** In real hospitals, some patients will not have every test. If a model was trained on all four blocks and a new patient is missing one, does the model still work?

**How to read it.**
- Top row (a, b): the score of each method in five situations. From left to right: nothing missing, then no expression, no methylation, no mutation, and finally clinical data only. The dotted line is the clinical model.
- Bottom row (c, d): how much better late fusion and MOFA do than early fusion in the same situation. Points to the right of the zero line mean better than early fusion. Filled markers are clear differences.

**What it shows.**
- With the Cox model, MOFA (green) is the highest method whenever any omics block is present, and its score hardly changes when one block is removed: 0.607 to 0.611.
- MOFA beats early fusion under both models, by about 0.036. This is the most consistent positive result of the study.
- Early fusion gets *better* when omics blocks are removed. Its extra features were hurting it.
- With all omics removed, every method falls back to about the clinical model's score, as it should.

**Keep in mind.** MOFA sits a little above the clinical line (0.611 against 0.598), but that gap is not clear. It may be zero, so the project does not claim that MOFA beats clinical data.

## Figure 4. All 34 planned comparisons

![All comparisons](../results/figures/fig4_contrasts_pfi.png)

**What it is.** Every comparison that was decided in advance, 17 per model type. Each row reads "first method minus second method".

**How to read it.** Points right of zero favour the first method. Black filled points are clear differences, and grey open points are not.

**What it shows.** 11 of the 34 comparisons are clear; about 2 would be expected by chance alone. All 9 clear wins are an integration method (MOFA or late fusion) beating early fusion or late fusion. Both clear losses are an omics block added to clinical data doing worse than clinical data alone.

**Keep in mind.** No correction is made for running 34 comparisons. They were fixed in advance, which is the main protection against chance findings.

## Figure 5. Does it hold in other hospitals' patients?

![External validation](../results/figures/fig5_external.png)

**The question.** A model can look good on the patients it was developed on and fail elsewhere. Here the models trained on the 440 TCGA patients were applied, without any change, to three separate patient groups from Japan and the United States (GEO cohorts GSE31210, GSE68465 and GSE72094).

**How to read it.** Each column is one patient group and one outcome. The number of patients and events is printed on top. Each row is a method. The position shows how much better (right of zero) or worse (left of zero) the method does than the clinical model. The top row of panels uses the Cox model and the bottom row the forest. "Same as clinical" means the model gave exactly the clinical model's predictions there, because it kept no gene at all.

**What it shows.** In these patients molecular data do help. Late fusion beats the clinical model in 6 of the 10 panels and MOFA in 5 of 10. Neither is ever worse. Their largest gains are about 0.08 with the Cox model and about 0.12 with the forest.

**Keep in mind.** These groups have only gene expression and four clinical facts, not ten. So the clinical model is weaker here than in TCGA, and part of the gain comes from that weaker baseline, not from the method alone.

## Figure 6. What the ten MOFA factors capture

![MOFA factors](../results/figures/fig6_mofa_factors.png)

**What it is.** MOFA summarises thousands of measurements per patient as ten numbers, the factors. This figure describes them.

**How to read it.**
- (a) How much of each block's variation each factor captures, in percent. Darker blue means more.
- (b) How strongly each factor is linked to progression. Bars past the dotted lines at ±2 are a clear link. Negative means a higher factor value goes with lower risk.
- (c) How each factor relates to patient characteristics. Blue is a negative correlation and orange a positive one.

**What it shows.** Only factor 2 is clearly linked to outcome (z = −3.3). It is also the only factor that draws on all three omics blocks. It goes with a lower mutation burden (−0.57). Factor 1 is almost purely methylation and is not linked to outcome.

**Why it matters.** It explains Figure 3. MOFA hands the survival model a few numbers instead of thousands, and one of them carries the signal, so the model has little room to learn noise.

## Figure 7. Two lists of genes, two kinds of biology

![Gene lists](../results/figures/fig7_biology.png)

**The question.** Which genes are behind the predictions? Two lists are compared:
- *prognostic* genes: genes whose activity, taken one at a time, is linked to higher or lower risk;
- *model* genes: the genes the Cox model actually chose to use.

You might expect these to be the same genes. They are not.

**How to read it.**
- (a) Genes are grouped into modules, groups of proteins that work together. The table counts how many genes of each list fall in each module, and darker blue means a larger share.
- (b) For each list, how many partner proteins each gene has. The bar is the median.
- (c) How many genes two lists share (filled dot) against the number expected by chance (open dot).
- (d) How many protein-protein links run between two lists, against the number expected by chance.

**What it shows.**
- The higher-risk prognostic genes sit in modules 1 and 3, which run cell division (the cell cycle). Fast-dividing tumours do worse.
- The model genes sit mostly in modules 4 and 7: mucins and other genes that mark mature, differentiated lung cells, such as CLDN2 and MUC21.
- Cell-division genes are highly connected (median 13 partners). Model genes are not (median 2).
- The lists share more genes than chance (13 against 3.1), yet there are far fewer links between them than expected (51 against 427).

**A likely reason.** Dozens of cell-division genes carry the same information. A penalised model needs only a little of it, so it spends its genes on other, independent signals. This is an interpretation, not something the project tested.

**Keep in mind.** The expected 427 in panel d comes from a shuffle that does not keep the number of partners per gene. The direction (far fewer links than expected) is reliable, and the exact size is not.

## Figure 8. The protein network, drawn in Cytoscape

![Network by gene list](../results/figures/network_cytoscape_lists.png)

**What it is.** A map of the genes from the five lists. Each shape is a gene, and a line means the two proteins are known to interact (from the STRING database). Genes are grouped into modules, and each module is named after its main biological function.

**How to read it.** Colour and shape show the list a gene belongs to: vermillion circles are higher-risk genes, blue diamonds protective genes, green squares model genes, purple triangles MOFA factor 2 genes, orange hexagons proliferation genes, and black octagons genes in more than one list. A bigger shape means a stronger link to outcome. The position of a gene inside its module means nothing.

**What it shows.** The same story as Figure 7, as a picture. Modules 1 and 3 (cell division) are full of vermillion risk genes and tightly connected. Modules 4 and 7 (surfactant and mucin genes) hold most of the green model genes and are sparse.

The same network coloured from blue (protective) to vermillion (risk): [network_cytoscape_coxz.png](../results/figures/network_cytoscape_coxz.png). An overview drawn in Python: [network.png](../results/figures/network.png). To explore the network yourself, open [results/network/network.cys](../results/network/network.cys) in Cytoscape.

## Figure 9. Checks that the results can be trusted

![Checks](../results/figures/fig8_checks.png)

**(a) Shuffled outcome.** The outcomes were shuffled at random between patients, and every model was run again. If the pipeline leaked information from the test patients, the models would still score well. They fall to a coin toss (about 0.51, grey), while on the real outcome they score 0.56 to 0.61 (blue). The pipeline does not cheat.

**(b) Fixed number of genes.** Is the "omics does not help" result just bad tuning? Here each omics block is fixed at 50, 500 or 2,000 features. Every line stays below zero, meaning below the clinical model, at every size, and is mostly lower with more features.

**(c) A second scoring rule.** Each of the 34 comparisons is scored with Uno's C (across) and with Harrell's C, an older version of the score (up). The points lie close to the diagonal (r = 0.91), so the two scores mostly agree. 27 of 34 verdicts are the same, and 5 comparisons change sign.

The figure is numbered 9 in the report; its file is `fig8_checks.png`.

## Figure 10. What a score of 0.60 looks like

![Survival by predicted risk](../results/figures/fig9_survival_pfi.png)

**The question.** "Uno's C = 0.60" is hard to picture. This figure shows what it means for patients.

**How to read it.** Each model ranked the 440 patients by predicted risk, always using a model that had not seen the patient. The patients were then split into three equal groups: low (blue, solid), middle (orange, dashed) and high (vermillion, dotted) predicted risk. Each curve shows the share of a group still free of progression over five years. The table under each panel gives how many patients were still being followed at each time point.

**What it shows.**
- Every model picks out a clear high-risk group. At three years about a third of the high-risk group is free of progression, against about 60% of the low-risk group.
- The clinical Cox model (a) cannot tell its low and middle groups apart: their curves cross. With MOFA (b) the three groups are in order.

**Keep in mind.** This is a picture of the scores already reported, not a new test. It does not show that MOFA beats the clinical model; that comparison (Figure 3) is not clear. This figure was added after the first run.

The same figure for overall survival (death from any cause): [fig9_survival_os.png](../results/figures/fig9_survival_os.png).

## Figure 11. What MOFA factor 2 really is

![Factor 2](../results/figures/fig10_factor_biology.png)

**The question.** Factor 2 is the one factor linked to outcome (Figure 6). It is a single number per patient. What does it measure?

**How to read it.**
- (a) How factor 2 correlates with known biological programmes (groups of marker genes), with mutations and with patient characteristics. Points left of zero mean "goes down when factor 2 goes up". Filled points are clear.
- (b) How strongly factor 2 is linked to progression, first as it is, then after removing the part of it that another variable explains. Blue bars past the dotted line are still a clear link, and grey bars are not.

**What it shows.**
- Factor 2 measures how fast the tumour divides. Its strongest correlation is with the cell-division programme (−0.82). At the other end is lung differentiation (+0.64). A low value means a fast-dividing tumour, and a high value a slow, more mature one.
- Remove the cell-division part and the link to outcome almost disappears (z from −3.3 to −0.7). Remove mutation burden instead and the link stays (−3.8). So cell division, not mutation count, is why factor 2 predicts outcome.
- Removing stage or all clinical facts weakens the link only partly (−2.5 and −2.6).

**Keep in mind.** The factor and the programmes come from the same expression data, so this describes the factor; it does not confirm it independently. The marker gene lists are short and hand-picked. This figure was added after the first run and is exploratory.

---

## Overall survival versions

The main analysis uses time to progression. As a check, the whole analysis was repeated with overall survival (time to death from any cause, 149 deaths). These figures are drawn exactly like Figures 2, 3, 4 and 10:

- [fig2_prediction_os.png](../results/figures/fig2_prediction_os.png): the same picture as Figure 2. Clinical alone scores 0.634, and no omics block added to it is clearly better.
- [fig3_integration_os.png](../results/figures/fig3_integration_os.png): MOFA and late fusion still beat early fusion with the forest, but not clearly with the Cox model.
- [figS_contrasts_os.png](../results/figures/figS_contrasts_os.png): 8 of 34 comparisons are clear.
- [fig9_survival_os.png](../results/figures/fig9_survival_os.png): survival curves by predicted risk.

## Other files in the figures folder

Every figure above has a PDF beside the PNG; the PDF is the version for printing and journals. The numbers behind every panel are in [results/source_data/](../results/source_data/), one CSV per panel. `contrasts_pfi.png`, `contrasts_os.png` and `external.png` are quick-look plots written by the analysis steps while they run. The figures above replace them.
