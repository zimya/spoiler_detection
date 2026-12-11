#import "@preview/charged-ieee:0.1.4": ieee

#show: ieee.with(
  title: [Plot-Aware Spoiler Detection for Chinese Short Movie Reviews],
  authors: (
    (
      name: "Zongyu Hu",
      department: "DATASCI 507: Data Science Analytics Using Python",
      organization: "University of Michigan",
      location: "Ann Arbor, MI, USA",
    ),
  ),
  abstract: [
    Douban's short-comment feed caps posts at 300 Chinese characters without a spoiler toggle, so one sentence naming a killer or twist can ruin a thriller in seconds. We build a Python and Hugging Face pipeline on 31,910 Chinese short reviews across 11 films (six from Kaggle's DMSC corpus and five scraped from Douban and Mtime) using a three-run plot-grounded GPT-5.4-mini weak-labeling ensemble (1x medium, 2x high) audited against 219 blind human labels with inverse probability weighting (IPW). Three-run smoothing lifts teacher IPW $F_1$ from 0.729 to 0.783 (majority vote) and IPW PR-AUC from 0.614 to 0.734 (soft targets). Training student encoders on continuous soft targets across four stages examines capacity, plot grounding, and asymmetric costs. On #emph[Your Name], scaling from TF-IDF + LR to RoBERTa-large (330M) lifts held-out PR-AUC from 0.7796 to 0.8430, reaches 0.9003 to 0.9328 human-gold IPW PR-AUC and 0.9900 counterfactual PR-AUC, and achieves 0.0% trigger-word false alarms at 0.50 (96.25% counterfactual accuracy at the validation threshold); Captum Integrated Gradients confirms contextual cue suppression. Under strict movie-level 3-fold group cross-validation, text-only RoBERTa-base loses 24.5 PR-AUC points on #emph[Your Name]. Douban's spoiler-free synopsis hurts RoBERTa-base on every split, whereas a compressed full plot lifts 3-layer RBT3 across all targets (+13.4 points on unseen in-domain films to 0.4664, +8.0 on three suspense films to 0.5904, and +9.4 on #emph[Spider-Man: Far From Home] to 0.3938), while a swapped plot drops suspense PR-AUC to 0.4213. With five training plots per fold, RBT3 beats RoBERTa-base on suspense OOD (0.5904 vs. 0.4606) because the larger model overfits those five passages. Enforcing 90% recall (FNR at most 10%) masks 24.8% to 27.7% of benign in-domain comments and 32.5% to 36.1% on suspense OOD; Focal Loss achieves the highest 3-fold suspense PR-AUC (0.6121), lowest Brier score (0.0693), lowest suspense masking cost (32.53%), and tight thresholds (0.192 to 0.216), making click-to-reveal filtering practical once calibrated across multiple films.
  ],
  index-terms: (
    "Spoiler detection",
    "Chinese short reviews",
    "plot grounding",
    "interpretability",
    "asymmetric cost",
  ),
  bibliography: bibliography("reference.bib"),
)

#set text(font: ("Times New Roman", "PingFang SC"), size: 10pt, spacing: .35em)
#show raw: set text(font: "Courier New", ligatures: false, size: 8.5pt, spacing: 100%)
#show figure: set block(spacing: 7.5pt)
#show figure: set place(clearance: 8.5pt)

= Introduction

Before buying a movie ticket, many Chinese viewers skim Douban's short-comment feed to check audience reception. Douban provides a manual spoiler checkbox for long essays, yet the short-comment section, which caps posts at 300 characters and draws most casual readers, relies on viewer restraint. One sentence naming a killer or late-act twist can ruin a thriller in two seconds.

Public spoiler benchmarks focus on English platforms such as TV Tropes, Goodreads, and IMDb, leaving labeled datasets and reproducible baselines for Chinese short reviews scarce. Building a workable filter also exposes three practical problems that accuracy hides: classifiers can memorize surface trigger words instead of recognizing plot disclosures, text-only encoders cannot tell whether a sentence spoils an unseen movie whose plot they have never read, and missing a spoiler hurts readers far more than collapsing a harmless review behind a click-to-reveal mask.

We build a Python and Hugging Face pipeline to answer three questions. First (RQ1), on a single twist-driven film, does scaling Transformer capacity produce genuine contextual disambiguation, or do larger models just memorize trigger words like "ending," "twist," and "killer"? Second (RQ2), under strict movie-level splits with zero title overlap, does appending a spoiler-free official synopsis or a compressed full plot improve cross-movie generalization over review text alone? Third (RQ3), when deployment caps false negatives at $"FNR" <= 10%$ (at least 90% recall), what fraction of harmless comments gets masked, and how do asymmetric losses affect threshold stability?

= Related Work

Early spoiler detection treated the task as lexical classification backed by metadata. Boyd-Graber et al. #cite(label("https://doi.org/10.1002/meet.14505001073")) compiled a TV Tropes corpus and showed that lexical features alone struggle, whereas genre and narrative-timing cues improve accuracy. Later neural architectures modeled genre shifts, user habits, and syntax. Chang et al. #cite(label("10.1007/978-3-319-93034-3_15")) proposed a genre-aware attention network (DNSD) to capture genre-specific spoiler patterns. Wan et al. @wan-etal-2019-fine released a large Goodreads corpus and built SpoilerNet, a hierarchical attention model capturing item-specific language and user spoiler rates. To keep classifiers from firing on figurative phrases like "killing me," Chang et al. @chang-etal-2021-killing introduced SDGNN, propagating syntactic dependencies through a graph neural network.

Recent work argues that review text hits a ceiling without factual knowledge of the film. Wang et al. @wang-etal-2023-detecting built the LCS movie-review benchmark and proposed MVSD, combining movie knowledge graphs with user interaction networks to outperform text-only encoders. Graph-based user modeling helps on mature platforms with rich user histories, but it cannot score anonymous short comments or newly released films without interaction graphs. For Chinese short-text classification, Cui et al. @9599397 released whole-word-masked BERT/RoBERTa encoders (`chinese-roberta-wwm-ext`) alongside the 3-layer `rbt3` family. We pair these Hugging Face cross-encoders with a single compressed plot summary and evaluate cross-movie generalization, attributions, and low-FNR costs.

= Methodology

== Problem Formulation and Metrics

We compare two binary classifiers mapping a review $x$ to a spoiler probability $hat(p) in [0, 1]$: a text-only encoder $f_theta (x)$ and a plot-conditioned cross-encoder $f_theta (x, c)$ formatted as `[CLS] review [SEP] context [SEP]`. Because spoilers make up only 10% to 16% of short comments, predicting all zeros exceeds 84% accuracy. We omit accuracy and report PR-AUC (average precision), positive-class $F_1$, recall-weighted $F_2$ ($beta = 2$), Brier score, and false positive rate (FPR) at $"Recall" >= 0.90$ ($"FNR" <= 10%$).

== Hybrid Corpus, Weak Labeling, and Human IPW Audit

We assemble 31,910 deduplicated reviews across 11 films from two sources. Six mainstream titles come from Kaggle's Douban Movie Short Comments dataset (`DMSC.csv`): #emph[Your Name], #emph[Zootopia], #emph[Goodbye Mr. Loser], #emph[The Avengers], #emph[Avengers: Age of Ultron], and #emph[Captain America: Civil War]. Because raw Douban feeds contain mostly brief reactions ("great film!"), uniform sampling wastes labeling budget while dropping short posts creates a length shortcut. For each DMSC film, we draw 3,000 unique reviews stratified at 80% long ($>= 30$ characters) and 20% short anchors ($< 30$ characters).

To cover classic twist-heavy thrillers missing from `DMSC.csv`, we scraped five titles from Douban and Mtime (13,910 unique reviews after cross-platform deduplication): #emph[Fight Club] (5,637), #emph[The Invisible Guest] (2,542), #emph[Andhadhun] (2,039), #emph[The Usual Suspects] (1,848), and #emph[Spider-Man: Far From Home] (1,844). For all 11 films, we compiled `movies_meta.csv` with Douban's spoiler-free official synopsis (`douban_desc`, 279 to 508 characters) and a condensed Chinese full plot summary derived from Wikipedia (`short_plot`, 223 to 301 characters).

All 31,910 reviews were labeled three times using OpenAI's `gpt-5.4-mini` (one `medium` run plus two `high` reasoning-effort runs, Pydantic Structured Outputs) grounded in each film's `short_plot`. Calls were batched by movie (20 reviews per call with prompt caching) and checked for exact ID alignment and concrete Chinese rationales, with automatic retry and batch bisection on errors. Combining the three runs (`smooth_labels.py`) produces a 3-run majority-vote binary target (`>= 2/3`, flagging 3,374 spoilers or 10.57%, from 2.63% on #emph[Zootopia] to 14.80% on #emph[Your Name]) alongside a continuous soft target $q_i = ("vote_sum") / 3 in {0, 1/3, 2/3, 1}$ (mean 10.75%) that captures borderline uncertainty across the 5.00% (1,597) split-vote reviews.

To audit teacher bias and evaluate students against human judgment, we drew 300 blind gold reviews across all 11 films from the initial `medium` stratification, enriched to 110 GPT-positive and 190 GPT-negative items. Each item retains its frozen Horvitz-Thompson inverse probability weight $w_i = N_(m,y) / n_(m,y)$, which remains unbiased for any relabeling scheme. All 300 gold IDs were excluded from every train, validation, and GPT-test split in Stages 1 to 4. Blind human labeling was completed on 219 items covering all eight titles that appear in any test or OOD split (27 to 28 per title; the remaining 81 belong to the three Avengers and Civil War titles used only for training and validation).

== Stage 1: Single-Movie Capacity Ladder and Attribution

Stage 1 isolates parameter scaling from cross-movie transfer on #emph[Your Name]. Excluding the 27 gold rows leaves 2,973 reviews, split 70/15/15 jointly stratified by majority-vote label and length into 2,081 train (302 positives), 446 validation (65), and 446 test (65). We train character 1-to-3-gram TF-IDF + Logistic Regression ($C in {0.5, 1, 2, 5, 10}$ on binary majority targets), RBT3 (`hfl/rbt3`, 3L, lr $3 times 10^(-5)$), RoBERTa-base (`hfl/chinese-roberta-wwm-ext`, 110M, lr $2 times 10^(-5)$), and RoBERTa-large (`hfl/chinese-roberta-wwm-ext-large`, 330M, lr $1.5 times 10^(-5)$, batch 16 with 2x accumulation) for 5 epochs with AdamW, 10% linear warmup, and validation PR-AUC checkpointing, with neural models minimizing soft cross-entropy against $q_i$.

To test lexical shortcuts directly, we wrote an 80-item counterfactual stress set for #emph[Your Name] (zero overlap with the corpus): 40 trigger-word non-spoilers containing terms like "spoiler," "killer," "died," or "ending" without disclosing plot events, and 40 implicit spoilers hinting at concrete twists (such as the 2013 vs. 2016 gap or writing "I love you" on the palm) without obvious trigger words. On six high-disagreement cases, we compute token attributions via Captum `LayerIntegratedGradients` (32 steps against a `[PAD]` baseline).

== Stages 2 and 3: Movie-Level Group CV and Context Ablation

Stages 2 and 3 enforce strict movie-level splits so zero reviews from validation or test films enter training. Four scraped titles stay frozen as a shared OOD benchmark: 6,346 reviews (718 majority-vote positives; 83 human gold) from the three suspense films (#emph[The Invisible Guest], #emph[Andhadhun], #emph[The Usual Suspects]), plus 1,817 reviews (193 positives; 27 gold) from #emph[Spider-Man: Far From Home] as a cross-source superhero control. The remaining seven titles form a 3-fold group CV setup: each fold trains on five films including #emph[Fight Club] (length-balanced 80% $>= 30$ / 20% $< 30$, 1,500 per film, 7,500 total), validates on one unseen Marvel film, and tests on one unseen DMSC film (#emph[Goodbye Mr. Loser] in Fold 1, #emph[Your Name] in Fold 2, #emph[Zootopia] in Fold 3).

Stage 2 trains text-only baselines (TF-IDF with $C in {0.1, 0.25, 0.5, 1, 2}$; RBT3 and RoBERTa-base trained on soft targets $q_i$ with label smoothing 0.05, weight decay 0.02, 4 epochs, `max_length=384`, half-epoch validation PR-AUC checkpointing). Stage 3 uses the same splits, soft targets, and hyperparameters to compare (a) text only, (b) official Douban synopsis, and (c) compressed full plot on RBT3 and RoBERTa-base with `truncation="only_second"` and `max_length=512`. Reviews are never truncated; only 0.13% of Fold 1 training pairs and 0.92% of OOD pairs exceed 512 tokens with `short_plot` (vs. 1.63% and 1.13% for `douban_desc`). Every test split is scored twice: once with its matched plot and once with a swapped Wrong-Plot from another title.

== Stage 4: Asymmetric Cost Optimization

Stage 4 compares four soft-target losses on Stage 2 splits without uniform label smoothing: soft cross-entropy (CE), square-root weighted CE ($w_+ = sqrt(N_- / N_+)$), full-ratio weighted CE ($w_+ = N_- / N_+$), and soft Focal Loss ($gamma = 2.0, alpha_+ = 0.75$). We run all four losses across three folds on RBT3 + full plot and on Fold 1 for RoBERTa-base text only, evaluating two low-FNR operating rules: (1) Val-Calibrated ($tau_("val")$), transferring the validation 90%-recall threshold unchanged to test films; and (2) Intrinsic ($"FPR" @ "Recall" = 0.90$), reading minimum masking cost directly from the target PR/ROC curve. All neural models ran in PyTorch on Apple Silicon MPS.

= Results and Analysis

== Stage 0: Weak-Labeling Smoothing and Gold Audit

Across the full 31,910-review corpus, pairwise agreement between individual runs is 96.5% to 96.8% ($kappa = 0.819$ to $0.835$), meaning single calls suffer ~3.4% flip noise concentrated on borderline reviews. Table I compares single-run teachers against the 3-run smoothed ensembles on the 219 blind human labels. Single `medium` achieves unweighted $kappa = 0.803$ ($F_1 = 0.875$, 20 disagreements), while IPW reveals a conservative recall gap (0.610 recall, 0.729 $F_1$, vs. 15.71% true spoiler rate). Single `high` runs reduce DMSC misses (DMSC IPW $F_1$ from 0.599 to 0.795--0.802) yet exhibit run-to-run variance on suspense OOD. Three-run majority voting (`>=2/3`) eliminates random flips, raising unweighted $kappa$ to 0.851 (15 disagreements: 9 FN, 6 FP) and IPW $F_1$ to 0.783 (precision 0.938). Furthermore, the continuous soft target $q_i = ("vote_sum") / 3$ lifts IPW PR-AUC from 0.614 to 0.734 (95% stratified bootstrap CI $[+0.030, +0.217]$, $p < 0.003$) and cuts IPW Brier score from 0.071 to 0.055.

#figure(
  table(
    columns: (auto, auto, auto, auto, auto, auto),
    align: (left, right, right, right, right, right),
    stroke: none,
    inset: (x: 2.5pt, y: 1.4pt),
    table.hline(stroke: 0.8pt),
    table.header([*Scheme (Subset)*], [*$kappa$*], [*Prec.*], [*Rec.*], [*F1*], [*F2*]),
    table.hline(stroke: 0.4pt),
    [Single Med (Unw)], [0.803], [0.875], [0.875], [0.875], [0.875],
    [3-Run Maj3 (Unw)], [*0.851*], [*0.922*], [*0.888*], [*0.905*], [*0.894*],
    table.hline(stroke: 0.4pt),
    [Single Med (IPW)], [0.690], [0.907], [0.610], [0.729], [0.653],
    [High #1 (IPW)], [0.718], [0.856], [0.679], [0.757], [0.708],
    [High #2 (IPW)], [0.724], [0.935], [0.639], [0.759], [0.682],
    [*3-Run Maj3 (IPW)*], [0.751], [*0.938*], [0.673], [0.783], [0.713],
    [3-Run Union (IPW)], [*0.763*], [0.845], [*0.755*], [*0.798*], [*0.772*],
    table.hline(stroke: 0.8pt),
  ),
  caption: [Stage 0 audit on 219 blind human labels (Unw: unweighted; IPW: $N_"eff"=22.9$k; Union: `>=1/3`).],
) <tab:stage0>

Inspecting the 15 Maj3 disagreements shows remaining teacher misses are mostly premise-level twists (marking a fake-blind pianist witnessing a murder in #emph[Andhadhun] as setup), while false positives are short ending allusions. We therefore train student encoders on soft targets $q_i$ and evaluate against Maj3 alongside human gold IPW scores.

== Stage 1: Capacity vs. Keyword Shortcuts (RQ1)

#figure(
  image("../outputs/stage1/figures/stage1_model_comparison.svg", width: 84%),
  placement: top,
  scope: "parent",
  caption: [Stage 1 single-movie capacity ladder on #emph[Your Name]: PR-AUC on Test, Human Gold (IPW), and Counterfactual sets (left); Test and Gold F1 (middle); counterfactual trigger-word FPR and implicit-spoiler FNR at validation-optimal thresholds (right).],
) <fig:stage1_comp>

Fig. 1 shows cleaner rankings with smoothed supervision on #emph[Your Name]. Held-out Test PR-AUC climbs from 0.7796 (TF-IDF + LR) and 0.7173 (RBT3) to 0.8286 (RoBERTa-base) and 0.8430 (RoBERTa-large), while validation-tuned Test $F_1$ reaches 0.7397. On the 27 human gold reviews, RoBERTa-base reaches 0.9328 IPW PR-AUC (0.8432 IPW $F_1$) and RoBERTa-large reaches 0.9003 IPW PR-AUC (0.8182 unweighted $F_1$ at 0.50, vs. 0.5000 for TF-IDF).

The counterfactual stress set separates surface matching from plot comprehension. TF-IDF assigns its largest positive weights to tokens like "like you" (+4.97), "character" (+4.59), "three" (+4.34), "after" (+4.24), and "hand" (+4.11). On the 40 implicit spoilers lacking those cues, TF-IDF misses 92.5% at threshold 0.50 (37.5% after threshold tuning). RoBERTa-large reaches 0.9900 counterfactual PR-AUC, cuts implicit-spoiler FNR to 5.0% at its validation-optimal threshold (96.25% overall accuracy), and produces 0.0% false alarms at 0.50 across all 40 trigger-word non-spoilers (maximum probability 0.4512; 2.5% at validation threshold).

Captum `LayerIntegratedGradients` gives token-level evidence for RQ1. On trigger-word non-spoiler `CF_T03` ("Before the film started I thought there would be a killer or mystery twist, but the romance won me over"), RBT3 misfires ($p = 0.544$), whereas RoBERTa-base ($p = 0.002$) and RoBERTa-large ($p = 0.001$) assign strong negative attribution to "opening" ($-0.265, -0.554$) and "mystery" ($-0.210$). Similarly, on `CF_T20` ("...applause during credits"), RBT3 fires ($p = 0.661$) while RoBERTa-base/large suppress "credits/roll" ($p = 0.002, 0.004$). On implicit spoiler `CF_I16` ("...because one side was already not in the same year"), RBT3 misses the twist ($p = 0.028$), whereas RoBERTa-base ($p = 0.930$) and RoBERTa-large ($p = 0.680$) assign positive attribution to the broken-contact and temporal tokens.

== Stages 2 and 3: Cross-Movie Ceiling and Plot Grounding (RQ2)

Table II reports 3-fold group CV PR-AUC for Stage 2 (text only) and Stage 3 (official synopsis, full plot, and swapped Wrong-Plot checks), paired with Fig. 2.

#figure(
  table(
    columns: (auto, auto, auto, auto, auto, auto, auto, auto),
    align: (left, left, right, right, right, right, right, right),
    stroke: none,
    inset: (x: 3.5pt, y: 2.3pt),
    table.hline(stroke: 0.8pt),
    table.header(
      [*Model*], [*Context*], [*ID Test*], [*Susp. OOD*], [*Susp. Wrong*], [*Gold IPW*], [*Marvel OOD*], [*Marv. Wrong*]
    ),
    table.hline(stroke: 0.4pt),
    [TF-IDF + LR], [Text only], [0.261 $plus.minus$ .134], [0.401 $plus.minus$ .020], [--], [0.569 $plus.minus$ .008], [0.288 $plus.minus$ .026], [--],
    [RBT3 (3L)], [Text only], [0.333 $plus.minus$ .179], [0.510 $plus.minus$ .009], [--], [0.740 $plus.minus$ .004], [0.300 $plus.minus$ .008], [--],
    [RBT3 (3L)], [Official syn.], [0.380 $plus.minus$ .168], [0.520 $plus.minus$ .026], [0.509 $plus.minus$ .023], [0.711 $plus.minus$ .021], [0.290 $plus.minus$ .037], [0.281 $plus.minus$ .035],
    [RBT3 (3L)], [*Full plot*], [*0.466* $plus.minus$ .163], [*0.590* $plus.minus$ .012], [0.421 $plus.minus$ .021], [*0.755* $plus.minus$ .025], [*0.394* $plus.minus$ .016], [0.291 $plus.minus$ .019],
    [RoBERTa-b], [Text only], [0.408 $plus.minus$ .171], [*0.613* $plus.minus$ .008], [--], [*0.803* $plus.minus$ .030], [0.384 $plus.minus$ .025], [--],
    [RoBERTa-b], [Official syn.], [0.344 $plus.minus$ .198], [0.464 $plus.minus$ .115], [0.441 $plus.minus$ .093], [0.605 $plus.minus$ .089], [0.279 $plus.minus$ .016], [0.307 $plus.minus$ .035],
    [RoBERTa-b], [Full plot], [*0.490* $plus.minus$ .141], [0.461 $plus.minus$ .046], [0.396 $plus.minus$ .049], [0.609 $plus.minus$ .130], [*0.439* $plus.minus$ .022], [0.152 $plus.minus$ .071],
    table.hline(stroke: 0.8pt),
  ),
  placement: top,
  scope: "parent",
  caption: [Stages 2 and 3 cross-movie 3-fold Group CV results (PR-AUC, mean $plus.minus$ std). "Wrong" columns pair test reviews with a swapped plot from another movie at inference.],
) <tab:stage23>

#figure(
  image("../outputs/stage3/figures/stage3_3fold_ablation.svg", width: 76%),
  placement: top,
  scope: "parent",
  caption: [Stage 3 three-way context ablation (3-fold mean $plus.minus$ std PR-AUC) comparing text-only, official Douban synopsis, and compressed full plot on RBT3 (left) and RoBERTa-base (right).],
) <fig:stage3_ablation>

Without plot context (Stage 2), classifiers hit an unseen-plot ceiling. On #emph[Your Name], RoBERTa-base loses 24.5 PR-AUC points when trained on other films (0.5832 in Fold 2 vs. 0.8286 in Stage 1). Across three folds, text-only RoBERTa-base averages 0.4080 on unseen ID movies, 0.6134 on Suspense OOD (0.8030 gold IPW), and 0.3842 on #emph[Spider-Man: Far From Home], ahead of RBT3 (0.5105 Suspense OOD) and TF-IDF (0.4007).

In Stage 3, Douban's spoiler-free official synopsis is ineffective or harmful. Because blurbs hide twists and endings, RBT3 drops on gold IPW (0.740 to 0.711) and Marvel OOD (0.300 to 0.290), while RoBERTa-base degrades everywhere (ID 0.408 to 0.344; Suspense OOD 0.613 to 0.464; Marvel OOD 0.384 to 0.279). Swapping a wrong synopsis barely changes scores (0.520 vs. 0.509 on RBT3 Suspense OOD; 0.279 vs. 0.307 on RoBERTa-base Marvel OOD), confirming no causal alignment.

Full plot summaries lift RBT3 across every target: ID Test rises +13.4 points (0.333 to 0.466), Suspense OOD rises +8.0 points (0.510 to 0.590), Suspense Gold IPW reaches 0.755, and #emph[Spider-Man: Far From Home] climbs +9.4 points (0.300 to 0.394). Swapping in a Wrong-Plot causes PR-AUC to collapse everywhere (ID to 0.301, Suspense to 0.421, Marvel to 0.291), verifying factual alignment.

Comparing RBT3 and RoBERTa-base with full plots exposes a capacity-versus-overfitting trade-off. RoBERTa-base with full plot improves on ID movies (0.490), Marvel OOD (0.439, collapsing to 0.152 under Wrong-Plot), and #emph[Andhadhun] (0.739 to 0.774 across folds), yet falls behind RBT3 on Suspense OOD overall (0.461 vs. 0.590). Per-movie results trace this drop to #emph[The Usual Suspects] (0.297 to 0.391 vs. 0.542 to 0.578 text only) and #emph[The Invisible Guest] (0.397 to 0.508 vs. 0.561 to 0.581). Because each fold repeats only five unique plots across 7,500 examples, the 110M encoder memorizes those five passages as movie priors and misfires on character-dense unseen plots, whereas 3-layer RBT3 retains generalizable review-to-plot matching.

Inspecting the 30 hardest Fold 1 text-only false negatives in Suspense OOD (mean probability 0.0246) shows that `full_plot` lifts mean probability nearly tenfold to 0.2237 (RoBERTa-base, up to 0.4403), raising several #emph[Andhadhun] and #emph[The Invisible Guest] disclosures toward the detection boundary while terse metaphors remain hard without finer entity cues.

== Stage 4: Asymmetric Cost and Low-FNR Feasibility (RQ3)

Table III and Fig. 3 compare the four soft-target losses on RBT3 + full plot (3-fold mean) and RoBERTa-base text only (Fold 1). Unlike standard hard-label runs, soft-target Focal Loss is the clear all-around winner on RBT3 + full plot: it achieves the highest 3-fold Suspense OOD PR-AUC (0.6121, vs. 0.6029 for `weighted_ce_sqrt`, 0.5994 for `weighted_ce_full`, and 0.5949 for CE), the lowest Brier score (0.0693), the lowest intrinsic masking cost at 90% recall (0.3253 FPR, 26.1% precision), and remarkably tight validation thresholds (0.192 to 0.216). On Fold 1 RoBERTa-base text only, Focal Loss likewise achieves the top PR-AUC (0.6228), lowest Brier (0.0697), and highest $F_2$ (0.692).

#figure(
  table(
    columns: (auto, auto, auto, auto, auto, auto, auto),
    align: (left, right, right, right, right, right, right),
    stroke: none,
    inset: (x: 4pt, y: 2.3pt),
    table.hline(stroke: 0.8pt),
    table.header(
      [*Loss (Track)*], [*Susp. PR*], [*Brier*], [*Val Rec*], [*Int. FPR*], [*Gold FPR*], [*$tau_("val")$ Range*]
    ),
    table.hline(stroke: 0.4pt),
    [CE (RBT3 + full plot, 3-fold)], [0.595], [0.077], [0.770], [0.361], [*0.424*], [0.007 to 0.014],
    [W-CE sqrt (RBT3 + full plot)], [0.603], [0.073], [0.771], [0.361], [0.596], [0.022 to 0.048],
    [W-CE full (RBT3 + full plot)], [0.599], [0.072], [*0.789*], [0.346], [0.468], [0.024 to 0.036],
    [*Focal (RBT3 + full plot)*], [*0.612*], [*0.069*], [0.774], [*0.325*], [0.583], [*0.192 to 0.216*],
    table.hline(stroke: 0.4pt),
    [CE (RoBERTa text only, F1)], [0.592], [0.070], [0.868], [*0.297*], [0.641], [0.014],
    [Focal (RoBERTa text only, F1)], [*0.623*], [*0.070*], [0.865], [0.299], [0.606], [*0.188*],
    table.hline(stroke: 0.8pt),
  ),
  placement: top,
  scope: "parent",
  caption: [Stage 4 asymmetric loss comparison on Suspense OOD. "Val Rec" is realized recall using $tau_("val")$ transferred from the validation movie; "Int. FPR" and "Gold FPR" report intrinsic non-spoiler masking cost at Recall = 0.90.],
) <tab:stage4>

#figure(
  image("../outputs/stage4/figures/stage4_threshold_tradeoff.svg", width: 100%),
  placement: top,
  caption: [Stage 4 Fold 1 Suspense OOD trade-off curves for RBT3 + Full Plot (top) and RoBERTa-base Text Only (bottom): Spoiler Recall vs. Non-Spoiler FPR with the 90% recall target marked (left), and F2-score across thresholds (right).],
) <fig:stage4_tradeoff>

For RQ3, hitting $"FNR" <= 10%$ masks 24.8% to 27.7% of benign reviews on unseen ID movies and 32.5% to 36.1% on unseen suspense movies (precision 24% to 26%; 29.7% to 32.2% on Fold 1 text-only RoBERTa). Standard CE collapses its 90%-recall threshold into the brittle 0.007 to 0.014 tail, whereas Focal Loss anchors thresholds around 0.19 to 0.22. Because flagged Douban short comments collapse behind a click-to-reveal veil rather than being deleted, hiding roughly one in four to one in three benign posts to block 90% of spoilers is workable in practice. However, transferring $tau_("val")$ from a lower-spoiler validation title (such as #emph[The Avengers], 6.13% Maj3 spoilers) onto higher-spoiler suspense OOD films (10.1% to 12.6%) drops realized recall on RBT3 + full plot to 77.0% to 78.9%, and small 83-item gold IPW tail FPRs fluctuate (42.4% to 59.6%), so deployment requires multi-movie or quantile calibration.

= Limitations and Conclusion

Across 31,910 reviews from 11 films, three-run GPT smoothing (`1x medium + 2x high`) and soft-target training strengthen all four stages. For RQ1, scaling Transformer capacity on #emph[Your Name] removes trigger-word misfires (0.0% trigger FPR at 0.50 and 0.9900 counterfactual PR-AUC for RoBERTa-large) through contextual suppression verified by Captum attributions. For RQ2, text-only classifiers drop sharply on unseen titles, spoiler-free official synopses fail to help, and compressed full plots lift cross-movie generalization on lightweight RBT3 by +8.0 to +13.4 PR-AUC points, confirmed by Wrong-Plot drops. For RQ3, soft-target Focal Loss achieves the best ranking, calibration, and lowest 90%-recall suspense masking cost (32.53%) while keeping thresholds well-calibrated (0.192 to 0.216).

Three limitations remain. Training on only five distinct plots per fold led 110M-parameter RoBERTa-base to memorize passages on character-dense thrillers like #emph[The Usual Suspects]. Expanding to 50 or more films should let larger cross-encoders generalize. Per-film human gold sets remain small (27 to 28 reviews), increasing IPW variance in the 90%-recall tail. Cross-franchise spoilers (#emph[Spider-Man: Far From Home]) and genre base-rate shifts still require multi-movie calibration before rollout.
