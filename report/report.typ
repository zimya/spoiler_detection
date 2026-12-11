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
    Douban's short-comment feed caps posts at 300 Chinese characters without a spoiler toggle, so one sentence naming a killer or twist can ruin a thriller in seconds. We build a Python and Hugging Face pipeline on 31,910 Chinese short reviews across 11 films (six from Kaggle's DMSC corpus and five scraped from Douban and Mtime) using plot-grounded GPT-5.4-mini weak labeling audited against 219 blind human labels with inverse probability weighting (IPW). Four stages examine capacity, plot grounding, and asymmetric costs. On #emph[Your Name], scaling from TF-IDF + Logistic Regression to RoBERTa-large (330M) lifts held-out PR-AUC from 0.6539 to 0.7753, reaches 0.9201 human-gold IPW F1 and 0.9950 counterfactual PR-AUC, and drops trigger-word false alarms to 0.0%; Captum Integrated Gradients confirms contextual cue suppression. Under strict movie-level 3-fold group cross-validation, text-only encoders lose 21.0 PR-AUC points on an unseen film. Douban's spoiler-free synopsis hurts RoBERTa-base on every split, whereas a compressed full plot lifts 3-layer RBT3 across all targets (+14.4 points on unseen in-domain films to 0.4757, +9.7 on three suspense films to 0.5911, and +12.9 on #emph[Spider-Man: Far From Home] to 0.3992), while a swapped plot drops suspense PR-AUC to 0.4514. With five training plots per fold, RBT3 beats RoBERTa-base on suspense OOD (0.5911 vs. 0.5308) because the larger model overfits those five passages. Enforcing 90% recall (FNR at most 10%) masks 23.7% to 33.7% of benign comments; Focal Loss cuts gold IPW masking cost from 47.83% to 36.32% and stabilizes thresholds (0.127 to 0.193), making click-to-reveal filtering practical once calibrated across multiple films.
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

All 31,910 reviews were labeled using OpenAI's `gpt-5.4-mini` (`medium` reasoning effort, Pydantic Structured Outputs) grounded in each film's `short_plot`. Calls were batched by movie (20 reviews per call with prompt caching) and checked for exact ID alignment and concrete Chinese rationales, with automatic retry and batch bisection on errors. The teacher flagged 3,329 spoilers (10.43%), ranging from 2.77% on #emph[Zootopia] to 15.03% on #emph[Avengers: Age of Ultron].

To audit teacher bias and evaluate students against human judgment, we drew 300 blind gold reviews across all 11 films, enriched to 110 GPT-positive and 190 GPT-negative items. Each item stores its inverse probability weight $w_i = N_(m,y) / n_(m,y)$ to recover unbiased population metrics. All 300 gold IDs were excluded from every train, validation, and GPT-test split in Stages 1 to 4. Blind human labeling was completed on 219 items covering all eight titles that appear in any test or OOD split (27 to 28 per title; the remaining 81 belong to the three Avengers and Civil War titles used only for training and validation).

== Stage 1: Single-Movie Capacity Ladder and Attribution

Stage 1 isolates parameter scaling from cross-movie transfer on #emph[Your Name]. Excluding the 27 gold rows leaves 2,973 reviews, split 70/15/15 jointly stratified by label and length into 2,081 train (301 spoilers), 446 validation (65), and 446 test (64). We train character 1-to-3-gram TF-IDF + Logistic Regression ($C in {0.5, 1, 2, 5, 10}$), RBT3 (`hfl/rbt3`, 3L, lr $3 times 10^(-5)$), RoBERTa-base (`hfl/chinese-roberta-wwm-ext`, 110M, lr $2 times 10^(-5)$), and RoBERTa-large (`hfl/chinese-roberta-wwm-ext-large`, 330M, lr $1.5 times 10^(-5)$, batch 16 with 2x accumulation) for 5 epochs with AdamW, 10% linear warmup, and validation PR-AUC checkpointing.

To test lexical shortcuts directly, we wrote an 80-item counterfactual stress set for #emph[Your Name] (zero overlap with the corpus): 40 trigger-word non-spoilers containing terms like "spoiler," "killer," "died," or "ending" without disclosing plot events, and 40 implicit spoilers hinting at concrete twists (such as the 2013 vs. 2016 gap or writing "I love you" on the palm) without obvious trigger words. On six high-disagreement cases, we compute token attributions via Captum `LayerIntegratedGradients` (32 steps against a `[PAD]` baseline).

== Stages 2 and 3: Movie-Level Group CV and Context Ablation

Stages 2 and 3 enforce strict movie-level splits so zero reviews from validation or test films enter training. Four scraped titles stay frozen as a shared OOD benchmark: 6,346 reviews (705 GPT positives; 83 human gold) from the three suspense films (#emph[The Invisible Guest], #emph[Andhadhun], #emph[The Usual Suspects]), plus 1,817 reviews (190 positives; 27 gold) from #emph[Spider-Man: Far From Home] as a cross-source superhero control. The remaining seven titles form a 3-fold group CV setup: each fold trains on five films including #emph[Fight Club] (length-balanced 80% $>= 30$ / 20% $< 30$, 1,500 per film, 7,500 total), validates on one unseen Marvel film, and tests on one unseen DMSC film (#emph[Goodbye Mr. Loser] in Fold 1, #emph[Your Name] in Fold 2, #emph[Zootopia] in Fold 3).

Stage 2 trains text-only baselines (TF-IDF with $C in {0.1, 0.25, 0.5, 1, 2}$; RBT3 and RoBERTa-base with label smoothing 0.05, weight decay 0.02, 4 epochs, `max_length=384`, half-epoch validation PR-AUC checkpointing). Stage 3 uses the same splits and hyperparameters to compare (a) text only, (b) official Douban synopsis, and (c) compressed full plot on RBT3 and RoBERTa-base with `truncation="only_second"` and `max_length=512`. Because the longest review is 370 characters, reviews are never truncated; only 0.29% of `short_plot` pairs exceed 509 characters (vs. 12.38% for `douban_desc`). Every test split is scored twice: once with its matched plot and once with a swapped Wrong-Plot from another title.

== Stage 4: Asymmetric Cost Optimization

Stage 4 compares four losses on Stage 2 splits without label smoothing: standard cross-entropy (CE), square-root weighted CE ($w_+ = sqrt(N_- / N_+)$), full-ratio weighted CE ($w_+ = N_- / N_+$), and Focal Loss ($gamma = 2.0, alpha_+ = 0.75$). We run all four losses across three folds on RBT3 + full plot and on Fold 1 for RoBERTa-base text only, evaluating two low-FNR operating rules: (1) Val-Calibrated ($tau_("val")$), transferring the validation 90%-recall threshold unchanged to test films; and (2) Intrinsic ($"FPR" @ "Recall" = 0.90$), reading minimum masking cost directly from the target PR/ROC curve. All neural models ran in PyTorch on Apple Silicon MPS.

= Results and Analysis

== Stage 0: Weak-Labeling Quality Audit

Table I reports agreement between `gpt-5.4-mini` and the 219 blind human labels. Raw agreement on the enriched sample is high (Cohen's $kappa = 0.803$, $F_1 = 0.875$, with 10 false positives and 10 false negatives). After IPW reweighting restores the natural distribution, a conservative bias appears: precision rises to 0.907 while recall drops to 0.610 ($"FNR" = 0.390$), estimating a 15.71% true spoiler rate versus GPT's 10.56%.

#figure(
  table(
    columns: (auto, auto, auto, auto, auto, auto),
    align: (left, right, right, right, right, right),
    stroke: none,
    inset: (x: 4pt, y: 2.5pt),
    table.hline(stroke: 0.8pt),
    table.header([*Subset*], [*$kappa$*], [*Prec.*], [*Rec.*], [*F1*], [*FNR*]),
    table.hline(stroke: 0.4pt),
    [All Unweighted ($n=219$)], [0.803], [0.875], [0.875], [0.875], [0.125],
    [All IPW ($N_"eff"=22.9$k)], [0.690], [0.907], [0.610], [0.729], [0.390],
    [DMSC IPW ($n=81$)], [0.554], [0.789], [0.482], [0.599], [0.518],
    [Scraped OOD IPW ($n=138$)], [0.756], [0.958], [0.673], [0.790], [0.327],
    table.hline(stroke: 0.8pt),
  ),
  caption: [Stage 0 human-vs-LLM weak-labeling audit on 219 blind annotations covering all eight test and OOD films.],
) <tab:stage0>

Inspecting the 20 disagreements shows that GPT often passes premise-level twists as setup (such as marking a fake-blind pianist witnessing a murder in #emph[Andhadhun] as safe) or misses indirect hints, while its false positives are brief puns ("never look down on disabled people" on #emph[The Usual Suspects]). The teacher is precise enough for training, yet downstream evaluation must also track IPW human gold scores.

== Stage 1: Capacity vs. Keyword Shortcuts (RQ1)

#figure(
  image("../outputs/stage1/figures/stage1_model_comparison.svg", width: 86%),
  placement: top,
  scope: "parent",
  caption: [Stage 1 single-movie capacity ladder on #emph[Your Name]: PR-AUC on Test, Human Gold (IPW), and Counterfactual sets (left); Test and Gold F1 (middle); counterfactual trigger-word FPR and implicit-spoiler FNR at validation-optimal thresholds (right).],
) <fig:stage1_comp>

Fig. 1 shows steady gains across the four models on #emph[Your Name]. Held-out Test PR-AUC climbs from 0.6539 (TF-IDF + LR) to 0.6768 (RBT3), 0.7654 (RoBERTa-base), and 0.7753 (RoBERTa-large), while validation-tuned Test F1 rises from 0.5854 to 0.7077. On the 27 human gold reviews, RoBERTa-large reaches 0.9267 IPW PR-AUC and 0.9201 IPW F1 (vs. 0.7021 for TF-IDF and 0.8432 for RoBERTa-base).

The counterfactual stress set separates surface matching from plot comprehension. TF-IDF assigns its largest positive weights to tokens like "like you" (+4.66), "save" (+3.96), "end" (+3.94), "town" (+3.90), and "finally" (+3.65). On the 40 implicit spoilers lacking those cues, TF-IDF misses 95.0% at threshold 0.50 (67.5% after threshold tuning). RoBERTa-large reaches 0.9950 counterfactual PR-AUC, lowers implicit-spoiler FNR to 25.0% at its validation-optimal threshold, and produces 0.0% false alarms across all 40 trigger-word non-spoilers (maximum probability 0.0102, vs. 5.0% FPR and maximum 0.7546 for RoBERTa-base).

Captum `LayerIntegratedGradients` gives token-level evidence for RQ1. On trigger-word non-spoiler `CF_T03` ("Before the film started I thought there would be a killer or mystery twist, but the romance won me over"), RBT3 attends to "killer" ($+0.448$) and misfires ($p = 0.548$), whereas RoBERTa-base ($p = 0.005$) and RoBERTa-large ($p = 0.0001$) assign negative attribution to "before opening" ($-0.495, -0.429$) and "mystery" ($-0.201, -0.187$), neutralizing the cue. On `CF_T28` ("Heard the lead almost died..."), RoBERTa-base still fires ($p = 0.705$), while RoBERTa-large suppresses "heard" ($-0.365, -0.610$) and "died" ($-0.251$) down to $p = 0.010$. On implicit spoiler `CF_I16` ("...because one side was already not in the same year"), RBT3 misses the twist ($p = 0.023$), whereas RoBERTa-base ($p = 0.825$) and RoBERTa-large ($p = 0.994$) concentrate positive attribution on the broken-contact and "year" ($+0.430$) tokens.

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
    [TF-IDF + LR], [Text only], [0.255 $plus.minus$ .133], [0.394 $plus.minus$ .036], [--], [0.572 $plus.minus$ .049], [0.263 $plus.minus$ .018], [--],
    [RBT3 (3L)], [Text only], [0.332 $plus.minus$ .167], [0.494 $plus.minus$ .005], [--], [0.748 $plus.minus$ .056], [0.270 $plus.minus$ .029], [--],
    [RBT3 (3L)], [Official syn.], [0.365 $plus.minus$ .143], [0.508 $plus.minus$ .007], [0.498 $plus.minus$ .011], [0.695 $plus.minus$ .070], [0.282 $plus.minus$ .041], [0.256 $plus.minus$ .026],
    [RBT3 (3L)], [*Full plot*], [*0.476* $plus.minus$ .147], [*0.591* $plus.minus$ .014], [0.451 $plus.minus$ .028], [*0.783* $plus.minus$ .022], [*0.399* $plus.minus$ .022], [0.267 $plus.minus$ .032],
    [RoBERTa-b], [Text only], [0.440 $plus.minus$ .112], [*0.605* $plus.minus$ .007], [--], [*0.830* $plus.minus$ .013], [0.354 $plus.minus$ .057], [--],
    [RoBERTa-b], [Official syn.], [0.382 $plus.minus$ .150], [0.514 $plus.minus$ .044], [0.485 $plus.minus$ .036], [0.711 $plus.minus$ .115], [0.262 $plus.minus$ .044], [0.291 $plus.minus$ .034],
    [RoBERTa-b], [Full plot], [*0.494* $plus.minus$ .155], [0.531 $plus.minus$ .032], [0.460 $plus.minus$ .038], [0.742 $plus.minus$ .031], [*0.432* $plus.minus$ .038], [0.188 $plus.minus$ .042],
    table.hline(stroke: 0.8pt),
  ),
  placement: top,
  scope: "parent",
  caption: [Stages 2 and 3 cross-movie 3-fold Group CV results (PR-AUC, mean $plus.minus$ std). "Wrong" columns pair test reviews with a swapped plot from another movie at inference.],
) <tab:stage23>

#figure(
  image("../outputs/stage3/figures/stage3_3fold_ablation.svg", width: 84%),
  placement: top,
  scope: "parent",
  caption: [Stage 3 three-way context ablation (3-fold mean $plus.minus$ std PR-AUC) comparing text-only, official Douban synopsis, and compressed full plot on RBT3 (left) and RoBERTa-base (right).],
) <fig:stage3_ablation>

Without plot context (Stage 2), classifiers hit an unseen-plot ceiling. On #emph[Your Name], RoBERTa-base loses 21.0 PR-AUC points when trained on other films (0.5559 in Fold 2 vs. 0.7654 in Stage 1). Across three folds, text-only RoBERTa-base averages 0.4400 on unseen ID movies, 0.6050 on Suspense OOD (0.8304 gold IPW), and 0.3538 on #emph[Spider-Man: Far From Home], ahead of RBT3 (0.4943 Suspense OOD) and TF-IDF (0.3944).

In Stage 3, Douban's spoiler-free official synopsis is ineffective or harmful. Because blurbs hide twists and endings, RBT3 gains little on GPT splits while dropping on gold IPW (0.748 to 0.695), and RoBERTa-base degrades everywhere (ID 0.440 to 0.382; Suspense OOD 0.605 to 0.514; Marvel OOD 0.354 to 0.262). Swapping a wrong synopsis barely changes scores (0.508 vs. 0.498 on RBT3 Suspense OOD; 0.262 vs. 0.291 on RoBERTa-base Marvel OOD), confirming no causal alignment.

Full plot summaries lift RBT3 across every target: ID Test rises +14.4 points (0.332 to 0.476), Suspense OOD rises +9.7 points (0.494 to 0.591), Suspense Gold IPW reaches 0.783, and #emph[Spider-Man: Far From Home] climbs +12.9 points (0.270 to 0.399). Swapping in a Wrong-Plot causes PR-AUC to collapse everywhere (ID to 0.295, Suspense to 0.451, Marvel to 0.267), verifying factual alignment.

Comparing RBT3 and RoBERTa-base with full plots exposes a capacity-versus-overfitting trade-off. RoBERTa-base with full plot improves on ID movies (0.494), Marvel OOD (0.432, collapsing to 0.188 under Wrong-Plot), and #emph[Andhadhun] (0.726 to 0.734 across folds), yet trails RBT3 on Suspense OOD overall (0.531 vs. 0.591). Per-movie results trace this drop to #emph[The Usual Suspects], where RoBERTa-base falls from 0.514 to 0.561 (text only) down to 0.313 to 0.423 (full plot), and in Fold 3 scores higher with a wrong plot (0.442) than the right one (0.313). Because each fold repeats only five unique plots across 7,500 examples, the 110M encoder memorizes those five passages as movie priors and misfires on character-dense unseen plots, whereas 3-layer RBT3 retains generalizable review-to-plot matching.

Inspecting the 30 hardest Fold 1 text-only false negatives in Suspense OOD (mean probability 0.0211) shows the limit of short plots: `full_plot` raises mean probability to 0.0680 (RoBERTa-base) and 0.0611 (RBT3, lifting several #emph[Andhadhun] and #emph[The Invisible Guest] spoilers to 0.17 to 0.28), while terse jokes and metaphors stay below 0.50. The +9.7 to +14.4 point PR-AUC gains come mainly from lifting mid-difficulty entity and event disclosures across the wider review pool.

== Stage 4: Asymmetric Cost and Low-FNR Feasibility (RQ3)

Table III and Fig. 3 compare the four losses on RBT3 + full plot (3-fold mean) and RoBERTa-base text only (Fold 1). Full-ratio reweighting (7x to 9x positive weight) hurts ranking (0.5935 Suspense PR-AUC on RBT3; 0.5702 on RoBERTa-base) and raises variance. Square-root weighting (`weighted_ce_sqrt`) reaches the highest 3-fold Suspense PR-AUC (0.6081, and 0.6229 on Fold 1) and the flattest F2 plateau in Fig. 3, though its validation threshold varies widely across folds (0.004 to 0.327).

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
    [CE (RBT3 + full plot, 3-fold)], [0.603], [0.069], [0.802], [0.334], [0.478], [0.010 to 0.023],
    [W-CE sqrt (RBT3 + full plot)], [*0.608*], [0.079], [0.774], [*0.313*], [0.463], [0.004 to 0.327],
    [W-CE full (RBT3 + full plot)], [0.594], [0.071], [0.761], [0.337], [0.425], [0.018 to 0.044],
    [Focal (RBT3 + full plot)], [0.600], [*0.068*], [0.777], [*0.313*], [*0.363*], [0.127 to 0.193],
    table.hline(stroke: 0.4pt),
    [CE (RoBERTa text only, F1)], [0.589], [0.068], [0.896], [0.269], [0.534], [0.008],
    [Focal (RoBERTa text only, F1)], [0.582], [0.091], [0.864], [0.349], [0.670], [0.269],
    table.hline(stroke: 0.8pt),
  ),
  placement: top,
  scope: "parent",
  caption: [Stage 4 asymmetric loss comparison on Suspense OOD. "Val Rec" is realized recall using $tau_("val")$ transferred from the validation movie; "Int. FPR" and "Gold FPR" report intrinsic non-spoiler masking cost at Recall = 0.90.],
) <tab:stage4>

#figure(
  image("../outputs/stage4/figures/stage4_threshold_tradeoff.svg", width: 62%),
  placement: top,
  scope: "parent",
  caption: [Stage 4 Fold 1 Suspense OOD trade-off curves for RBT3 + Full Plot (top) and RoBERTa-base Text Only (bottom): Spoiler Recall vs. Non-Spoiler FPR with the 90% recall target marked (left), and F2-score across thresholds (right).],
) <fig:stage4_tradeoff>

Focal Loss is the most balanced choice for RBT3 + full plot. It maintains ranking quality (0.6005 Suspense PR-AUC, 0.3821 Marvel OOD PR-AUC) with the lowest Brier score (0.0681), cuts intrinsic gold IPW masking cost at 90% recall from 47.83% under CE to 36.32%, and fixes probability collapse: CE forces the 90%-recall threshold into the brittle 0.010 to 0.023 tail, whereas Focal Loss keeps thresholds in a stable 0.127 to 0.193 band.

For RQ3, hitting $"FNR" <= 10%$ masks 23.7% to 29.8% of benign reviews on unseen ID movies and 31.3% to 33.7% on unseen suspense movies (precision 25% to 27%). Because flagged Douban short comments can collapse behind a click-to-reveal veil instead of being deleted, hiding roughly one in four to one in three benign posts to block 90% of spoilers is workable in practice. However, transferring $tau_("val")$ from a lower-spoiler validation title (such as #emph[The Avengers], 5.93% spoilers) directly onto higher-spoiler suspense OOD films (10.3% to 13.2%) drops realized recall on RBT3 + full plot to 77.4% to 80.2% (FNR 20% to 23%), so deployment requires multi-movie or quantile calibration.

= Limitations and Conclusion

Across 31,910 reviews from 11 films, our four-stage pipeline answers all three research questions. For RQ1, scaling Transformer capacity on #emph[Your Name] removes trigger-word misfires (0.0% trigger FPR and 0.9950 counterfactual PR-AUC for RoBERTa-large) through contextual suppression verified by Captum attributions. For RQ2, text-only classifiers drop sharply on unseen titles, spoiler-free official synopses fail to help, and compressed full plots lift cross-movie generalization on lightweight RBT3 by +9.7 to +14.4 PR-AUC points, confirmed by Wrong-Plot drops. For RQ3, Focal Loss and square-root weighted CE achieve 90% spoiler recall at a 24% to 33% non-spoiler masking cost for click-to-reveal interfaces while preventing threshold collapse.

Three limitations remain. Training on only five distinct plots per fold led 110M-parameter RoBERTa-base to memorize passages on character-dense titles like #emph[The Usual Suspects]. Expanding to 50 or more films or anonymizing entities should let larger cross-encoders generalize. Per-film human gold sets remain small (27 to 28 reviews), increasing IPW variance. Cross-franchise spoilers (#emph[Spider-Man: Far From Home]) and genre base-rate shifts still need broader multi-movie calibration before rollout.
