// DATASCI 507 Project Proposal — Compatible with Typst 0.15.1

#set document(
  title: "Automated Spoiler Detection for Chinese Movie Reviews",
  author: "Zongyu Hu",
)

#set page(
  paper: "us-letter",
  margin: (x: 0.95in, y: 0.9in),
  numbering: "1",
  footer: context [
    #set text(size: 8.5pt, fill: luma(110))
    DATASCI 507 Project Proposal
    #h(1fr)
    Page #counter(page).display() of #counter(page).final().first()
  ],
)

#set text(
  font: "New Computer Modern",
  size: 10.5pt,
  lang: "en",
)

#set par(
  justify: true,
  leading: 0.62em,
  spacing: 0.85em,
)

#set heading(numbering: "1.1")
#show heading.where(level: 1): it => {
  v(0.55em)
  text(size: 12pt, weight: "bold", it)
  v(0.15em)
}
#show heading.where(level: 2): it => {
  v(0.35em)
  text(size: 10.5pt, weight: "bold", it)
  v(0.1em)
}

#show raw.where(block: false): it => box(
  fill: luma(244),
  inset: (x: 3pt, y: 0pt),
  outset: (y: 2pt),
  radius: 2pt,
  text(size: 9.2pt, it),
)

// ---------- Title Header ----------
#align(center)[
  #text(size: 15pt, weight: "bold")[
    Plot-Aware Spoiler Detection for Chinese Movie Reviews
  ]
  #v(0.45em)
  #text(size: 10.5pt)[Zongyu Hu] \
  #text(size: 9.5pt, fill: luma(90))[DATASCI 507: Data Science Analytics Using Python — Project Proposal]
]
#v(0.3em)
#line(length: 100%, stroke: 0.6pt + luma(170))
#v(0.2em)

// =========================================================================
= Overview

== Background and Motivation

Before buying a movie ticket, many Chinese moviegoers check Douban's short-comment section to decide whether a film is worth watching. Douban caps each short comment at 300 Chinese characters without any spoiler-warning toggle. Long-form reviews have a manual "may contain spoilers" checkbox, yet the short-comment feed, which most casual users actually read, relies entirely on viewer restraint. A single sentence naming a killer or revealing a late-act twist can ruin a thriller in two seconds.

While English spoiler detection has established benchmarks built on IMDb and Goodreads, public labeled datasets and end-to-end baselines for Chinese movie reviews remain hard to find. This project builds a complete, reproducible Python pipeline for binary spoiler detection on Douban short reviews (spoiler vs. non-spoiler).

// Rather than treating classification accuracy as an end in itself, the project examines where text-only classifiers break down, whether giving a model plot context fixes those failures, and how well a detector behaves when missing a spoiler is much worse than hiding a harmless comment.

The project focuses on three practical questions: where text-only classifiers fail, whether adding plot context fixes those errors, and how well a detector holds up when missing a spoiler costs far more than hiding a harmless comment.

== Data and Models

The pipeline uses a hybrid data setup paired with open Chinese pre-trained models from Hugging Face:

- *Public base corpus (`DMSC.csv`):* The Kaggle Douban Movie Short Comments dataset contains 2,125,056 user reviews across 28 mainstream theatrical releases. I will filter and select 6 to 8 films with clear narrative arcs and identifiable plot twists as the main pool.
- *Targeted suspense test set:* Because `DMSC.csv` skews toward 2015--2016 commercial hits and lacks classic whodunits, I will scrape 3 to 4 twist-heavy suspense films (such as *The Invisible Guest* and *Andhadhun*, up to Douban's 1,200-comment cap per title) to form a separate out-of-distribution (OOD) hard test set.
- *Model ladder:* I will compare a TF-IDF + Logistic Regression baseline against Chinese Transformer models of increasing size from Hugging Face Hub: `hfl/rbt3` (3-layer compact model), `hfl/chinese-roberta-wwm-ext` (\~110M parameters), and `hfl/chinese-roberta-wwm-ext-large` (\~330M parameters).

// 这里需要添加LLM weak labeling吗？

== Research Questions and Expected Insights

The experiments are structured around three concrete questions:

+ *Capacity vs. keyword shortcuts:* On a single twist-heavy film with several thousand labeled comments, does scaling up parameter count help a model recognize actual plot disclosures, or does it just memorize trigger words like "ending," "twist," and "killer"? I will test this directly with a counterfactual stress set and token-level attribution plots.
+ *Value of plot context across unseen movies:* When training and testing on completely separate films (strict movie-level group splits), does appending a movie's official spoiler-free synopsis or a compressed full plot summary improve generalization over text-only input?
+ *Feasibility under strict false-negative limits:* In a real review feed, letting a spoiler slip through (false negative) hurts far more than collapsing an innocent comment behind a click-to-reveal mask (false positive). If we require a false negative rate of $"FNR" <= 10%$ (at least 90% recall), what fraction of non-spoiler comments gets caught in the net, and is that trade-off workable in practice?

// =========================================================================
= Prior Work
== Literature Review

Automatic spoiler detection has moved through three main stages over the past decade:

- *Lexical and metadata baselines:* Boyd-Graber et al. #cite(label("https://doi.org/10.1002/meet.14505001073")) formalized spoiler detection on TV Tropes posts, showing that lexical features alone struggle and that adding metadata—such as genre cues and references to narrative timing—substantially improves accuracy.
- *Genre, user bias, and syntax modeling:* Chang et al. #cite(label("10.1007/978-3-319-93034-3_15")) introduced a genre-aware attention network (DNSD) to capture how spoilers differ across genres like romance and thrillers. Wan et al. @wan-etal-2019-fine released a large-scale Goodreads book-review dataset and built SpoilerNet, a hierarchical attention model accounting for both item-specific patterns and user spoiler habits. To stop models from overreacting to figurative phrases such as "killing me," Chang et al. @chang-etal-2021-killing proposed SDGNN, which propagates syntactic dependency relations over a graph neural network.
- *External knowledge and pre-trained encoders:* Recent work argues that review text by itself hits a ceiling without knowledge of what actually happens in the film. Wang et al. @wang-etal-2023-detecting built the LCS movie-review benchmark and proposed MVSD, combining external movie knowledge graphs with user interaction networks to outperform text-only baselines at EMNLP 2023. On the Chinese language modeling side, Cui et al. @9599397 released the whole-word-masking Chinese BERT/RoBERTa family (`chinese-roberta-wwm-ext` and the compact `RBT` series), which remains a strong default backbone for Chinese short-text classification.

== Proposed Methodology

Drawing on these findings while keeping the workload realistic for a five-week solo project, the workflow runs in four stages (Figure 1):

+ *Plot-grounded weak labeling and human audit:* Douban's official synopses intentionally avoid endings, so feeding only a synopsis to an LLM teacher would force it to guess. Instead, I will pair each sampled review with a manually verified full plot summary from Wikipedia, prompting an LLM with a short chain-of-thought instruction to output a binary label and a one-sentence reason. To avoid grading student models solely against a noisy teacher, I will hand-label 200 to 300 cross-movie reviews as a gold test set and report human--LLM agreement (Cohen's $kappa$ and F1).
+ *Stage 1 (Single-movie capacity study):* Draw 3,000 to 5,000 star-stratified comments from a single twist-driven film in `DMSC.csv` (*Your Name* or *Zootopia*). Train TF-IDF + LR, `rbt3`, `RoBERTa-base`, and `RoBERTa-large`. Evaluate them on 60 to 100 hand-checked counterfactual examples—half containing scary trigger words without spoiling anything, half hinting at the ending without obvious keywords—and inspect token attributions using `Captum` (Integrated Gradients).
+ *Stages 2 and 3 (Cross-movie generalization and context ablation):* Sample 500 to 600 reviews per film across 6 to 8 selected `DMSC.csv` movies (\~3,000 reviews total) and split strictly by movie so zero reviews from test films leak into training. Compare three input formats on both regular held-out movies and the scraped suspense OOD set: (a) review text only, (b) `[CLS] review [SEP] official synopsis [SEP]`, and (c) `[CLS] review [SEP] compressed full plot [SEP]`. Keeping the review first and capping plot summaries under 180 characters avoids silent truncation at the 512-token limit.
+ *Asymmetric cost optimization:* Compare standard cross-entropy against class-weighted loss (`pos_weight`) and Focal Loss, then sweep probability thresholds on the validation set. Evaluation centers on $F_2$-score, PR-AUC, and the false-positive cost at the $"Recall" = 0.90$ operating point.

#figure(
  image("figure1.svg.svg"),
  caption: [Overview of the proposed four-stage Chinese spoiler detection pipeline, from hybrid data collection and plot-grounded LLM weak labeling to cross-movie ablation and low-FNR thresholding.],
) <fig:pipeline>

// =========================================================================
= Preliminary Results

== Data Understanding

I have downloaded `DMSC.csv` via `kagglehub` and completed an initial schema and volume audit. The raw file holds 2,125,056 rows across 28 films with 10 columns: `ID`, `Movie_Name_EN`, `Movie_Name_CN`, `Crawl_Date`, `Number`, `Username`, `Date`, `Star` (1--5 rating), `Comment`, and `Like`.

Reviewing the full catalog shows a clear split between plot-light comedies/romances and story-driven releases. Table 1 lists six strong candidate titles in `DMSC.csv` that combine large comment volume with concrete, verifiable plot twists.

#figure(
  table(
    columns: (auto, auto, 1fr, auto),
    align: (left, right, left, left),
    stroke: none,
    inset: (x: 6pt, y: 5pt),
    table.hline(stroke: 1pt),
    table.header([*Movie Title*], [*Raw Reviews*], [*Primary Spoiler Elements*], [*Planned Role*]),
    table.hline(stroke: 0.6pt),
    [*Zootopia*], [137,511], [True mastermind twist, "Night Howler" reveal], [Stage 1 / Stages 2--3],
    [*Your Name*], [113,260], [3-year time gap, comet impact, Mitsuha's fate], [Stage 1 Primary],
    [*Train to Busan*], [102,876], [Character deaths and final survivors], [Stages 2--3 Train/Val],
    [*La La Land*], [96,620], [Final breakup and epilogue dream sequence], [Stages 2--3 Train/Val],
    [*Soulmate*], [68,359], [Identity swap and late-act death twist], [Stages 2--3 Test],
    [*Captain America: Civil War*], [64,410], [Zemo's real motive, Stark parents reveal], [Stages 2--3 Train/Val],
    table.hline(stroke: 1pt),
  ),
  caption: [High-volume, plot-rich films identified in `DMSC.csv` during initial data exploration.],
) <tab:candidates>

== Data Quality Assessment and Potential Challenges

Four practical issues stood out right away during exploration:

+ *Genre skew and low-rated titles:* The 28 films lean heavily toward 2015--2016 commercial blockbusters, including low-rated franchise entries (*Tiny Times 1.0/3.0*, *My Sunshine*) and zero classic mystery thrillers. Keeping a few low-rated films is actually useful—it tests whether models confuse angry one-star rants with spoilers—while the scraped 3--4 suspense films close the genre gap for OOD evaluation.
// + *Short-comment noise vs. length shortcuts:* Raw Douban feeds contain huge numbers of 5-to-15-character reactions ("great movie!"). Sampling uniformly wastes LLM labeling budget on empty reactions, yet deleting every short comment lets a classifier cheat by learning that short equals safe. I will use mixed stratified sampling: 80% drawn from 30--300 character reviews and 20% retained from reviews under 30 characters as negative anchors, balanced across 1--5 star ratings.
+ *Severe class imbalance:* True spoilers typically make up only 5% to 15% of short comments, meaning a trivial majority-class predictor can clear 85% accuracy. Accuracy will therefore never be used as the headline metric; evaluation will rely on positive-class F1, $F_2$-score, and PR-AUC.
+ *Missing plot metadata:* `DMSC.csv` ships without synopses. Because the final study only spans around 20 films, compiling a clean `movies_meta.csv` file by hand (official synopsis plus a verified full plot summary under 180 characters) takes less than an hour and guarantees clean text alignment.

== Resource Requirements and Performance Bottlenecks

- *Compute and memory:* The TF-IDF + LR baseline runs in seconds on CPU. Fine-tuning `rbt3` and `chinese-roberta-wwm-ext` on \~10,000 examples for 3--5 epochs takes roughly 15--30 minutes per run on a single Google Colab T4 GPU (16 GB VRAM). Memory pressure will peak on `RoBERTa-large` (\~330M parameters), which will require mixed-precision training (`fp16`) and gradient accumulation.
- *Sequence length:* Standard Chinese RoBERTa models cap inputs at 512 tokens. Concatenating a 300-character review with a full Wikipedia plot article would truncate important details, so compressing each full plot summary to <= 180 characters is mandatory before Stage 3.
- *Labeling cost:* Labeling \~15,000 comments with an economical API model (such as `gemini-4-hydrogen`) while grouping requests by movie to take advantage of system-prompt caching for the shared plot text keeps total API spending under \$10.

== Tools and GenAI / LLM Usage

- *Core course stack:* `pandas`, `numpy`, `scikit-learn`, `matplotlib`, and `seaborn` for data cleaning, stratified sampling, exploratory plots, TF-IDF baselines, and PR-curve analysis.
- *Additional tools to explore:* `kagglehub` for reproducible data loading; `PyTorch` and Hugging Face `transformers`, `datasets`, and `accelerate` for Transformer fine-tuning; and `Captum` (or `SHAP`) for token-level interpretability.
- *Explicit GenAI scope:*  LLM acts as a plot-grounded weak-labeling teacher to bootstrap binary labels across \~15,000 unlabeled Chinese reviews, with its error rate explicitly measured against the human gold set. LLM will also be a programming assistant for template scripts and debugging. All experimental design, data-processing logic and statistical evaluation will be reviewed and tested by me.
// Second, an LLM assists in condensing long encyclopedia plot articles to fit the 512-token encoder window and drafting candidate counterfactual stress-test sentences (all manually vetted before evaluation). All downstream detection models are fine-tuned open-source Hugging Face encoders, not prompted LLM wrappers.

// =========================================================================
= Project Deliverables

The final submission aims to deliver:

+ *Curated Chinese spoiler dataset and audit scripts:* Cleaning and stratified sampling code for `DMSC.csv`, the lightweight Douban scraper for the suspense OOD set, the verified `movies_meta.csv` table, the plot-grounded LLM weak-labeling script, and the 200--300 review human gold set with inter-annotator agreement metrics.
+ *Three-stage modeling and interpretability codebase:* Reproducible training and evaluation scripts covering the TF-IDF baseline, `rbt3`, `RoBERTa-base`, and `RoBERTa-large`, alongside counterfactual stress testing and token attribution visualizations.
+ *Empirical findings and deployment analysis:* Quantitative answers to all three research questions, including the model-capacity comparison, the three-way context ablation (none vs. official synopsis vs. full plot), regular vs. suspense OOD generalization gaps, and Precision-Recall trade-off curves at the $"FNR" <= 10%$ threshold.

// =========================================================================
= Timeline

Budgeted for approximately 40 hours across three weeks:

- *Week 1 (Data pipeline, weak labeling, and quality audit — \~14 hrs):* Finish full EDA on `DMSC.csv` (length and star distributions), lock in the 6--8 main films and Stage 1 target (*Your Name*), scrape the 3--4 suspense OOD films, assemble `movies_meta.csv`, run the LLM labeling pipeline on \~15,000 sampled comments, and hand-label the 200--300 review gold set to audit agreement.
- *Week 2 (Modeling, interpretability, and ablations — \~18 hrs):* During Week 3, run the Stage 1 single-movie capacity ladder (`TF-IDF` through `RoBERTa-large`), finalize the counterfactual test set, and produce `Captum` token-attribution plots. During Week 4, execute Stages 2 and 3 with strict movie-level group splits, testing text-only vs. official synopsis vs. full plot on both regular held-out movies and the suspense OOD set.
- *Week 3 (Low-FNR optimization, cleanup, and reporting — \~8 hrs):* Run `pos_weight` and Focal Loss comparisons, sweep validation thresholds to analyze the $"FNR" <= 10%$ operating point, polish the GitHub repository (`README.md`, `requirements.txt`, end-to-end scripts), and write the final 2--5 page summary report.

// =========================================================================

#bibliography("reference.bib", style: "ieee")
