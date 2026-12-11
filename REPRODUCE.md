# Plot-Aware Spoiler Detection for Chinese Movie Reviews

End-to-end, reproducible Python pipeline for binary spoiler detection on Chinese short movie reviews (Douban & Mtime), covering:
- **Stage 0**: Hybrid dataset construction (`DMSC.csv` + scraped OOD suspense films), 3-run plot-grounded LLM weak labeling (`1× medium + 2× high`), consensus/soft-label smoothing (`smooth_labels.py`), and human gold-set audit with Inverse Probability Weighting (IPW).
- **Stage 1**: Single-movie capacity ladder (`TF-IDF + LR`, `hfl/rbt3`, `hfl/chinese-roberta-wwm-ext`, `hfl/chinese-roberta-wwm-ext-large`) on *Your Name* (`你的名字`) trained with instance-dependent soft targets, counterfactual stress testing, and `Captum` Integrated Gradients attribution.
- **Stage 2**: Cross-movie generalization under strict movie-level group splits (fixed split + 3-Fold Group CV) evaluated on both an unseen in-domain film and untouched OOD suspense films.
- **Stage 3**: Plot-context ablation comparing `(a) text_only` vs. `(b) official_synopsis` vs. `(c) full_plot` (with `truncation="only_second", max_length=512`), plus Wrong-Plot causal sanity checks.
- **Stage 4**: Asymmetric cost optimization (`CE`, `Weighted CE (sqrt)`, `Weighted CE (full)`, `Focal Loss`, all supporting continuous soft targets) and threshold sweeping targeting `FNR <= 10%` (`Recall >= 0.90`).

---

## 1. Repository Structure

```text
spoiler_detection/
├── src/spoiler_detection/
│   ├── douban.py                  # Douban Frodo API client & signing helper
│   ├── losses.py                  # Soft-target CE, weighted CE & Focal losses
│   └── metrics.py                 # Binary metrics (PR-AUC, F1, F2, kappa, IPW, thresholding)
├── sample_data.py                 # Stage 0: DMSC deduplication & 80/20 length-stratified sampling
├── douban_comments.py             # Stage 0: Douban short-comment scraper
├── mtime.py                       # Stage 0: Mtime short-comment scraper
├── prepare_scrape.py              # Stage 0: Merge & deduplicate scraped OOD reviews
├── label_spoilers.py              # Stage 0: Plot-grounded GPT weak labeling with checkpointing
├── smooth_labels.py               # Stage 0: Merge 3 GPT runs into Maj3 + Soft-label table & audit
├── make_gold_set.py               # Stage 0: Blind gold-set sampling with IPW weights
├── eval_gold_set.py               # Stage 0: Unweighted & IPW-weighted human-vs-LLM evaluation
├── stage1_prepare.py              # Stage 1: Clean splits (gold-excluded) + 80 counterfactuals
├── stage1_train_eval.py           # Stage 1: Train & evaluate 4-model ladder
├── stage1_interpret.py            # Stage 1: Plots, TF-IDF top n-grams & Captum attributions
├── stage2_prepare.py              # Stage 2: Movie-level fixed split (fold1) & 3-Fold Group CV
├── stage2_train_eval.py           # Stage 2: Text-only cross-movie training & evaluation
├── stage2_analyze.py              # Stage 2: CV aggregation, plots & hard OOD FN export
├── stage3_train_eval.py           # Stage 3: Context ablation (b/c vs Stage 2 a) & Wrong-Plot check
├── stage3_analyze.py              # Stage 3: Ablation CV aggregation, plots & FN recovery
├── stage4_train_eval.py           # Stage 4: Asymmetric losses & low-FNR threshold evaluation
└── stage4_analyze.py              # Stage 4: Loss comparisons & Recall-FPR / F2 trade-off curves
```

---

## 2. Environment Setup

This repository uses [uv](https://docs.astral.sh/uv/) with `.python-version` (`3.14`), `pyproject.toml`, and `uv.lock`. Creating the virtual environment and installing all dependencies (including the local `spoiler_detection` package in editable mode) requires a single command:

```bash
uv sync
```

*(If `uv` is not installed, install Python `>= 3.14` and run `pip install -e .` inside a virtual environment.)*

Training automatically uses Apple Silicon MPS (`mps`) if available, otherwise CUDA (`cuda`) or CPU (`cpu`). Run scripts via `uv run python ...` or `.venv/bin/python ...` (prefixing `PYTHONUNBUFFERED=1` is recommended for long GPU runs to stream epoch logs in real time).

---

## 3. Data Prerequisites

- **If starting directly from the pre-labeled corpus (Stages 1–4)**: ensure the following files exist before running Stage 1:
  - `data/movies_meta.csv` (11 movies with `douban_desc` and verified `short_plot`)
  - `data/labeled/all_labeled.csv` (31,910 smoothed 3-run GPT-labeled reviews with majority-vote `is_spoiler` and continuous `soft_label = vote_sum / 3.0`)
  - *(Optional source runs for re-smoothing via `smooth_labels.py`: `all_labeled_medium.csv`, `all_labeled_2.csv`, `all_labeled_3.csv`)*
  - `data/gold/gold_key_private.csv` (300 blind-sampling keys & IPW weights; used strictly to exclude gold `sample_id`s from train/val/test)
  - `data/gold/gold_evaluated.csv` (human-evaluated gold subset with `human_label` and `ipw_weight`)
- **If reproducing from raw files (Stage 0)**: you also need `data/DMSC.csv` (Kaggle Douban Movie Short Comments), raw scraped CSVs under `data/scrape/{movie}_{douban,mtime}.csv`, and `OPENAI_API_KEY` for `label_spoilers.py`.

---

## 4. End-to-End Reproduction Commands (In Execution Order)

### Stage 0: Data Preparation, Weak Labeling & Gold Audit

> Skip Stage 0 if `data/labeled/all_labeled.csv` and `data/gold/gold_evaluated.csv` are already present.

1. **Sample DMSC base corpus** (3,000 reviews per matched movie, 80% `>=30` chars / 20% `<30` chars):
   ```bash
   .venv/bin/python sample_data.py
   ```
   Outputs `data/processed/dmsc_sampled.csv`.

2. **(Optional) Scrape OOD reviews** from Douban / Mtime (`douban_comments.py` / `mtime.py`) into `data/scrape/`, then merge and deduplicate:
   ```bash
   .venv/bin/python prepare_scrape.py
   ```
   Outputs `data/processed/scrape_merged.csv`.

3. **Run plot-grounded LLM weak labeling (3-run ensemble)** (requires `OPENAI_API_KEY`; supports incremental resume via JSONL):
   Run once at `medium` (`all_labeled_medium.csv`) and twice at `high` (`all_labeled_2.csv`, `all_labeled_3.csv`), then merge into the consensus + soft-label table:
   ```bash
   export OPENAI_API_KEY="your-api-key"
   PYTHONUNBUFFERED=1 .venv/bin/python label_spoilers.py --reasoning-effort medium \
     --jsonl data/labeled/gpt_labels.jsonl --output-csv data/labeled/all_labeled_medium.csv
   PYTHONUNBUFFERED=1 .venv/bin/python label_spoilers.py --reasoning-effort high \
     --jsonl data/labeled/gpt_labels_high.jsonl --output-csv data/labeled/all_labeled_2.csv
   PYTHONUNBUFFERED=1 .venv/bin/python label_spoilers.py --reasoning-effort high \
     --jsonl data/labeled/gpt_labels_high_3.jsonl --output-csv data/labeled/all_labeled_3.csv
   ```

4. **Create blind human gold set** (300 stratified samples across 11 movies with IPW weights) and **evaluate human-vs-LLM agreement** after filling `human_label` (`0`/`1`) in `data/gold/gold_to_label.csv`:
   ```bash
   .venv/bin/python make_gold_set.py
   .venv/bin/python eval_gold_set.py
   ```
   Outputs `data/gold/gold_evaluated.csv` and `data/gold/disagreements.csv` (pass `--strict` to enforce 100% completion).

5. **Smooth the 3 weak-labeling runs and audit against human gold**:
   Merges `all_labeled_medium.csv`, `all_labeled_2.csv`, and `all_labeled_3.csv` into `data/labeled/all_labeled.csv` (`is_spoiler` = 3-run majority `>=2/3`, `soft_label = vote_sum / 3.0`), without altering `gold_key_private.csv` or `gold_evaluated.csv`.
   ```bash
   .venv/bin/python smooth_labels.py
   ```
   Outputs `data/labeled/all_labeled.csv`, `data/gold/gold_smoothed_audit.csv`, and `data/gold/disagreements_maj3.csv`.

---

### Stage 1: Single-Movie Capacity & Shortcut Study (*Your Name* / `你的名字`)

1. **Build zero-leakage splits & 80-item counterfactual stress set**:
   Excludes all 27 *Your Name* gold `sample_id`s, stratifies remaining 2,973 reviews into `train` (2,081, 302 Maj3 positives) / `val` (446, 65) / `test` (446, 65), exports the 27 human gold rows, and generates 80 counterfactuals (40 trigger-word non-spoilers + 40 implicit spoilers).
   ```bash
   .venv/bin/python stage1_prepare.py
   ```
   Outputs `data/stage1/{train,val,test,gold_your_name,counterfactual_your_name}.csv`.

2. **Train and evaluate the 4-model ladder** (`tfidf_lr`, `rbt3`, `roberta_base`, `roberta_large`):
   Neural models train against `soft_label` (`{0, 1/3, 2/3, 1}`) via `SoftCrossEntropyLoss`, select checkpoints by `Val PR-AUC` (against Maj3 `is_spoiler`), and evaluate on Test, Human Gold (Unweighted & IPW), and Counterfactuals.
   ```bash
   PYTHONUNBUFFERED=1 .venv/bin/python stage1_train_eval.py --models tfidf_lr rbt3 roberta_base roberta_large
   ```
   *(You can run subsets via `--models ...`; predictions and `metrics_summary.csv` merge cleanly. To re-score existing checkpoints without retraining, append `--eval-only`.)*
   Outputs `outputs/stage1/models/*`, `outputs/stage1/metrics_summary.{csv,json}`, `outputs/stage1/training_history.csv`, and `outputs/stage1/{val,test,gold,cf}_preds.csv`.

3. **Run `Captum` attribution analysis & generate Stage 1 figures**:
   Exports top TF-IDF n-grams, computes `LayerIntegratedGradients` on 6 counterfactual disagreement cases across `rbt3` / `roberta_base` / `roberta_large`, and generates comparison charts, PR curves, and attribution heatmaps.
   ```bash
   PYTHONUNBUFFERED=1 .venv/bin/python stage1_interpret.py
   ```
   *(Pass `--plots-only` to regenerate bar/PR charts without recomputing `Captum` attributions.)*
   Outputs `outputs/stage1/tfidf_top_ngrams.csv`, `outputs/stage1/captum_case_attributions.csv`, and `outputs/stage1/figures/{stage1_model_comparison,stage1_pr_curves,stage1_captum_attributions}.svg`.

---

### Stage 2: Cross-Movie Generalization (Fixed Split & 3-Fold Group CV)

1. **Build strict movie-level group splits (`fold1` = fixed split, `fold1`–`fold3` = 3-Fold CV)**:
   Excludes all 300 gold `sample_id`s. Holds out 4 scraped movies (`看不见的客人`, `调音师`, `非常嫌疑犯`, `蜘蛛侠英雄远征`) as an untouched shared OOD test set (`8,163` GPT-labeled + `110` human gold). Each fold trains on 5 diverse movies (including `搏击俱乐部`, length-balanced at 80% `>=30` / 20% `<30`, 1,500 per movie = 7,500 rows), validates on 1 unseen DMSC movie, and tests on 1 unseen gold-covered DMSC movie (`夏洛特烦恼`, `你的名字`, `疯狂动物城`).
   ```bash
   .venv/bin/python stage2_prepare.py
   ```
   Outputs `data/stage2/ood_{test,gold}.csv`, `data/stage2/split_manifest.json`, and `data/stage2/fold{1,2,3}/{train,val,id_test,id_gold}.csv`.

2. **Train and evaluate text-only models on the fixed split (`fold1`) first**:
   Neural models train on `soft_label` with `label_smoothing=0.05` (`SoftCrossEntropyLoss`), `weight_decay=0.02`, half-epoch Val `PR-AUC` early stopping, `max_length=384`, and `C in {0.1..2.0}` for `tfidf_lr`.
   ```bash
   PYTHONUNBUFFERED=1 .venv/bin/python stage2_train_eval.py --folds fold1 --models tfidf_lr rbt3 roberta_base
   ```
   *(Optionally add `roberta_large` to `--models` for a larger fixed-split comparison.)*

3. **Extend to 3-Fold Group CV (`fold2` & `fold3`)**:
   ```bash
   PYTHONUNBUFFERED=1 .venv/bin/python stage2_train_eval.py --folds fold2 fold3 --models tfidf_lr rbt3 roberta_base
   ```
   *(Use `--eval-only` with `--folds ... --models ...` to re-evaluate saved checkpoints.)*
   Outputs `outputs/stage2/metrics_summary.{csv,json}`, `outputs/stage2/per_movie_metrics.csv`, `outputs/stage2/training_history.csv`, and `outputs/stage2/fold{1,2,3}/*_preds.csv`.

4. **Aggregate 3-Fold mean ± std, plot Stage 2 figures & export hard OOD FNs**:
   ```bash
   .venv/bin/python stage2_analyze.py
   ```
   Outputs `outputs/stage2/cv_summary.csv`, `outputs/stage2/fold1_suspense_ood_hard_fn.csv`, and `outputs/stage2/figures/{stage2_fixed_comparison,stage2_3fold_cv,stage2_per_movie_ood}.svg`.

---

### Stage 3: Plot-Aware Context Ablation (`official_synopsis` & `full_plot`)

> Stage 3 reuses `data/stage2/` splits and automatically pulls `(a) text_only` baselines from `outputs/stage2/`. Inputs are tokenized with `truncation="only_second", max_length=512` so reviews are never truncated, and every test split is evaluated twice: once with the matched plot and once with a swapped **Wrong-Plot** sanity check.

1. **Run `fold1` (fixed split) context ablation** (`rbt3` and `roberta_base` on `official_synopsis` and `full_plot`):
   ```bash
   PYTHONUNBUFFERED=1 .venv/bin/python stage3_train_eval.py --folds fold1 --models rbt3 roberta_base
   ```

2. **Run `fold2` and `fold3` sequentially on MPS** (recommended to run one fold per command for cleaner monitoring, ~1.8–2.8h per fold on M5 Pro):
   ```bash
   PYTHONUNBUFFERED=1 .venv/bin/python stage3_train_eval.py --folds fold2 --models rbt3 roberta_base
   PYTHONUNBUFFERED=1 .venv/bin/python stage3_train_eval.py --folds fold3 --models rbt3 roberta_base
   ```
   *(Supports `--contexts official_synopsis full_plot`, `--models ...`, and `--eval-only`.)*
   Outputs `outputs/stage3/metrics_summary.{csv,json}`, `outputs/stage3/per_movie_metrics.csv`, `outputs/stage3/training_history.csv`, and `outputs/stage3/fold{1,2,3}/{official_synopsis,full_plot}/*_preds.csv`.

3. **Aggregate 3-Fold ablation results, plot charts & inspect hard-FN recovery**:
   ```bash
   .venv/bin/python stage3_analyze.py
   ```
   Outputs `outputs/stage3/cv_summary.csv`, `outputs/stage3/fold1_hard_fn_recovery.csv`, and `outputs/stage3/figures/{stage3_fold1_ablation,stage3_3fold_ablation,stage3_wrong_plot_check}.svg`.

---

### Stage 4: Asymmetric Cost Optimization & Low-FNR (`FNR <= 10%`) Evaluation

Compares 4 soft-target loss functions (`ce`, `weighted_ce_sqrt`, `weighted_ce_full`, `focal`) on `rbt3_full_plot` and `roberta_text_only`, evaluating `PR-AUC`, `F2-score`, `Brier Score`, and the non-spoiler masking cost (`FPR`) at the `Recall >= 0.90` (`FNR <= 10%`) operating point.

1. **Run `fold1` across both tracks and all 4 losses**:
   ```bash
   PYTHONUNBUFFERED=1 .venv/bin/python stage4_train_eval.py \
     --folds fold1 \
     --tracks rbt3_full_plot roberta_text_only \
     --losses ce weighted_ce_sqrt weighted_ce_full focal
   ```

2. **Run `fold2` and `fold3` on `rbt3_full_plot` for 3-Fold verification**:
   ```bash
   PYTHONUNBUFFERED=1 .venv/bin/python stage4_train_eval.py \
     --folds fold2 \
     --tracks rbt3_full_plot \
     --losses ce weighted_ce_sqrt weighted_ce_full focal

   PYTHONUNBUFFERED=1 .venv/bin/python stage4_train_eval.py \
     --folds fold3 \
     --tracks rbt3_full_plot \
     --losses ce weighted_ce_sqrt weighted_ce_full focal
   ```
   *(Supports `--eval-only` to re-score saved checkpoints without retraining.)*
   Outputs `outputs/stage4/metrics_summary.{csv,json}`, `outputs/stage4/training_history.csv`, and `outputs/stage4/fold{1,2,3}/{track}/*_preds.csv`.

3. **Generate Stage 4 summaries, loss comparison charts & Recall-FPR / F2 sweep curves**:
   ```bash
   .venv/bin/python stage4_analyze.py
   ```
   Outputs `outputs/stage4/cv_summary.csv` and `outputs/stage4/figures/{stage4_fold1_loss_comparison,stage4_3fold_loss_comparison,stage4_threshold_tradeoff}.svg`.

---

## 5. Key Output Artifacts Summary

| Stage | Summary CSV | Key Figures |
| :--- | :--- | :--- |
| Stage 0 | `data/gold/gold_evaluated.csv`, `data/gold/gold_smoothed_audit.csv`, `data/gold/disagreements_maj3.csv` | — |
| Stage 1 | `outputs/stage1/metrics_summary.csv`, `outputs/stage1/captum_case_attributions.csv` | `outputs/stage1/figures/stage1_{model_comparison,pr_curves,captum_attributions}.svg` |
| Stage 2 | `outputs/stage2/cv_summary.csv`, `outputs/stage2/per_movie_metrics.csv` | `outputs/stage2/figures/stage2_{fixed_comparison,3fold_cv,per_movie_ood}.svg` |
| Stage 3 | `outputs/stage3/cv_summary.csv`, `outputs/stage3/per_movie_metrics.csv` | `outputs/stage3/figures/stage3_{fold1_ablation,3fold_ablation,wrong_plot_check}.svg` |
| Stage 4 | `outputs/stage4/cv_summary.csv`, `outputs/stage4/metrics_summary.csv` | `outputs/stage4/figures/stage4_{fold1_loss_comparison,3fold_loss_comparison,threshold_tradeoff}.svg` |
