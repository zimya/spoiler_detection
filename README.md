# Plot-Aware Spoiler Detection for Chinese Movie Reviews

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

## Environment

Requires [uv](https://docs.astral.sh/uv/)

```bash
uv sync

# Quick verification
.venv/bin/python stage1_prepare.py
.venv/bin/python stage1_train_eval.py --models tfidf_lr
```

## Full Reproduction

See [REPRODUCE.md](REPRODUCE.md) for the complete Stage 0–4 pipeline, data prerequisites, and commands.

## Paper PDF

[report/report.pdf](report/report.pdf)

Typst source: [report/report.typ](report/report.typ)

### How to Build

Requires [Typst](https://typst.app/).

```bash
typst compile --root . report/report.typ report/report.pdf
```

## Key Conclusions

Across 31,910 Chinese short reviews from 11 films (6 from DMSC + 5 scraped from Douban/Mtime), we evaluate a 3-run `gpt-5.4-mini` (`1x medium + 2x high`) weak-labeling ensemble audited on 219 blind human labels (IPW) and four student stages:

- **Stage 0 (Weak-Label Smoothing)**: 3-run smoothing lifts teacher agreement on human gold from IPW F1 `0.729` to `0.783` (majority vote) and raises IPW PR-AUC from `0.614` to `0.734` (soft targets).
- **Stage 1 (Capacity & Shortcuts, RQ1)**: On _Your Name_, scaling from TF-IDF + LR to RoBERTa-large lifts held-out PR-AUC (`0.7796` -> `0.8430`), reaches `0.9003`–`0.9328` human-gold IPW PR-AUC and `0.9900` counterfactual PR-AUC, and achieves `0.0%` trigger-word FPR at `0.50`, with Captum confirming contextual suppression.
- **Stages 2 & 3 (Cross-Movie Plot Grounding, RQ2)**: Text-only models drop sharply on unseen films (`-24.5` PR-AUC on _Your Name_). Spoiler-free official synopses hurt `roberta_base` across splits, whereas compressed full plots boost lightweight `rbt3` on every target (`+13.4` to `0.4664` ID-Test, `+8.0` to `0.5904` Suspense OOD, `+9.4` to `0.3938` _Spider-Man: Far From Home_), verified by Wrong-Plot drops (`0.4213` on Suspense OOD). With only 5 training plots per fold, `roberta_base` overfits passage priors (`0.4606` vs. `0.5904` on Suspense OOD).
- **Stage 4 (Asymmetric Cost, RQ3)**: Soft-target Focal Loss (`gamma=2.0, alpha=0.75`) achieves the top 3-fold Suspense OOD PR-AUC (`0.6121`), lowest Brier score (`0.0693`), lowest 90%-recall masking cost (`32.53%` FPR; `24.8%`–`27.7%` on unseen ID films), and stable thresholds (`0.192`–`0.216` vs. `0.007`–`0.014` for CE), making click-to-reveal masking viable with multi-movie calibration.

## License

Original code, documentation, reports, and annotations in this repository are licensed under the [MIT + NO CLAUDE License (`MITNC-1.0`)](LICENSE) (`LicenseRef-MITNC-1.0`), a source-available license based on MIT that excludes Anthropic, PBC and its affiliates. Third-party datasets, scraped reviews (e.g., DMSC, Douban, Mtime), and upstream dependencies remain subject to their respective original terms.
