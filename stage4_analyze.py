#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Stage 4 结果分析与可视化脚本（回答 RQ3）：
1. 汇总 3-Fold（及 Fold 1 双赛道）不同损失函数（CE / sqrt-Weighted / full-Weighted / Focal）
   在 PR-AUC、F2、Brier 校准与 Recall=0.90 误伤率（FPR）上的对比表；
2. 绘制概率阈值扫描曲线（Threshold -> Recall / FNR / FPR / F2-score），
   标出 FNR <= 10% (Recall >= 0.90) 工作点并直观显示误伤正常评论的比例；
3. 绘制四种损失函数在 Suspense OOD 与 Human Gold IPW 上的 F2 & FPR@Recall=0.90 柱状对比图。
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


DEFAULT_OUT_DIR = Path("outputs/stage4")
LOSS_ORDER = ["ce", "weighted_ce_sqrt", "weighted_ce_full", "focal"]
LOSS_LABELS = {
    "ce": "Standard CE",
    "weighted_ce_sqrt": "Weighted CE (sqrt)",
    "weighted_ce_full": "Weighted CE (full)",
    "focal": "Focal Loss (γ=2)",
}
LOSS_COLORS = {
    "ce": "#4a5568",
    "weighted_ce_sqrt": "#3182ce",
    "weighted_ce_full": "#805ad5",
    "focal": "#dd6b20",
}
TRACK_ORDER = ["rbt3_full_plot", "roberta_text_only"]
TRACK_LABELS = {
    "rbt3_full_plot": "RBT3 + Full Plot",
    "roberta_text_only": "RoBERTa-base (Text Only)",
}


def setup_chinese_font() -> None:
    plt.rcParams["font.sans-serif"] = [
        "PingFang SC",
        "Hiragino Sans GB",
        "STHeiti",
        "Arial Unicode MS",
        "SimHei",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["svg.fonttype"] = "path"


def compute_cv_summary(summary_df: pd.DataFrame) -> pd.DataFrame:
    metric_cols = [
        "val_pr_auc",
        "val_brier",
        "id_pr_auc",
        "id_f2_at_f2th",
        "id_int_r90_fpr",
        "susp_pr_auc",
        "susp_brier",
        "susp_f2_at_f2th",
        "susp_val_r90_recall",
        "susp_val_r90_fnr",
        "susp_val_r90_fpr",
        "susp_int_r90_fpr",
        "susp_int_r90_p",
        "susp_int_r90_f2",
        "susp_gold_ipw_pr_auc",
        "susp_gold_ipw_val_r90_recall",
        "susp_gold_ipw_val_r90_fpr",
        "susp_gold_ipw_int_r90_fpr",
        "marvel_pr_auc",
        "marvel_int_r90_fpr",
    ]
    rows: list[dict[str, object]] = []
    for t in TRACK_ORDER:
        for l in LOSS_ORDER:
            sub = summary_df[(summary_df["track"] == t) & (summary_df["loss_name"] == l)]
            if sub.empty:
                continue
            row: dict[str, object] = {"track": t, "loss_name": l, "n_folds": len(sub)}
            for col in metric_cols:
                vals = sub[col].dropna().to_numpy(dtype=float)
                row[f"{col}_mean"] = float(np.mean(vals)) if len(vals) else float("nan")
                row[f"{col}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            rows.append(row)
    return pd.DataFrame(rows)


def sweep_curves(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ths = np.unique(
        np.concatenate([np.geomspace(1e-4, 0.01, 25), np.linspace(0.01, 0.95, 95)])
    )
    recalls, fprs, f2s = [], [], []
    n_pos = max(1, int((y_true == 1).sum()))
    n_neg = max(1, int((y_true == 0).sum()))
    for th in ths:
        yp = (y_prob >= th).astype(int)
        tp = int(((y_true == 1) & (yp == 1)).sum())
        fp = int(((y_true == 0) & (yp == 1)).sum())
        fn = n_pos - tp
        rec = tp / n_pos
        fpr = fp / n_neg
        denom = 5 * tp + 4 * fn + fp
        f2 = (5 * tp / denom) if denom > 0 else 0.0
        recalls.append(rec)
        fprs.append(fpr)
        f2s.append(f2)
    return ths, np.array(recalls), np.array(fprs), np.array(f2s)


def plot_threshold_tradeoff(out_dir: Path, fig_dir: Path) -> None:
    tracks_present = [t for t in TRACK_ORDER if (out_dir / "fold1" / t / "ood_test_preds.csv").exists()]
    if not tracks_present:
        return

    fig, axes = plt.subplots(len(tracks_present), 2, figsize=(13, 4.6 * len(tracks_present)), dpi=160)
    if len(tracks_present) == 1:
        axes = np.array([axes])

    for row_idx, track in enumerate(tracks_present):
        ood = pd.read_csv(out_dir / "fold1" / track / "ood_test_preds.csv")
        susp = ood[ood["ood_group"] == "suspense_ood"]
        y_true = susp["is_spoiler"].to_numpy(dtype=int)

        ax_roc, ax_th = axes[row_idx, 0], axes[row_idx, 1]
        for loss_name in LOSS_ORDER:
            col = f"prob_{loss_name}"
            if col not in susp.columns:
                continue
            y_prob = susp[col].to_numpy(dtype=float)
            ths, recs, fprs, f2s = sweep_curves(y_true, y_prob)
            # Panel A: Recall vs FPR (Operating trade-off)
            ax_roc.plot(fprs, recs, lw=2.0, color=LOSS_COLORS[loss_name], label=LOSS_LABELS[loss_name])
            # 标出 Recall >= 0.90 最低 FPR 点
            idx_r90 = np.where(recs >= 0.90)[0]
            if len(idx_r90) > 0:
                best_i = idx_r90[-1]  # highest threshold achieving >=0.90 recall -> lowest FPR
                ax_roc.scatter([fprs[best_i]], [recs[best_i]], color=LOSS_COLORS[loss_name], s=40, zorder=5)

            # Panel B: F2 vs Threshold
            ax_th.plot(ths, f2s, lw=2.0, color=LOSS_COLORS[loss_name], label=LOSS_LABELS[loss_name])

        ax_roc.axhline(0.90, color="#e53e3e", ls="--", lw=1.3, label="Target Recall = 0.90 (FNR ≤ 10%)")
        ax_roc.set_xlabel("False Positive Rate (Non-Spoilers Hidden ↓)")
        ax_roc.set_ylabel("Spoiler Recall (↑)")
        ax_roc.set_xlim(0, 1.0)
        ax_roc.set_ylim(0, 1.02)
        ax_roc.set_title(f"{TRACK_LABELS[track]} — Suspense OOD Recall vs. Masking Cost (Fold 1)")
        ax_roc.legend(frameon=False, fontsize=8, loc="lower right")
        ax_roc.grid(alpha=0.25)

        ax_th.set_xlabel("Probability Threshold")
        ax_th.set_ylabel("F2-Score (↑)")
        ax_th.set_xlim(0, 0.95)
        ax_th.set_ylim(0, 0.85)
        ax_th.set_title(f"{TRACK_LABELS[track]} — F2-Score Across Thresholds (Fold 1)")
        ax_th.legend(frameon=False, fontsize=8, loc="upper right")
        ax_th.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(fig_dir / "stage4_threshold_tradeoff.svg", bbox_inches="tight")
    plt.close(fig)


def plot_loss_comparison(summary_df: pd.DataFrame, cv_df: pd.DataFrame, fig_dir: Path) -> None:
    # Fold 1 损失函数对比（PR-AUC、F2、FPR@Recall=0.90）
    fold1 = summary_df[summary_df["fold"] == "fold1"].copy()
    tracks_p = [t for t in TRACK_ORDER if t in fold1["track"].values]
    if tracks_p:
        fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), dpi=160)
        x = np.arange(len(LOSS_ORDER))
        w = 0.34
        for ax, (col, title, fmt) in zip(
            axes,
            [
                ("susp_pr_auc", "Suspense OOD PR-AUC (↑)", ".3f"),
                ("susp_f2_at_f2th", "Suspense OOD F2 (Val-opt th ↑)", ".3f"),
                ("susp_int_r90_fpr", "Non-Spoiler FPR @ Recall=0.90 (↓)", ".3f"),
            ],
        ):
            for tidx, t in enumerate(tracks_p):
                sub = fold1[fold1["track"] == t].set_index("loss_name")
                vals = [float(sub.loc[l, col]) if l in sub.index else 0.0 for l in LOSS_ORDER]
                offset = (tidx - (len(tracks_p) - 1) / 2) * w
                color = "#dd6b20" if t == "rbt3_full_plot" else "#2b6cb0"
                ax.bar(x + offset, vals, width=w, label=TRACK_LABELS[t], color=color)
                for j, v in enumerate(vals):
                    ax.text(x[j] + offset, v + 0.014, f"{v:{fmt}}", ha="center", fontsize=7.5)
            ax.set_xticks(x)
            ax.set_xticklabels([LOSS_LABELS[l] for l in LOSS_ORDER], rotation=14, fontsize=8.5)
            ax.set_ylim(0, 0.85)
            ax.set_title(title)
            ax.legend(frameon=False, fontsize=8.5, loc="upper left")
            ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(fig_dir / "stage4_fold1_loss_comparison.svg", bbox_inches="tight")
        plt.close(fig)

    # 3-Fold CV chart if available
    cv_multi = cv_df[cv_df["n_folds"] >= 2].copy()
    if not cv_multi.empty:
        fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=160)
        t0 = cv_multi["track"].iloc[0]
        sub = cv_multi[cv_multi["track"] == t0].set_index("loss_name")
        x = np.arange(len(LOSS_ORDER))
        for ax, (col, title) in zip(
            axes,
            [
                ("susp_pr_auc", f"{TRACK_LABELS.get(t0, t0)} — Suspense PR-AUC (3-Fold)"),
                ("susp_gold_ipw_pr_auc", f"{TRACK_LABELS.get(t0, t0)} — Gold IPW PR-AUC (3-Fold)"),
                ("susp_int_r90_fpr", f"{TRACK_LABELS.get(t0, t0)} — FPR @ Recall=0.90 (↓)"),
            ],
        ):
            means = [float(sub.loc[l, f"{col}_mean"]) for l in LOSS_ORDER]
            stds = [float(sub.loc[l, f"{col}_std"]) for l in LOSS_ORDER]
            bars = ax.bar(
                x,
                means,
                yerr=stds,
                capsize=4,
                width=0.55,
                color=[LOSS_COLORS[l] for l in LOSS_ORDER],
            )
            for j, (mv, sv) in enumerate(zip(means, stds)):
                ax.text(x[j], mv + sv + 0.015, f"{mv:.3f}", ha="center", fontsize=8)
            ax.set_xticks(x)
            ax.set_xticklabels([LOSS_LABELS[l] for l in LOSS_ORDER], rotation=14, fontsize=8.5)
            ax.set_ylim(0, 1.0)
            ax.set_title(title)
            ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(fig_dir / "stage4_3fold_loss_comparison.svg", bbox_inches="tight")
        plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 4 非对称代价分析与可视化")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    setup_chinese_font()
    fig_dir = args.out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    summary_df = pd.read_csv(args.out_dir / "metrics_summary.csv")
    cv_df = compute_cv_summary(summary_df)
    cv_df.to_csv(args.out_dir / "cv_summary.csv", index=False, encoding="utf-8-sig")

    plot_loss_comparison(summary_df, cv_df, fig_dir)
    plot_threshold_tradeoff(args.out_dir, fig_dir)

    disp = [
        "track",
        "loss_name",
        "n_folds",
        "susp_pr_auc_mean",
        "susp_f2_at_f2th_mean",
        "susp_brier_mean",
        "susp_val_r90_recall_mean",
        "susp_val_r90_fpr_mean",
        "susp_int_r90_fpr_mean",
        "susp_gold_ipw_pr_auc_mean",
        "susp_gold_ipw_int_r90_fpr_mean",
    ]
    print("=== Stage 4 Asymmetric Cost Summary ===")
    print(cv_df[disp].to_string(index=False, float_format=lambda x: f"{x:.4f}" if pd.notna(x) else "  -  "))
    print(f"\nSaved Stage 4 figures to {fig_dir}")


if __name__ == "__main__":
    main()
