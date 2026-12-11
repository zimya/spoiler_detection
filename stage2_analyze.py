#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Stage 2 汇总分析与可视化脚本：
1. 生成 3-Fold Group CV 均值±标准差汇总表（cv_summary.csv）；
2. 绘制固定切分（Fold 1）与 3-Fold 跨电影泛化对比图（ID vs Suspense OOD vs Marvel OOD）；
3. 绘制各 OOD 电影逐片 PR-AUC 对比图；
4. 导出 Fold 1 RoBERTa-base 在核心悬疑 OOD 上的代表性漏报（FN）案例，
   定量/定性展示“缺乏剧情上下文导致跨片实体/设定漏判”，为 Stage 3 提供直接依据。
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


DEFAULT_OUT_DIR = Path("outputs/stage2")
MODEL_ORDER = ["tfidf_lr", "rbt3", "roberta_base", "roberta_large"]
MODEL_LABELS = {
    "tfidf_lr": "TF-IDF + LR",
    "rbt3": "RBT3 (3L)",
    "roberta_base": "RoBERTa-base (110M)",
    "roberta_large": "RoBERTa-large (330M)",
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
        "id_pr_auc",
        "id_f1_opt",
        "id_gold_ipw_pr_auc",
        "susp_ood_pr_auc",
        "susp_ood_f1_opt",
        "susp_gold_unw_pr_auc",
        "susp_gold_ipw_pr_auc",
        "susp_gold_ipw_f1_opt",
        "marvel_ood_pr_auc",
        "marvel_gold_ipw_pr_auc",
    ]
    rows: list[dict[str, object]] = []
    for m in MODEL_ORDER:
        sub = summary_df[summary_df["model"] == m]
        if sub.empty:
            continue
        row: dict[str, object] = {"model": m, "n_folds": len(sub)}
        for col in metric_cols:
            vals = sub[col].dropna().to_numpy(dtype=float)
            row[f"{col}_mean"] = float(np.mean(vals)) if len(vals) else float("nan")
            row[f"{col}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def plot_fold1_and_cv(summary_df: pd.DataFrame, cv_df: pd.DataFrame, fig_dir: Path) -> None:
    fold1 = summary_df[summary_df["fold"] == "fold1"].copy()
    if not fold1.empty:
        fold1 = fold1.set_index("model").loc[[m for m in MODEL_ORDER if m in fold1["model"].values]].reset_index()
        x = np.arange(len(fold1))
        labels = [MODEL_LABELS.get(m, m) for m in fold1["model"]]

        fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=160)
        w = 0.25
        axes[0].bar(x - w, fold1["id_pr_auc"], width=w, label="ID Test (夏洛特烦恼)", color="#2b6cb0")
        axes[0].bar(x, fold1["susp_ood_pr_auc"], width=w, label="Suspense OOD (3部悬疑)", color="#dd6b20")
        axes[0].bar(x + w, fold1["marvel_ood_pr_auc"], width=w, label="Marvel OOD (蜘蛛侠)", color="#319795")
        for i, r in fold1.iterrows():
            axes[0].text(i - w, r["id_pr_auc"] + 0.015, f"{r['id_pr_auc']:.3f}", ha="center", fontsize=8)
            axes[0].text(i, r["susp_ood_pr_auc"] + 0.015, f"{r['susp_ood_pr_auc']:.3f}", ha="center", fontsize=8)
            axes[0].text(i + w, r["marvel_ood_pr_auc"] + 0.015, f"{r['marvel_ood_pr_auc']:.3f}", ha="center", fontsize=8)
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(labels, rotation=12, fontsize=9)
        axes[0].set_ylim(0, 1.05)
        axes[0].set_ylabel("PR-AUC")
        axes[0].set_title("Fixed Split (Fold 1) — GPT Weak-Label PR-AUC")
        axes[0].legend(frameon=False, fontsize=8.5, loc="upper left")
        axes[0].grid(axis="y", alpha=0.25)

        axes[1].bar(x - w, fold1["id_gold_ipw_pr_auc"], width=w, label="ID Human Gold (IPW)", color="#4c51bf")
        axes[1].bar(x, fold1["susp_gold_ipw_pr_auc"], width=w, label="Suspense Gold (IPW)", color="#e53e3e")
        axes[1].bar(x + w, fold1["marvel_gold_ipw_pr_auc"], width=w, label="Marvel Gold (IPW)", color="#38a169")
        for i, r in fold1.iterrows():
            axes[1].text(i - w, r["id_gold_ipw_pr_auc"] + 0.015, f"{r['id_gold_ipw_pr_auc']:.3f}", ha="center", fontsize=8)
            axes[1].text(i, r["susp_gold_ipw_pr_auc"] + 0.015, f"{r['susp_gold_ipw_pr_auc']:.3f}", ha="center", fontsize=8)
            axes[1].text(i + w, r["marvel_gold_ipw_pr_auc"] + 0.015, f"{r['marvel_gold_ipw_pr_auc']:.3f}", ha="center", fontsize=8)
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(labels, rotation=12, fontsize=9)
        axes[1].set_ylim(0, 1.05)
        axes[1].set_ylabel("IPW PR-AUC")
        axes[1].set_title("Fixed Split (Fold 1) — Human Gold IPW PR-AUC")
        axes[1].legend(frameon=False, fontsize=8.5, loc="upper left")
        axes[1].grid(axis="y", alpha=0.25)

        fig.tight_layout()
        fig.savefig(fig_dir / "stage2_fixed_comparison.svg", bbox_inches="tight")
        plt.close(fig)

    # 3-Fold CV chart for models with n_folds >= 2
    cv_multi = cv_df[cv_df["n_folds"] >= 2].copy()
    if not cv_multi.empty:
        x = np.arange(len(cv_multi))
        labels = [MODEL_LABELS.get(m, m) for m in cv_multi["model"]]
        fig, ax = plt.subplots(figsize=(9, 4.8), dpi=160)
        w = 0.25
        ax.bar(
            x - w,
            cv_multi["id_pr_auc_mean"],
            yerr=cv_multi["id_pr_auc_std"],
            capsize=4,
            width=w,
            label="ID Test PR-AUC (mean±std)",
            color="#2b6cb0",
        )
        ax.bar(
            x,
            cv_multi["susp_ood_pr_auc_mean"],
            yerr=cv_multi["susp_ood_pr_auc_std"],
            capsize=4,
            width=w,
            label="Suspense OOD PR-AUC",
            color="#dd6b20",
        )
        ax.bar(
            x + w,
            cv_multi["susp_gold_ipw_pr_auc_mean"],
            yerr=cv_multi["susp_gold_ipw_pr_auc_std"],
            capsize=4,
            width=w,
            label="Suspense Gold IPW PR-AUC",
            color="#e53e3e",
        )
        for i, r in cv_multi.iterrows():
            ax.text(i - w, r["id_pr_auc_mean"] + r["id_pr_auc_std"] + 0.015, f"{r['id_pr_auc_mean']:.3f}", ha="center", fontsize=8)
            ax.text(i, r["susp_ood_pr_auc_mean"] + r["susp_ood_pr_auc_std"] + 0.015, f"{r['susp_ood_pr_auc_mean']:.3f}", ha="center", fontsize=8)
            ax.text(i + w, r["susp_gold_ipw_pr_auc_mean"] + r["susp_gold_ipw_pr_auc_std"] + 0.015, f"{r['susp_gold_ipw_pr_auc_mean']:.3f}", ha="center", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=9.5)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("PR-AUC")
        ax.set_title("3-Fold Group CV — Cross-Movie Generalization (Mean ± Std)")
        ax.legend(frameon=False, fontsize=8.5, loc="upper left")
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(fig_dir / "stage2_3fold_cv.svg", bbox_inches="tight")
        plt.close(fig)


def plot_per_movie_ood(pm_df: pd.DataFrame, fig_dir: Path) -> None:
    fold1_ood = pm_df[(pm_df["fold"] == "fold1") & (pm_df["split"] != "id_test")].copy()
    if fold1_ood.empty:
        return
    movies = ["看不见的客人", "调音师", "非常嫌疑犯", "蜘蛛侠英雄远征"]
    models = [m for m in MODEL_ORDER if m in fold1_ood["model"].values]
    x = np.arange(len(movies))
    w = 0.8 / max(1, len(models))

    fig, ax = plt.subplots(figsize=(11, 4.8), dpi=160)
    colors = {"tfidf_lr": "#718096", "rbt3": "#3182ce", "roberta_base": "#38a169", "roberta_large": "#d53f8c"}
    for idx, m in enumerate(models):
        sub = fold1_ood[fold1_ood["model"] == m].set_index("movie")
        vals = [float(sub.loc[mv, "gpt_pr_auc"]) for mv in movies]
        offset = (idx - (len(models) - 1) / 2) * w
        ax.bar(x + offset, vals, width=w, label=MODEL_LABELS.get(m, m), color=colors.get(m))
        for j, v in enumerate(vals):
            ax.text(x[j] + offset, v + 0.012, f"{v:.2f}", ha="center", fontsize=7.5)

    ax.set_xticks(x)
    ax.set_xticklabels(movies, fontsize=10)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("PR-AUC (GPT Weak Labels)")
    ax.set_title("Fold 1 Per-Movie OOD Performance (Text-Only Baseline)")
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_dir / "stage2_per_movie_ood.svg", bbox_inches="tight")
    plt.close(fig)


def export_ood_errors(out_dir: Path) -> None:
    ood_preds_path = out_dir / "fold1" / "ood_test_preds.csv"
    if not ood_preds_path.exists():
        return
    df = pd.read_csv(ood_preds_path)
    col = "prob_roberta_base" if "prob_roberta_base" in df.columns else "prob_rbt3"
    susp = df[(df["ood_group"] == "suspense_ood") & (df["is_spoiler"] == 1)].copy()
    fn = susp.sort_values(col, ascending=True).head(30)
    fn.to_csv(out_dir / "fold1_suspense_ood_hard_fn.csv", index=False, encoding="utf-8-sig")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 2 结果汇总与画图")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    setup_chinese_font()
    fig_dir = args.out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    summary_df = pd.read_csv(args.out_dir / "metrics_summary.csv")
    pm_df = pd.read_csv(args.out_dir / "per_movie_metrics.csv")

    cv_df = compute_cv_summary(summary_df)
    cv_df.to_csv(args.out_dir / "cv_summary.csv", index=False, encoding="utf-8-sig")

    plot_fold1_and_cv(summary_df, cv_df, fig_dir)
    plot_per_movie_ood(pm_df, fig_dir)
    export_ood_errors(args.out_dir)

    print("=== Stage 2 CV Summary (mean ± std) ===")
    print(cv_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nSaved figures to {fig_dir}")


if __name__ == "__main__":
    main()
