#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Stage 3 结果汇总与可视化脚本：
1. 生成 3-Fold Context Ablation 均值±标准差汇总表（cv_summary.csv）；
2. 绘制 Fold 1 与 3-Fold 三路上下文消融对比图（text_only vs official_synopsis vs full_plot）；
3. 绘制 Correct-Plot vs Wrong-Plot 因果校验图（证明模型真正阅读并对齐剧情）；
4. 检查 Stage 2 中 `fold1_suspense_ood_hard_fn.csv` 的高难漏报案例在加入 `full_plot` 后的概率修复情况。
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


DEFAULT_OUT_DIR = Path("outputs/stage3")
DEFAULT_STAGE2_OUT = Path("outputs/stage2")
CONTEXT_ORDER = ["text_only", "official_synopsis", "full_plot"]
CONTEXT_LABELS = {
    "text_only": "(a) Text Only",
    "official_synopsis": "(b) + Douban Synopsis",
    "full_plot": "(c) + Full Plot",
}
MODEL_ORDER = ["rbt3", "roberta_base", "roberta_large"]
MODEL_LABELS = {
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
        "id_wrong_plot_pr_auc",
        "susp_ood_pr_auc",
        "susp_ood_f1_opt",
        "susp_wrong_plot_pr_auc",
        "susp_gold_unw_pr_auc",
        "susp_gold_ipw_pr_auc",
        "susp_gold_ipw_f1_opt",
        "marvel_ood_pr_auc",
        "marvel_wrong_plot_pr_auc",
        "marvel_gold_ipw_pr_auc",
    ]
    rows: list[dict[str, object]] = []
    for m in MODEL_ORDER:
        for ctx in CONTEXT_ORDER:
            sub = summary_df[(summary_df["model"] == m) & (summary_df["context_type"] == ctx)]
            if sub.empty:
                continue
            row: dict[str, object] = {"model": m, "context_type": ctx, "n_folds": len(sub)}
            for col in metric_cols:
                vals = sub[col].dropna().to_numpy(dtype=float)
                row[f"{col}_mean"] = float(np.mean(vals)) if len(vals) else float("nan")
                row[f"{col}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            rows.append(row)
    return pd.DataFrame(rows)


def plot_ablation(summary_df: pd.DataFrame, cv_df: pd.DataFrame, fig_dir: Path) -> None:
    # 1) Fold 1 detailed comparison (RoBERTa-base & RBT3)
    fold1 = summary_df[summary_df["fold"] == "fold1"].copy()
    models_present = [m for m in MODEL_ORDER if m in fold1["model"].values]
    if models_present:
        fig, axes = plt.subplots(1, len(models_present), figsize=(6.8 * len(models_present), 4.8), dpi=160)
        if len(models_present) == 1:
            axes = [axes]
        ctx_colors = {"text_only": "#718096", "official_synopsis": "#3182ce", "full_plot": "#dd6b20"}
        targets = [
            ("id_pr_auc", "ID Test"),
            ("susp_ood_pr_auc", "Suspense OOD"),
            ("susp_gold_ipw_pr_auc", "Suspense Gold (IPW)"),
            ("marvel_ood_pr_auc", "Marvel OOD"),
        ]
        x = np.arange(len(targets))
        w = 0.25
        for ax, m in zip(axes, models_present):
            sub = fold1[fold1["model"] == m].set_index("context_type")
            for idx, ctx in enumerate(CONTEXT_ORDER):
                if ctx not in sub.index:
                    continue
                vals = [float(sub.loc[ctx, col]) for col, _ in targets]
                offset = (idx - 1) * w
                ax.bar(x + offset, vals, width=w, label=CONTEXT_LABELS[ctx], color=ctx_colors[ctx])
                for j, v in enumerate(vals):
                    ax.text(x[j] + offset, v + 0.014, f"{v:.3f}", ha="center", fontsize=7.5)
            ax.set_xticks(x)
            ax.set_xticklabels([lbl for _, lbl in targets], fontsize=9)
            ax.set_ylim(0, 1.08)
            ax.set_ylabel("PR-AUC")
            ax.set_title(f"Fold 1 Context Ablation — {MODEL_LABELS.get(m, m)}")
            ax.legend(frameon=False, fontsize=8.5, loc="upper left")
            ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(fig_dir / "stage3_fold1_ablation.svg", bbox_inches="tight")
        plt.close(fig)

    # 2) 3-Fold CV comparison if n_folds >= 2
    cv_multi = cv_df[cv_df["n_folds"] >= 2].copy()
    if not cv_multi.empty:
        models_cv = [m for m in MODEL_ORDER if m in cv_multi["model"].values]
        fig, axes = plt.subplots(1, len(models_cv), figsize=(6.8 * len(models_cv), 4.8), dpi=160)
        if len(models_cv) == 1:
            axes = [axes]
        ctx_colors = {"text_only": "#718096", "official_synopsis": "#3182ce", "full_plot": "#dd6b20"}
        targets = [
            ("id_pr_auc", "ID Test"),
            ("susp_ood_pr_auc", "Suspense OOD"),
            ("susp_gold_ipw_pr_auc", "Suspense Gold (IPW)"),
            ("marvel_ood_pr_auc", "Marvel OOD"),
        ]
        x = np.arange(len(targets))
        w = 0.25
        for ax, m in zip(axes, models_cv):
            sub = cv_multi[cv_multi["model"] == m].set_index("context_type")
            for idx, ctx in enumerate(CONTEXT_ORDER):
                if ctx not in sub.index:
                    continue
                means = [float(sub.loc[ctx, f"{col}_mean"]) for col, _ in targets]
                stds = [float(sub.loc[ctx, f"{col}_std"]) for col, _ in targets]
                offset = (idx - 1) * w
                ax.bar(
                    x + offset,
                    means,
                    yerr=stds,
                    capsize=3,
                    width=w,
                    label=CONTEXT_LABELS[ctx],
                    color=ctx_colors[ctx],
                )
                for j, (mv, sv) in enumerate(zip(means, stds)):
                    ax.text(x[j] + offset, mv + sv + 0.015, f"{mv:.3f}", ha="center", fontsize=7.5)
            ax.set_xticks(x)
            ax.set_xticklabels([lbl for _, lbl in targets], fontsize=9)
            ax.set_ylim(0, 1.08)
            ax.set_ylabel("PR-AUC (Mean ± Std)")
            ax.set_title(f"3-Fold Context Ablation — {MODEL_LABELS.get(m, m)}")
            ax.legend(frameon=False, fontsize=8.5, loc="upper left")
            ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(fig_dir / "stage3_3fold_ablation.svg", bbox_inches="tight")
        plt.close(fig)


def plot_wrong_plot_check(summary_df: pd.DataFrame, fig_dir: Path) -> None:
    sub = summary_df[
        (summary_df["fold"] == "fold1") & (summary_df["context_type"].isin(["official_synopsis", "full_plot"]))
    ].copy()
    if sub.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), dpi=160)
    for ax, (col_ok, col_bad, title) in zip(
        axes,
        [
            ("susp_ood_pr_auc", "susp_wrong_plot_pr_auc", "Suspense OOD: Matched vs Wrong Plot"),
            ("marvel_ood_pr_auc", "marvel_wrong_plot_pr_auc", "Marvel OOD: Matched vs Wrong Plot"),
        ],
    ):
        labels = [f"{r['model']}\n({r['context_type']})" for _, r in sub.iterrows()]
        x = np.arange(len(sub))
        w = 0.35
        ax.bar(x - w / 2, sub[col_ok], width=w, label="Matched Plot", color="#38a169")
        ax.bar(x + w / 2, sub[col_bad], width=w, label="Wrong (Swapped) Plot", color="#e53e3e")
        for i, (_, r) in enumerate(sub.iterrows()):
            ax.text(i - w / 2, r[col_ok] + 0.015, f"{r[col_ok]:.3f}", ha="center", fontsize=8)
            ax.text(i + w / 2, r[col_bad] + 0.015, f"{r[col_bad]:.3f}", ha="center", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=12, fontsize=8.5)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("PR-AUC")
        ax.set_title(title)
        ax.legend(frameon=False, fontsize=8.5, loc="upper left")
        ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_dir / "stage3_wrong_plot_check.svg", bbox_inches="tight")
    plt.close(fig)


def inspect_hard_fn_recovery(out_dir: Path, stage2_out: Path) -> None:
    fn_path = stage2_out / "fold1_suspense_ood_hard_fn.csv"
    full_path = out_dir / "fold1" / "full_plot" / "ood_test_preds.csv"
    syn_path = out_dir / "fold1" / "official_synopsis" / "ood_test_preds.csv"
    if not (fn_path.exists() and full_path.exists()):
        return
    fn_df = pd.read_csv(fn_path)
    full_df = pd.read_csv(full_path)[["sample_id", "prob_roberta_base"]].rename(
        columns={"prob_roberta_base": "prob_full_plot"}
    )
    merged = fn_df.merge(full_df, on="sample_id", how="left")
    if syn_path.exists():
        syn_df = pd.read_csv(syn_path)[["sample_id", "prob_roberta_base"]].rename(
            columns={"prob_roberta_base": "prob_official_synopsis"}
        )
        merged = merged.merge(syn_df, on="sample_id", how="left")
    merged.to_csv(out_dir / "fold1_hard_fn_recovery.csv", index=False, encoding="utf-8-sig")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 3 结果汇总与画图")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--stage2-out", type=Path, default=DEFAULT_STAGE2_OUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    setup_chinese_font()
    fig_dir = args.out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    summary_df = pd.read_csv(args.out_dir / "metrics_summary.csv")
    cv_df = compute_cv_summary(summary_df)
    cv_df.to_csv(args.out_dir / "cv_summary.csv", index=False, encoding="utf-8-sig")

    plot_ablation(summary_df, cv_df, fig_dir)
    plot_wrong_plot_check(summary_df, fig_dir)
    inspect_hard_fn_recovery(args.out_dir, args.stage2_out)

    disp = [
        "model",
        "context_type",
        "n_folds",
        "id_pr_auc_mean",
        "susp_ood_pr_auc_mean",
        "susp_wrong_plot_pr_auc_mean",
        "susp_gold_ipw_pr_auc_mean",
        "marvel_ood_pr_auc_mean",
    ]
    print("=== Stage 3 Context Ablation CV Summary ===")
    print(cv_df[disp].to_string(index=False, float_format=lambda x: f"{x:.4f}" if pd.notna(x) else "   -  "))
    print(f"\nSaved figures to {fig_dir}")


if __name__ == "__main__":
    main()
