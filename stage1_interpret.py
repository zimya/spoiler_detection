#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Stage 1 可解释性与可视化脚本：
1. 绘制四模型阶梯对比图（Test PR-AUC / F1 / F2 vs 反事实 Trigger FPR & Implicit FNR）；
2. 绘制 Test 集与反事实集 Precision-Recall 曲线；
3. 导出 TF-IDF + LR 最高权重 n-gram 特征，验证关键词快捷方式；
4. 使用 Captum (LayerIntegratedGradients) 对 rbt3 / RoBERTa-base / RoBERTa-large
   在代表性反事实样本上计算 token 级归因并绘制对比热力图。
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
import torch
from captum.attr import LayerIntegratedGradients
from sklearn.metrics import precision_recall_curve
from transformers import AutoModelForSequenceClassification, AutoTokenizer

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


DEFAULT_OUT_DIR = Path("outputs/stage1")
DEFAULT_DATA_DIR = Path("data/stage1")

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


def plot_model_comparison(summary_df: pd.DataFrame, fig_dir: Path) -> None:
    df = summary_df.set_index("model").loc[[m for m in MODEL_ORDER if m in summary_df["model"].values]].reset_index()
    x = np.arange(len(df))
    labels = [MODEL_LABELS.get(m, m) for m in df["model"]]

    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8), dpi=160)

    # Panel 1: Threshold-free PR-AUC across all 3 eval sets
    w = 0.25
    axes[0].bar(x - w, df["test_pr_auc"], width=w, label="Test PR-AUC", color="#2b6cb0")
    axes[0].bar(x, df["gold_ipw_pr_auc"], width=w, label="Human Gold IPW PR-AUC", color="#319795")
    axes[0].bar(x + w, df["cf_pr_auc"], width=w, label="Counterfactual PR-AUC", color="#dd6b20")
    for i, r in df.iterrows():
        axes[0].text(i - w, r["test_pr_auc"] + 0.015, f"{r['test_pr_auc']:.3f}", ha="center", fontsize=7.5)
        axes[0].text(i, r["gold_ipw_pr_auc"] + 0.015, f"{r['gold_ipw_pr_auc']:.3f}", ha="center", fontsize=7.5)
        axes[0].text(i + w, r["cf_pr_auc"] + 0.015, f"{r['cf_pr_auc']:.3f}", ha="center", fontsize=7.5)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=15, fontsize=8.5)
    axes[0].set_ylim(0, 1.24)
    axes[0].set_ylabel("PR-AUC")
    axes[0].set_title("Threshold-Free Ranking (PR-AUC ↑)")
    axes[0].legend(frameon=False, fontsize=8, loc="upper left", ncol=1)
    axes[0].grid(axis="y", alpha=0.25)

    # Panel 2: F1 across Test & Gold
    axes[1].bar(x - w, df["test_f1_05"], width=w, label="Test F1 (@0.5)", color="#4c51bf")
    axes[1].bar(x, df["test_f1_opt"], width=w, label="Test F1 (@val-opt)", color="#6b46c1")
    axes[1].bar(x + w, df["gold_unw_f1_05"], width=w, label="Human Gold F1 (@0.5)", color="#38a169")
    for i, r in df.iterrows():
        axes[1].text(i - w, r["test_f1_05"] + 0.015, f"{r['test_f1_05']:.3f}", ha="center", fontsize=7.5)
        axes[1].text(i, r["test_f1_opt"] + 0.015, f"{r['test_f1_opt']:.3f}", ha="center", fontsize=7.5)
        axes[1].text(i + w, r["gold_unw_f1_05"] + 0.015, f"{r['gold_unw_f1_05']:.3f}", ha="center", fontsize=7.5)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=15, fontsize=8.5)
    axes[1].set_ylim(0, 1.24)
    axes[1].set_ylabel("F1 Score")
    axes[1].set_title("Test & Human Gold F1 (↑)")
    axes[1].legend(frameon=False, fontsize=8, loc="upper left", ncol=1)
    axes[1].grid(axis="y", alpha=0.25)

    # Panel 3: Counterfactual error breakdown (@val-opt)
    w2 = 0.34
    axes[2].bar(x - w2 / 2, df["cf_trigger_fpr_opt"], width=w2, label="Trigger-Word Non-Spoiler FPR (↓)", color="#e53e3e")
    axes[2].bar(x + w2 / 2, df["cf_implicit_fnr_opt"], width=w2, label="Implicit Spoiler FNR (↓)", color="#805ad5")
    for i, r in df.iterrows():
        axes[2].text(i - w2 / 2, r["cf_trigger_fpr_opt"] + 0.015, f"{r['cf_trigger_fpr_opt']:.2f}", ha="center", fontsize=8)
        axes[2].text(i + w2 / 2, r["cf_implicit_fnr_opt"] + 0.015, f"{r['cf_implicit_fnr_opt']:.2f}", ha="center", fontsize=8)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels, rotation=15, fontsize=8.5)
    axes[2].set_ylim(0, 1.24)
    axes[2].set_ylabel("Error Rate (@val-opt)")
    axes[2].set_title("Counterfactual Stress-Set Errors (↓)")
    axes[2].legend(frameon=False, fontsize=8, loc="upper right", ncol=1)
    axes[2].grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(fig_dir / "stage1_model_comparison.svg", bbox_inches="tight")
    plt.close(fig)


def plot_pr_curves(test_preds: pd.DataFrame, cf_preds: pd.DataFrame, fig_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=160)
    colors = {
        "tfidf_lr": "#718096",
        "rbt3": "#3182ce",
        "roberta_base": "#38a169",
        "roberta_large": "#d53f8c",
    }

    for df_eval, ax, title, y_col in [
        (test_preds, axes[0], "Your Name — Held-Out Test PR Curve", "is_spoiler"),
        (cf_preds, axes[1], "Your Name — Counterfactual Stress Set PR Curve", "label"),
    ]:
        y_true = df_eval[y_col].to_numpy(dtype=int)
        for m in MODEL_ORDER:
            col = f"prob_{m}"
            if col not in df_eval.columns:
                continue
            prec, rec, _ = precision_recall_curve(y_true, df_eval[col].to_numpy(dtype=float))
            ax.plot(rec, prec, lw=2.0, color=colors[m], label=MODEL_LABELS[m])
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_xlim(0, 1.02)
        ax.set_ylim(0, 1.05)
        ax.set_title(title)
        ax.grid(alpha=0.25)
        ax.legend(frameon=False, fontsize=8.5, loc="lower left")

    fig.tight_layout()
    fig.savefig(fig_dir / "stage1_pr_curves.svg", bbox_inches="tight")
    plt.close(fig)


def export_tfidf_top_ngrams(out_dir: Path, top_k: int = 25) -> pd.DataFrame:
    pipe = joblib.load(out_dir / "models" / "tfidf_lr" / "model.joblib")
    vec = pipe.named_steps["tfidf"]
    clf = pipe.named_steps["clf"]
    feats = np.array(vec.get_feature_names_out())
    coefs = clf.coef_[0]

    pos_idx = np.argsort(coefs)[-top_k:][::-1]
    neg_idx = np.argsort(coefs)[:top_k]

    rows: list[dict[str, object]] = []
    for idx in pos_idx:
        rows.append({"direction": "spoiler (+)", "ngram": feats[idx], "coef": float(coefs[idx])})
    for idx in neg_idx:
        rows.append({"direction": "non_spoiler (-)", "ngram": feats[idx], "coef": float(coefs[idx])})

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "tfidf_top_ngrams.csv", index=False, encoding="utf-8-sig")
    return df


def compute_lig_for_text(
    model_dir: Path,
    texts: list[str],
    n_steps: int = 32,
) -> list[dict[str, object]]:
    """使用 CPU 运行 LayerIntegratedGradients，避免 MPS float64 兼容限制。"""
    device = torch.device("cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device)
    model.eval()

    encoder = getattr(model, "bert", getattr(model, "roberta", None))
    emb_layer = encoder.embeddings.word_embeddings

    def forward_func(input_ids: torch.Tensor, attention_mask: torch.Tensor, token_type_ids: torch.Tensor):
        return model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        ).logits

    lig = LayerIntegratedGradients(forward_func, emb_layer)
    results: list[dict[str, object]] = []

    for text in texts:
        enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=256)
        input_ids = enc["input_ids"].to(device)
        attention_mask = enc["attention_mask"].to(device)
        token_type_ids = enc.get("token_type_ids", torch.zeros_like(input_ids)).to(device)

        with torch.no_grad():
            logits = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
            ).logits
            prob_spoiler = float(torch.softmax(logits, dim=-1)[0, 1].item())

        # 保留首尾 [CLS] 与 [SEP]，正文替换为 [PAD] 作为基线
        baseline_ids = torch.full_like(input_ids, tokenizer.pad_token_id)
        baseline_ids[0, 0] = input_ids[0, 0]
        baseline_ids[0, -1] = input_ids[0, -1]

        attr = lig.attribute(
            inputs=input_ids,
            baselines=baseline_ids,
            additional_forward_args=(attention_mask, token_type_ids),
            target=1,
            n_steps=n_steps,
            internal_batch_size=16,
        )
        token_attr = attr.sum(dim=-1).squeeze(0).detach().numpy()
        tokens = tokenizer.convert_ids_to_tokens(input_ids[0].tolist())

        # 去掉 [CLS] 和 [SEP]
        content_tokens = tokens[1:-1]
        content_scores = token_attr[1:-1]
        max_abs = float(np.max(np.abs(content_scores))) if len(content_scores) > 0 else 1.0
        norm_scores = content_scores / max(max_abs, 1e-8)

        results.append(
            {
                "prob_spoiler": prob_spoiler,
                "tokens": content_tokens,
                "scores": content_scores.tolist(),
                "norm_scores": norm_scores.tolist(),
            }
        )
    return results


def select_attribution_cases(cf_preds: pd.DataFrame) -> pd.DataFrame:
    """挑选最具代表性的反事实分歧/对比案例（触发词误报 + 隐晦剧透漏报）。"""
    trig = cf_preds[cf_preds["category"] == "trigger_word_non_spoiler"].copy()
    impl = cf_preds[cf_preds["category"] == "implicit_spoiler"].copy()

    # 若存在小模型错而大模型对的样本优先选取，否则按概率差距最大选取
    if {"prob_rbt3", "prob_roberta_large"}.issubset(cf_preds.columns):
        trig["gap"] = trig["prob_rbt3"] - trig["prob_roberta_large"]
        impl["gap"] = impl["prob_roberta_large"] - impl["prob_rbt3"]
        sel_trig = trig.sort_values("gap", ascending=False).head(3)
        sel_impl = impl.sort_values("gap", ascending=False).head(3)
    else:
        sel_trig = trig.head(3)
        sel_impl = impl.head(3)

    return pd.concat([sel_trig, sel_impl], ignore_index=True)


def plot_captum_heatmaps(
    cases_df: pd.DataFrame,
    attr_by_model: dict[str, list[dict[str, object]]],
    fig_dir: Path,
) -> None:
    transformer_keys = [m for m in ["rbt3", "roberta_base", "roberta_large"] if m in attr_by_model]
    if not transformer_keys or cases_df.empty:
        return

    n_cases = len(cases_df)
    n_models = len(transformer_keys)
    fig, axes = plt.subplots(n_cases, 1, figsize=(15, 2.7 * n_cases), dpi=160)
    if n_cases == 1:
        axes = [axes]

    for idx, (_, row) in enumerate(cases_df.iterrows()):
        ax = axes[idx]
        tokens = attr_by_model[transformer_keys[0]][idx]["tokens"]
        # 截断过长展示至前 48 个 token 保持可读性
        max_tok = min(len(tokens), 48)
        tokens_disp = tokens[:max_tok]
        mat = np.array(
            [attr_by_model[m][idx]["norm_scores"][:max_tok] for m in transformer_keys],
            dtype=float,
        )

        ax.pcolormesh(mat, cmap="coolwarm", vmin=-1.0, vmax=1.0, shading="flat", edgecolors="none")
        ax.set_xlim(0, max_tok)
        ax.set_ylim(n_models, 0)
        ax.set_xticks(np.arange(max_tok) + 0.5)
        ax.set_xticklabels(tokens_disp, fontsize=8, rotation=0)
        y_labels = [
            f"{MODEL_LABELS[m]}\n(p={attr_by_model[m][idx]['prob_spoiler']:.2f})"
            for m in transformer_keys
        ]
        ax.set_yticks(np.arange(n_models) + 0.5)
        ax.set_yticklabels(y_labels, fontsize=8.5)
        ax.set_title(
            f"[{row['cf_id']}] {row['category']} (gold={row['label']}, cue={row['cue']}) — {row['comment'][:52]}",
            fontsize=9.5,
            loc="left",
        )

    fig.tight_layout()
    fig.savefig(fig_dir / "stage1_captum_attributions.svg", bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 1 归因分析与可视化")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--n-steps", type=int, default=32)
    parser.add_argument("--plots-only", action="store_true", help="仅重绘对比图与 PR 曲线，跳过 Captum 计算")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    setup_chinese_font()

    fig_dir = args.out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    summary_df = pd.read_csv(args.out_dir / "metrics_summary.csv")
    test_preds = pd.read_csv(args.out_dir / "test_preds.csv")
    cf_preds = pd.read_csv(args.out_dir / "cf_preds.csv")

    plot_model_comparison(summary_df, fig_dir)
    plot_pr_curves(test_preds, cf_preds, fig_dir)

    if args.plots_only:
        print(f"Updated plots in {fig_dir}")
        return

    if (args.out_dir / "models" / "tfidf_lr" / "model.joblib").exists():
        ngrams_df = export_tfidf_top_ngrams(args.out_dir, top_k=25)
        print("=== TF-IDF + LR Top 15 Spoiler N-grams ===")
        print(ngrams_df[ngrams_df["direction"] == "spoiler (+)"].head(15).to_string(index=False))

    cases_df = select_attribution_cases(cf_preds)
    texts = cases_df["comment"].astype(str).tolist()
    attr_by_model: dict[str, list[dict[str, object]]] = {}
    attr_records: list[dict[str, object]] = []

    for m in ["rbt3", "roberta_base", "roberta_large"]:
        mdir = args.out_dir / "models" / m
        if not mdir.exists():
            continue
        print(f"[Captum LIG] Computing attributions for {m} on {len(texts)} counterfactual cases ...")
        res = compute_lig_for_text(mdir, texts, n_steps=args.n_steps)
        attr_by_model[m] = res
        for idx, (_, row) in enumerate(cases_df.iterrows()):
            toks = res[idx]["tokens"]
            scs = res[idx]["scores"]
            top_pos = sorted(zip(toks, scs), key=lambda x: x[1], reverse=True)[:5]
            top_neg = sorted(zip(toks, scs), key=lambda x: x[1])[:5]
            attr_records.append(
                {
                    "cf_id": row["cf_id"],
                    "category": row["category"],
                    "gold_label": row["label"],
                    "model": m,
                    "prob_spoiler": res[idx]["prob_spoiler"],
                    "top_pos_tokens": ", ".join(f"{t}({v:+.3f})" for t, v in top_pos),
                    "top_neg_tokens": ", ".join(f"{t}({v:+.3f})" for t, v in top_neg),
                }
            )

    if attr_records:
        attr_df = pd.DataFrame(attr_records)
        attr_df.to_csv(args.out_dir / "captum_case_attributions.csv", index=False, encoding="utf-8-sig")
        plot_captum_heatmaps(cases_df, attr_by_model, fig_dir)
        print(f"\nSaved Captum attributions to {args.out_dir / 'captum_case_attributions.csv'}")

    print(f"Saved figures to {fig_dir}")


if __name__ == "__main__":
    main()
