#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
人工盲标结果评测脚本。

将填写好 human_label (0/1) 的 data/gold/gold_to_label.csv 与私有映射表
data/gold/gold_key_private.csv 对齐，计算：
1. 原始盲标集指标（Unweighted）：混淆矩阵、Accuracy、Cohen's kappa、Precision、Recall、F1、F2、FPR、FNR；
2. 按 DMSC 主语料 vs 自爬 OOD 测试集分别拆分的指标；
3. IPW 逆概率加权还原真实分布后的无偏指标；
4. 自动导出人机分歧样本清单 disagreements.csv，便于误差分析。
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_BLIND_PATH = Path("data/gold/gold_to_label.csv")
DEFAULT_KEY_PATH = Path("data/gold/gold_key_private.csv")
DEFAULT_MERGED_PATH = Path("data/gold/gold_evaluated.csv")
DEFAULT_DISAGREE_PATH = Path("data/gold/disagreements.csv")


def compute_binary_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    weights: np.ndarray | None = None,
) -> dict[str, float]:
    """计算二分类指标（支持未加权与 IPW 加权）。"""
    w = np.ones(len(y_true), dtype=float) if weights is None else weights.astype(float)

    tp = float(w[(y_true == 1) & (y_pred == 1)].sum())
    fp = float(w[(y_true == 0) & (y_pred == 1)].sum())
    fn = float(w[(y_true == 1) & (y_pred == 0)].sum())
    tn = float(w[(y_true == 0) & (y_pred == 0)].sum())
    total = tp + fp + fn + tn

    acc = (tp + tn) / total if total > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    f2 = (5 * precision * recall / (4 * precision + recall)) if (4 * precision + recall) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0

    # Cohen's kappa
    p_obs = acc
    p_yes = ((tp + fp) / total) * ((tp + fn) / total) if total > 0 else 0.0
    p_no = ((tn + fn) / total) * ((tn + fp) / total) if total > 0 else 0.0
    p_exp = p_yes + p_no
    kappa = (p_obs - p_exp) / (1.0 - p_exp) if (1.0 - p_exp) > 1e-12 else 0.0

    true_pos_rate = (tp + fn) / total if total > 0 else 0.0
    pred_pos_rate = (tp + fp) / total if total > 0 else 0.0

    return {
        "n_eff": total,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "true_pos_pct": true_pos_rate * 100.0,
        "pred_pos_pct": pred_pos_rate * 100.0,
        "accuracy": acc,
        "kappa": kappa,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "f2": f2,
        "fpr": fpr,
        "fnr": fnr,
    }


def format_metrics_block(title: str, m: dict[str, float], is_weighted: bool = False) -> str:
    cnt_fmt = ".1f" if is_weighted else ".0f"
    lines = [
        f"=== {title} ===",
        (
            f"样本量={m['n_eff']:{cnt_fmt}} | 人工剧透占比={m['true_pos_pct']:.2f}% | "
            f"GPT剧透占比={m['pred_pos_pct']:.2f}%"
        ),
        (
            f"混淆矩阵 (以人工为真值): TP={m['tp']:{cnt_fmt}}, FP={m['fp']:{cnt_fmt}}, "
            f"FN={m['fn']:{cnt_fmt}}, TN={m['tn']:{cnt_fmt}}"
        ),
        (
            f"Cohen's kappa={m['kappa']:.4f} | Accuracy={m['accuracy']:.4f} | "
            f"F1={m['f1']:.4f} | F2={m['f2']:.4f}"
        ),
        (
            f"Precision={m['precision']:.4f} | Recall={m['recall']:.4f} | "
            f"FPR={m['fpr']:.4f} | FNR={m['fnr']:.4f}"
        ),
    ]
    return "\n".join(lines)


def validate_human_labels(df: pd.DataFrame, strict: bool = False) -> pd.DataFrame:
    parsed = pd.to_numeric(df["human_label"], errors="coerce")
    missing_mask = parsed.isna()
    if missing_mask.any():
        n_missing = int(missing_mask.sum())
        if strict:
            missing_ids = df.loc[missing_mask, "gold_id"].head(10).tolist()
            raise ValueError(
                f"仍有 {n_missing} 条样本未填写 human_label（示例: {missing_ids}）。"
            )
        skipped_movies = df.loc[missing_mask, "movie_name_cn"].value_counts().to_dict()
        print(f"[提示] 自动跳过 {n_missing} 条未填写样本（涉及影片: {skipped_movies}），仅评估已标注部分。")
        df = df[~missing_mask].copy()
        parsed = parsed[~missing_mask]

    invalid_mask = ~parsed.isin([0, 1])
    if invalid_mask.any():
        bad = df.loc[invalid_mask, ["gold_id", "human_label"]].head(5).to_dict("records")
        raise ValueError(f"human_label 只能为 0 或 1，发现非法值: {bad}")

    df = df.copy()
    df["human_label"] = parsed.astype(int)
    return df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="计算人工盲标与 GPT 弱标注的一致性及无偏加权指标")
    parser.add_argument(
        "--blind",
        type=Path,
        default=DEFAULT_BLIND_PATH,
        help="填好 human_label 的盲标 CSV (默认: data/gold/gold_to_label.csv)",
    )
    parser.add_argument(
        "--key",
        type=Path,
        default=DEFAULT_KEY_PATH,
        help="私有对照表与 IPW 权重 CSV (默认: data/gold/gold_key_private.csv)",
    )
    parser.add_argument(
        "--output-merged",
        type=Path,
        default=DEFAULT_MERGED_PATH,
        help="合并评估明细输出路径 (默认: data/gold/gold_evaluated.csv)",
    )
    parser.add_argument(
        "--output-errors",
        type=Path,
        default=DEFAULT_DISAGREE_PATH,
        help="人机分歧样本清单输出路径 (默认: data/gold/disagreements.csv)",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="严格模式：若存在未填写的 human_label 则报错退出",
    )
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="兼容旧参数（现已默认跳过未填写样本）",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    blind_df = pd.read_csv(args.blind)
    key_df = pd.read_csv(args.key)

    merged = key_df.merge(
        blind_df[["gold_id", "comment", "human_label", "note"]],
        on="gold_id",
        how="inner",
        validate="one_to_one",
    )
    if len(merged) != len(key_df):
        raise ValueError(
            f"gold_id 未完全对齐：key 有 {len(key_df)} 条，对齐后 {len(merged)} 条。"
        )

    evaluated = validate_human_labels(merged, strict=args.strict and not args.allow_partial)
    if evaluated.empty:
        raise RuntimeError("没有任何已填写的样本可供评估。")

    y_true = evaluated["human_label"].to_numpy()
    y_pred = evaluated["gpt_label"].to_numpy()
    weights = evaluated["ipw_weight"].to_numpy()

    print(format_metrics_block("1. 盲标集整体实测 (Unweighted)", compute_binary_metrics(y_true, y_pred)))
    print()
    print(
        format_metrics_block(
            "2. 逆概率加权还原真实分布 (IPW-Weighted)",
            compute_binary_metrics(y_true, y_pred, weights=weights),
            is_weighted=True,
        )
    )

    for file_name, sub in evaluated.groupby("input_file"):
        print()
        yt = sub["human_label"].to_numpy()
        yp = sub["gpt_label"].to_numpy()
        ws = sub["ipw_weight"].to_numpy()
        print(format_metrics_block(f"子集 [{file_name}] (Unweighted)", compute_binary_metrics(yt, yp)))
        print(
            format_metrics_block(
                f"子集 [{file_name}] (IPW-Weighted)",
                compute_binary_metrics(yt, yp, weights=ws),
                is_weighted=True,
            )
        )

    evaluated["error_type"] = np.where(
        evaluated["human_label"] == evaluated["gpt_label"],
        "match",
        np.where(evaluated["gpt_label"] == 1, "FP (GPT=1, Human=0)", "FN (GPT=0, Human=1)"),
    )
    disagreements = evaluated[evaluated["error_type"] != "match"].copy()

    args.output_merged.parent.mkdir(parents=True, exist_ok=True)
    evaluated.to_csv(args.output_merged, index=False, encoding="utf-8-sig")
    disagreements.to_csv(args.output_errors, index=False, encoding="utf-8-sig")

    print(f"\n已保存完整评估明细: {args.output_merged}")
    print(f"共 {len(disagreements)} 条人机分歧样本，已导出至: {args.output_errors}")
    if not disagreements.empty:
        print("\n=== 分歧示例预览 (最多各显示 3 条) ===")
        for err_type in ["FP (GPT=1, Human=0)", "FN (GPT=0, Human=1)"]:
            sub = disagreements[disagreements["error_type"] == err_type]
            print(f"\n--- {err_type} (共 {len(sub)} 条) ---")
            for _, r in sub.head(3).iterrows():
                print(
                    f"  [{r['gold_id']}] {r['movie_name_cn']} | {r['comment']}\n"
                    f"    GPT reason: {r['gpt_reason']}"
                )


if __name__ == "__main__":
    main()
