#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
合并三次 GPT-5.4-mini 标注结果（1× medium + 2× high），生成平滑后的全量弱标注表，
并在 219 条人类盲标金标集上输出完整的 IPW 对比审计表。

默认输出：
- data/labeled/all_labeled.csv：以 3 次多数决 (>=2/3) 作为二值 `is_spoiler`，
  同时写入连续软标签 `soft_label = (y_med + y_high1 + y_high2) / 3.0` 与各轮明细；
- data/gold/gold_smoothed_audit.csv：各标注方案在人类金标集上的对比汇总；
- data/gold/disagreements_maj3.csv：3 次多数决与人类金标的分歧清单。
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from eval_gold_set import compute_binary_metrics


DEFAULT_MED_PATH = Path("data/labeled/all_labeled_medium.csv")
DEFAULT_HIGH1_PATH = Path("data/labeled/all_labeled_2.csv")
DEFAULT_HIGH2_PATH = Path("data/labeled/all_labeled_3.csv")
DEFAULT_GOLD_EVAL_PATH = Path("data/gold/gold_evaluated.csv")
DEFAULT_OUT_CSV = Path("data/labeled/all_labeled.csv")
DEFAULT_AUDIT_CSV = Path("data/gold/gold_smoothed_audit.csv")
DEFAULT_DISAGREE_CSV = Path("data/gold/disagreements_maj3.csv")


def pick_consensus_reason(row: pd.Series) -> str:
    """优先选取与最终多数决标签一致的 high 挡位 reason。"""
    target = int(row["is_spoiler"])
    if int(row["is_spoiler_high1"]) == target:
        return str(row["reason_high1"])
    if int(row["is_spoiler_high2"]) == target:
        return str(row["reason_high2"])
    return str(row["reason_med"])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="合并 3 次 GPT 标注生成平滑数据集并审计金标")
    parser.add_argument("--med", type=Path, default=DEFAULT_MED_PATH)
    parser.add_argument("--high1", type=Path, default=DEFAULT_HIGH1_PATH)
    parser.add_argument("--high2", type=Path, default=DEFAULT_HIGH2_PATH)
    parser.add_argument("--gold-eval", type=Path, default=DEFAULT_GOLD_EVAL_PATH)
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_OUT_CSV)
    parser.add_argument("--audit-csv", type=Path, default=DEFAULT_AUDIT_CSV)
    parser.add_argument("--disagree-csv", type=Path, default=DEFAULT_DISAGREE_CSV)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df_med = pd.read_csv(args.med)
    df_h1 = pd.read_csv(args.high1)
    df_h2 = pd.read_csv(args.high2)

    if len(df_med) != len(df_h1) or len(df_med) != len(df_h2):
        raise ValueError(f"三份文件行数不一致: {len(df_med)}, {len(df_h1)}, {len(df_h2)}")

    base_cols = [c for c in df_med.columns if c not in {"is_spoiler", "reason", "model", "reasoning_effort"}]
    merged = df_med[base_cols + ["is_spoiler", "reason"]].rename(
        columns={"is_spoiler": "is_spoiler_med", "reason": "reason_med"}
    )
    merged = merged.merge(
        df_h1[["sample_id", "is_spoiler", "reason"]].rename(
            columns={"is_spoiler": "is_spoiler_high1", "reason": "reason_high1"}
        ),
        on="sample_id",
        how="inner",
        validate="one_to_one",
    ).merge(
        df_h2[["sample_id", "is_spoiler", "reason"]].rename(
            columns={"is_spoiler": "is_spoiler_high2", "reason": "reason_high2"}
        ),
        on="sample_id",
        how="inner",
        validate="one_to_one",
    )

    if len(merged) != len(df_med):
        raise ValueError("按 sample_id 合并后行数发生变化，请检查输入。")

    merged["vote_sum"] = (
        merged["is_spoiler_med"].astype(int)
        + merged["is_spoiler_high1"].astype(int)
        + merged["is_spoiler_high2"].astype(int)
    )
    merged["soft_label"] = merged["vote_sum"] / 3.0
    merged["is_spoiler_maj3"] = (merged["vote_sum"] >= 2).astype(int)
    merged["is_spoiler_any3"] = (merged["vote_sum"] >= 1).astype(int)
    merged["is_spoiler"] = merged["is_spoiler_maj3"]
    merged["reason"] = merged.apply(pick_consensus_reason, axis=1)
    merged["model"] = "gpt-5.4-mini"
    merged["reasoning_effort"] = "smoothed_3run(med+2xhigh)"

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(args.output_csv, index=False, encoding="utf-8-sig")

    print(f"已写入平滑全量标注 ({len(merged)} 条) -> {args.output_csv}")
    print("投票分布 (vote_sum):", merged["vote_sum"].value_counts().sort_index().to_dict())
    print(
        f"Medium pos={int(merged['is_spoiler_med'].sum())} ({merged['is_spoiler_med'].mean()*100:.2f}%) | "
        f"Maj3 pos={int(merged['is_spoiler_maj3'].sum())} ({merged['is_spoiler_maj3'].mean()*100:.2f}%) | "
        f"Soft mean={merged['soft_label'].mean()*100:.2f}%"
    )

    # 金标审计
    gold = pd.read_csv(args.gold_eval)
    g = gold.merge(
        merged[
            [
                "sample_id",
                "is_spoiler_med",
                "is_spoiler_high1",
                "is_spoiler_high2",
                "is_spoiler_maj3",
                "is_spoiler_any3",
                "soft_label",
                "reason",
            ]
        ],
        on="sample_id",
        how="left",
        validate="one_to_one",
    )
    y_true = g["human_label"].to_numpy(int)
    w_ipw = g["ipw_weight"].to_numpy(float)

    audit_rows: list[dict[str, object]] = []
    subsets = [
        ("all", np.ones(len(g), dtype=bool)),
        ("dmsc_sampled.csv", (g["input_file"] == "dmsc_sampled.csv").to_numpy()),
        ("scrape_merged.csv", (g["input_file"] == "scrape_merged.csv").to_numpy()),
    ]
    schemes = [
        ("medium", "is_spoiler_med"),
        ("high1", "is_spoiler_high1"),
        ("high2", "is_spoiler_high2"),
        ("maj3", "is_spoiler_maj3"),
        ("any3", "is_spoiler_any3"),
    ]
    for sub_name, mask in subsets:
        for scheme_name, col in schemes:
            yp = g.loc[mask, col].to_numpy(int)
            yt = y_true[mask]
            ws = w_ipw[mask]
            for weight_mode, w_arg in [("unweighted", None), ("ipw", ws)]:
                m = compute_binary_metrics(yt, yp, weights=w_arg)
                audit_rows.append(
                    {
                        "subset": sub_name,
                        "scheme": scheme_name,
                        "weighting": weight_mode,
                        **m,
                    }
                )

    audit_df = pd.DataFrame(audit_rows)
    args.audit_csv.parent.mkdir(parents=True, exist_ok=True)
    audit_df.to_csv(args.audit_csv, index=False, encoding="utf-8-sig")

    g["error_type_maj3"] = np.where(
        g["human_label"] == g["is_spoiler_maj3"],
        "match",
        np.where(g["is_spoiler_maj3"] == 1, "FP (Maj3=1, Human=0)", "FN (Maj3=0, Human=1)"),
    )
    dis_maj3 = g[g["error_type_maj3"] != "match"].copy()
    dis_maj3.to_csv(args.disagree_csv, index=False, encoding="utf-8-sig")

    print("\n=== 人类金标集对比汇总 (all, IPW) ===")
    disp = audit_df[(audit_df["subset"] == "all") & (audit_df["weighting"] == "ipw")][
        ["scheme", "kappa", "precision", "recall", "f1", "f2", "fnr", "pred_pos_pct"]
    ]
    print(disp.to_string(index=False, float_format=lambda x: f"{x:.4f}" if x < 2 else f"{x:.2f}"))
    print(f"\nMaj3 分歧数: {len(dis_maj3)} 条 -> {args.disagree_csv}")


if __name__ == "__main__":
    main()
