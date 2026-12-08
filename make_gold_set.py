#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
生成人工盲标金标集（Gold Set）的抽样脚本。

策略：
- 从 data/labeled/all_labeled.csv 中按电影均衡抽取（默认共 300 条，覆盖全部 11 部电影）；
- 为避免自然 ~10% 剧透率导致正例太少，采用可控正例富集抽样（默认 110 条 GPT=1 + 190 条 GPT=0）；
- 记录每部电影、每个 GPT 标签层的总体容量与抽样比例，生成 IPW 逆概率权重（ipw_weight），
  供 eval_gold_set.py 还原真实分布下的无偏指标；
- 导出的 gold_to_label.csv 按电影分组方便阅读 short_plot，每部电影内部完全随机打乱，
  且彻底隐藏 sample_id、GPT 标签和 reason，保证严格盲标。
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


DEFAULT_LABELED_PATH = Path("data/labeled/all_labeled.csv")
DEFAULT_META_PATH = Path("data/movies_meta.csv")
DEFAULT_BLIND_PATH = Path("data/gold/gold_to_label.csv")
DEFAULT_KEY_PATH = Path("data/gold/gold_key_private.csv")


def allocate_quotas(
    df: pd.DataFrame,
    movies: list[str],
    n_total: int,
    n_pos: int,
) -> dict[str, tuple[int, int]]:
    """为每部电影分配 (n_pos_movie, n_neg_movie) 抽样配额。"""
    n_movies = len(movies)
    if n_total > len(df):
        raise ValueError(f"目标总数 {n_total} 超过总样本量 {len(df)}")
    if n_pos > n_total:
        raise ValueError(f"目标正例数 {n_pos} 不能大于总样本数 {n_total}")

    pos_avail = {m: int(((df["movie_name_cn"] == m) & (df["is_spoiler"] == 1)).sum()) for m in movies}
    neg_avail = {m: int(((df["movie_name_cn"] == m) & (df["is_spoiler"] == 0)).sum()) for m in movies}

    if sum(pos_avail.values()) < n_pos:
        raise ValueError(f"全库 GPT=1 仅 {sum(pos_avail.values())} 条，不足 {n_pos} 条")
    if sum(neg_avail.values()) < (n_total - n_pos):
        raise ValueError(f"全库 GPT=0 不足 {n_total - n_pos} 条")

    # 1) 均匀分配每部电影的总配额（余数分给前几部）
    base_tot, rem_tot = divmod(n_total, n_movies)
    tot_quota = {m: base_tot + (1 if i < rem_tot else 0) for i, m in enumerate(movies)}

    # 2) 均匀分配每部电影的 GPT=1 配额（受限于各片实际正例上限及该片总配额）
    pos_quota = {m: 0 for m in movies}
    remaining_pos = n_pos
    while remaining_pos > 0:
        progressed = False
        for m in movies:
            if remaining_pos == 0:
                break
            cap = min(pos_avail[m], tot_quota[m])
            if pos_quota[m] < cap:
                pos_quota[m] += 1
                remaining_pos -= 1
                progressed = True
        if not progressed:
            raise RuntimeError("无法在各片上限约束下分配正例配额，请减小 --n-pos。")

    neg_quota = {m: tot_quota[m] - pos_quota[m] for m in movies}
    for m in movies:
        if neg_quota[m] > neg_avail[m]:
            raise RuntimeError(f"电影 {m} 负例不足：需要 {neg_quota[m]}，实际只有 {neg_avail[m]}")

    return {m: (pos_quota[m], neg_quota[m]) for m in movies}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="生成严格盲标的人工金标集与私有 IPW 映射表")
    parser.add_argument(
        "--labeled",
        type=Path,
        default=DEFAULT_LABELED_PATH,
        help="GPT 全量标注输出 CSV (默认: data/labeled/all_labeled.csv)",
    )
    parser.add_argument(
        "--meta",
        type=Path,
        default=DEFAULT_META_PATH,
        help="电影元数据 CSV (默认: data/movies_meta.csv)",
    )
    parser.add_argument(
        "--output-blind",
        type=Path,
        default=DEFAULT_BLIND_PATH,
        help="供人工填写的盲标 CSV (默认: data/gold/gold_to_label.csv)",
    )
    parser.add_argument(
        "--output-key",
        type=Path,
        default=DEFAULT_KEY_PATH,
        help="私有对照表与 IPW 权重 (默认: data/gold/gold_key_private.csv)",
    )
    parser.add_argument(
        "--n-total",
        type=int,
        default=300,
        help="盲标总条数 (默认: 300)",
    )
    parser.add_argument(
        "--n-pos",
        type=int,
        default=110,
        help="从 GPT=1 池中抽取的条数，其余从 GPT=0 池中抽取 (默认: 110)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="随机种子 (默认: 42)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="允许覆盖已存在的盲标输出文件",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.overwrite:
        for path in (args.output_blind, args.output_key):
            if path.exists():
                raise FileExistsError(
                    f"文件已存在（为防误覆盖已标数据，拒绝覆写）: {path}\n"
                    f"如确认重抽，请显式传入 --overwrite"
                )

    df = pd.read_csv(args.labeled)
    meta = pd.read_csv(args.meta, usecols=["name", "short_plot"])
    plot_map = {str(r["name"]).strip(): str(r["short_plot"]).strip() for _, r in meta.iterrows()}

    # 按 movies_meta.csv 顺序排列电影（先 5 部 OOD 或按 meta 顺序均可，这里保留 meta 顺序）
    meta_order = [str(n).strip() for n in meta["name"].tolist()]
    present = set(df["movie_name_cn"].unique())
    movies = [m for m in meta_order if m in present] + sorted(present - set(meta_order))

    quotas = allocate_quotas(df, movies, n_total=args.n_total, n_pos=args.n_pos)

    sampled_parts: list[pd.DataFrame] = []
    summary_rows: list[dict[str, int | float | str]] = []

    for idx, movie in enumerate(movies):
        n_p, n_n = quotas[movie]
        df_m = df[df["movie_name_cn"] == movie]
        pos_pool = df_m[df_m["is_spoiler"] == 1].copy()
        neg_pool = df_m[df_m["is_spoiler"] == 0].copy()

        pos_sample = pos_pool.sample(n=n_p, random_state=args.seed + idx * 10)
        pos_sample["pool_size"] = len(pos_pool)
        pos_sample["sampled_size"] = n_p
        pos_sample["ipw_weight"] = len(pos_pool) / n_p

        neg_sample = neg_pool.sample(n=n_n, random_state=args.seed + idx * 10 + 1)
        neg_sample["pool_size"] = len(neg_pool)
        neg_sample["sampled_size"] = n_n
        neg_sample["ipw_weight"] = len(neg_pool) / n_n

        # 每部电影内部彻底随机打乱正负样本顺序，确保人工盲标无法猜测顺序规律
        movie_sample = pd.concat([pos_sample, neg_sample], ignore_index=True)
        movie_sample = movie_sample.sample(frac=1.0, random_state=args.seed + idx * 10 + 2).reset_index(drop=True)
        sampled_parts.append(movie_sample)

        summary_rows.append(
            {
                "movie": movie,
                "input_file": str(df_m["input_file"].iloc[0]),
                "total": len(movie_sample),
                "gpt_pos": n_p,
                "gpt_neg": n_n,
                "w_pos": round(len(pos_pool) / n_p, 2),
                "w_neg": round(len(neg_pool) / n_n, 2),
                "ge30": int((movie_sample["length_stratum"] == ">=30").sum()),
            }
        )

    gold_df = pd.concat(sampled_parts, ignore_index=True)
    gold_df.insert(0, "gold_id", [f"G{i + 1:03d}" for i in range(len(gold_df))])
    gold_df["short_plot"] = gold_df["movie_name_cn"].map(plot_map)

    blind_df = pd.DataFrame(
        {
            "gold_id": gold_df["gold_id"],
            "movie_name_cn": gold_df["movie_name_cn"],
            "comment": gold_df["comment"],
            "human_label": "",
            "note": "",
            "short_plot": gold_df["short_plot"],
        }
    )

    key_df = pd.DataFrame(
        {
            "gold_id": gold_df["gold_id"],
            "sample_id": gold_df["sample_id"],
            "input_file": gold_df["input_file"],
            "source": gold_df["source"],
            "movie_name_cn": gold_df["movie_name_cn"],
            "comment_len": gold_df["comment_len"],
            "length_stratum": gold_df["length_stratum"],
            "gpt_label": gold_df["is_spoiler"],
            "gpt_reason": gold_df["reason"],
            "pool_size": gold_df["pool_size"],
            "sampled_size": gold_df["sampled_size"],
            "ipw_weight": gold_df["ipw_weight"],
        }
    )

    args.output_blind.parent.mkdir(parents=True, exist_ok=True)
    args.output_key.parent.mkdir(parents=True, exist_ok=True)
    blind_df.to_csv(args.output_blind, index=False, encoding="utf-8-sig")
    key_df.to_csv(args.output_key, index=False, encoding="utf-8-sig")

    print("=== 盲标集抽样分配汇总 ===")
    print(pd.DataFrame(summary_rows).to_string(index=False))
    print(f"\n请打开并填写 `human_label` (0 或 1): {args.output_blind}")
    print(f"私有对照表与权重已保存（盲标期间请勿打开）: {args.output_key}")


if __name__ == "__main__":
    main()
