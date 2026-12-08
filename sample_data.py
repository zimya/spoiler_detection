#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DMSC 评论去重与长度分层抽样脚本。

默认读取 data/movies_meta.csv 中的电影名单，从 data/DMSC.csv 中筛选对应影片，
按评论长度进行分层抽样（默认每部 3,000 条，其中 >= 30 字占 80%、< 30 字占 20%），
不限制星级配额。
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd


DEFAULT_META_PATH = Path("data/movies_meta.csv")
DEFAULT_DMSC_PATH = Path("data/DMSC.csv")
DEFAULT_OUTPUT_PATH = Path("data/processed/dmsc_sampled.csv")

WHITESPACE_RE = re.compile(r"\s+")


def clean_comment(text: object) -> str:
    """标准化短评文本：去除首尾空白并折叠换行/连续空白为单个空格。"""
    if pd.isna(text):
        return ""
    return WHITESPACE_RE.sub(" ", str(text)).strip()


def load_target_movies(meta_path: Path) -> list[str]:
    """从 movies_meta.csv 读取目标电影中文名列表（保持原顺序并去重）。"""
    meta = pd.read_csv(meta_path, usecols=["name"])
    names = [str(n).strip() for n in meta["name"].dropna().tolist() if str(n).strip()]
    return list(dict.fromkeys(names))


def stratified_sample_by_length(
    cleaned: pd.DataFrame,
    n_total: int,
    long_ratio: float,
    long_threshold: int,
    seed: int,
) -> pd.DataFrame:
    """对已清洗去重的单部电影评论执行长度分层抽样（无视星级配额）。"""
    df = cleaned.copy()
    if "comment_len" not in df.columns:
        df["comment_len"] = df["comment"].str.len()
    df["length_stratum"] = df["comment_len"].map(
        lambda x: f">={long_threshold}" if x >= long_threshold else f"<{long_threshold}"
    )

    long_pool = df[df["comment_len"] >= long_threshold]
    short_pool = df[df["comment_len"] < long_threshold]

    target_long = round(n_total * long_ratio)
    target_short = n_total - target_long

    # 若某一层样本不足，则从另一层补足
    n_long = min(target_long, len(long_pool))
    n_short = min(target_short, len(short_pool))
    shortfall = n_total - (n_long + n_short)
    if shortfall > 0:
        extra_long = min(shortfall, len(long_pool) - n_long)
        n_long += extra_long
        shortfall -= extra_long
    if shortfall > 0:
        extra_short = min(shortfall, len(short_pool) - n_short)
        n_short += extra_short

    parts: list[pd.DataFrame] = []
    if n_long > 0:
        parts.append(long_pool.sample(n=n_long, random_state=seed))
    if n_short > 0:
        parts.append(short_pool.sample(n=n_short, random_state=seed + 1))

    sampled = pd.concat(parts, ignore_index=True) if parts else df.iloc[0:0].copy()
    # 打乱每部电影内部顺序，避免长评与短评聚块排列
    return sampled.sample(frac=1.0, random_state=seed + 2).reset_index(drop=True)


def sample_one_movie(
    df_movie: pd.DataFrame,
    n_total: int,
    long_ratio: float,
    long_threshold: int,
    seed: int,
) -> tuple[pd.DataFrame, dict[str, int | float | str]]:
    """对单部电影执行去重与长度分层抽样（无视星级配额）。"""
    movie_cn = str(df_movie["Movie_Name_CN"].iloc[0])
    raw_count = len(df_movie)

    cleaned = df_movie.copy()
    cleaned["comment"] = cleaned["Comment"].map(clean_comment)
    cleaned = cleaned[cleaned["comment"] != ""].copy()
    cleaned = cleaned.drop_duplicates(subset=["comment"], keep="first").reset_index(drop=True)
    cleaned["comment_len"] = cleaned["comment"].str.len()

    dedup_count = len(cleaned)
    sampled = stratified_sample_by_length(
        cleaned=cleaned,
        n_total=n_total,
        long_ratio=long_ratio,
        long_threshold=long_threshold,
        seed=seed,
    )

    actual_n = len(sampled)
    actual_long = int((sampled["comment_len"] >= long_threshold).sum())
    actual_short = actual_n - actual_long
    star_dist = sampled["Star"].value_counts().sort_index().to_dict()

    stats: dict[str, int | float | str] = {
        "movie": movie_cn,
        "raw_count": raw_count,
        "dedup_count": dedup_count,
        "sampled_count": actual_n,
        "long_count": actual_long,
        "long_pct": (actual_long / actual_n * 100.0) if actual_n else 0.0,
        "short_count": actual_short,
        "len_median": float(sampled["comment_len"].median()) if actual_n else 0.0,
        "len_mean": float(sampled["comment_len"].mean()) if actual_n else 0.0,
        "star_dist": str(star_dist),
    }
    return sampled, stats


def format_output(df: pd.DataFrame) -> pd.DataFrame:
    """整理并输出统一字段格式。"""
    out = pd.DataFrame(
        {
            "source": "dmsc",
            "raw_id": df["ID"],
            "movie_name_cn": df["Movie_Name_CN"],
            "movie_name_en": df["Movie_Name_EN"],
            "comment": df["comment"],
            "comment_len": df["comment_len"],
            "length_stratum": df["length_stratum"],
            "star": df["Star"],
            "like": df["Like"],
            "date": df["Date"],
            "username": df["Username"],
        }
    )
    out.insert(0, "sample_id", [f"dmsc_{i:06d}" for i in range(len(out))])
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="按 movies_meta.csv 从 DMSC.csv 进行去重与长度分层抽样"
    )
    parser.add_argument(
        "--meta",
        type=Path,
        default=DEFAULT_META_PATH,
        help="电影元数据 CSV 路径 (默认: data/movies_meta.csv)",
    )
    parser.add_argument(
        "--dmsc",
        type=Path,
        default=DEFAULT_DMSC_PATH,
        help="DMSC 原始 CSV 路径 (默认: data/DMSC.csv)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="抽样结果输出路径 (默认: data/processed/dmsc_sampled.csv)",
    )
    parser.add_argument(
        "--n-per-movie",
        type=int,
        default=3000,
        help="每部电影抽取条数 (默认: 3000)",
    )
    parser.add_argument(
        "--long-ratio",
        type=float,
        default=0.8,
        help="长评 (>= long-threshold 字) 占比 (默认: 0.8)",
    )
    parser.add_argument(
        "--long-threshold",
        type=int,
        default=30,
        help="长短评字符长度分界阈值 (默认: 30)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="随机种子 (默认: 42)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not 0.0 <= args.long_ratio <= 1.0:
        raise ValueError(f"--long-ratio 必须在 [0, 1] 之间，当前为 {args.long_ratio}")
    if args.n_per_movie <= 0:
        raise ValueError(f"--n-per-movie 必须为正整数，当前为 {args.n_per_movie}")

    target_movies = load_target_movies(args.meta)
    usecols = ["ID", "Movie_Name_EN", "Movie_Name_CN", "Username", "Date", "Star", "Comment", "Like"]
    dmsc = pd.read_csv(args.dmsc, usecols=usecols)

    dmsc_movies = set(dmsc["Movie_Name_CN"].dropna().unique())
    matched = [m for m in target_movies if m in dmsc_movies]
    unmatched = [m for m in target_movies if m not in dmsc_movies]

    print(f"movies_meta.csv 共 {len(target_movies)} 部电影，匹配到 DMSC.csv 的有 {len(matched)} 部：{matched}")
    if unmatched:
        print(f"未在 DMSC.csv 中出现的电影（如自爬 OOD 集）已跳过：{unmatched}")

    if not matched:
        raise RuntimeError("未在 DMSC.csv 中匹配到任何 movies_meta.csv 里的电影，请检查电影名称。")

    sampled_frames: list[pd.DataFrame] = []
    summary_rows: list[dict[str, int | float | str]] = []

    for idx, movie_name in enumerate(matched):
        df_movie = dmsc[dmsc["Movie_Name_CN"] == movie_name]
        sampled_df, stats = sample_one_movie(
            df_movie=df_movie,
            n_total=args.n_per_movie,
            long_ratio=args.long_ratio,
            long_threshold=args.long_threshold,
            seed=args.seed + idx * 100,
        )
        sampled_frames.append(sampled_df)
        summary_rows.append(stats)

    result = format_output(pd.concat(sampled_frames, ignore_index=True))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False, encoding="utf-8-sig")

    summary_df = pd.DataFrame(summary_rows)
    print("\n=== 抽样统计汇总 ===")
    print(summary_df.to_string(index=False))
    print(f"\n已保存共 {len(result)} 条抽样评论至: {args.output}")


if __name__ == "__main__":
    main()
