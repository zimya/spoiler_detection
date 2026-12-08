#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
自爬 OOD 影评聚合与清洗脚本。

读取 data/scrape/ 下的 *_douban.csv 和 *_mtime.csv，并与 data/movies_meta.csv 对齐片名，
完成文本清洗、跨平台去重、评分尺度统一（统一为 1-5 星制），输出字段与
data/processed/dmsc_sampled.csv 完全对齐的单个 CSV，方便直接送入 GPT 弱标注流水线。
"""

from __future__ import annotations

import argparse
from pathlib import Path
from urllib.parse import unquote

import pandas as pd

from sample_data import clean_comment, load_target_movies, stratified_sample_by_length


DEFAULT_META_PATH = Path("data/movies_meta.csv")
DEFAULT_SCRAPE_DIR = Path("data/scrape")
DEFAULT_OUTPUT_PATH = Path("data/processed/scrape_merged.csv")


def load_meta_en_map(meta_path: Path) -> dict[str, str]:
    """从 movies_meta.csv 的 wikipedia_link 提取英文片名映射。"""
    meta = pd.read_csv(meta_path, usecols=["name", "wikipedia_link"])
    mapping: dict[str, str] = {}
    for _, row in meta.iterrows():
        name = str(row["name"]).strip()
        link = str(row["wikipedia_link"]).strip() if pd.notna(row["wikipedia_link"]) else ""
        slug = unquote(link.rstrip("/").split("/")[-1]).replace("_", " ") if link else ""
        mapping[name] = slug
    return mapping


def normalize_douban(path: Path, movie_cn: str, movie_en: str) -> pd.DataFrame:
    """将单个豆瓣自爬 CSV 标准化为统一字段。"""
    df = pd.read_csv(path)
    return pd.DataFrame(
        {
            "source": "douban",
            "raw_id": df["id"].astype(str),
            "movie_name_cn": movie_cn,
            "movie_name_en": movie_en,
            "comment": df["comment"].map(clean_comment),
            "star": pd.to_numeric(df["rating"], errors="coerce"),
            "raw_rating": pd.to_numeric(df["rating"], errors="coerce"),
            "like": pd.to_numeric(df["vote_count"], errors="coerce").fillna(0).astype(int),
            "date": df["create_time"].astype(str),
            "username": df["user_name"].fillna("").astype(str),
            "order_by": df["order_by"].fillna("").astype(str),
        }
    )


def normalize_mtime(path: Path, movie_cn: str, movie_en: str) -> pd.DataFrame:
    """将单个时光网自爬 CSV 标准化为统一字段（10 分制折算为 5 星制，-1 记为缺失）。"""
    df = pd.read_csv(path)
    raw_rating = pd.to_numeric(df["rating"], errors="coerce")
    star = raw_rating.where(raw_rating >= 0) / 2.0
    return pd.DataFrame(
        {
            "source": "mtime",
            "raw_id": df["commentId"].astype(str),
            "movie_name_cn": movie_cn,
            "movie_name_en": movie_en,
            "comment": df["content"].map(clean_comment),
            "star": star,
            "raw_rating": raw_rating,
            "like": pd.to_numeric(df["praiseCount"], errors="coerce").fillna(0).astype(int),
            "date": df["commentTimeStr"].astype(str),
            "username": df["nickname"].fillna("").astype(str),
            "order_by": "",
        }
    )


def aggregate_movie_scrape(
    movie_cn: str,
    movie_en: str,
    scrape_dir: Path,
    sources: list[str],
    long_threshold: int,
    n_per_movie: int | None,
    long_ratio: float,
    seed: int,
) -> tuple[pd.DataFrame, dict[str, int | float | str]]:
    """合并单部影片所选自爬来源、清洗去重并按需抽样。"""
    parts: list[pd.DataFrame] = []
    # 先加载 douban 再加载 mtime，跨平台文本去重时优先保留 douban 来源
    for src in sources:
        file_path = scrape_dir / f"{movie_cn}_{src}.csv"
        if not file_path.exists():
            continue
        if src == "douban":
            parts.append(normalize_douban(file_path, movie_cn, movie_en))
        elif src == "mtime":
            parts.append(normalize_mtime(file_path, movie_cn, movie_en))

    if not parts:
        return pd.DataFrame(), {"movie": movie_cn, "raw_count": 0, "dedup_count": 0, "final_count": 0}

    merged = pd.concat(parts, ignore_index=True)
    raw_count = len(merged)
    merged = merged[merged["comment"] != ""].copy()
    merged = merged.drop_duplicates(subset=["comment"], keep="first").reset_index(drop=True)
    merged["comment_len"] = merged["comment"].str.len()
    dedup_count = len(merged)

    if n_per_movie is not None:
        final_df = stratified_sample_by_length(
            cleaned=merged,
            n_total=n_per_movie,
            long_ratio=long_ratio,
            long_threshold=long_threshold,
            seed=seed,
        )
    else:
        final_df = merged.copy()
        final_df["length_stratum"] = final_df["comment_len"].map(
            lambda x: f">={long_threshold}" if x >= long_threshold else f"<{long_threshold}"
        )

    long_count = int((final_df["comment_len"] >= long_threshold).sum())
    final_count = len(final_df)
    src_counts = final_df["source"].value_counts().to_dict()

    stats: dict[str, int | float | str] = {
        "movie": movie_cn,
        "raw_count": raw_count,
        "dedup_count": dedup_count,
        "final_count": final_count,
        "long_count": long_count,
        "long_pct": (long_count / final_count * 100.0) if final_count else 0.0,
        "len_median": float(final_df["comment_len"].median()) if final_count else 0.0,
        "sources": str(src_counts),
    }
    return final_df, stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="聚合 data/scrape 下的自爬影评为单个统一 CSV（兼容 GPT 标注格式）"
    )
    parser.add_argument(
        "--meta",
        type=Path,
        default=DEFAULT_META_PATH,
        help="电影元数据 CSV 路径 (默认: data/movies_meta.csv)",
    )
    parser.add_argument(
        "--scrape-dir",
        type=Path,
        default=DEFAULT_SCRAPE_DIR,
        help="自爬文件所在目录 (默认: data/scrape)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="合并输出 CSV 路径 (默认: data/processed/scrape_merged.csv)",
    )
    parser.add_argument(
        "--sources",
        nargs="+",
        choices=["douban", "mtime"],
        default=["douban", "mtime"],
        help="要合并的数据来源，按顺序优先保留去重首条 (默认: douban mtime)",
    )
    parser.add_argument(
        "--n-per-movie",
        type=int,
        default=None,
        help="可选：每部电影抽样条数；不传则保留全部去重后评论",
    )
    parser.add_argument(
        "--long-ratio",
        type=float,
        default=0.8,
        help="当指定 --n-per-movie 时，长评占比 (默认: 0.8)",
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

    target_movies = load_target_movies(args.meta)
    en_map = load_meta_en_map(args.meta)

    frames: list[pd.DataFrame] = []
    summary_rows: list[dict[str, int | float | str]] = []

    for idx, movie_cn in enumerate(target_movies):
        has_any = any((args.scrape_dir / f"{movie_cn}_{src}.csv").exists() for src in args.sources)
        if not has_any:
            continue
        df_movie, stats = aggregate_movie_scrape(
            movie_cn=movie_cn,
            movie_en=en_map.get(movie_cn, ""),
            scrape_dir=args.scrape_dir,
            sources=args.sources,
            long_threshold=args.long_threshold,
            n_per_movie=args.n_per_movie,
            long_ratio=args.long_ratio,
            seed=args.seed + idx * 100,
        )
        if not df_movie.empty:
            frames.append(df_movie)
            summary_rows.append(stats)

    if not frames:
        raise RuntimeError(f"在 {args.scrape_dir} 下未匹配到任何 movies_meta.csv 中的自爬文件。")

    result = pd.concat(frames, ignore_index=True)
    cols = [
        "source",
        "raw_id",
        "movie_name_cn",
        "movie_name_en",
        "comment",
        "comment_len",
        "length_stratum",
        "star",
        "raw_rating",
        "like",
        "date",
        "username",
        "order_by",
    ]
    result = result[cols]
    result.insert(0, "sample_id", [f"scrape_{i:06d}" for i in range(len(result))])

    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False, encoding="utf-8-sig")

    print("\n=== 自爬数据聚合统计 ===")
    print(pd.DataFrame(summary_rows).to_string(index=False))
    print(f"\n已保存共 {len(result)} 条聚合评论至: {args.output}")


if __name__ == "__main__":
    main()
