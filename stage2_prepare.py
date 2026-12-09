#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Stage 2 数据准备脚本：严格电影级分组切分（含单次固定切分 + 3-Fold Group CV）。

设计要点：
1. 严格剔除 data/gold/gold_key_private.csv 中的全部 300 条金标 ID，零测试泄漏；
2. 四部自爬未参与训练的影片全部留作 OOD Hard Test：
   - 核心悬疑 OOD（3部）：看不见的客人、调音师、非常嫌疑犯
   - 跨源漫威对照 OOD（1部）：蜘蛛侠英雄远征
3. 《搏击俱乐部》进入训练集作为心理悬疑代表，但每部训练片均按与 DMSC 完全一致的
   80% (>=30字) + 20% (<30字) 长度分层抽样（默认每部 1,500 条，5 部共 7,500 条），
   并在各长度层内按剧透比例分层抽样，避免模型学成平台/长度快捷方式；
4. Fold 1 即为单次固定切分，Fold 1/2/3 轮换让夏洛特烦恼、你的名字、疯狂动物城分别做 ID-Test。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


DEFAULT_LABELED_PATH = Path("data/labeled/all_labeled.csv")
DEFAULT_GOLD_KEY_PATH = Path("data/gold/gold_key_private.csv")
DEFAULT_GOLD_EVAL_PATH = Path("data/gold/gold_evaluated.csv")
DEFAULT_OUT_DIR = Path("data/stage2")

CORE_SUSPENSE_OOD = ["看不见的客人", "调音师", "非常嫌疑犯"]
MARVEL_OOD = ["蜘蛛侠英雄远征"]
ALL_OOD_MOVIES = CORE_SUSPENSE_OOD + MARVEL_OOD

FOLDS: dict[str, dict[str, object]] = {
    "fold1": {
        "train_movies": ["复仇者联盟2", "美国队长3", "你的名字", "疯狂动物城", "搏击俱乐部"],
        "val_movie": "复仇者联盟",
        "id_test_movie": "夏洛特烦恼",
    },
    "fold2": {
        "train_movies": ["复仇者联盟", "复仇者联盟2", "夏洛特烦恼", "疯狂动物城", "搏击俱乐部"],
        "val_movie": "美国队长3",
        "id_test_movie": "你的名字",
    },
    "fold3": {
        "train_movies": ["复仇者联盟", "美国队长3", "你的名字", "夏洛特烦恼", "搏击俱乐部"],
        "val_movie": "复仇者联盟2",
        "id_test_movie": "疯狂动物城",
    },
}


def sample_balanced_length_movie(
    df_movie: pd.DataFrame,
    n_per_movie: int,
    long_ratio: float,
    seed: int,
) -> pd.DataFrame:
    """按 80% >=30 + 20% <30 抽样，并在每层内按 is_spoiler 保持原始比例。"""
    n_long = round(n_per_movie * long_ratio)
    n_short = n_per_movie - n_long

    parts: list[pd.DataFrame] = []
    for stratum, target_n, offset in [(">=30", n_long, 0), ("<30", n_short, 100)]:
        pool = df_movie[df_movie["length_stratum"] == stratum]
        if len(pool) < target_n:
            raise ValueError(
                f"{df_movie['movie_name_cn'].iloc[0]} [{stratum}] 仅 {len(pool)} 条，不足 {target_n} 条"
            )
        pos_pool = pool[pool["is_spoiler"] == 1]
        neg_pool = pool[pool["is_spoiler"] == 0]
        n_pos = min(round(target_n * (len(pos_pool) / len(pool))), len(pos_pool))
        n_neg = target_n - n_pos
        parts.append(pos_pool.sample(n=n_pos, random_state=seed + offset))
        parts.append(neg_pool.sample(n=n_neg, random_state=seed + offset + 1))

    sampled = pd.concat(parts, ignore_index=True)
    return sampled.sample(frac=1.0, random_state=seed + 200).reset_index(drop=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="准备 Stage 2 电影级分组切分与 OOD 测试集")
    parser.add_argument("--labeled", type=Path, default=DEFAULT_LABELED_PATH)
    parser.add_argument("--gold-key", type=Path, default=DEFAULT_GOLD_KEY_PATH)
    parser.add_argument("--gold-eval", type=Path, default=DEFAULT_GOLD_EVAL_PATH)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--n-per-train-movie", type=int, default=1500)
    parser.add_argument("--long-ratio", type=float, default=0.80)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.labeled)
    key_df = pd.read_csv(args.gold_key)
    eval_df = pd.read_csv(args.gold_eval)

    gold_ids = set(key_df["sample_id"].astype(str))
    df_clean = df[~df["sample_id"].astype(str).isin(gold_ids)].copy().reset_index(drop=True)
    assert len(set(df_clean["sample_id"].astype(str)) & gold_ids) == 0

    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 共享 OOD 测试集（4部未参与任何训练/验证的自爬电影）与对应人类金标集
    ood_df = df_clean[df_clean["movie_name_cn"].isin(ALL_OOD_MOVIES)].copy().reset_index(drop=True)
    ood_df["ood_group"] = ood_df["movie_name_cn"].map(
        lambda m: "suspense_ood" if m in CORE_SUSPENSE_OOD else "marvel_ood"
    )
    ood_df.to_csv(args.out_dir / "ood_test.csv", index=False, encoding="utf-8-sig")

    ood_gold_df = eval_df[eval_df["movie_name_cn"].isin(ALL_OOD_MOVIES)].copy().reset_index(drop=True)
    ood_gold_df["ood_group"] = ood_gold_df["movie_name_cn"].map(
        lambda m: "suspense_ood" if m in CORE_SUSPENSE_OOD else "marvel_ood"
    )
    ood_gold_df.to_csv(args.out_dir / "ood_gold.csv", index=False, encoding="utf-8-sig")

    manifest: dict[str, object] = {
        "n_per_train_movie": args.n_per_train_movie,
        "long_ratio": args.long_ratio,
        "ood_movies": ALL_OOD_MOVIES,
        "ood_test_rows": len(ood_df),
        "ood_gold_rows": len(ood_gold_df),
        "folds": {},
    }

    print("=== Stage 2 共享 OOD 测试集 ===")
    print(
        f"  ood_test: {len(ood_df)} 条 (suspense={int((ood_df['ood_group']=='suspense_ood').sum())}, "
        f"marvel={int((ood_df['ood_group']=='marvel_ood').sum())})"
    )
    print(
        f"  ood_gold: {len(ood_gold_df)} 条 (suspense={int((ood_gold_df['ood_group']=='suspense_ood').sum())}, "
        f"marvel={int((ood_gold_df['ood_group']=='marvel_ood').sum())})"
    )

    for fold_idx, (fold_name, cfg) in enumerate(FOLDS.items()):
        train_movies: list[str] = cfg["train_movies"]  # type: ignore[assignment]
        val_movie: str = str(cfg["val_movie"])
        id_test_movie: str = str(cfg["id_test_movie"])

        assert set(train_movies).isdisjoint({val_movie, id_test_movie} | set(ALL_OOD_MOVIES))
        assert val_movie != id_test_movie

        train_parts = [
            sample_balanced_length_movie(
                df_clean[df_clean["movie_name_cn"] == m],
                n_per_movie=args.n_per_train_movie,
                long_ratio=args.long_ratio,
                seed=args.seed + fold_idx * 1000 + m_idx * 10,
            )
            for m_idx, m in enumerate(train_movies)
        ]
        train_df = pd.concat(train_parts, ignore_index=True).sample(
            frac=1.0, random_state=args.seed + fold_idx
        ).reset_index(drop=True)

        val_df = df_clean[df_clean["movie_name_cn"] == val_movie].copy().reset_index(drop=True)
        id_test_df = df_clean[df_clean["movie_name_cn"] == id_test_movie].copy().reset_index(drop=True)
        id_gold_df = eval_df[eval_df["movie_name_cn"] == id_test_movie].copy().reset_index(drop=True)

        fold_dir = args.out_dir / fold_name
        fold_dir.mkdir(parents=True, exist_ok=True)
        train_df.to_csv(fold_dir / "train.csv", index=False, encoding="utf-8-sig")
        val_df.to_csv(fold_dir / "val.csv", index=False, encoding="utf-8-sig")
        id_test_df.to_csv(fold_dir / "id_test.csv", index=False, encoding="utf-8-sig")
        id_gold_df.to_csv(fold_dir / "id_gold.csv", index=False, encoding="utf-8-sig")

        manifest["folds"][fold_name] = {  # type: ignore[index]
            "train_movies": train_movies,
            "val_movie": val_movie,
            "id_test_movie": id_test_movie,
            "train_rows": len(train_df),
            "train_pos": int((train_df["is_spoiler"] == 1).sum()),
            "val_rows": len(val_df),
            "val_pos": int((val_df["is_spoiler"] == 1).sum()),
            "id_test_rows": len(id_test_df),
            "id_test_pos": int((id_test_df["is_spoiler"] == 1).sum()),
            "id_gold_rows": len(id_gold_df),
        }

        print(f"\n=== {fold_name} (fixed={fold_name == 'fold1'}) ===")
        print(f"  Train ({len(train_movies)}片): {train_movies}")
        print(
            f"    -> {len(train_df)} 条 | pos={int((train_df['is_spoiler']==1).sum())} "
            f"({train_df['is_spoiler'].mean()*100:.2f}%)"
        )
        print(
            f"  Val   ({val_movie}): {len(val_df)} 条 | pos={int((val_df['is_spoiler']==1).sum())} "
            f"({val_df['is_spoiler'].mean()*100:.2f}%)"
        )
        print(
            f"  IDTest({id_test_movie}): {len(id_test_df)} 条 | pos={int((id_test_df['is_spoiler']==1).sum())} "
            f"({id_test_df['is_spoiler'].mean()*100:.2f}%) | id_gold={len(id_gold_df)}"
        )

    (args.out_dir / "split_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\nSaved Stage 2 splits to {args.out_dir}")


if __name__ == "__main__":
    main()
