#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Stage 3 剧情上下文消融实验脚本（基于 Stage 2 的严格电影级分组切分）：

对比三种输入格式（复用 Stage 2 的 (a) text_only 结果，避免重复训练）：
- (a) text_only: [CLS] review [SEP]  (来自 outputs/stage2/)
- (b) official_synopsis: [CLS] review [SEP] douban_desc [SEP]
- (c) full_plot: [CLS] review [SEP] short_plot [SEP]

关键细节：
1. 严格使用 truncation="only_second", max_length=512，保证评论本身 100% 不被截断，仅在超长时截断第二段剧情；
   并精确统计并打印每个数据集的截断比例；
2. 保持与 Stage 2 完全相同的超参数与训练配方（label_smoothing=0.05, weight_decay=0.02, epochs=4,
   每 0.5 epoch 按 Val PR-AUC 选优，batch_size=16 * grad_accum=2 = 32）；
3. 额外执行 Wrong-Plot 置换对照测试（把测试集电影的剧情替换成另一部电影的剧情），
   直接检验模型究竟是在“对齐评论与剧情事实”，还是仅仅把剧情当成电影偏置或忽略了剧情。
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from spoiler_detection.losses import SoftCrossEntropyLoss
from spoiler_detection.metrics import (
    compute_binary_metrics,
    find_low_fnr_threshold,
    find_optimal_threshold,
)


DEFAULT_STAGE2_DATA = Path("data/stage2")
DEFAULT_STAGE2_OUT = Path("outputs/stage2")
DEFAULT_META_PATH = Path("data/movies_meta.csv")
DEFAULT_OUT_DIR = Path("outputs/stage3")

MODEL_ORDER = ["rbt3", "roberta_base", "roberta_large"]
FOLD_ORDER = ["fold1", "fold2", "fold3"]
CONTEXT_ORDER = ["official_synopsis", "full_plot"]

CONTEXT_COL_MAP = {
    "official_synopsis": "douban_desc",
    "full_plot": "short_plot",
}


@dataclass(frozen=True)
class TransformerSpec:
    key: str
    model_name: str
    lr: float
    batch_size: int
    grad_accum: int
    epochs: int = 4
    max_length: int = 512
    label_smoothing: float = 0.05
    weight_decay: float = 0.02


TRANSFORMER_SPECS: dict[str, TransformerSpec] = {
    "rbt3": TransformerSpec(
        key="rbt3",
        model_name="hfl/rbt3",
        lr=3e-5,
        batch_size=16,
        grad_accum=2,
    ),
    "roberta_base": TransformerSpec(
        key="roberta_base",
        model_name="hfl/chinese-roberta-wwm-ext",
        lr=1.5e-5,
        batch_size=16,
        grad_accum=2,
    ),
    "roberta_large": TransformerSpec(
        key="roberta_large",
        model_name="hfl/chinese-roberta-wwm-ext-large",
        lr=1e-5,
        batch_size=8,
        grad_accum=4,
    ),
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class PairDataset(Dataset):
    def __init__(self, reviews: list[str], plots: list[str], labels: list[float] | None = None) -> None:
        self.reviews = reviews
        self.plots = plots
        self.labels = labels

    def __len__(self) -> int:
        return len(self.reviews)

    def __getitem__(self, idx: int) -> dict[str, object]:
        item: dict[str, object] = {"review": self.reviews[idx], "plot": self.plots[idx]}
        if self.labels is not None:
            item["label"] = float(self.labels[idx])
        return item


def make_pair_collate_fn(tokenizer, max_length: int):
    def collate(batch: list[dict[str, object]]) -> dict[str, torch.Tensor]:
        reviews = [str(x["review"]) for x in batch]
        plots = [str(x["plot"]) for x in batch]
        enc = tokenizer(
            reviews,
            plots,
            padding=True,
            truncation="only_second",
            max_length=max_length,
            return_tensors="pt",
        )
        if "label" in batch[0]:
            enc["labels"] = torch.tensor([float(x["label"]) for x in batch], dtype=torch.float32)
        return enc

    return collate


def count_truncations(tokenizer, reviews: list[str], plots: list[str], max_length: int = 512) -> tuple[int, int]:
    """统计超过 max_length 而触发 only_second 截断的样本数。"""
    n_trunc = 0
    for r, p in zip(reviews, plots):
        full_len = len(tokenizer.encode(r, p, add_special_tokens=True))
        if full_len > max_length:
            n_trunc += 1
    return n_trunc, len(reviews)


def load_plot_maps(meta_path: Path) -> dict[str, dict[str, str]]:
    meta = pd.read_csv(meta_path)
    out: dict[str, dict[str, str]] = {}
    for ctx_key, col in CONTEXT_COL_MAP.items():
        if meta[col].isna().any():
            raise ValueError(f"{meta_path} 缺少 {col}")
        out[ctx_key] = {
            str(r["name"]).strip(): str(r[col]).strip()
            for _, r in meta.iterrows()
        }
    return out


def make_wrong_plots(movies: pd.Series, plot_map: dict[str, str], all_movies: list[str]) -> list[str]:
    """将每部电影的剧情轮换替换为另一部不同电影的剧情，用于 Wrong-Plot 因果校验。"""
    unique_present = list(dict.fromkeys(movies.astype(str).tolist()))
    pool = unique_present if len(unique_present) >= 2 else [m for m in all_movies if m not in unique_present]
    wrong_map: dict[str, str] = {}
    for i, mv in enumerate(unique_present):
        if len(unique_present) >= 2:
            other = unique_present[(i + 1) % len(unique_present)]
        else:
            other = pool[0]
        wrong_map[mv] = plot_map[other]
    return [wrong_map[str(m)] for m in movies]


@torch.no_grad()
def predict_pairs(
    model: AutoModelForSequenceClassification,
    tokenizer,
    reviews: list[str],
    plots: list[str],
    device: torch.device,
    batch_size: int = 32,
    max_length: int = 512,
) -> np.ndarray:
    model.eval()
    ds = PairDataset(reviews, plots)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=make_pair_collate_fn(tokenizer, max_length),
    )
    probs: list[np.ndarray] = []
    for batch in loader:
        inputs = {k: v.to(device) for k, v in batch.items() if k != "labels"}
        logits = model(**inputs).logits
        p = torch.softmax(logits, dim=-1)[:, 1].detach().cpu().numpy()
        probs.append(p)
    return np.concatenate(probs, axis=0)


def train_pair_transformer(
    fold: str,
    context_type: str,
    spec: TransformerSpec,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    plot_map: dict[str, str],
    out_dir: Path,
    device: torch.device,
    seed: int,
) -> tuple[Path, list[dict[str, object]], dict[str, str]]:
    set_seed(seed)
    print(f"\n[{fold}][{context_type}][{spec.key}] Loading {spec.model_name} on {device} ...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(spec.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(spec.model_name, num_labels=2).to(device)
    criterion = SoftCrossEntropyLoss(label_smoothing=spec.label_smoothing)

    train_reviews = train_df["comment"].astype(str).tolist()
    train_plots = [plot_map[str(m)] for m in train_df["movie_name_cn"]]
    label_col = "soft_label" if "soft_label" in train_df.columns else "is_spoiler"
    train_labels = train_df[label_col].astype(float).tolist()

    val_reviews = val_df["comment"].astype(str).tolist()
    val_plots = [plot_map[str(m)] for m in val_df["movie_name_cn"]]
    val_labels = val_df["is_spoiler"].to_numpy(dtype=int)

    tr_trunc, tr_tot = count_truncations(tokenizer, train_reviews, train_plots, spec.max_length)
    va_trunc, va_tot = count_truncations(tokenizer, val_reviews, val_plots, spec.max_length)
    print(
        f"[{fold}][{context_type}][{spec.key}] only_second>{spec.max_length} trunc: "
        f"train={tr_trunc}/{tr_tot} ({tr_trunc/tr_tot*100:.2f}%), "
        f"val={va_trunc}/{va_tot} ({va_trunc/va_tot*100:.2f}%)",
        flush=True,
    )

    train_ds = PairDataset(train_reviews, train_plots, train_labels)
    train_loader = DataLoader(
        train_ds,
        batch_size=spec.batch_size,
        shuffle=True,
        collate_fn=make_pair_collate_fn(tokenizer, spec.max_length),
    )

    n_batches = len(train_loader)
    half_epoch_step = max(1, n_batches // 2)
    eval_batches = {half_epoch_step, n_batches}

    steps_per_epoch = math.ceil(n_batches / spec.grad_accum)
    total_steps = steps_per_epoch * spec.epochs
    warmup_steps = max(1, int(0.10 * total_steps))

    no_decay = ("bias", "LayerNorm.weight", "LayerNorm.bias")
    grouped_params = [
        {
            "params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
            "weight_decay": spec.weight_decay,
        },
        {
            "params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
            "weight_decay": 0.0,
        },
    ]
    optimizer = torch.optim.AdamW(grouped_params, lr=spec.lr)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )

    best_dir = out_dir / fold / context_type / "models" / spec.key
    best_dir.mkdir(parents=True, exist_ok=True)
    best_pr_auc = -1.0
    history: list[dict[str, object]] = []
    t_start = time.time()

    for epoch in range(1, spec.epochs + 1):
        model.train()
        optimizer.zero_grad()
        window_loss = 0.0
        window_count = 0
        t_win = time.time()

        for step, batch in enumerate(train_loader, start=1):
            labels = batch["labels"].to(device)
            inputs = {k: v.to(device) for k, v in batch.items() if k != "labels"}
            logits = model(**inputs).logits
            loss = criterion(logits, labels) / spec.grad_accum
            loss.backward()
            window_loss += float(loss.item()) * spec.grad_accum
            window_count += 1

            if step % spec.grad_accum == 0 or step == n_batches:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            if step in eval_batches:
                if device.type == "mps":
                    torch.mps.synchronize()
                avg_loss = window_loss / max(1, window_count)
                val_prob = predict_pairs(
                    model, tokenizer, val_reviews, val_plots, device=device, batch_size=32, max_length=spec.max_length
                )
                m = compute_binary_metrics(val_labels, (val_prob >= 0.5).astype(int), y_prob=val_prob)
                eval_pt = round((epoch - 1) + step / n_batches, 2)
                win_sec = time.time() - t_win
                print(
                    f"[{fold}][{context_type}][{spec.key}] Ep {eval_pt:.2f}/{spec.epochs} | "
                    f"loss={avg_loss:.4f} | val_pr_auc={m['pr_auc']:.4f} | val_f1@0.5={m['f1']:.4f} | {win_sec:.1f}s",
                    flush=True,
                )
                history.append(
                    {
                        "fold": fold,
                        "context_type": context_type,
                        "model": spec.key,
                        "eval_point": eval_pt,
                        "train_loss": round(avg_loss, 5),
                        "val_pr_auc": m["pr_auc"],
                        "val_f1_05": m["f1"],
                        "elapsed_sec": round(time.time() - t_start, 2),
                    }
                )
                if m["pr_auc"] > best_pr_auc:
                    best_pr_auc = m["pr_auc"]
                    model.save_pretrained(best_dir)
                    tokenizer.save_pretrained(best_dir)

                model.train()
                window_loss = 0.0
                window_count = 0
                t_win = time.time()

    del model, optimizer, scheduler
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()

    print(f"[{fold}][{context_type}][{spec.key}] Best Val PR-AUC={best_pr_auc:.4f} saved to {best_dir}", flush=True)
    trunc_info = {"train_trunc": f"{tr_trunc}/{tr_tot}", "val_trunc": f"{va_trunc}/{va_tot}"}
    return best_dir, history, trunc_info


def evaluate_subset(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    th_opt: float,
    th_rec90: float,
    weights: np.ndarray | None = None,
) -> dict[str, float]:
    m05 = compute_binary_metrics(y_true, (y_prob >= 0.5).astype(int), y_prob=y_prob, weights=weights)
    mopt = compute_binary_metrics(y_true, (y_prob >= th_opt).astype(int), y_prob=y_prob, weights=weights)
    mr90 = compute_binary_metrics(y_true, (y_prob >= th_rec90).astype(int), y_prob=y_prob, weights=weights)
    return {
        "pr_auc": mopt["pr_auc"],
        "roc_auc": mopt["roc_auc"],
        "f1_05": m05["f1"],
        "f1_opt": mopt["f1"],
        "f2_opt": mopt["f2"],
        "p_opt": mopt["precision"],
        "r_opt": mopt["recall"],
        "fpr_at_rec90th": mr90["fpr"],
    }


def evaluate_all_sets(
    fold: str,
    context_type: str,
    model_key: str,
    val_movie: str,
    id_test_movie: str,
    val_prob: np.ndarray,
    id_prob: np.ndarray,
    id_g_prob: np.ndarray,
    ood_prob: np.ndarray,
    ood_g_prob: np.ndarray,
    id_wrong_prob: np.ndarray,
    ood_wrong_prob: np.ndarray,
    val_df: pd.DataFrame,
    id_test_df: pd.DataFrame,
    id_gold_df: pd.DataFrame,
    ood_df: pd.DataFrame,
    ood_gold_df: pd.DataFrame,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    y_val = val_df["is_spoiler"].to_numpy(dtype=int)
    th_f1, val_f1_opt = find_optimal_threshold(y_val, val_prob, beta=1.0, min_th=0.15, max_th=0.85)
    th_rec90 = find_low_fnr_threshold(y_val, val_prob, target_recall=0.90)
    val_m = compute_binary_metrics(y_val, (val_prob >= th_f1).astype(int), y_prob=val_prob)

    id_m = evaluate_subset(id_test_df["is_spoiler"].to_numpy(int), id_prob, th_f1, th_rec90)
    id_wrong_m = evaluate_subset(id_test_df["is_spoiler"].to_numpy(int), id_wrong_prob, th_f1, th_rec90)
    id_g_ipw = evaluate_subset(
        id_gold_df["human_label"].to_numpy(int),
        id_g_prob,
        th_f1,
        th_rec90,
        weights=id_gold_df["ipw_weight"].to_numpy(float),
    )

    susp_mask = (ood_df["ood_group"] == "suspense_ood").to_numpy()
    marv_mask = (ood_df["ood_group"] == "marvel_ood").to_numpy()
    susp_g_mask = (ood_gold_df["ood_group"] == "suspense_ood").to_numpy()
    marv_g_mask = (ood_gold_df["ood_group"] == "marvel_ood").to_numpy()

    susp_m = evaluate_subset(ood_df.loc[susp_mask, "is_spoiler"].to_numpy(int), ood_prob[susp_mask], th_f1, th_rec90)
    susp_wrong_m = evaluate_subset(
        ood_df.loc[susp_mask, "is_spoiler"].to_numpy(int), ood_wrong_prob[susp_mask], th_f1, th_rec90
    )
    marv_m = evaluate_subset(ood_df.loc[marv_mask, "is_spoiler"].to_numpy(int), ood_prob[marv_mask], th_f1, th_rec90)
    marv_wrong_m = evaluate_subset(
        ood_df.loc[marv_mask, "is_spoiler"].to_numpy(int), ood_wrong_prob[marv_mask], th_f1, th_rec90
    )
    susp_g_unw = evaluate_subset(
        ood_gold_df.loc[susp_g_mask, "human_label"].to_numpy(int), ood_gold_df["human_label"].to_numpy(int) * 0 + ood_g_prob[susp_g_mask], th_f1, th_rec90
    ) if False else evaluate_subset(
        ood_gold_df.loc[susp_g_mask, "human_label"].to_numpy(int), ood_g_prob[susp_g_mask], th_f1, th_rec90
    )
    susp_g_ipw = evaluate_subset(
        ood_gold_df.loc[susp_g_mask, "human_label"].to_numpy(int),
        ood_g_prob[susp_g_mask],
        th_f1,
        th_rec90,
        weights=ood_gold_df.loc[susp_g_mask, "ipw_weight"].to_numpy(float),
    )
    marv_g_ipw = evaluate_subset(
        ood_gold_df.loc[marv_g_mask, "human_label"].to_numpy(int),
        ood_g_prob[marv_g_mask],
        th_f1,
        th_rec90,
        weights=ood_gold_df.loc[marv_g_mask, "ipw_weight"].to_numpy(float),
    )

    row: dict[str, object] = {
        "fold": fold,
        "context_type": context_type,
        "model": model_key,
        "val_movie": val_movie,
        "id_test_movie": id_test_movie,
        "th_f1": th_f1,
        "th_rec90": th_rec90,
        "val_pr_auc": val_m["pr_auc"],
        "val_f1_opt": val_f1_opt,
        "id_pr_auc": id_m["pr_auc"],
        "id_f1_opt": id_m["f1_opt"],
        "id_f2_opt": id_m["f2_opt"],
        "id_gold_ipw_pr_auc": id_g_ipw["pr_auc"],
        "id_gold_ipw_f1_opt": id_g_ipw["f1_opt"],
        "id_wrong_plot_pr_auc": id_wrong_m["pr_auc"],
        "susp_ood_pr_auc": susp_m["pr_auc"],
        "susp_ood_f1_opt": susp_m["f1_opt"],
        "susp_ood_f2_opt": susp_m["f2_opt"],
        "susp_ood_fpr_at_rec90": susp_m["fpr_at_rec90th"],
        "susp_wrong_plot_pr_auc": susp_wrong_m["pr_auc"],
        "susp_gold_unw_pr_auc": susp_g_unw["pr_auc"],
        "susp_gold_ipw_pr_auc": susp_g_ipw["pr_auc"],
        "susp_gold_ipw_f1_opt": susp_g_ipw["f1_opt"],
        "marvel_ood_pr_auc": marv_m["pr_auc"],
        "marvel_ood_f1_opt": marv_m["f1_opt"],
        "marvel_wrong_plot_pr_auc": marv_wrong_m["pr_auc"],
        "marvel_gold_ipw_pr_auc": marv_g_ipw["pr_auc"],
    }

    per_movie_rows: list[dict[str, object]] = []
    for mv in ood_df["movie_name_cn"].unique():
        m_mask = (ood_df["movie_name_cn"] == mv).to_numpy()
        mg_mask = (ood_gold_df["movie_name_cn"] == mv).to_numpy()
        mm = evaluate_subset(ood_df.loc[m_mask, "is_spoiler"].to_numpy(int), ood_prob[m_mask], th_f1, th_rec90)
        mm_w = evaluate_subset(ood_df.loc[m_mask, "is_spoiler"].to_numpy(int), ood_wrong_prob[m_mask], th_f1, th_rec90)
        mm_g = evaluate_subset(
            ood_gold_df.loc[mg_mask, "human_label"].to_numpy(int),
            ood_g_prob[mg_mask],
            th_f1,
            th_rec90,
            weights=ood_gold_df.loc[mg_mask, "ipw_weight"].to_numpy(float),
        )
        per_movie_rows.append(
            {
                "fold": fold,
                "context_type": context_type,
                "model": model_key,
                "split": str(ood_df.loc[m_mask, "ood_group"].iloc[0]),
                "movie": mv,
                "gpt_pr_auc": mm["pr_auc"],
                "gpt_wrong_plot_pr_auc": mm_w["pr_auc"],
                "gpt_f1_opt": mm["f1_opt"],
                "gold_ipw_pr_auc": mm_g["pr_auc"],
                "gold_ipw_f1_opt": mm_g["f1_opt"],
            }
        )
    return row, per_movie_rows


def load_stage2_baseline_rows(stage2_out: Path, folds: list[str], models: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    s2_sum = pd.read_csv(stage2_out / "metrics_summary.csv")
    s2_pm = pd.read_csv(stage2_out / "per_movie_metrics.csv")

    s2_sum = s2_sum[s2_sum["fold"].isin(folds) & s2_sum["model"].isin(models)].copy()
    s2_sum["context_type"] = "text_only"
    s2_sum["id_wrong_plot_pr_auc"] = float("nan")
    s2_sum["susp_wrong_plot_pr_auc"] = float("nan")
    s2_sum["marvel_wrong_plot_pr_auc"] = float("nan")

    s2_pm = s2_pm[s2_pm["fold"].isin(folds) & s2_pm["model"].isin(models) & (s2_pm["split"] != "id_test")].copy()
    s2_pm["context_type"] = "text_only"
    s2_pm["gpt_wrong_plot_pr_auc"] = float("nan")
    return s2_sum, s2_pm


def load_or_init_preds(path: Path, base_df: pd.DataFrame) -> pd.DataFrame:
    if path.exists():
        return pd.read_csv(path)
    return base_df.copy()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 3 剧情上下文消融实验")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_STAGE2_DATA)
    parser.add_argument("--stage2-out", type=Path, default=DEFAULT_STAGE2_OUT)
    parser.add_argument("--meta", type=Path, default=DEFAULT_META_PATH)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--folds", nargs="+", default=["fold1"], choices=FOLD_ORDER)
    parser.add_argument("--contexts", nargs="+", default=CONTEXT_ORDER, choices=CONTEXT_ORDER)
    parser.add_argument("--models", nargs="+", default=["rbt3", "roberta_base"], choices=MODEL_ORDER)
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = get_device()
    print(f"Using device: {device}", flush=True)

    plot_maps = load_plot_maps(args.meta)
    all_meta_movies = list(plot_maps["full_plot"].keys())

    ood_df = pd.read_csv(args.data_dir / "ood_test.csv")
    ood_gold_df = pd.read_csv(args.data_dir / "ood_gold.csv")
    manifest = json.loads((args.data_dir / "split_manifest.json").read_text(encoding="utf-8"))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    hist_path = args.out_dir / "training_history.csv"
    summary_path = args.out_dir / "metrics_summary.csv"
    pm_path = args.out_dir / "per_movie_metrics.csv"

    existing_hist = pd.read_csv(hist_path) if hist_path.exists() else pd.DataFrame()
    existing_summary = pd.read_csv(summary_path) if summary_path.exists() else pd.DataFrame()
    existing_pm = pd.read_csv(pm_path) if pm_path.exists() else pd.DataFrame()

    new_hist: list[dict[str, object]] = []
    new_summary: list[dict[str, object]] = []
    new_pm: list[dict[str, object]] = []

    for fold_idx, fold in enumerate(args.folds):
        fold_in = args.data_dir / fold
        train_df = pd.read_csv(fold_in / "train.csv")
        val_df = pd.read_csv(fold_in / "val.csv")
        id_test_df = pd.read_csv(fold_in / "id_test.csv")
        id_gold_df = pd.read_csv(fold_in / "id_gold.csv")

        f_meta = manifest["folds"][fold]
        val_movie = str(f_meta["val_movie"])
        id_test_movie = str(f_meta["id_test_movie"])

        for ctx_idx, context_type in enumerate(args.contexts):
            plot_map = plot_maps[context_type]
            ctx_out = args.out_dir / fold / context_type
            ctx_out.mkdir(parents=True, exist_ok=True)

            val_preds = load_or_init_preds(
                ctx_out / "val_preds.csv", val_df[["sample_id", "movie_name_cn", "is_spoiler"]]
            )
            id_preds = load_or_init_preds(
                ctx_out / "id_test_preds.csv",
                id_test_df[["sample_id", "movie_name_cn", "comment", "is_spoiler"]],
            )
            id_g_preds = load_or_init_preds(
                ctx_out / "id_gold_preds.csv",
                id_gold_df[["gold_id", "sample_id", "movie_name_cn", "comment", "human_label", "gpt_label", "ipw_weight"]],
            )
            ood_preds = load_or_init_preds(
                ctx_out / "ood_test_preds.csv",
                ood_df[["sample_id", "ood_group", "movie_name_cn", "source", "comment", "is_spoiler"]],
            )
            ood_g_preds = load_or_init_preds(
                ctx_out / "ood_gold_preds.csv",
                ood_gold_df[
                    ["gold_id", "sample_id", "ood_group", "movie_name_cn", "comment", "human_label", "gpt_label", "ipw_weight"]
                ],
            )

            val_reviews = val_df["comment"].astype(str).tolist()
            val_plots = [plot_map[str(m)] for m in val_df["movie_name_cn"]]
            id_reviews = id_test_df["comment"].astype(str).tolist()
            id_plots = [plot_map[str(m)] for m in id_test_df["movie_name_cn"]]
            id_wrong_plots = make_wrong_plots(id_test_df["movie_name_cn"], plot_map, all_meta_movies)
            id_g_reviews = id_gold_df["comment"].astype(str).tolist()
            id_g_plots = [plot_map[str(m)] for m in id_gold_df["movie_name_cn"]]
            ood_reviews = ood_df["comment"].astype(str).tolist()
            ood_plots = [plot_map[str(m)] for m in ood_df["movie_name_cn"]]
            ood_wrong_plots = make_wrong_plots(ood_df["movie_name_cn"], plot_map, all_meta_movies)
            ood_g_reviews = ood_gold_df["comment"].astype(str).tolist()
            ood_g_plots = [plot_map[str(m)] for m in ood_gold_df["movie_name_cn"]]

            for model_key in args.models:
                spec = TRANSFORMER_SPECS[model_key]
                best_dir = ctx_out / "models" / spec.key
                if not (args.eval_only and best_dir.exists()):
                    best_dir, hist, _ = train_pair_transformer(
                        fold=fold,
                        context_type=context_type,
                        spec=spec,
                        train_df=train_df,
                        val_df=val_df,
                        plot_map=plot_map,
                        out_dir=args.out_dir,
                        device=device,
                        seed=args.seed + fold_idx * 100 + ctx_idx * 10,
                    )
                    new_hist.extend(hist)

                tok = AutoTokenizer.from_pretrained(best_dir)
                mdl = AutoModelForSequenceClassification.from_pretrained(best_dir).to(device)
                ood_trunc, ood_tot = count_truncations(tok, ood_reviews, ood_plots, spec.max_length)
                print(
                    f"[{fold}][{context_type}][{spec.key}] OOD only_second>{spec.max_length} trunc: "
                    f"{ood_trunc}/{ood_tot} ({ood_trunc/ood_tot*100:.2f}%)",
                    flush=True,
                )

                val_prob = predict_pairs(mdl, tok, val_reviews, val_plots, device, max_length=spec.max_length)
                id_prob = predict_pairs(mdl, tok, id_reviews, id_plots, device, max_length=spec.max_length)
                id_g_prob = predict_pairs(mdl, tok, id_g_reviews, id_g_plots, device, max_length=spec.max_length)
                ood_prob = predict_pairs(mdl, tok, ood_reviews, ood_plots, device, max_length=spec.max_length)
                ood_g_prob = predict_pairs(mdl, tok, ood_g_reviews, ood_g_plots, device, max_length=spec.max_length)
                id_wrong_prob = predict_pairs(mdl, tok, id_reviews, id_wrong_plots, device, max_length=spec.max_length)
                ood_wrong_prob = predict_pairs(mdl, tok, ood_reviews, ood_wrong_plots, device, max_length=spec.max_length)

                del mdl
                gc.collect()
                if device.type == "mps":
                    torch.mps.empty_cache()

                val_preds[f"prob_{model_key}"] = val_prob
                id_preds[f"prob_{model_key}"] = id_prob
                id_preds[f"prob_{model_key}_wrong_plot"] = id_wrong_prob
                id_g_preds[f"prob_{model_key}"] = id_g_prob
                ood_preds[f"prob_{model_key}"] = ood_prob
                ood_preds[f"prob_{model_key}_wrong_plot"] = ood_wrong_prob
                ood_g_preds[f"prob_{model_key}"] = ood_g_prob

                row, pm_rows = evaluate_all_sets(
                    fold=fold,
                    context_type=context_type,
                    model_key=model_key,
                    val_movie=val_movie,
                    id_test_movie=id_test_movie,
                    val_prob=val_prob,
                    id_prob=id_prob,
                    id_g_prob=id_g_prob,
                    ood_prob=ood_prob,
                    ood_g_prob=ood_g_prob,
                    id_wrong_prob=id_wrong_prob,
                    ood_wrong_prob=ood_wrong_prob,
                    val_df=val_df,
                    id_test_df=id_test_df,
                    id_gold_df=id_gold_df,
                    ood_df=ood_df,
                    ood_gold_df=ood_gold_df,
                )
                new_summary.append(row)
                new_pm.extend(pm_rows)

            val_preds.to_csv(ctx_out / "val_preds.csv", index=False, encoding="utf-8-sig")
            id_preds.to_csv(ctx_out / "id_test_preds.csv", index=False, encoding="utf-8-sig")
            id_g_preds.to_csv(ctx_out / "id_gold_preds.csv", index=False, encoding="utf-8-sig")
            ood_preds.to_csv(ctx_out / "ood_test_preds.csv", index=False, encoding="utf-8-sig")
            ood_g_preds.to_csv(ctx_out / "ood_gold_preds.csv", index=False, encoding="utf-8-sig")

    if new_hist:
        new_hist_df = pd.DataFrame(new_hist)
        if not existing_hist.empty:
            drop_mask = (
                existing_hist["fold"].isin(args.folds)
                & existing_hist["context_type"].isin(args.contexts)
                & existing_hist["model"].isin(args.models)
            )
            merged_hist = pd.concat([existing_hist[~drop_mask], new_hist_df], ignore_index=True)
        else:
            merged_hist = new_hist_df
        merged_hist.to_csv(hist_path, index=False, encoding="utf-8-sig")

    # 合并 Stage 2 的 text_only 基线 + 本次新跑的 Stage 3 结果
    s2_sum, s2_pm = load_stage2_baseline_rows(args.stage2_out, args.folds, args.models)
    new_sum_df = pd.DataFrame(new_summary)
    if not existing_summary.empty:
        drop_mask = (
            existing_summary["fold"].isin(args.folds)
            & existing_summary["context_type"].isin(args.contexts + ["text_only"])
            & existing_summary["model"].isin(args.models)
        )
        base_sum = existing_summary[~drop_mask]
    else:
        base_sum = pd.DataFrame()

    # 只保留列交集/并集规范拼接
    keep_cols = list(new_sum_df.columns)
    s2_sum_aligned = s2_sum.reindex(columns=keep_cols)
    summary_df = pd.concat([base_sum, s2_sum_aligned, new_sum_df], ignore_index=True)

    ctx_order = {"text_only": 0, "official_synopsis": 1, "full_plot": 2}
    fold_map = {f: i for i, f in enumerate(FOLD_ORDER)}
    mod_map = {m: i for i, m in enumerate(MODEL_ORDER)}
    summary_df["_fo"] = summary_df["fold"].map(lambda x: fold_map.get(x, 99))
    summary_df["_mo"] = summary_df["model"].map(lambda x: mod_map.get(x, 99))
    summary_df["_co"] = summary_df["context_type"].map(lambda x: ctx_order.get(x, 99))
    summary_df = summary_df.sort_values(["_fo", "_mo", "_co"]).drop(columns=["_fo", "_mo", "_co"]).reset_index(drop=True)
    summary_df.to_csv(summary_path, index=False, encoding="utf-8-sig")
    (args.out_dir / "metrics_summary.json").write_text(
        json.dumps(summary_df.to_dict(orient="records"), ensure_ascii=False, indent=2), encoding="utf-8"
    )

    new_pm_df = pd.DataFrame(new_pm)
    pm_cols = list(new_pm_df.columns)
    s2_pm_aligned = s2_pm.reindex(columns=pm_cols)
    if not existing_pm.empty:
        drop_pm = (
            existing_pm["fold"].isin(args.folds)
            & existing_pm["context_type"].isin(args.contexts + ["text_only"])
            & existing_pm["model"].isin(args.models)
        )
        base_pm = existing_pm[~drop_pm]
    else:
        base_pm = pd.DataFrame()
    pm_df = pd.concat([base_pm, s2_pm_aligned, new_pm_df], ignore_index=True)
    pm_df.to_csv(pm_path, index=False, encoding="utf-8-sig")

    disp = [
        "fold",
        "model",
        "context_type",
        "val_pr_auc",
        "id_pr_auc",
        "id_wrong_plot_pr_auc",
        "susp_ood_pr_auc",
        "susp_wrong_plot_pr_auc",
        "susp_gold_ipw_pr_auc",
        "marvel_ood_pr_auc",
        "marvel_wrong_plot_pr_auc",
    ]
    print("\n=== Stage 3 三路上下文消融结果汇总 ===")
    print(summary_df[disp].to_string(index=False, float_format=lambda x: f"{x:.4f}" if pd.notna(x) else "   -  "))


if __name__ == "__main__":
    main()
