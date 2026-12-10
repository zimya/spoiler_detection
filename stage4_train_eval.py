#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Stage 4 非对称代价优化与低漏报率（FNR <= 10% / Recall >= 90%）可行性实验脚本。

对比 4 种训练损失函数（在相同电影级切分 data/stage2/ 上）：
1. ce: 标准无加权交叉熵（label_smoothing=0.0）
2. weighted_ce_sqrt: 温和类别加权交叉熵（w_pos = sqrt(N_neg / N_pos)）
3. weighted_ce_full: 全比例类别加权交叉熵（w_pos = N_neg / N_pos）
4. focal: Focal Loss（gamma=2.0, alpha_pos=0.75）

支持两条主力跨电影配置：
- `rbt3_full_plot`: Stage 3 跨电影综合表现最优的剧情感知模型（3层小模型 + 完整剧情）
- `roberta_text_only`: Stage 2 表现最强的纯文本基线（RoBERTa-base + 仅短评）

核心评估维度（回答 RQ3）：
- PR-AUC、ROC-AUC、Brier Score（概率校准质量）
- Val-opt F2-score 与 F1-score
- 两种低漏报工作点：
  (1) Val-Calibrated (th_val_r90)：在 Val 上找到 Recall >= 0.90 的最高阈值，迁移到 Test/OOD，
      观察真实 Recall/FNR 与误伤率 FPR；
  (2) Intrinsic (FPR @ Recall=0.90)：直接在目标集 PR/ROC 曲线上读取达到 90% 召回时的理论最低 FPR，
      剥离跨电影阈值漂移后衡量模型本身在高召回尾部的判别力。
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
import torch.nn.functional as F
from sklearn.metrics import brier_score_loss
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from spoiler_detection.metrics import (
    compute_binary_metrics,
    find_low_fnr_threshold,
    find_optimal_threshold,
)


DEFAULT_STAGE2_DATA = Path("data/stage2")
DEFAULT_META_PATH = Path("data/movies_meta.csv")
DEFAULT_OUT_DIR = Path("outputs/stage4")

LOSS_ORDER = ["ce", "weighted_ce_sqrt", "weighted_ce_full", "focal"]
TRACK_ORDER = ["rbt3_full_plot", "roberta_text_only"]
FOLD_ORDER = ["fold1", "fold2", "fold3"]


@dataclass(frozen=True)
class TrackSpec:
    key: str
    model_name: str
    use_plot: bool
    lr: float
    batch_size: int
    grad_accum: int
    max_length: int
    epochs: int = 4
    weight_decay: float = 0.02


TRACK_SPECS: dict[str, TrackSpec] = {
    "rbt3_full_plot": TrackSpec(
        key="rbt3_full_plot",
        model_name="hfl/rbt3",
        use_plot=True,
        lr=3e-5,
        batch_size=16,
        grad_accum=2,
        max_length=512,
    ),
    "roberta_text_only": TrackSpec(
        key="roberta_text_only",
        model_name="hfl/chinese-roberta-wwm-ext",
        use_plot=False,
        lr=1.5e-5,
        batch_size=32,
        grad_accum=1,
        max_length=384,
    ),
}


class FocalLoss(nn.Module):
    """二分类 Focal Loss：FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)."""

    def __init__(self, alpha_pos: float = 0.75, gamma: float = 2.0) -> None:
        super().__init__()
        self.alpha_pos = alpha_pos
        self.alpha_neg = 1.0 - alpha_pos
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        log_probs = F.log_softmax(logits, dim=-1)
        probs = torch.exp(log_probs)
        targets_one_hot = F.one_hot(targets, num_classes=2).float()

        p_t = (probs * targets_one_hot).sum(dim=-1)
        log_p_t = (log_probs * targets_one_hot).sum(dim=-1)
        alpha_t = torch.where(targets == 1, self.alpha_pos, self.alpha_neg)

        loss = -alpha_t * torch.pow(1.0 - p_t, self.gamma) * log_p_t
        return loss.mean()


def build_criterion(loss_name: str, train_labels: np.ndarray, device: torch.device) -> tuple[nn.Module, float]:
    n_pos = int((train_labels == 1).sum())
    n_neg = int((train_labels == 0).sum())
    ratio = n_neg / max(1, n_pos)

    if loss_name == "ce":
        return nn.CrossEntropyLoss(), 1.0
    if loss_name == "weighted_ce_sqrt":
        w_pos = math.sqrt(ratio)
        w = torch.tensor([1.0, w_pos], dtype=torch.float32, device=device)
        return nn.CrossEntropyLoss(weight=w), w_pos
    if loss_name == "weighted_ce_full":
        w_pos = ratio
        w = torch.tensor([1.0, w_pos], dtype=torch.float32, device=device)
        return nn.CrossEntropyLoss(weight=w), w_pos
    if loss_name == "focal":
        return FocalLoss(alpha_pos=0.75, gamma=2.0), 0.75
    raise ValueError(f"Unknown loss_name: {loss_name}")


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


class FlexDataset(Dataset):
    def __init__(self, reviews: list[str], plots: list[str] | None, labels: list[int] | None = None) -> None:
        self.reviews = reviews
        self.plots = plots
        self.labels = labels

    def __len__(self) -> int:
        return len(self.reviews)

    def __getitem__(self, idx: int) -> dict[str, object]:
        item: dict[str, object] = {"review": self.reviews[idx]}
        if self.plots is not None:
            item["plot"] = self.plots[idx]
        if self.labels is not None:
            item["label"] = int(self.labels[idx])
        return item


def make_collate_fn(tokenizer, max_length: int, use_plot: bool):
    def collate(batch: list[dict[str, object]]) -> dict[str, torch.Tensor]:
        reviews = [str(x["review"]) for x in batch]
        if use_plot:
            plots = [str(x["plot"]) for x in batch]
            enc = tokenizer(
                reviews,
                plots,
                padding=True,
                truncation="only_second",
                max_length=max_length,
                return_tensors="pt",
            )
        else:
            enc = tokenizer(
                reviews,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
        if "label" in batch[0]:
            enc["labels"] = torch.tensor([int(x["label"]) for x in batch], dtype=torch.long)
        return enc

    return collate


@torch.no_grad()
def predict_probs(
    model: AutoModelForSequenceClassification,
    tokenizer,
    reviews: list[str],
    plots: list[str] | None,
    use_plot: bool,
    device: torch.device,
    batch_size: int = 64,
    max_length: int = 512,
) -> np.ndarray:
    model.eval()
    ds = FlexDataset(reviews, plots)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=make_collate_fn(tokenizer, max_length, use_plot),
    )
    probs: list[np.ndarray] = []
    for batch in loader:
        inputs = {k: v.to(device) for k, v in batch.items() if k != "labels"}
        logits = model(**inputs).logits
        p = torch.softmax(logits, dim=-1)[:, 1].detach().cpu().numpy()
        probs.append(p)
    return np.concatenate(probs, axis=0)


def train_one_run(
    fold: str,
    track: TrackSpec,
    loss_name: str,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    plot_map: dict[str, str],
    out_dir: Path,
    device: torch.device,
    seed: int,
) -> tuple[Path, list[dict[str, object]], float]:
    set_seed(seed)
    train_reviews = train_df["comment"].astype(str).tolist()
    train_plots = [plot_map[str(m)] for m in train_df["movie_name_cn"]] if track.use_plot else None
    train_labels = train_df["is_spoiler"].to_numpy(dtype=int)

    val_reviews = val_df["comment"].astype(str).tolist()
    val_plots = [plot_map[str(m)] for m in val_df["movie_name_cn"]] if track.use_plot else None
    val_labels = val_df["is_spoiler"].to_numpy(dtype=int)

    criterion, weight_param = build_criterion(loss_name, train_labels, device)
    print(
        f"\n[{fold}][{track.key}][{loss_name}] Loading {track.model_name} (param={weight_param:.3f}) on {device} ...",
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(track.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(track.model_name, num_labels=2).to(device)

    train_ds = FlexDataset(train_reviews, train_plots, train_labels.tolist())
    train_loader = DataLoader(
        train_ds,
        batch_size=track.batch_size,
        shuffle=True,
        collate_fn=make_collate_fn(tokenizer, track.max_length, track.use_plot),
    )

    n_batches = len(train_loader)
    half_step = max(1, n_batches // 2)
    eval_batches = {half_step, n_batches}

    steps_per_epoch = math.ceil(n_batches / track.grad_accum)
    total_steps = steps_per_epoch * track.epochs
    warmup_steps = max(1, int(0.10 * total_steps))

    no_decay = ("bias", "LayerNorm.weight", "LayerNorm.bias")
    grouped_params = [
        {
            "params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
            "weight_decay": track.weight_decay,
        },
        {
            "params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
            "weight_decay": 0.0,
        },
    ]
    optimizer = torch.optim.AdamW(grouped_params, lr=track.lr)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )

    best_dir = out_dir / fold / track.key / loss_name / "model"
    best_dir.mkdir(parents=True, exist_ok=True)
    best_pr_auc = -1.0
    history: list[dict[str, object]] = []
    t_start = time.time()

    for epoch in range(1, track.epochs + 1):
        model.train()
        optimizer.zero_grad()
        win_loss = 0.0
        win_cnt = 0
        t_win = time.time()

        for step, batch in enumerate(train_loader, start=1):
            labels = batch["labels"].to(device)
            inputs = {k: v.to(device) for k, v in batch.items() if k != "labels"}
            logits = model(**inputs).logits
            loss = criterion(logits, labels) / track.grad_accum
            loss.backward()
            win_loss += float(loss.item()) * track.grad_accum
            win_cnt += 1

            if step % track.grad_accum == 0 or step == n_batches:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            if step in eval_batches:
                if device.type == "mps":
                    torch.mps.synchronize()
                avg_loss = win_loss / max(1, win_cnt)
                val_prob = predict_probs(
                    model,
                    tokenizer,
                    val_reviews,
                    val_plots,
                    track.use_plot,
                    device=device,
                    batch_size=64,
                    max_length=track.max_length,
                )
                m = compute_binary_metrics(val_labels, (val_prob >= 0.5).astype(int), y_prob=val_prob)
                eval_pt = round((epoch - 1) + step / n_batches, 2)
                print(
                    f"[{fold}][{track.key}][{loss_name}] Ep {eval_pt:.2f}/{track.epochs} | "
                    f"loss={avg_loss:.4f} | val_pr_auc={m['pr_auc']:.4f} | val_f2@0.5={m['f2']:.4f} | "
                    f"{time.time() - t_win:.1f}s",
                    flush=True,
                )
                history.append(
                    {
                        "fold": fold,
                        "track": track.key,
                        "loss_name": loss_name,
                        "eval_point": eval_pt,
                        "train_loss": round(avg_loss, 5),
                        "val_pr_auc": m["pr_auc"],
                        "val_f2_05": m["f2"],
                        "elapsed_sec": round(time.time() - t_start, 2),
                    }
                )
                if m["pr_auc"] > best_pr_auc:
                    best_pr_auc = m["pr_auc"]
                    model.save_pretrained(best_dir)
                    tokenizer.save_pretrained(best_dir)

                model.train()
                win_loss = 0.0
                win_cnt = 0
                t_win = time.time()

    del model, optimizer, scheduler
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()

    print(f"[{fold}][{track.key}][{loss_name}] Best Val PR-AUC={best_pr_auc:.4f}", flush=True)
    return best_dir, history, weight_param


def evaluate_asymmetric_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    th_f2: float,
    th_val_r90: float,
    weights: np.ndarray | None = None,
) -> dict[str, float]:
    m_f2 = compute_binary_metrics(y_true, (y_prob >= th_f2).astype(int), y_prob=y_prob, weights=weights)
    m_vr90 = compute_binary_metrics(y_true, (y_prob >= th_val_r90).astype(int), y_prob=y_prob, weights=weights)

    # 目标域内生阈值：直接达成 Recall >= 0.90 时的最小 FPR（仅非加权或样本排序读取）
    if weights is None:
        th_int_r90 = find_low_fnr_threshold(y_true, y_prob, target_recall=0.90)
    else:
        # 加权情况下按概率降序累加权重找 Recall >= 0.90 阈值
        order = np.argsort(-y_prob)
        pos_w_tot = float(weights[y_true == 1].sum())
        cum_pos_w = np.cumsum(np.where(y_true[order] == 1, weights[order], 0.0))
        hit_idx = int(np.searchsorted(cum_pos_w, 0.90 * pos_w_tot, side="left"))
        hit_idx = min(hit_idx, len(order) - 1)
        th_int_r90 = float(y_prob[order[hit_idx]])

    m_ir90 = compute_binary_metrics(y_true, (y_prob >= th_int_r90).astype(int), y_prob=y_prob, weights=weights)
    brier = float(brier_score_loss(y_true, y_prob, sample_weight=weights)) if len(np.unique(y_true)) == 2 else float("nan")

    return {
        "pr_auc": m_f2["pr_auc"],
        "roc_auc": m_f2["roc_auc"],
        "brier": brier,
        "f1_at_f2th": m_f2["f1"],
        "f2_at_f2th": m_f2["f2"],
        "p_at_f2th": m_f2["precision"],
        "r_at_f2th": m_f2["recall"],
        "fpr_at_f2th": m_f2["fpr"],
        "val_r90_recall": m_vr90["recall"],
        "val_r90_fnr": m_vr90["fnr"],
        "val_r90_fpr": m_vr90["fpr"],
        "val_r90_p": m_vr90["precision"],
        "val_r90_f2": m_vr90["f2"],
        "int_r90_th": th_int_r90,
        "int_r90_recall": m_ir90["recall"],
        "int_r90_fpr": m_ir90["fpr"],
        "int_r90_p": m_ir90["precision"],
        "int_r90_f2": m_ir90["f2"],
    }


def load_or_init_preds(path: Path, base_df: pd.DataFrame) -> pd.DataFrame:
    if path.exists():
        return pd.read_csv(path)
    return base_df.copy()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 4 非对称代价优化与低 FNR 实验")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_STAGE2_DATA)
    parser.add_argument("--meta", type=Path, default=DEFAULT_META_PATH)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--folds", nargs="+", default=["fold1"], choices=FOLD_ORDER)
    parser.add_argument("--tracks", nargs="+", default=TRACK_ORDER, choices=TRACK_ORDER)
    parser.add_argument("--losses", nargs="+", default=LOSS_ORDER, choices=LOSS_ORDER)
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = get_device()
    print(f"Using device: {device}", flush=True)

    meta = pd.read_csv(args.meta)
    plot_map = {str(r["name"]).strip(): str(r["short_plot"]).strip() for _, r in meta.iterrows()}

    ood_df = pd.read_csv(args.data_dir / "ood_test.csv")
    ood_gold_df = pd.read_csv(args.data_dir / "ood_gold.csv")
    manifest = json.loads((args.data_dir / "split_manifest.json").read_text(encoding="utf-8"))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    hist_path = args.out_dir / "training_history.csv"
    summary_path = args.out_dir / "metrics_summary.csv"

    existing_hist = pd.read_csv(hist_path) if hist_path.exists() else pd.DataFrame()
    existing_summary = pd.read_csv(summary_path) if summary_path.exists() else pd.DataFrame()

    new_hist: list[dict[str, object]] = []
    new_summary: list[dict[str, object]] = []

    for fold_idx, fold in enumerate(args.folds):
        fold_in = args.data_dir / fold
        train_df = pd.read_csv(fold_in / "train.csv")
        val_df = pd.read_csv(fold_in / "val.csv")
        id_test_df = pd.read_csv(fold_in / "id_test.csv")
        id_gold_df = pd.read_csv(fold_in / "id_gold.csv")

        f_meta = manifest["folds"][fold]
        val_movie = str(f_meta["val_movie"])
        id_test_movie = str(f_meta["id_test_movie"])

        for track_idx, track_key in enumerate(args.tracks):
            track = TRACK_SPECS[track_key]
            track_out = args.out_dir / fold / track.key
            track_out.mkdir(parents=True, exist_ok=True)

            val_preds = load_or_init_preds(
                track_out / "val_preds.csv", val_df[["sample_id", "movie_name_cn", "is_spoiler"]]
            )
            id_preds = load_or_init_preds(
                track_out / "id_test_preds.csv",
                id_test_df[["sample_id", "movie_name_cn", "comment", "is_spoiler"]],
            )
            id_g_preds = load_or_init_preds(
                track_out / "id_gold_preds.csv",
                id_gold_df[["gold_id", "sample_id", "movie_name_cn", "comment", "human_label", "gpt_label", "ipw_weight"]],
            )
            ood_preds = load_or_init_preds(
                track_out / "ood_test_preds.csv",
                ood_df[["sample_id", "ood_group", "movie_name_cn", "source", "comment", "is_spoiler"]],
            )
            ood_g_preds = load_or_init_preds(
                track_out / "ood_gold_preds.csv",
                ood_gold_df[
                    ["gold_id", "sample_id", "ood_group", "movie_name_cn", "comment", "human_label", "gpt_label", "ipw_weight"]
                ],
            )

            val_reviews = val_df["comment"].astype(str).tolist()
            val_plots = [plot_map[str(m)] for m in val_df["movie_name_cn"]] if track.use_plot else None
            id_reviews = id_test_df["comment"].astype(str).tolist()
            id_plots = [plot_map[str(m)] for m in id_test_df["movie_name_cn"]] if track.use_plot else None
            id_g_reviews = id_gold_df["comment"].astype(str).tolist()
            id_g_plots = [plot_map[str(m)] for m in id_gold_df["movie_name_cn"]] if track.use_plot else None
            ood_reviews = ood_df["comment"].astype(str).tolist()
            ood_plots = [plot_map[str(m)] for m in ood_df["movie_name_cn"]] if track.use_plot else None
            ood_g_reviews = ood_gold_df["comment"].astype(str).tolist()
            ood_g_plots = [plot_map[str(m)] for m in ood_gold_df["movie_name_cn"]] if track.use_plot else None

            for loss_idx, loss_name in enumerate(args.losses):
                best_dir = args.out_dir / fold / track.key / loss_name / "model"
                if not (args.eval_only and best_dir.exists()):
                    best_dir, hist, _ = train_one_run(
                        fold=fold,
                        track=track,
                        loss_name=loss_name,
                        train_df=train_df,
                        val_df=val_df,
                        plot_map=plot_map,
                        out_dir=args.out_dir,
                        device=device,
                        seed=args.seed + fold_idx * 100 + track_idx * 10 + loss_idx,
                    )
                    new_hist.extend(hist)

                tok = AutoTokenizer.from_pretrained(best_dir)
                mdl = AutoModelForSequenceClassification.from_pretrained(best_dir).to(device)
                val_prob = predict_probs(mdl, tok, val_reviews, val_plots, track.use_plot, device, max_length=track.max_length)
                id_prob = predict_probs(mdl, tok, id_reviews, id_plots, track.use_plot, device, max_length=track.max_length)
                id_g_prob = predict_probs(mdl, tok, id_g_reviews, id_g_plots, track.use_plot, device, max_length=track.max_length)
                ood_prob = predict_probs(mdl, tok, ood_reviews, ood_plots, track.use_plot, device, max_length=track.max_length)
                ood_g_prob = predict_probs(mdl, tok, ood_g_reviews, ood_g_plots, track.use_plot, device, max_length=track.max_length)

                del mdl
                gc.collect()
                if device.type == "mps":
                    torch.mps.empty_cache()

                val_preds[f"prob_{loss_name}"] = val_prob
                id_preds[f"prob_{loss_name}"] = id_prob
                id_g_preds[f"prob_{loss_name}"] = id_g_prob
                ood_preds[f"prob_{loss_name}"] = ood_prob
                ood_g_preds[f"prob_{loss_name}"] = ood_g_prob

                y_val = val_df["is_spoiler"].to_numpy(dtype=int)
                th_f2, val_f2_opt = find_optimal_threshold(y_val, val_prob, beta=2.0, min_th=0.05, max_th=0.85)
                th_val_r90 = find_low_fnr_threshold(y_val, val_prob, target_recall=0.90)
                val_m = evaluate_asymmetric_metrics(y_val, val_prob, th_f2, th_val_r90)

                id_m = evaluate_asymmetric_metrics(id_test_df["is_spoiler"].to_numpy(int), id_prob, th_f2, th_val_r90)
                susp_mask = (ood_df["ood_group"] == "suspense_ood").to_numpy()
                susp_g_mask = (ood_gold_df["ood_group"] == "suspense_ood").to_numpy()
                marv_mask = (ood_df["ood_group"] == "marvel_ood").to_numpy()

                susp_m = evaluate_asymmetric_metrics(
                    ood_df.loc[susp_mask, "is_spoiler"].to_numpy(int), ood_prob[susp_mask], th_f2, th_val_r90
                )
                susp_g_ipw = evaluate_asymmetric_metrics(
                    ood_gold_df.loc[susp_g_mask, "human_label"].to_numpy(int),
                    ood_g_prob[susp_g_mask],
                    th_f2,
                    th_val_r90,
                    weights=ood_gold_df.loc[susp_g_mask, "ipw_weight"].to_numpy(float),
                )
                marv_m = evaluate_asymmetric_metrics(
                    ood_df.loc[marv_mask, "is_spoiler"].to_numpy(int), ood_prob[marv_mask], th_f2, th_val_r90
                )

                new_summary.append(
                    {
                        "fold": fold,
                        "track": track.key,
                        "loss_name": loss_name,
                        "val_movie": val_movie,
                        "id_test_movie": id_test_movie,
                        "th_f2": th_f2,
                        "th_val_r90": th_val_r90,
                        "val_pr_auc": val_m["pr_auc"],
                        "val_f2_opt": val_f2_opt,
                        "val_brier": val_m["brier"],
                        "id_pr_auc": id_m["pr_auc"],
                        "id_f2_at_f2th": id_m["f2_at_f2th"],
                        "id_val_r90_recall": id_m["val_r90_recall"],
                        "id_val_r90_fpr": id_m["val_r90_fpr"],
                        "id_int_r90_fpr": id_m["int_r90_fpr"],
                        "susp_pr_auc": susp_m["pr_auc"],
                        "susp_brier": susp_m["brier"],
                        "susp_f2_at_f2th": susp_m["f2_at_f2th"],
                        "susp_val_r90_recall": susp_m["val_r90_recall"],
                        "susp_val_r90_fnr": susp_m["val_r90_fnr"],
                        "susp_val_r90_fpr": susp_m["val_r90_fpr"],
                        "susp_val_r90_f2": susp_m["val_r90_f2"],
                        "susp_int_r90_th": susp_m["int_r90_th"],
                        "susp_int_r90_fpr": susp_m["int_r90_fpr"],
                        "susp_int_r90_p": susp_m["int_r90_p"],
                        "susp_int_r90_f2": susp_m["int_r90_f2"],
                        "susp_gold_ipw_pr_auc": susp_g_ipw["pr_auc"],
                        "susp_gold_ipw_f2_at_f2th": susp_g_ipw["f2_at_f2th"],
                        "susp_gold_ipw_val_r90_recall": susp_g_ipw["val_r90_recall"],
                        "susp_gold_ipw_val_r90_fpr": susp_g_ipw["val_r90_fpr"],
                        "susp_gold_ipw_int_r90_fpr": susp_g_ipw["int_r90_fpr"],
                        "marvel_pr_auc": marv_m["pr_auc"],
                        "marvel_int_r90_fpr": marv_m["int_r90_fpr"],
                    }
                )

            val_preds.to_csv(track_out / "val_preds.csv", index=False, encoding="utf-8-sig")
            id_preds.to_csv(track_out / "id_test_preds.csv", index=False, encoding="utf-8-sig")
            id_g_preds.to_csv(track_out / "id_gold_preds.csv", index=False, encoding="utf-8-sig")
            ood_preds.to_csv(track_out / "ood_test_preds.csv", index=False, encoding="utf-8-sig")
            ood_g_preds.to_csv(track_out / "ood_gold_preds.csv", index=False, encoding="utf-8-sig")

    if new_hist:
        new_hist_df = pd.DataFrame(new_hist)
        if not existing_hist.empty:
            drop_h = (
                existing_hist["fold"].isin(args.folds)
                & existing_hist["track"].isin(args.tracks)
                & existing_hist["loss_name"].isin(args.losses)
            )
            merged_hist = pd.concat([existing_hist[~drop_h], new_hist_df], ignore_index=True)
        else:
            merged_hist = new_hist_df
        merged_hist.to_csv(hist_path, index=False, encoding="utf-8-sig")

    new_sum_df = pd.DataFrame(new_summary)
    if not existing_summary.empty:
        drop_s = (
            existing_summary["fold"].isin(args.folds)
            & existing_summary["track"].isin(args.tracks)
            & existing_summary["loss_name"].isin(args.losses)
        )
        summary_df = pd.concat([existing_summary[~drop_s], new_sum_df], ignore_index=True)
    else:
        summary_df = new_sum_df

    fold_map = {f: i for i, f in enumerate(FOLD_ORDER)}
    track_map = {t: i for i, t in enumerate(TRACK_ORDER)}
    loss_map = {l: i for i, l in enumerate(LOSS_ORDER)}
    summary_df["_fo"] = summary_df["fold"].map(lambda x: fold_map.get(x, 99))
    summary_df["_to"] = summary_df["track"].map(lambda x: track_map.get(x, 99))
    summary_df["_lo"] = summary_df["loss_name"].map(lambda x: loss_map.get(x, 99))
    summary_df = summary_df.sort_values(["_fo", "_to", "_lo"]).drop(columns=["_fo", "_to", "_lo"]).reset_index(drop=True)
    summary_df.to_csv(summary_path, index=False, encoding="utf-8-sig")
    (args.out_dir / "metrics_summary.json").write_text(
        json.dumps(summary_df.to_dict(orient="records"), ensure_ascii=False, indent=2), encoding="utf-8"
    )

    disp = [
        "fold",
        "track",
        "loss_name",
        "th_val_r90",
        "susp_pr_auc",
        "susp_f2_at_f2th",
        "susp_val_r90_recall",
        "susp_val_r90_fpr",
        "susp_int_r90_fpr",
        "susp_gold_ipw_pr_auc",
        "susp_gold_ipw_int_r90_fpr",
    ]
    print("\n=== Stage 4 非对称代价与低漏报对比总表 ===")
    print(summary_df[disp].to_string(index=False, float_format=lambda x: f"{x:.4f}" if pd.notna(x) else "  -  "))


if __name__ == "__main__":
    main()
