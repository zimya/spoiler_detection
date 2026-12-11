#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Stage 2 跨电影泛化训练与评估脚本（固定切分 Fold 1 + 3-Fold Group CV）。

核心设计：
- 仅使用短评文本（为 Stage 3 剧情消融建立严格无上下文基线）；
- TF-IDF + LR 搜索更强正则 C in {0.1, 0.25, 0.5, 1.0, 2.0} 防止记住单部电影专属实体；
- Transformer 使用 label_smoothing=0.05、weight_decay=0.02、epochs=4，
  且每 0.5 个 epoch 在 Val 上按 PR-AUC 选优保存，避免过自信导致的跨片阈值塌陷；
- 动态 batch padding + max_length=384，兼顾 M5 Pro MPS 训练速度与长评论零截断；
- 同时评估 ID-Test（GPT & 人类金标）、核心悬疑 OOD（3部 GPT & 83条人类金标）
  与跨源漫威对照 OOD（蜘蛛侠英雄远征）。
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

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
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


DEFAULT_DATA_DIR = Path("data/stage2")
DEFAULT_OUT_DIR = Path("outputs/stage2")
MODEL_ORDER = ["tfidf_lr", "rbt3", "roberta_base", "roberta_large"]
FOLD_ORDER = ["fold1", "fold2", "fold3"]


@dataclass(frozen=True)
class TransformerSpec:
    key: str
    model_name: str
    lr: float
    batch_size: int
    grad_accum: int
    epochs: int = 4
    max_length: int = 384
    label_smoothing: float = 0.05
    weight_decay: float = 0.02


TRANSFORMER_SPECS: dict[str, TransformerSpec] = {
    "rbt3": TransformerSpec(
        key="rbt3",
        model_name="hfl/rbt3",
        lr=3e-5,
        batch_size=32,
        grad_accum=1,
    ),
    "roberta_base": TransformerSpec(
        key="roberta_base",
        model_name="hfl/chinese-roberta-wwm-ext",
        lr=1.5e-5,
        batch_size=32,
        grad_accum=1,
    ),
    "roberta_large": TransformerSpec(
        key="roberta_large",
        model_name="hfl/chinese-roberta-wwm-ext-large",
        lr=1e-5,
        batch_size=16,
        grad_accum=2,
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


class TextDataset(Dataset):
    def __init__(self, texts: list[str], labels: list[float] | None = None) -> None:
        self.texts = texts
        self.labels = labels

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> dict[str, object]:
        item: dict[str, object] = {"text": self.texts[idx]}
        if self.labels is not None:
            item["label"] = float(self.labels[idx])
        return item


def make_collate_fn(tokenizer, max_length: int):
    def collate(batch: list[dict[str, object]]) -> dict[str, torch.Tensor]:
        texts = [str(x["text"]) for x in batch]
        enc = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        if "label" in batch[0]:
            enc["labels"] = torch.tensor([float(x["label"]) for x in batch], dtype=torch.float32)
        return enc

    return collate


@torch.no_grad()
def predict_transformer(
    model: AutoModelForSequenceClassification,
    tokenizer,
    texts: list[str],
    device: torch.device,
    batch_size: int = 64,
    max_length: int = 384,
) -> np.ndarray:
    model.eval()
    ds = TextDataset(texts)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=make_collate_fn(tokenizer, max_length),
    )
    probs: list[np.ndarray] = []
    for batch in loader:
        inputs = {k: v.to(device) for k, v in batch.items() if k != "labels"}
        logits = model(**inputs).logits
        p = torch.softmax(logits, dim=-1)[:, 1].detach().cpu().numpy()
        probs.append(p)
    return np.concatenate(probs, axis=0)


def train_tfidf_lr(
    fold: str,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    fold_out: Path,
) -> tuple[Pipeline, list[dict[str, object]]]:
    x_train = train_df["comment"].astype(str).tolist()
    y_train = train_df["is_spoiler"].to_numpy(dtype=int)
    x_val = val_df["comment"].astype(str).tolist()
    y_val = val_df["is_spoiler"].to_numpy(dtype=int)

    best_pipe: Pipeline | None = None
    best_pr_auc = -1.0
    best_c = 0.5
    history: list[dict[str, object]] = []

    t0 = time.time()
    for c_val in [0.1, 0.25, 0.5, 1.0, 2.0]:
        pipe = Pipeline(
            [
                (
                    "tfidf",
                    TfidfVectorizer(
                        analyzer="char",
                        ngram_range=(1, 3),
                        min_df=3,
                        max_features=80000,
                        sublinear_tf=True,
                    ),
                ),
                ("clf", LogisticRegression(C=c_val, max_iter=2000, solver="lbfgs")),
            ]
        )
        pipe.fit(x_train, y_train)
        val_prob = pipe.predict_proba(x_val)[:, 1]
        m = compute_binary_metrics(y_val, (val_prob >= 0.5).astype(int), y_prob=val_prob)
        history.append(
            {
                "fold": fold,
                "model": "tfidf_lr",
                "eval_point": c_val,
                "train_loss": float("nan"),
                "val_pr_auc": m["pr_auc"],
                "val_f1_05": m["f1"],
                "elapsed_sec": round(time.time() - t0, 2),
            }
        )
        if m["pr_auc"] > best_pr_auc:
            best_pr_auc = m["pr_auc"]
            best_pipe = pipe
            best_c = c_val

    assert best_pipe is not None
    model_dir = fold_out / "models" / "tfidf_lr"
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipe, model_dir / "model.joblib")
    print(
        f"[{fold}][tfidf_lr] Best C={best_c} | Val PR-AUC={best_pr_auc:.4f} | "
        f"Time={time.time() - t0:.2f}s",
        flush=True,
    )
    return best_pipe, history


def train_transformer(
    fold: str,
    spec: TransformerSpec,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    fold_out: Path,
    device: torch.device,
    seed: int,
) -> tuple[Path, list[dict[str, object]]]:
    set_seed(seed)
    print(f"\n[{fold}][{spec.key}] Loading {spec.model_name} on {device} ...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(spec.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(spec.model_name, num_labels=2).to(device)
    criterion = SoftCrossEntropyLoss(label_smoothing=spec.label_smoothing)

    train_texts = train_df["comment"].astype(str).tolist()
    label_col = "soft_label" if "soft_label" in train_df.columns else "is_spoiler"
    train_labels = train_df[label_col].astype(float).tolist()
    val_texts = val_df["comment"].astype(str).tolist()
    val_labels = val_df["is_spoiler"].to_numpy(dtype=int)

    train_ds = TextDataset(train_texts, train_labels)
    train_loader = DataLoader(
        train_ds,
        batch_size=spec.batch_size,
        shuffle=True,
        collate_fn=make_collate_fn(tokenizer, spec.max_length),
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

    best_dir = fold_out / "models" / spec.key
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
                val_prob = predict_transformer(
                    model, tokenizer, val_texts, device=device, batch_size=64, max_length=spec.max_length
                )
                m = compute_binary_metrics(val_labels, (val_prob >= 0.5).astype(int), y_prob=val_prob)
                eval_pt = round((epoch - 1) + step / n_batches, 2)
                win_sec = time.time() - t_win
                print(
                    f"[{fold}][{spec.key}] Ep {eval_pt:.2f}/{spec.epochs} | loss={avg_loss:.4f} | "
                    f"val_pr_auc={m['pr_auc']:.4f} | val_f1@0.5={m['f1']:.4f} | {win_sec:.1f}s",
                    flush=True,
                )
                history.append(
                    {
                        "fold": fold,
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

    print(f"[{fold}][{spec.key}] Best Val PR-AUC={best_pr_auc:.4f} saved to {best_dir}", flush=True)
    return best_dir, history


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
        "f2_05": m05["f2"],
        "f1_opt": mopt["f1"],
        "f2_opt": mopt["f2"],
        "p_opt": mopt["precision"],
        "r_opt": mopt["recall"],
        "fpr_opt": mopt["fpr"],
        "fnr_opt": mopt["fnr"],
        "r_at_rec90th": mr90["recall"],
        "fpr_at_rec90th": mr90["fpr"],
    }


def evaluate_fold_model(
    fold: str,
    model_key: str,
    val_movie: str,
    id_test_movie: str,
    val_prob: np.ndarray,
    id_test_prob: np.ndarray,
    id_gold_prob: np.ndarray,
    ood_prob: np.ndarray,
    ood_gold_prob: np.ndarray,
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

    id_m = evaluate_subset(id_test_df["is_spoiler"].to_numpy(int), id_test_prob, th_f1, th_rec90)
    id_g_unw = evaluate_subset(id_gold_df["human_label"].to_numpy(int), id_gold_prob, th_f1, th_rec90)
    id_g_ipw = evaluate_subset(
        id_gold_df["human_label"].to_numpy(int),
        id_gold_prob,
        th_f1,
        th_rec90,
        weights=id_gold_df["ipw_weight"].to_numpy(float),
    )

    susp_mask = (ood_df["ood_group"] == "suspense_ood").to_numpy()
    marv_mask = (ood_df["ood_group"] == "marvel_ood").to_numpy()
    susp_g_mask = (ood_gold_df["ood_group"] == "suspense_ood").to_numpy()
    marv_g_mask = (ood_gold_df["ood_group"] == "marvel_ood").to_numpy()

    susp_m = evaluate_subset(
        ood_df.loc[susp_mask, "is_spoiler"].to_numpy(int), ood_prob[susp_mask], th_f1, th_rec90
    )
    marv_m = evaluate_subset(
        ood_df.loc[marv_mask, "is_spoiler"].to_numpy(int), ood_prob[marv_mask], th_f1, th_rec90
    )
    all_ood_m = evaluate_subset(ood_df["is_spoiler"].to_numpy(int), ood_prob, th_f1, th_rec90)

    susp_g_unw = evaluate_subset(
        ood_gold_df.loc[susp_g_mask, "human_label"].to_numpy(int),
        ood_gold_prob[susp_g_mask],
        th_f1,
        th_rec90,
    )
    susp_g_ipw = evaluate_subset(
        ood_gold_df.loc[susp_g_mask, "human_label"].to_numpy(int),
        ood_gold_prob[susp_g_mask],
        th_f1,
        th_rec90,
        weights=ood_gold_df.loc[susp_g_mask, "ipw_weight"].to_numpy(float),
    )
    marv_g_ipw = evaluate_subset(
        ood_gold_df.loc[marv_g_mask, "human_label"].to_numpy(int),
        ood_gold_prob[marv_g_mask],
        th_f1,
        th_rec90,
        weights=ood_gold_df.loc[marv_g_mask, "ipw_weight"].to_numpy(float),
    )

    row: dict[str, object] = {
        "fold": fold,
        "model": model_key,
        "val_movie": val_movie,
        "id_test_movie": id_test_movie,
        "th_f1": th_f1,
        "th_rec90": th_rec90,
        "val_pr_auc": val_m["pr_auc"],
        "val_f1_opt": val_f1_opt,
        "id_pr_auc": id_m["pr_auc"],
        "id_roc_auc": id_m["roc_auc"],
        "id_f1_05": id_m["f1_05"],
        "id_f1_opt": id_m["f1_opt"],
        "id_f2_opt": id_m["f2_opt"],
        "id_gold_unw_pr_auc": id_g_unw["pr_auc"],
        "id_gold_ipw_pr_auc": id_g_ipw["pr_auc"],
        "id_gold_ipw_f1_opt": id_g_ipw["f1_opt"],
        "susp_ood_pr_auc": susp_m["pr_auc"],
        "susp_ood_roc_auc": susp_m["roc_auc"],
        "susp_ood_f1_05": susp_m["f1_05"],
        "susp_ood_f1_opt": susp_m["f1_opt"],
        "susp_ood_f2_opt": susp_m["f2_opt"],
        "susp_ood_p_opt": susp_m["p_opt"],
        "susp_ood_r_opt": susp_m["r_opt"],
        "susp_ood_fpr_at_rec90": susp_m["fpr_at_rec90th"],
        "susp_gold_unw_pr_auc": susp_g_unw["pr_auc"],
        "susp_gold_unw_f1_opt": susp_g_unw["f1_opt"],
        "susp_gold_ipw_pr_auc": susp_g_ipw["pr_auc"],
        "susp_gold_ipw_f1_opt": susp_g_ipw["f1_opt"],
        "marvel_ood_pr_auc": marv_m["pr_auc"],
        "marvel_ood_f1_opt": marv_m["f1_opt"],
        "marvel_gold_ipw_pr_auc": marv_g_ipw["pr_auc"],
        "all_ood_pr_auc": all_ood_m["pr_auc"],
        "all_ood_f1_opt": all_ood_m["f1_opt"],
    }

    per_movie_rows: list[dict[str, object]] = []
    # ID test movie
    per_movie_rows.append(
        {
            "fold": fold,
            "model": model_key,
            "split": "id_test",
            "movie": id_test_movie,
            "n_gpt": len(id_test_df),
            "gpt_pos": int((id_test_df["is_spoiler"] == 1).sum()),
            "gpt_pr_auc": id_m["pr_auc"],
            "gpt_f1_05": id_m["f1_05"],
            "gpt_f1_opt": id_m["f1_opt"],
            "n_gold": len(id_gold_df),
            "gold_ipw_pr_auc": id_g_ipw["pr_auc"],
            "gold_ipw_f1_opt": id_g_ipw["f1_opt"],
        }
    )
    # Each OOD movie
    for mv in ood_df["movie_name_cn"].unique():
        m_mask = (ood_df["movie_name_cn"] == mv).to_numpy()
        mg_mask = (ood_gold_df["movie_name_cn"] == mv).to_numpy()
        mm = evaluate_subset(ood_df.loc[m_mask, "is_spoiler"].to_numpy(int), ood_prob[m_mask], th_f1, th_rec90)
        mm_g = evaluate_subset(
            ood_gold_df.loc[mg_mask, "human_label"].to_numpy(int),
            ood_gold_prob[mg_mask],
            th_f1,
            th_rec90,
            weights=ood_gold_df.loc[mg_mask, "ipw_weight"].to_numpy(float),
        )
        per_movie_rows.append(
            {
                "fold": fold,
                "model": model_key,
                "split": str(ood_df.loc[m_mask, "ood_group"].iloc[0]),
                "movie": mv,
                "n_gpt": int(m_mask.sum()),
                "gpt_pos": int((ood_df.loc[m_mask, "is_spoiler"] == 1).sum()),
                "gpt_pr_auc": mm["pr_auc"],
                "gpt_f1_05": mm["f1_05"],
                "gpt_f1_opt": mm["f1_opt"],
                "n_gold": int(mg_mask.sum()),
                "gold_ipw_pr_auc": mm_g["pr_auc"],
                "gold_ipw_f1_opt": mm_g["f1_opt"],
            }
        )

    return row, per_movie_rows


def load_or_init_preds(path: Path, base_df: pd.DataFrame) -> pd.DataFrame:
    if path.exists():
        return pd.read_csv(path)
    return base_df.copy()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 2 跨电影泛化训练与评估")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--folds", nargs="+", default=["fold1"], choices=FOLD_ORDER)
    parser.add_argument("--models", nargs="+", default=["tfidf_lr", "rbt3", "roberta_base"], choices=MODEL_ORDER)
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = get_device()
    print(f"Using device: {device}", flush=True)

    ood_df = pd.read_csv(args.data_dir / "ood_test.csv")
    ood_gold_df = pd.read_csv(args.data_dir / "ood_gold.csv")
    manifest = json.loads((args.data_dir / "split_manifest.json").read_text(encoding="utf-8"))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    hist_path = args.out_dir / "training_history.csv"
    summary_path = args.out_dir / "metrics_summary.csv"
    per_movie_path = args.out_dir / "per_movie_metrics.csv"

    existing_hist = pd.read_csv(hist_path) if hist_path.exists() else pd.DataFrame()
    existing_summary = pd.read_csv(summary_path) if summary_path.exists() else pd.DataFrame()
    existing_pm = pd.read_csv(per_movie_path) if per_movie_path.exists() else pd.DataFrame()

    new_hist: list[dict[str, object]] = []
    new_summary: list[dict[str, object]] = []
    new_pm: list[dict[str, object]] = []

    for fold_idx, fold in enumerate(args.folds):
        fold_in = args.data_dir / fold
        fold_out = args.out_dir / fold
        fold_out.mkdir(parents=True, exist_ok=True)

        train_df = pd.read_csv(fold_in / "train.csv")
        val_df = pd.read_csv(fold_in / "val.csv")
        id_test_df = pd.read_csv(fold_in / "id_test.csv")
        id_gold_df = pd.read_csv(fold_in / "id_gold.csv")

        f_meta = manifest["folds"][fold]
        val_movie = str(f_meta["val_movie"])
        id_test_movie = str(f_meta["id_test_movie"])

        val_preds = load_or_init_preds(
            fold_out / "val_preds.csv", val_df[["sample_id", "movie_name_cn", "is_spoiler"]]
        )
        id_preds = load_or_init_preds(
            fold_out / "id_test_preds.csv",
            id_test_df[["sample_id", "movie_name_cn", "comment", "is_spoiler"]],
        )
        id_g_preds = load_or_init_preds(
            fold_out / "id_gold_preds.csv",
            id_gold_df[["gold_id", "sample_id", "movie_name_cn", "comment", "human_label", "gpt_label", "ipw_weight"]],
        )
        ood_preds = load_or_init_preds(
            fold_out / "ood_test_preds.csv",
            ood_df[["sample_id", "ood_group", "movie_name_cn", "source", "comment", "is_spoiler"]],
        )
        ood_g_preds = load_or_init_preds(
            fold_out / "ood_gold_preds.csv",
            ood_gold_df[
                ["gold_id", "sample_id", "ood_group", "movie_name_cn", "comment", "human_label", "gpt_label", "ipw_weight"]
            ],
        )

        for model_key in args.models:
            if model_key == "tfidf_lr":
                mpath = fold_out / "models" / "tfidf_lr" / "model.joblib"
                if args.eval_only and mpath.exists():
                    pipe = joblib.load(mpath)
                else:
                    pipe, hist = train_tfidf_lr(fold, train_df, val_df, fold_out)
                    new_hist.extend(hist)
                val_prob = pipe.predict_proba(val_df["comment"].astype(str).tolist())[:, 1]
                id_prob = pipe.predict_proba(id_test_df["comment"].astype(str).tolist())[:, 1]
                id_g_prob = pipe.predict_proba(id_gold_df["comment"].astype(str).tolist())[:, 1]
                ood_prob = pipe.predict_proba(ood_df["comment"].astype(str).tolist())[:, 1]
                ood_g_prob = pipe.predict_proba(ood_gold_df["comment"].astype(str).tolist())[:, 1]
            else:
                spec = TRANSFORMER_SPECS[model_key]
                best_dir = fold_out / "models" / spec.key
                if not (args.eval_only and best_dir.exists()):
                    best_dir, hist = train_transformer(
                        fold=fold,
                        spec=spec,
                        train_df=train_df,
                        val_df=val_df,
                        fold_out=fold_out,
                        device=device,
                        seed=args.seed + fold_idx * 100,
                    )
                    new_hist.extend(hist)
                tok = AutoTokenizer.from_pretrained(best_dir)
                mdl = AutoModelForSequenceClassification.from_pretrained(best_dir).to(device)
                val_prob = predict_transformer(mdl, tok, val_df["comment"].astype(str).tolist(), device, max_length=384)
                id_prob = predict_transformer(mdl, tok, id_test_df["comment"].astype(str).tolist(), device, max_length=384)
                id_g_prob = predict_transformer(mdl, tok, id_gold_df["comment"].astype(str).tolist(), device, max_length=384)
                ood_prob = predict_transformer(mdl, tok, ood_df["comment"].astype(str).tolist(), device, max_length=384)
                ood_g_prob = predict_transformer(mdl, tok, ood_gold_df["comment"].astype(str).tolist(), device, max_length=384)
                del mdl
                gc.collect()
                if device.type == "mps":
                    torch.mps.empty_cache()

            val_preds[f"prob_{model_key}"] = val_prob
            id_preds[f"prob_{model_key}"] = id_prob
            id_g_preds[f"prob_{model_key}"] = id_g_prob
            ood_preds[f"prob_{model_key}"] = ood_prob
            ood_g_preds[f"prob_{model_key}"] = ood_g_prob

            row, pm_rows = evaluate_fold_model(
                fold=fold,
                model_key=model_key,
                val_movie=val_movie,
                id_test_movie=id_test_movie,
                val_prob=val_prob,
                id_test_prob=id_prob,
                id_gold_prob=id_g_prob,
                ood_prob=ood_prob,
                ood_gold_prob=ood_g_prob,
                val_df=val_df,
                id_test_df=id_test_df,
                id_gold_df=id_gold_df,
                ood_df=ood_df,
                ood_gold_df=ood_gold_df,
            )
            new_summary.append(row)
            new_pm.extend(pm_rows)

        val_preds.to_csv(fold_out / "val_preds.csv", index=False, encoding="utf-8-sig")
        id_preds.to_csv(fold_out / "id_test_preds.csv", index=False, encoding="utf-8-sig")
        id_g_preds.to_csv(fold_out / "id_gold_preds.csv", index=False, encoding="utf-8-sig")
        ood_preds.to_csv(fold_out / "ood_test_preds.csv", index=False, encoding="utf-8-sig")
        ood_g_preds.to_csv(fold_out / "ood_gold_preds.csv", index=False, encoding="utf-8-sig")

    # 合并落盘
    if new_hist:
        new_hist_df = pd.DataFrame(new_hist)
        if not existing_hist.empty:
            mask_drop = existing_hist["fold"].isin(args.folds) & existing_hist["model"].isin(args.models)
            merged_hist = pd.concat([existing_hist[~mask_drop], new_hist_df], ignore_index=True)
        else:
            merged_hist = new_hist_df
        merged_hist.to_csv(hist_path, index=False, encoding="utf-8-sig")

    new_sum_df = pd.DataFrame(new_summary)
    if not existing_summary.empty:
        mask_drop = existing_summary["fold"].isin(args.folds) & existing_summary["model"].isin(args.models)
        summary_df = pd.concat([existing_summary[~mask_drop], new_sum_df], ignore_index=True)
    else:
        summary_df = new_sum_df

    fold_map = {f: i for i, f in enumerate(FOLD_ORDER)}
    mod_map = {m: i for i, m in enumerate(MODEL_ORDER)}
    summary_df["_fo"] = summary_df["fold"].map(lambda x: fold_map.get(x, 99))
    summary_df["_mo"] = summary_df["model"].map(lambda x: mod_map.get(x, 99))
    summary_df = summary_df.sort_values(["_fo", "_mo"]).drop(columns=["_fo", "_mo"]).reset_index(drop=True)
    summary_df.to_csv(summary_path, index=False, encoding="utf-8-sig")
    (args.out_dir / "metrics_summary.json").write_text(
        json.dumps(summary_df.to_dict(orient="records"), ensure_ascii=False, indent=2), encoding="utf-8"
    )

    new_pm_df = pd.DataFrame(new_pm)
    if not existing_pm.empty:
        mask_drop = existing_pm["fold"].isin(args.folds) & existing_pm["model"].isin(args.models)
        pm_df = pd.concat([existing_pm[~mask_drop], new_pm_df], ignore_index=True)
    else:
        pm_df = new_pm_df
    pm_df.to_csv(per_movie_path, index=False, encoding="utf-8-sig")

    disp_cols = [
        "fold",
        "model",
        "th_f1",
        "val_pr_auc",
        "id_pr_auc",
        "id_f1_opt",
        "id_gold_ipw_pr_auc",
        "susp_ood_pr_auc",
        "susp_ood_f1_opt",
        "susp_gold_ipw_pr_auc",
        "susp_gold_ipw_f1_opt",
        "marvel_ood_pr_auc",
    ]
    print("\n=== Stage 2 跨电影评估结果汇总 ===")
    print(summary_df[disp_cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
