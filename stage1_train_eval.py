#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Stage 1 模型阶梯训练与评估脚本（《你的名字》单电影研究）：
1. TF-IDF (char n-gram 1~3) + Logistic Regression
2. hfl/rbt3
3. hfl/chinese-roberta-wwm-ext (RoBERTa-base)
4. hfl/chinese-roberta-wwm-ext-large (RoBERTa-large)

在 Apple Silicon MPS GPU 上训练，按验证集 PR-AUC 选优，并在 Test、人类金标子集
及 80 条反事实压力测试集上全面对比模型容量与快捷方式依赖程度。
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


DEFAULT_DATA_DIR = Path("data/stage1")
DEFAULT_OUT_DIR = Path("outputs/stage1")
MODEL_ORDER = ["tfidf_lr", "rbt3", "roberta_base", "roberta_large"]


@dataclass(frozen=True)
class TransformerSpec:
    key: str
    model_name: str
    lr: float
    batch_size: int
    grad_accum: int
    epochs: int
    max_length: int = 256


TRANSFORMER_SPECS: dict[str, TransformerSpec] = {
    "rbt3": TransformerSpec(
        key="rbt3",
        model_name="hfl/rbt3",
        lr=3e-5,
        batch_size=32,
        grad_accum=1,
        epochs=5,
    ),
    "roberta_base": TransformerSpec(
        key="roberta_base",
        model_name="hfl/chinese-roberta-wwm-ext",
        lr=2e-5,
        batch_size=32,
        grad_accum=1,
        epochs=5,
    ),
    "roberta_large": TransformerSpec(
        key="roberta_large",
        model_name="hfl/chinese-roberta-wwm-ext-large",
        lr=1.5e-5,
        batch_size=16,
        grad_accum=2,
        epochs=5,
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


class TextClassificationDataset(Dataset):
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
    max_length: int = 256,
) -> np.ndarray:
    model.eval()
    ds = TextClassificationDataset(texts)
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
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    out_dir: Path,
) -> tuple[Pipeline, list[dict[str, object]]]:
    x_train = train_df["comment"].astype(str).tolist()
    y_train = train_df["is_spoiler"].to_numpy(dtype=int)
    x_val = val_df["comment"].astype(str).tolist()
    y_val = val_df["is_spoiler"].to_numpy(dtype=int)

    best_pipe: Pipeline | None = None
    best_pr_auc = -1.0
    best_c = 1.0
    history: list[dict[str, object]] = []

    t0 = time.time()
    for c_val in [0.5, 1.0, 2.0, 5.0, 10.0]:
        pipe = Pipeline(
            [
                (
                    "tfidf",
                    TfidfVectorizer(
                        analyzer="char",
                        ngram_range=(1, 3),
                        min_df=2,
                        max_features=50000,
                        sublinear_tf=True,
                    ),
                ),
                ("clf", LogisticRegression(C=c_val, max_iter=2000, solver="lbfgs")),
            ]
        )
        pipe.fit(x_train, y_train)
        val_prob = pipe.predict_proba(x_val)[:, 1]
        val_pred = (val_prob >= 0.5).astype(int)
        m = compute_binary_metrics(y_val, val_pred, y_prob=val_prob)
        history.append(
            {
                "model": "tfidf_lr",
                "step_or_epoch": c_val,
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
    model_dir = out_dir / "models" / "tfidf_lr"
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipe, model_dir / "model.joblib")
    print(
        f"[tfidf_lr] Best C={best_c} | Val PR-AUC={best_pr_auc:.4f} | "
        f"Time={time.time() - t0:.2f}s"
    )
    return best_pipe, history


def train_transformer(
    spec: TransformerSpec,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    out_dir: Path,
    device: torch.device,
    seed: int,
) -> tuple[Path, list[dict[str, object]]]:
    set_seed(seed)
    print(f"\n[{spec.key}] Loading {spec.model_name} on {device} ...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(spec.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(spec.model_name, num_labels=2).to(device)

    train_texts = train_df["comment"].astype(str).tolist()
    label_col = "soft_label" if "soft_label" in train_df.columns else "is_spoiler"
    train_labels = train_df[label_col].astype(float).tolist()
    val_texts = val_df["comment"].astype(str).tolist()
    val_labels = val_df["is_spoiler"].to_numpy(dtype=int)
    criterion = SoftCrossEntropyLoss(label_smoothing=0.0)

    train_ds = TextClassificationDataset(train_texts, train_labels)
    train_loader = DataLoader(
        train_ds,
        batch_size=spec.batch_size,
        shuffle=True,
        collate_fn=make_collate_fn(tokenizer, spec.max_length),
    )

    steps_per_epoch = math.ceil(len(train_loader) / spec.grad_accum)
    total_steps = steps_per_epoch * spec.epochs
    warmup_steps = max(1, int(0.1 * total_steps))

    no_decay = ("bias", "LayerNorm.weight", "LayerNorm.bias")
    grouped_params = [
        {
            "params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
            "weight_decay": 0.01,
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

    best_dir = out_dir / "models" / spec.key
    best_dir.mkdir(parents=True, exist_ok=True)
    best_pr_auc = -1.0
    history: list[dict[str, object]] = []
    t_start = time.time()

    for epoch in range(1, spec.epochs + 1):
        t_ep = time.time()
        model.train()
        optimizer.zero_grad()
        running_loss = 0.0
        n_batches = len(train_loader)

        for step, batch in enumerate(train_loader, start=1):
            labels = batch["labels"].to(device)
            inputs = {k: v.to(device) for k, v in batch.items() if k != "labels"}
            logits = model(**inputs).logits
            loss = criterion(logits, labels) / spec.grad_accum
            loss.backward()
            running_loss += float(loss.item()) * spec.grad_accum

            if step % spec.grad_accum == 0 or step == n_batches:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

        if device.type == "mps":
            torch.mps.synchronize()

        avg_train_loss = running_loss / n_batches
        val_prob = predict_transformer(
            model, tokenizer, val_texts, device=device, batch_size=64, max_length=spec.max_length
        )
        val_pred = (val_prob >= 0.5).astype(int)
        m = compute_binary_metrics(val_labels, val_pred, y_prob=val_prob)

        ep_sec = time.time() - t_ep
        print(
            f"[{spec.key}] Epoch {epoch}/{spec.epochs} | train_loss={avg_train_loss:.4f} | "
            f"val_pr_auc={m['pr_auc']:.4f} | val_f1@0.5={m['f1']:.4f} | "
            f"val_p={m['precision']:.4f} val_r={m['recall']:.4f} | {ep_sec:.1f}s",
            flush=True,
        )
        history.append(
            {
                "model": spec.key,
                "step_or_epoch": epoch,
                "train_loss": round(avg_train_loss, 5),
                "val_pr_auc": m["pr_auc"],
                "val_f1_05": m["f1"],
                "elapsed_sec": round(time.time() - t_start, 2),
            }
        )

        if m["pr_auc"] > best_pr_auc:
            best_pr_auc = m["pr_auc"]
            model.save_pretrained(best_dir)
            tokenizer.save_pretrained(best_dir)

    del model, optimizer, scheduler
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()

    print(f"[{spec.key}] Best Val PR-AUC={best_pr_auc:.4f} saved to {best_dir}", flush=True)
    return best_dir, history


def evaluate_model_on_datasets(
    model_key: str,
    val_prob: np.ndarray,
    test_prob: np.ndarray,
    gold_prob: np.ndarray,
    cf_prob: np.ndarray,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    gold_df: pd.DataFrame,
    cf_df: pd.DataFrame,
) -> dict[str, object]:
    y_val = val_df["is_spoiler"].to_numpy(dtype=int)
    y_test = test_df["is_spoiler"].to_numpy(dtype=int)
    y_gold = gold_df["human_label"].to_numpy(dtype=int)
    w_gold = gold_df["ipw_weight"].to_numpy(dtype=float)
    y_cf = cf_df["label"].to_numpy(dtype=int)

    th_f1, val_f1_opt = find_optimal_threshold(y_val, val_prob, beta=1.0)
    th_f2, val_f2_opt = find_optimal_threshold(y_val, val_prob, beta=2.0)
    th_rec90 = find_low_fnr_threshold(y_val, val_prob, target_recall=0.90)

    test_m_05 = compute_binary_metrics(y_test, (test_prob >= 0.5).astype(int), y_prob=test_prob)
    test_m_opt = compute_binary_metrics(y_test, (test_prob >= th_f1).astype(int), y_prob=test_prob)
    test_m_r90 = compute_binary_metrics(y_test, (test_prob >= th_rec90).astype(int), y_prob=test_prob)

    gold_unw_05 = compute_binary_metrics(y_gold, (gold_prob >= 0.5).astype(int), y_prob=gold_prob)
    gold_unw_opt = compute_binary_metrics(y_gold, (gold_prob >= th_f1).astype(int), y_prob=gold_prob)
    gold_ipw_05 = compute_binary_metrics(
        y_gold, (gold_prob >= 0.5).astype(int), y_prob=gold_prob, weights=w_gold
    )
    gold_ipw_opt = compute_binary_metrics(
        y_gold, (gold_prob >= th_f1).astype(int), y_prob=gold_prob, weights=w_gold
    )

    cf_pred_05 = (cf_prob >= 0.5).astype(int)
    cf_pred_opt = (cf_prob >= th_f1).astype(int)
    cf_m_05 = compute_binary_metrics(y_cf, cf_pred_05, y_prob=cf_prob)
    cf_m_opt = compute_binary_metrics(y_cf, cf_pred_opt, y_prob=cf_prob)

    trig_mask = (cf_df["category"] == "trigger_word_non_spoiler").to_numpy()
    impl_mask = (cf_df["category"] == "implicit_spoiler").to_numpy()
    trig_fpr_05 = float((cf_pred_05[trig_mask] == 1).mean())
    trig_fpr_opt = float((cf_pred_opt[trig_mask] == 1).mean())
    impl_fnr_05 = float((cf_pred_05[impl_mask] == 0).mean())
    impl_fnr_opt = float((cf_pred_opt[impl_mask] == 0).mean())

    return {
        "model": model_key,
        "th_f1": th_f1,
        "th_f2": th_f2,
        "th_rec90": th_rec90,
        "val_f1_opt": val_f1_opt,
        "val_f2_opt": val_f2_opt,
        "test_pr_auc": test_m_opt["pr_auc"],
        "test_roc_auc": test_m_opt["roc_auc"],
        "test_f1_05": test_m_05["f1"],
        "test_f2_05": test_m_05["f2"],
        "test_p_05": test_m_05["precision"],
        "test_r_05": test_m_05["recall"],
        "test_fpr_05": test_m_05["fpr"],
        "test_fnr_05": test_m_05["fnr"],
        "test_f1_opt": test_m_opt["f1"],
        "test_f2_opt": test_m_opt["f2"],
        "test_p_opt": test_m_opt["precision"],
        "test_r_opt": test_m_opt["recall"],
        "test_fpr_opt": test_m_opt["fpr"],
        "test_fnr_opt": test_m_opt["fnr"],
        "test_r_at_rec90th": test_m_r90["recall"],
        "test_fpr_at_rec90th": test_m_r90["fpr"],
        "gold_unw_pr_auc": gold_unw_opt["pr_auc"],
        "gold_unw_f1_05": gold_unw_05["f1"],
        "gold_unw_f1_opt": gold_unw_opt["f1"],
        "gold_ipw_pr_auc": gold_ipw_opt["pr_auc"],
        "gold_ipw_f1_05": gold_ipw_05["f1"],
        "gold_ipw_f1_opt": gold_ipw_opt["f1"],
        "cf_pr_auc": cf_m_opt["pr_auc"],
        "cf_acc_05": cf_m_05["accuracy"],
        "cf_f1_05": cf_m_05["f1"],
        "cf_acc_opt": cf_m_opt["accuracy"],
        "cf_f1_opt": cf_m_opt["f1"],
        "cf_trigger_fpr_05": trig_fpr_05,
        "cf_trigger_fpr_opt": trig_fpr_opt,
        "cf_implicit_fnr_05": impl_fnr_05,
        "cf_implicit_fnr_opt": impl_fnr_opt,
    }


def load_or_init_preds(path: Path, base_df: pd.DataFrame) -> pd.DataFrame:
    if path.exists():
        return pd.read_csv(path)
    return base_df.copy()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 1 模型训练与评估")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--models",
        nargs="+",
        default=MODEL_ORDER,
        choices=MODEL_ORDER,
    )
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="跳过训练，直接加载已有模型检查点进行全量评估",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = get_device()
    print(f"Using device: {device}", flush=True)

    train_df = pd.read_csv(args.data_dir / "train.csv")
    val_df = pd.read_csv(args.data_dir / "val.csv")
    test_df = pd.read_csv(args.data_dir / "test.csv")
    gold_df = pd.read_csv(args.data_dir / "gold_your_name.csv")
    cf_df = pd.read_csv(args.data_dir / "counterfactual_your_name.csv")

    args.out_dir.mkdir(parents=True, exist_ok=True)

    hist_path = args.out_dir / "training_history.csv"
    summary_path = args.out_dir / "metrics_summary.csv"

    existing_hist = pd.read_csv(hist_path) if hist_path.exists() else pd.DataFrame()
    existing_summary = pd.read_csv(summary_path) if summary_path.exists() else pd.DataFrame()

    val_preds = load_or_init_preds(
        args.out_dir / "val_preds.csv",
        pd.DataFrame({"sample_id": val_df["sample_id"], "is_spoiler": val_df["is_spoiler"]}),
    )
    test_preds = load_or_init_preds(
        args.out_dir / "test_preds.csv",
        pd.DataFrame(
            {"sample_id": test_df["sample_id"], "comment": test_df["comment"], "is_spoiler": test_df["is_spoiler"]}
        ),
    )
    gold_preds = load_or_init_preds(
        args.out_dir / "gold_preds.csv",
        gold_df[["gold_id", "sample_id", "comment", "human_label", "gpt_label", "ipw_weight"]],
    )
    cf_preds = load_or_init_preds(args.out_dir / "cf_preds.csv", cf_df)

    new_history: list[dict[str, object]] = []
    new_summary: list[dict[str, object]] = []

    for model_key in args.models:
        if model_key == "tfidf_lr":
            model_path = args.out_dir / "models" / "tfidf_lr" / "model.joblib"
            if args.eval_only and model_path.exists():
                pipe = joblib.load(model_path)
            else:
                pipe, hist = train_tfidf_lr(train_df, val_df, args.out_dir)
                new_history.extend(hist)
            val_prob = pipe.predict_proba(val_df["comment"].astype(str).tolist())[:, 1]
            test_prob = pipe.predict_proba(test_df["comment"].astype(str).tolist())[:, 1]
            gold_prob = pipe.predict_proba(gold_df["comment"].astype(str).tolist())[:, 1]
            cf_prob = pipe.predict_proba(cf_df["comment"].astype(str).tolist())[:, 1]
        else:
            spec = TRANSFORMER_SPECS[model_key]
            best_dir = args.out_dir / "models" / spec.key
            if not (args.eval_only and best_dir.exists()):
                best_dir, hist = train_transformer(
                    spec=spec,
                    train_df=train_df,
                    val_df=val_df,
                    out_dir=args.out_dir,
                    device=device,
                    seed=args.seed,
                )
                new_history.extend(hist)
            tok = AutoTokenizer.from_pretrained(best_dir)
            mdl = AutoModelForSequenceClassification.from_pretrained(best_dir).to(device)
            val_prob = predict_transformer(mdl, tok, val_df["comment"].astype(str).tolist(), device)
            test_prob = predict_transformer(mdl, tok, test_df["comment"].astype(str).tolist(), device)
            gold_prob = predict_transformer(mdl, tok, gold_df["comment"].astype(str).tolist(), device)
            cf_prob = predict_transformer(mdl, tok, cf_df["comment"].astype(str).tolist(), device)
            del mdl
            gc.collect()
            if device.type == "mps":
                torch.mps.empty_cache()

        val_preds[f"prob_{model_key}"] = val_prob
        test_preds[f"prob_{model_key}"] = test_prob
        gold_preds[f"prob_{model_key}"] = gold_prob
        cf_preds[f"prob_{model_key}"] = cf_prob

        new_summary.append(
            evaluate_model_on_datasets(
                model_key=model_key,
                val_prob=val_prob,
                test_prob=test_prob,
                gold_prob=gold_prob,
                cf_prob=cf_prob,
                val_df=val_df,
                test_df=test_df,
                gold_df=gold_df,
                cf_df=cf_df,
            )
        )

    if new_history:
        new_hist_df = pd.DataFrame(new_history)
        if not existing_hist.empty:
            existing_hist = existing_hist[~existing_hist["model"].isin(args.models)]
            merged_hist = pd.concat([existing_hist, new_hist_df], ignore_index=True)
        else:
            merged_hist = new_hist_df
        merged_hist.to_csv(hist_path, index=False, encoding="utf-8-sig")

    new_summary_df = pd.DataFrame(new_summary)
    if not existing_summary.empty:
        existing_summary = existing_summary[~existing_summary["model"].isin(args.models)]
        summary_df = pd.concat([existing_summary, new_summary_df], ignore_index=True)
    else:
        summary_df = new_summary_df

    order_map = {m: i for i, m in enumerate(MODEL_ORDER)}
    summary_df["_order"] = summary_df["model"].map(lambda m: order_map.get(m, 99))
    summary_df = summary_df.sort_values("_order").drop(columns=["_order"]).reset_index(drop=True)

    summary_df.to_csv(summary_path, index=False, encoding="utf-8-sig")
    (args.out_dir / "metrics_summary.json").write_text(
        json.dumps(summary_df.to_dict(orient="records"), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    val_preds.to_csv(args.out_dir / "val_preds.csv", index=False, encoding="utf-8-sig")
    test_preds.to_csv(args.out_dir / "test_preds.csv", index=False, encoding="utf-8-sig")
    gold_preds.to_csv(args.out_dir / "gold_preds.csv", index=False, encoding="utf-8-sig")
    cf_preds.to_csv(args.out_dir / "cf_preds.csv", index=False, encoding="utf-8-sig")

    cols = [
        "model",
        "th_f1",
        "test_pr_auc",
        "test_f1_05",
        "test_f1_opt",
        "gold_unw_f1_05",
        "gold_ipw_pr_auc",
        "cf_pr_auc",
        "cf_acc_05",
        "cf_trigger_fpr_05",
        "cf_implicit_fnr_05",
    ]
    print("\n=== Stage 1 模型对比总表 ===")
    print(summary_df[cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
