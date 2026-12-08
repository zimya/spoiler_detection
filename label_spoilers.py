#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
使用 OpenAI GPT-5.4-mini（medium 思考挡位 + Structured Outputs）对短评进行剧透弱标注。

特性：
1. 仅使用 data/movies_meta.csv 中的 short_plot 作为剧情梗概上下文（不喂豆瓣简介）；
2. 按电影分组并批量送标（默认每批 20 条），配合 prompt_cache_key 提高缓存命中；
3. 强制 Structured Outputs 输出，严格校验返回条数、sample_id 一一对应以及 reason 非敷衍；
4. 校验失败自动重试并在必要时二分拆批，保证零错位、零漏标；
5. JSONL 增量落盘支持断点续传，并按 UTC 日期统计总 Token，达每日上限自动熔断停止。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import pandas as pd
from openai import APIConnectionError, APITimeoutError, OpenAI, RateLimitError
from pydantic import BaseModel, Field
from tqdm import tqdm


DEFAULT_META_PATH = Path("data/movies_meta.csv")
DEFAULT_INPUTS = [
    Path("data/processed/dmsc_sampled.csv"),
    Path("data/processed/scrape_merged.csv"),
]
DEFAULT_JSONL_PATH = Path("data/labeled/gpt_labels.jsonl")
DEFAULT_OUTPUT_CSV = Path("data/labeled/all_labeled.csv")

MIN_REASON_CHARS = 6
LAZY_REASONS = {"无", "略", "无剧透", "剧透", "不知道", "暂无", "n/a", "na", "none", "..."}

SYSTEM_INSTRUCTIONS = """你是一名严谨的中文电影短评剧透标注专家。你的任务是对照给定的【电影完整剧情梗概】，逐条判断观众短评是否包含剧透。

【剧透判定标准】
1. 标为剧透（is_spoiler = 1）：
   - 直接点明或具体指向影片中后段关键情节、核心反转、幕后黑手/真凶身份、角色生死命运、核心诡计/骗局真相或片尾结局/彩蛋的具体内容；
   - 即使使用隐晦说法、外号、谐音、玩梗或反讽，只要结合【完整剧情梗概】能清晰看出泄露了具体关键剧情或结局，也必须标为 1。
2. 标为非剧透（is_spoiler = 0）：
   - 仅评价演技、配乐、画面、节奏、导演风格、个人情绪或打分吐槽（例如“好看到哭”“神作”“全程无尿点”）；
   - 仅做笼统评价而未泄露具体内容（例如“结尾反转太神了”“结局让人意想不到”未说明如何反转，不算剧透）；
   - 仅提及影片公开的开场背景、主角基本身份或众所周知的前提设定（例如“男主穿越回1997”“兔子和狐狸搭档破案”“男女主梦里互换身体”），且未透露后续转折或结局。

【输出与防偷懒要求】
- 必须严格针对输入的每一条评论输出一条结果，数量与 sample_id 必须完全一一对应，绝不能漏掉、合并或编造 ID；
- 每条都必须填写简短但具体的中文判断依据 reason（建议 12~45 字）：
  - 若为 1，必须指明该评论具体泄露了梗概中的哪一个情节/人物命运/反转；
  - 若为 0，必须说明其属于哪类非剧透表达（如纯观感评价、泛泛夸反转、仅提开场前提等）。
  - 严禁只写“无”“剧透”“非剧透”“同上”等敷衍词。"""


class SpoilerItem(BaseModel):
    sample_id: str = Field(description="必须与输入评论中的 sample_id 完全一致")
    is_spoiler: Literal[0, 1] = Field(description="1 表示包含剧透，0 表示不含剧透")
    reason: str = Field(
        description="12~45字的中文具体判断依据，须对应评论内容与剧情事实，严禁敷衍"
    )


class BatchSpoilerOutput(BaseModel):
    items: list[SpoilerItem] = Field(
        description="与输入评论列表逐条对应的标注结果数组，长度和 sample_id 必须完全一致"
    )


def utc_today_str() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def load_short_plots(meta_path: Path) -> dict[str, str]:
    meta = pd.read_csv(meta_path, usecols=["name", "short_plot"])
    if meta["short_plot"].isna().any():
        missing = meta.loc[meta["short_plot"].isna(), "name"].tolist()
        raise ValueError(f"movies_meta.csv 中以下电影缺少 short_plot: {missing}")
    return {
        str(row["name"]).strip(): str(row["short_plot"]).strip()
        for _, row in meta.iterrows()
    }


def load_input_rows(input_paths: list[Path]) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for path in input_paths:
        if not path.exists():
            raise FileNotFoundError(f"找不到输入文件: {path}")
        df = pd.read_csv(path)
        df["input_file"] = path.name
        frames.append(df)
    combined = pd.concat(frames, ignore_index=True)
    if combined["sample_id"].duplicated().any():
        dups = combined.loc[combined["sample_id"].duplicated(), "sample_id"].head(5).tolist()
        raise ValueError(f"输入数据中存在重复 sample_id，例如: {dups}")
    return combined


def load_checkpoint(jsonl_path: Path) -> tuple[dict[str, dict], int]:
    """读取已完成标注，并统计今日（UTC）已消耗 Token 总数。"""
    completed: dict[str, dict] = {}
    today = utc_today_str()
    today_tokens = 0
    seen_request_ids: set[str] = set()

    if not jsonl_path.exists():
        return completed, 0

    with jsonl_path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"断点文件 {jsonl_path} 第 {line_no} 行 JSON 损坏: {exc}") from exc
            sid = str(rec["sample_id"])
            completed[sid] = rec
            if rec.get("utc_date") == today:
                req_id = rec.get("response_id") or f"line_{line_no}"
                if req_id not in seen_request_ids:
                    seen_request_ids.add(req_id)
                    today_tokens += int(rec.get("batch_total_tokens", 0))
    return completed, today_tokens


def validate_batch_output(
    parsed: BatchSpoilerOutput | None,
    batch_rows: list[dict[str, str]],
) -> dict[str, SpoilerItem]:
    """严格校验输出条数、sample_id 对齐与 reason 质量。"""
    if parsed is None:
        raise ValueError("Structured Outputs 返回为空 (output_parsed is None)")

    expected_ids = [r["sample_id"] for r in batch_rows]
    if len(parsed.items) != len(expected_ids):
        raise ValueError(
            f"返回条数不匹配：期望 {len(expected_ids)} 条，实际返回 {len(parsed.items)} 条"
        )

    item_map: dict[str, SpoilerItem] = {}
    for item in parsed.items:
        sid = item.sample_id.strip()
        if sid in item_map:
            raise ValueError(f"返回中出现重复 sample_id: {sid}")
        reason_clean = item.reason.strip()
        if len(reason_clean) < MIN_REASON_CHARS or reason_clean.lower() in LAZY_REASONS:
            raise ValueError(f"sample_id={sid} 的 reason 过短或疑似偷懒: {reason_clean!r}")
        item_map[sid] = SpoilerItem(
            sample_id=sid,
            is_spoiler=item.is_spoiler,
            reason=reason_clean,
        )

    expected_set = set(expected_ids)
    actual_set = set(item_map.keys())
    if actual_set != expected_set:
        missing = sorted(expected_set - actual_set)[:5]
        extra = sorted(actual_set - expected_set)[:5]
        raise ValueError(f"sample_id 集合不匹配: 缺失={missing}, 多余={extra}")

    return item_map


def build_user_prompt(movie_name: str, short_plot: str, batch_rows: list[dict[str, str]]) -> str:
    payload = [
        {"sample_id": r["sample_id"], "comment": r["comment"]}
        for r in batch_rows
    ]
    return (
        f"电影名称：{movie_name}\n"
        f"完整剧情梗概（short_plot）：\n{short_plot}\n\n"
        f"请对以下 {len(batch_rows)} 条短评逐条标注（必须返回恰好 {len(batch_rows)} 条结果）：\n"
        f"{json.dumps(payload, ensure_ascii=False)}"
    )


class DailyBudgetExceeded(RuntimeError):
    """达到本地设定的每日 Token 安全熔断线。"""


class SpoilerLabeler:
    def __init__(
        self,
        client: OpenAI,
        model: str,
        reasoning_effort: str,
        max_output_tokens: int,
        max_retries: int,
        max_tokens_per_day: int,
        initial_today_tokens: int,
        jsonl_path: Path,
    ) -> None:
        self.client = client
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.max_output_tokens = max_output_tokens
        self.max_retries = max_retries
        self.max_tokens_per_day = max_tokens_per_day
        self.today_str = utc_today_str()
        self.today_tokens = initial_today_tokens
        self.jsonl_path = jsonl_path

        self._budget_lock = threading.Lock()
        self._write_lock = threading.Lock()
        self._stop_event = threading.Event()

    def _check_budget_before_call(self) -> None:
        with self._budget_lock:
            now_utc = utc_today_str()
            if now_utc != self.today_str:
                self.today_str = now_utc
                self.today_tokens = 0
            if self.max_tokens_per_day > 0 and self.today_tokens >= self.max_tokens_per_day:
                self._stop_event.set()
                raise DailyBudgetExceeded(
                    f"今日（UTC {self.today_str}）已消耗 {self.today_tokens:,} tokens，"
                    f"达到安全熔断线 {self.max_tokens_per_day:,}，停止后续请求。"
                )

    def _record_usage(self, tokens: int) -> None:
        with self._budget_lock:
            now_utc = utc_today_str()
            if now_utc != self.today_str:
                self.today_str = now_utc
                self.today_tokens = 0
            self.today_tokens += tokens
            if self.max_tokens_per_day > 0 and self.today_tokens >= self.max_tokens_per_day:
                self._stop_event.set()

    def _call_once(
        self,
        movie_name: str,
        short_plot: str,
        batch_rows: list[dict[str, str]],
    ) -> tuple[dict[str, SpoilerItem], dict]:
        cache_key = "spoiler_" + hashlib.sha1(movie_name.encode("utf-8")).hexdigest()[:12]
        user_prompt = build_user_prompt(movie_name, short_plot, batch_rows)

        response = self.client.responses.parse(
            model=self.model,
            instructions=SYSTEM_INSTRUCTIONS,
            input=user_prompt,
            reasoning={"effort": self.reasoning_effort},
            text_format=BatchSpoilerOutput,
            max_output_tokens=self.max_output_tokens,
            prompt_cache_key=cache_key,
            store=True,
        )

        usage = response.usage
        total_tok = int(usage.total_tokens) if usage else 0
        input_tok = int(usage.input_tokens) if usage else 0
        output_tok = int(usage.output_tokens) if usage else 0
        cached_tok = (
            int(usage.input_tokens_details.cached_tokens)
            if usage and usage.input_tokens_details
            else 0
        )
        reasoning_tok = (
            int(usage.output_tokens_details.reasoning_tokens)
            if usage and usage.output_tokens_details
            else 0
        )

        self._record_usage(total_tok)

        if response.status != "completed":
            raise ValueError(f"响应未正常完成: status={response.status}, incomplete={response.incomplete_details}")

        item_map = validate_batch_output(response.output_parsed, batch_rows)
        meta = {
            "response_id": response.id,
            "utc_date": utc_today_str(),
            "batch_size": len(batch_rows),
            "batch_total_tokens": total_tok,
            "batch_input_tokens": input_tok,
            "batch_cached_tokens": cached_tok,
            "batch_output_tokens": output_tok,
            "batch_reasoning_tokens": reasoning_tok,
        }
        return item_map, meta

    def _write_batch(
        self,
        movie_name: str,
        batch_rows: list[dict[str, str]],
        item_map: dict[str, SpoilerItem],
        meta: dict,
    ) -> None:
        records: list[str] = []
        for row in batch_rows:
            sid = row["sample_id"]
            item = item_map[sid]
            rec = {
                "sample_id": sid,
                "movie_name_cn": movie_name,
                "is_spoiler": item.is_spoiler,
                "reason": item.reason,
                "model": self.model,
                "reasoning_effort": self.reasoning_effort,
                **meta,
            }
            records.append(json.dumps(rec, ensure_ascii=False))

        with self._write_lock:
            self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
            with self.jsonl_path.open("a", encoding="utf-8") as f:
                f.write("\n".join(records) + "\n")

    def process_batch(
        self,
        movie_name: str,
        short_plot: str,
        batch_rows: list[dict[str, str]],
    ) -> tuple[int, int]:
        """处理单个批次；若连续校验失败且 batch>1，则自动二分拆批重试。"""
        last_err: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            if self._stop_event.is_set():
                raise DailyBudgetExceeded("达到每日 Token 上限，已暂停新请求。")
            self._check_budget_before_call()
            try:
                item_map, meta = self._call_once(movie_name, short_plot, batch_rows)
                self._write_batch(movie_name, batch_rows, item_map, meta)
                return len(batch_rows), meta["batch_total_tokens"]
            except DailyBudgetExceeded:
                raise
            except (RateLimitError, APIConnectionError, APITimeoutError, ValueError) as exc:
                last_err = exc
                backoff = min(2 ** attempt, 20)
                time.sleep(backoff)

        if len(batch_rows) > 1:
            mid = len(batch_rows) // 2
            n1, t1 = self.process_batch(movie_name, short_plot, batch_rows[:mid])
            n2, t2 = self.process_batch(movie_name, short_plot, batch_rows[mid:])
            return n1 + n2, t1 + t2

        sid = batch_rows[0]["sample_id"]
        raise RuntimeError(f"单条样本 {sid} 重试 {self.max_retries} 次仍失败: {last_err}") from last_err


def export_merged_csv(
    df_all: pd.DataFrame,
    jsonl_path: Path,
    output_csv: Path,
) -> tuple[int, int]:
    completed, _ = load_checkpoint(jsonl_path)
    if not completed:
        return 0, 0
    labels_df = pd.DataFrame.from_dict(completed, orient="index").reset_index(drop=True)
    labels_df = labels_df[["sample_id", "is_spoiler", "reason", "model", "reasoning_effort"]]
    merged = df_all.merge(labels_df, on="sample_id", how="inner")
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(output_csv, index=False, encoding="utf-8-sig")
    pos_count = int((merged["is_spoiler"] == 1).sum())
    return len(merged), pos_count


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="使用 OpenAI GPT-5.4-mini (medium + Structured Outputs) 进行剧透弱标注"
    )
    parser.add_argument(
        "--meta",
        type=Path,
        default=DEFAULT_META_PATH,
        help="movies_meta.csv 路径 (默认: data/movies_meta.csv)",
    )
    parser.add_argument(
        "--inputs",
        nargs="+",
        type=Path,
        default=DEFAULT_INPUTS,
        help="待标注 CSV 路径列表 (默认: dmsc_sampled.csv 和 scrape_merged.csv)",
    )
    parser.add_argument(
        "--jsonl",
        type=Path,
        default=DEFAULT_JSONL_PATH,
        help="断点续传 JSONL 输出路径 (默认: data/labeled/gpt_labels.jsonl)",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=DEFAULT_OUTPUT_CSV,
        help="合并导出标注后的完整 CSV 路径 (默认: data/labeled/all_labeled.csv)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="gpt-5.4-mini",
        help="OpenAI 模型名 (默认: gpt-5.4-mini)",
    )
    parser.add_argument(
        "--reasoning-effort",
        type=str,
        choices=["none", "low", "medium", "high", "xhigh"],
        default="medium",
        help="思考挡位 (默认: medium)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=20,
        help="同电影单次请求打包条数 (默认: 20)",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=4,
        help="并发线程数 (默认: 4)",
    )
    parser.add_argument(
        "--max-output-tokens",
        type=int,
        default=16384,
        help="单次请求最大输出 token（含 reasoning tokens，默认: 16384）",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=3,
        help="单批校验或网络失败重试次数 (默认: 3)",
    )
    parser.add_argument(
        "--max-tokens-per-day",
        type=int,
        default=9_500_000,
        help="Tier 3 每日免费池安全熔断线 (默认: 9500000，设为 0 则不限制)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="可选：仅处理前 N 条未标注样本（适合先小批量试标，例如 --limit 60）",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not os.getenv("OPENAI_API_KEY"):
        raise EnvironmentError("未检测到环境变量 OPENAI_API_KEY，请先执行 export OPENAI_API_KEY=...")

    short_plots = load_short_plots(args.meta)
    df_all = load_input_rows(args.inputs)

    missing_movies = sorted(set(df_all["movie_name_cn"]) - set(short_plots.keys()))
    if missing_movies:
        raise ValueError(f"以下电影在 {args.meta} 中找不到 short_plot: {missing_movies}")

    completed, initial_today_tokens = load_checkpoint(args.jsonl)
    todo_df = df_all[~df_all["sample_id"].isin(completed.keys())].copy()
    if args.limit is not None:
        todo_df = todo_df.head(args.limit)

    print(
        f"总样本: {len(df_all)} | 已完成: {len(completed)} | 本次待标: {len(todo_df)} | "
        f"今日已用(UTC): {initial_today_tokens:,} tokens"
    )
    if todo_df.empty:
        labeled_n, pos_n = export_merged_csv(df_all, args.jsonl, args.output_csv)
        print(f"全部样本均已标注完成，已导出 {labeled_n} 条（剧透 {pos_n} 条）至: {args.output_csv}")
        return

    # 按电影分组构造批次，使每批共享同一部电影的 short_plot 与缓存前缀
    batches: list[tuple[str, str, list[dict[str, str]]]] = []
    for movie_name, group in todo_df.groupby("movie_name_cn", sort=False):
        movie_cn = str(movie_name)
        plot_text = short_plots[movie_cn]
        records = [
            {"sample_id": str(r["sample_id"]), "comment": str(r["comment"])}
            for _, r in group.iterrows()
        ]
        for i in range(0, len(records), args.batch_size):
            batches.append((movie_cn, plot_text, records[i : i + args.batch_size]))

    client = OpenAI()
    labeler = SpoilerLabeler(
        client=client,
        model=args.model,
        reasoning_effort=args.reasoning_effort,
        max_output_tokens=args.max_output_tokens,
        max_retries=args.max_retries,
        max_tokens_per_day=args.max_tokens_per_day,
        initial_today_tokens=initial_today_tokens,
        jsonl_path=args.jsonl,
    )

    done_items = 0
    session_tokens = 0
    stopped_by_budget = False

    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = [
            pool.submit(labeler.process_batch, movie_cn, plot_text, batch_rows)
            for movie_cn, plot_text, batch_rows in batches
        ]
        with tqdm(total=len(todo_df), desc=f"Labeling ({args.model}, {args.reasoning_effort})") as pbar:
            for fut in as_completed(futures):
                try:
                    n_done, tok = fut.result()
                    done_items += n_done
                    session_tokens += tok
                    pbar.update(n_done)
                except DailyBudgetExceeded as exc:
                    stopped_by_budget = True
                    tqdm.write(f"[熔断保护] {exc}")

    labeled_n, pos_n = export_merged_csv(df_all, args.jsonl, args.output_csv)
    pos_rate = (pos_n / labeled_n * 100.0) if labeled_n else 0.0
    print(
        f"\n本次新增标注: {done_items} 条 | 本次消耗: {session_tokens:,} tokens | "
        f"今日累计(UTC): {labeler.today_tokens:,} tokens"
    )
    print(f"累计已导出: {labeled_n} 条（剧透 {pos_n} 条，占比 {pos_rate:.2f}%）-> {args.output_csv}")
    if stopped_by_budget:
        print("已按每日 Token 安全上限停止；次日 00:00 UTC 重置后直接重新运行同一命令即可断点续传。")


if __name__ == "__main__":
    main()
