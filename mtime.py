#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
时光网 (Mtime) 电影短评爬取脚本
接口: https://front-gateway.mtime.com/library/movie/comment.api
"""

import argparse
import csv
from datetime import datetime, timezone, timedelta
import os
import ssl
import sys
import time
from typing import Any, Dict, List, Optional

import requests
from requests.adapters import HTTPAdapter


API_URL = "https://front-gateway.mtime.com/library/movie/comment.api"

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/605.1.15 (KHTML, like Gecko) Version/27.2 Safari/605.1.15"
    ),
    "Accept": "application/json, text/plain, */*",
    "Accept-Encoding": "gzip, deflate",
    "Content-Type": "application/json",
    "Origin": "https://movie.mtime.com",
    "Sec-Fetch-Site": "same-site",
    "Sec-Fetch-Mode": "cors",
    "Referer": "https://movie.mtime.com/",
    "Sec-Fetch-Dest": "empty",
    "X-Mtime-Wap-CheckValue": "mtime",
    "Accept-Language": "zh-CN,zh-Hans;q=0.9",
    "Priority": "u=3, i",
}

CSV_FIELDNAMES = [
    "movieId",
    "commentId",
    "userId",
    "nickname",
    "rating",
    "content",
    "commentTime",
    "commentTimeStr",
    "praiseCount",
    "praiseDownCount",
    "commentCount",
    "isTicket",
    "isWantSee",
    "memberLevel",
    "mvpType",
    "attitude",
    "location",
    "title",
    "userImage",
    "userRelation",
    "isPraise",
    "isPraiseDown",
]

CN_TZ = timezone(timedelta(hours=8))


class SystemSSLAdapter(HTTPAdapter):
    """使用系统默认 CA 信任库进行 TLS 验证，避免 certifi 缺少旧根证书导致校验失败。"""

    def init_poolmanager(self, *args: Any, **kwargs: Any) -> Any:
        kwargs["ssl_context"] = ssl.create_default_context()
        return super().init_poolmanager(*args, **kwargs)


class MtimeCommentClient:
    """时光网短评 API 客户端"""

    def __init__(
        self,
        cookie: Optional[str] = None,
        timeout: int = 30,
    ) -> None:
        self.timeout = timeout
        self.session = requests.Session()
        self.session.mount("https://", SystemSSLAdapter())
        self.headers = dict(DEFAULT_HEADERS)
        if cookie:
            self.headers["Cookie"] = cookie

    def fetch_comments_page(
        self,
        movie_id: int,
        page_index: int = 1,
        page_size: int = 20,
        order_type: int = 1,
    ) -> Dict[str, Any]:
        """获取单页短评响应体 data 字段。"""
        params = {
            "tt": int(time.time() * 1000),
            "movieId": movie_id,
            "pageIndex": page_index,
            "pageSize": page_size,
            "orderType": order_type,
        }
        response = self.session.get(
            API_URL,
            params=params,
            headers=self.headers,
            timeout=self.timeout,
        )
        response.raise_for_status()

        payload = response.json()
        if payload.get("code") != 0 or payload.get("data") is None:
            raise RuntimeError(
                f"接口返回异常 (code={payload.get('code')}, msg={payload.get('msg')})"
            )
        return payload["data"]

    def fetch_comments(
        self,
        movie_id: int,
        page_size: Optional[int] = None,
        page_index: int = 1,
        order_type: int = 1,
    ) -> List[Dict[str, Any]]:
        """
        获取电影短评列表。
        - 当 page_size 为 None 或 <= 0 时，自动探测总数并一次性获取全部短评（若服务端分页截断则自动续页）。
        - 当 page_size > 0 时，按指定的 pageIndex 和 pageSize 请求单页。
        """
        if page_size is not None and page_size > 0:
            data = self.fetch_comments_page(
                movie_id=movie_id,
                page_index=page_index,
                page_size=page_size,
                order_type=order_type,
            )
            return data.get("list") or []

        probe = self.fetch_comments_page(
            movie_id=movie_id,
            page_index=1,
            page_size=1,
            order_type=order_type,
        )
        total_count = int(probe.get("count") or 0)
        if total_count <= 0:
            return []

        all_items: List[Dict[str, Any]] = []
        current_page = 1
        while True:
            data = self.fetch_comments_page(
                movie_id=movie_id,
                page_index=current_page,
                page_size=total_count,
                order_type=order_type,
            )
            items = data.get("list") or []
            if not items:
                break
            all_items.extend(items)

            if not data.get("hasMore") or len(all_items) >= total_count:
                break
            current_page += 1

        return all_items


def format_timestamp(ts: Any) -> str:
    """将 Unix 秒级时间戳转为北京时间字符串。"""
    if ts is None or ts == "":
        return ""
    try:
        return datetime.fromtimestamp(int(ts), tz=CN_TZ).strftime("%Y-%m-%d %H:%M:%S")
    except (ValueError, TypeError, OSError):
        return ""


def comment_to_row(movie_id: int, item: Dict[str, Any]) -> Dict[str, Any]:
    """将单条 API 评论对象转换为 CSV 行字典。"""
    comment_time = item.get("commentTime", "")
    return {
        "movieId": movie_id,
        "commentId": item.get("commentId", ""),
        "userId": item.get("userId", ""),
        "nickname": item.get("nickname", ""),
        "rating": item.get("rating", ""),
        "content": item.get("content", ""),
        "commentTime": comment_time,
        "commentTimeStr": format_timestamp(comment_time),
        "praiseCount": item.get("praiseCount", 0),
        "praiseDownCount": item.get("praiseDownCount", 0),
        "commentCount": item.get("commentCount", 0),
        "isTicket": item.get("isTicket", ""),
        "isWantSee": item.get("isWantSee", ""),
        "memberLevel": item.get("memberLevel", ""),
        "mvpType": item.get("mvpType", ""),
        "attitude": item.get("attitude", ""),
        "location": item.get("location") if item.get("location") is not None else "",
        "title": item.get("title") if item.get("title") is not None else "",
        "userImage": item.get("userImage", ""),
        "userRelation": item.get("userRelation", ""),
        "isPraise": item.get("isPraise", ""),
        "isPraiseDown": item.get("isPraiseDown", ""),
    }


def append_comments_to_csv(
    movie_id: int,
    comments: List[Dict[str, Any]],
    filepath: str = "comments.csv",
) -> int:
    """将评论结果附加写入 CSV 文件；文件不存在或为空时自动写入表头。"""
    file_exists = os.path.exists(filepath) and os.path.getsize(filepath) > 0

    if file_exists:
        with open(filepath, "r", encoding="utf-8-sig", newline="") as f:
            reader = csv.reader(f)
            existing_header = next(reader, None)
        fieldnames = existing_header if existing_header else CSV_FIELDNAMES
        mode = "a"
        encoding = "utf-8"
    else:
        fieldnames = CSV_FIELDNAMES
        mode = "w"
        encoding = "utf-8-sig"

    with open(filepath, mode, encoding=encoding, newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        if not file_exists:
            writer.writeheader()
        for item in comments:
            writer.writerow(comment_to_row(movie_id, item))

    return len(comments)


def main() -> None:
    # ===== 可在此自定义默认参数 =====
    movie_id = 231633       # 时光网电影 ID（例如 231633 为《看不见的客人》）
    page_size = None        # None 表示自动一次性获取全部短评；也可设为具体整数如 20 或 3000
    order_type = 1          # 排序方式（1: 默认/热门）
    output_csv = "comments.csv"
    # ==============================

    parser = argparse.ArgumentParser(description="爬取时光网短评并附加到 comments.csv")
    parser.add_argument("--movie-id", type=int, default=movie_id, help="时光网电影 ID")
    parser.add_argument(
        "--page-size",
        type=int,
        default=page_size,
        help="每页条数；不传或设为 <=0 则自动获取全部短评",
    )
    parser.add_argument("--order-type", type=int, default=order_type, help="排序方式")
    parser.add_argument("-o", "--output", default=output_csv, help="输出 CSV 文件路径")
    args = parser.parse_args()

    client = MtimeCommentClient()
    try:
        comments = client.fetch_comments(
            movie_id=args.movie_id,
            page_size=args.page_size,
            order_type=args.order_type,
        )
    except Exception as exc:
        print(f"[错误] 抓取 movieId={args.movie_id} 失败: {exc}", file=sys.stderr)
        sys.exit(1)

    written = append_comments_to_csv(
        movie_id=args.movie_id,
        comments=comments,
        filepath=args.output,
    )
    print(f"[✓] movieId={args.movie_id}: 获取 {len(comments)} 条短评，已附加写入 {written} 条至 {args.output}")


if __name__ == "__main__":
    main()
