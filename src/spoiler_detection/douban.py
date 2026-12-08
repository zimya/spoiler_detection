#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
豆瓣电影短评数据爬取脚本 (支持 Frodo API 自动签名)
基于 /Users/hzy/codes/douban 中的 HMAC-SHA1 签名机制实现
"""

import argparse
import base64
import csv
import hashlib
import hmac
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional
from urllib.parse import quote, unquote

try:
    import requests
except ImportError:
    print("[错误] 未检测到 requests 库，请先安装：pip install requests 或 uv add requests", file=sys.stderr)
    sys.exit(1)


# 默认配置（来源于抓包最新 Frodo Android 客户端配置）
DEFAULT_SECRET_KEY = "bf7dddc7c9cfe6f7"
DEFAULT_API_KEY = "0dad551ec0f84ed02907ff5c42e8ec70"
DEFAULT_BEARER_TOKEN = "b0e68457a296ddfc12b38d06e7c499f4"
DEFAULT_UDID = "db87f91e63b18b9f94b50c897f792525533f0517"
DEFAULT_DOUBAN_UDID = "25e33fbb4f6ecfb0d41a8c29e82dd0879c05305f"
DEFAULT_USER_AGENT = (
    "api-client/1 com.douban.frodo/7.132.0(360) Android/36 "
    "udid/db87f91e63b18b9f94b50c897f792525533f0517 "
    "douban_udid/25e33fbb4f6ecfb0d41a8c29e82dd0879c05305f "
    "model/PLZ110 brand/OnePlus rom/android network/wifi platform/mobile foldable/0 product/PLZ110 vendor/OnePlus"
)


def custom_quote(s: str) -> str:
    """
    符合豆瓣 Frodo 规则的 URI 编码
    将 '/' 替换为 '%2F'，且对保留字符进行全转义
    """
    return quote(s, safe="").replace("/", "%2F")


def calculate_signature(
    path: str,
    bearer_token: Optional[str],
    secret_key: str = DEFAULT_SECRET_KEY,
    timestamp: Optional[int] = None,
    method: str = "GET",
) -> str:
    """
    根据请求路径、Token、Secret 和时间戳生成 HMAC-SHA1 Base64 签名

    规则：
    待签名串 = METHOD & custom_quote(path) [& bearer_token] & timestamp
    """
    if timestamp is None:
        timestamp = int(time.time())

    decoded_path = unquote(path)
    if decoded_path.endswith("/"):
        decoded_path = decoded_path[:-1]

    parts = [method.upper(), custom_quote(decoded_path)]

    if bearer_token:
        token = bearer_token.replace("Bearer ", "").strip()
        if token:
            parts.append(token)

    parts.append(str(timestamp))

    base_string = "&".join(parts)
    sig_bytes = hmac.new(
        secret_key.encode("utf-8"),
        base_string.encode("utf-8"),
        hashlib.sha1,
    ).digest()
    return base64.b64encode(sig_bytes).decode("utf-8")


class DoubanFrodoClient:
    """豆瓣 Frodo API 客户端"""

    BASE_URL = "https://frodo.douban.com"

    def __init__(
        self,
        token: Optional[str] = DEFAULT_BEARER_TOKEN,
        secret_key: str = DEFAULT_SECRET_KEY,
        api_key: str = DEFAULT_API_KEY,
        udid: str = DEFAULT_UDID,
        douban_udid: str = DEFAULT_DOUBAN_UDID,
        user_agent: str = DEFAULT_USER_AGENT,
        timezone: str = "Asia/Shanghai",
        channel: str = "OPPO_Market",
        os_rom: str = "android",
    ):
        self.token = token.strip() if token else None
        if self.token and self.token.startswith("Bearer "):
            self.token = self.token[7:].strip()

        self.secret_key = secret_key
        self.api_key = api_key
        self.udid = udid
        self.douban_udid = douban_udid
        self.user_agent = user_agent
        self.timezone = timezone
        self.channel = channel
        self.os_rom = os_rom

        self.session = requests.Session()

    def _get_headers(self) -> Dict[str, str]:
        headers = {
            "Host": "frodo.douban.com",
            "User-Agent": self.user_agent,
            "Accept-Encoding": "gzip",
            "Connection": "keep-alive",
        }
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        return headers

    def get_comments_page(
        self,
        movie_id: str,
        start: int = 0,
        count: int = 20,
        status: str = "done",
        order_by: str = "latest",
    ) -> Dict[str, Any]:
        """获取单页评论数据"""
        path = f"/api/v2/movie/{movie_id}/interests"
        timestamp = int(time.time())

        # 自动生成 _sig
        sig = calculate_signature(
            path=path,
            bearer_token=self.token,
            secret_key=self.secret_key,
            timestamp=timestamp,
            method="GET",
        )

        params = {
            "start": start,
            "count": count,
            "status": status,
            "order_by": order_by,
            "apikey": self.api_key,
            "channel": self.channel,
            "udid": self.udid,
            "os_rom": self.os_rom,
            "douban_udid": self.douban_udid,
            "timezone": self.timezone,
            "_sig": sig,
            "_ts": str(timestamp),
        }

        url = f"{self.BASE_URL}{path}"
        response = self.session.get(url, params=params, headers=self._get_headers(), timeout=10)

        if response.status_code != 200:
            try:
                err_data = response.json()
                msg = err_data.get("localized_message") or err_data.get("msg") or response.text
                err_code = err_data.get("code")
                raise RuntimeError(f"请求失败 (HTTP {response.status_code}, 错误码 {err_code}): {msg}")
            except (ValueError, requests.exceptions.JSONDecodeError):
                response.raise_for_status()

        return response.json()

    def fetch_comments(
        self,
        movie_id: str,
        total: int = 20,
        start_offset: int = 0,
        page_size: int = 20,
        status: str = "done",
        order_by: str = "latest",
        delay: float = 1.0,
        verbose: bool = True,
    ) -> List[Dict[str, Any]]:
        """
        分页获取评论数据
        :param movie_id: 电影 ID
        :param total: 期望抓取的评论总数
        :param start_offset: 初始偏移量
        :param page_size: 每页条数
        :param status: 状态 (done: 看过, doing: 在看, mark: 想看)
        :param order_by: 排序方式 (latest: 最新, hot: 热门)
        :param delay: 翻页延迟（秒）
        :param verbose: 是否打印进度信息
        """
        all_interests = []
        current_start = start_offset
        fetched_count = 0

        while fetched_count < total:
            req_count = min(page_size, total - fetched_count)
            if verbose:
                print(f"[*] 正在获取 offset={current_start}, count={req_count} ...", file=sys.stderr)

            data = self.get_comments_page(
                movie_id=movie_id,
                start=current_start,
                count=req_count,
                status=status,
                order_by=order_by,
            )

            interests = data.get("interests", [])
            total_available = data.get("total", 0)

            if not interests:
                if verbose:
                    print(f"[*] 没有更多评论了（豆瓣返回为空，电影总评数：{total_available}）。", file=sys.stderr)
                break

            all_interests.extend(interests)
            fetched_count += len(interests)
            current_start += len(interests)

            if verbose:
                print(f"[+] 已抓取 {fetched_count}/{total} 条 (豆瓣总数: {total_available})", file=sys.stderr)

            if fetched_count >= total:
                break

            if delay > 0:
                time.sleep(delay)

        return all_interests


def format_comment_text(item: Dict[str, Any], index: int) -> str:
    """格式化单条评论为终端易读文本"""
    user_info = item.get("user", {})
    user_name = user_info.get("name", "匿名")
    rating_info = item.get("rating")
    rating_val = f"{rating_info.get('value')} 星" if rating_info else "无评分"
    create_time = item.get("create_time", "")
    ip_loc = item.get("ip_location", "")
    votes = item.get("vote_count", 0)
    comment = item.get("comment", "").strip()

    loc_str = f" ({ip_loc})" if ip_loc else ""
    header = f"[{index}] 用户: {user_name}{loc_str} | 评分: {rating_val} | 时间: {create_time} | 有用: {votes}"
    separator = "-" * len(header)
    return f"{header}\n{comment}\n{separator}"


def save_to_csv(interests: List[Dict[str, Any]], filepath: str):
    """保存数据为 CSV 格式"""
    fieldnames = [
        "id",
        "user_name",
        "user_id",
        "rating",
        "create_time",
        "ip_location",
        "vote_count",
        "comment",
        "sharing_url",
    ]
    with open(filepath, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for item in interests:
            user = item.get("user") or {}
            rating = item.get("rating") or {}
            writer.writerow(
                {
                    "id": item.get("id", ""),
                    "user_name": user.get("name", ""),
                    "user_id": user.get("id", ""),
                    "rating": rating.get("value", ""),
                    "create_time": item.get("create_time", ""),
                    "ip_location": item.get("ip_location", ""),
                    "vote_count": item.get("vote_count", 0),
                    "comment": item.get("comment", ""),
                    "sharing_url": item.get("sharing_url", ""),
                }
            )


def main():
    parser = argparse.ArgumentParser(
        description="豆瓣电影评论抓取命令行工具 (基于 Frodo 签名算法)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("-m", "--movie-id", default="26580232", help="豆瓣电影/条目 ID (例如 26580232 代表《看不见的客人》)")
    parser.add_argument("-n", "--total", type=int, default=20, help="期望获取的评论总数")
    parser.add_argument("-s", "--start", type=int, default=0, help="起始 offset 偏移量")
    parser.add_argument("-c", "--count", type=int, default=20, help="单次请求抓取的数量 (建议不超过 50)")
    parser.add_argument(
        "-o", "--order-by", choices=["latest", "hot"], default="latest", help="排序方式：latest (最新) 或 hot (热门)"
    )
    parser.add_argument("--status", choices=["done", "doing", "mark"], default="done", help="状态：done(看过), doing(在看), mark(想看)")
    parser.add_argument(
        "-t",
        "--token",
        default=os.environ.get("DOUBAN_BEARER_TOKEN", DEFAULT_BEARER_TOKEN),
        help="Authorization Bearer Token (查看最新评论必需登录凭证；查看热门评论可为空)",
    )
    parser.add_argument("-o-file", "--output", help="输出保存路径 (支持 .json 或 .csv 格式)")
    parser.add_argument(
        "--format", choices=["text", "json"], default="text", help="终端输出格式：text (易读排版) 或 json (原始 JSON)"
    )
    parser.add_argument("--delay", type=float, default=1.0, help="分页抓取时的延迟时间（秒）")
    parser.add_argument("--secret-key", default=DEFAULT_SECRET_KEY, help="Frodo 签名 HMAC Secret Key")
    parser.add_argument("--apikey", default=DEFAULT_API_KEY, help="Frodo 客户端 APIKey")
    parser.add_argument("-q", "--quiet", action="store_true", help="静默模式，不输出过程日志")

    args = parser.parse_args()

    client = DoubanFrodoClient(
        token=args.token,
        secret_key=args.secret_key,
        api_key=args.apikey,
    )

    try:
        interests = client.fetch_comments(
            movie_id=args.movie_id,
            total=args.total,
            start_offset=args.start,
            page_size=args.count,
            status=args.status,
            order_by=args.order_by,
            delay=args.delay,
            verbose=not args.quiet,
        )
    except Exception as e:
        print(f"[错误] 抓取失败: {e}", file=sys.stderr)
        sys.exit(1)

    # 保存文件
    if args.output:
        out_path = args.output
        if out_path.endswith(".csv"):
            save_to_csv(interests, out_path)
            print(f"[✓] 成功保存 {len(interests)} 条评论至 CSV: {out_path}", file=sys.stderr)
        else:
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(interests, f, ensure_ascii=False, indent=2)
            print(f"[✓] 成功保存 {len(interests)} 条评论至 JSON: {out_path}", file=sys.stderr)

    # 终端展示
    if args.format == "json":
        print(json.dumps(interests, ensure_ascii=False, indent=2))
    elif not args.output:
        print(f"\n===== 抓取结果 (共 {len(interests)} 条) =====")
        for i, item in enumerate(interests, start=1):
            print(format_comment_text(item, i))
    elif not args.quiet:
        preview_count = min(len(interests), 5)
        print(f"\n===== 数据已保存，前 {preview_count} 条预览 =====")
        for i, item in enumerate(interests[:preview_count], start=1):
            print(format_comment_text(item, i))


if __name__ == "__main__":
    main()
