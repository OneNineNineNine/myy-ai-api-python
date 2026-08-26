from __future__ import annotations

import os
import re
from html import unescape
from typing import Any, Callable
from urllib.parse import quote_plus, urlparse, parse_qs, unquote

import httpx
from dotenv import load_dotenv

load_dotenv()

SEARCH_TOP_K = int(os.getenv("SEARCH_TOP_K", "5"))
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "").strip()
BOCHA_API_KEY = os.getenv("BOCHA_API_KEY", "").strip()
SERPER_API_KEY = os.getenv("SERPER_API_KEY", "").strip()


def _format_results(results: list[dict[str, str]]) -> str:
    if not results:
        return "未找到相关联网结果。"

    lines: list[str] = []
    for i, item in enumerate(results, start=1):
        title = item.get("title") or "无标题"
        url = item.get("url") or ""
        snippet = item.get("snippet") or ""
        lines.append(f"{i}. {title}\n链接：{url}\n摘要：{snippet}")
    return "\n\n".join(lines)


def _clean_html(text: str) -> str:
    text = re.sub(r"<[^>]+>", "", text)
    return unescape(re.sub(r"\s+", " ", text)).strip()


def _unwrap_bing_url(href: str) -> str:
    if "bing.com/ck/" in href or "bing.com/search" in href:
        parsed = urlparse(href)
        qs = parse_qs(parsed.query)
        for key in ("u", "r", "url"):
            if key in qs and qs[key]:
                raw = unquote(qs[key][0])
                if raw.startswith("http"):
                    return raw
    return href


def _search_tavily(query: str, top_k: int) -> list[dict[str, str]]:
    with httpx.Client(timeout=15.0) as client:
        response = client.post(
            "https://api.tavily.com/search",
            json={
                "api_key": TAVILY_API_KEY,
                "query": query,
                "search_depth": "basic",
                "include_answer": False,
                "max_results": top_k,
            },
        )
        response.raise_for_status()
        data = response.json()

    results: list[dict[str, str]] = []
    for item in data.get("results") or []:
        results.append(
            {
                "title": str(item.get("title") or ""),
                "url": str(item.get("url") or ""),
                "snippet": str(item.get("content") or item.get("snippet") or ""),
            }
        )
    return results


def _search_bocha(query: str, top_k: int) -> list[dict[str, str]]:
    with httpx.Client(timeout=15.0) as client:
        response = client.post(
            "https://api.bochaai.com/v1/web-search",
            headers={
                "Authorization": f"Bearer {BOCHA_API_KEY}",
                "Content-Type": "application/json",
            },
            json={
                "query": query,
                "summary": True,
                "count": top_k,
            },
        )
        response.raise_for_status()
        data = response.json()

    payload: Any = data.get("data") if isinstance(data, dict) else data
    web_pages: Any = {}
    if isinstance(payload, dict):
        web_pages = payload.get("webPages") or payload.get("web_pages") or {}
    items: list[Any] = []
    if isinstance(web_pages, dict):
        items = web_pages.get("value") or web_pages.get("results") or []
    elif isinstance(payload, list):
        items = payload

    results: list[dict[str, str]] = []
    for item in items[:top_k]:
        if not isinstance(item, dict):
            continue
        results.append(
            {
                "title": str(item.get("name") or item.get("title") or ""),
                "url": str(item.get("url") or item.get("displayUrl") or ""),
                "snippet": str(
                    item.get("summary")
                    or item.get("snippet")
                    or item.get("description")
                    or ""
                ),
            }
        )
    return results


def _search_serper(query: str, top_k: int) -> list[dict[str, str]]:
    with httpx.Client(timeout=15.0) as client:
        response = client.post(
            "https://google.serper.dev/search",
            headers={
                "X-API-KEY": SERPER_API_KEY,
                "Content-Type": "application/json",
            },
            json={"q": query, "num": top_k},
        )
        response.raise_for_status()
        data = response.json()

    results: list[dict[str, str]] = []
    for item in data.get("organic") or []:
        results.append(
            {
                "title": str(item.get("title") or ""),
                "url": str(item.get("link") or ""),
                "snippet": str(item.get("snippet") or ""),
            }
        )
    return results


def _search_bing(query: str, top_k: int) -> list[dict[str, str]]:
    url = f"https://cn.bing.com/search?q={quote_plus(query)}&setlang=zh-CN"
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/124.0.0.0 Safari/537.36"
        ),
        "Accept-Language": "zh-CN,zh;q=0.9",
    }
    with httpx.Client(timeout=12.0, follow_redirects=True) as client:
        response = client.get(url, headers=headers)
        response.raise_for_status()
        html = response.text

    # Bing 结果块：标题链接 + 摘要
    pattern = re.compile(
        r'<li class="b_algo".*?<h2[^>]*>\s*<a[^>]+href="([^"]+)"[^>]*>(.*?)</a>'
        r'.*?(?:<p[^>]*>(.*?)</p>|<div class="b_caption"[^>]*>.*?<p[^>]*>(.*?)</p>)',
        re.IGNORECASE | re.DOTALL,
    )
    results: list[dict[str, str]] = []
    for match in pattern.finditer(html):
        href = _unwrap_bing_url(match.group(1))
        title = _clean_html(match.group(2))
        snippet = _clean_html(match.group(3) or match.group(4) or "")
        if not title or not href:
            continue
        results.append({"title": title, "url": href, "snippet": snippet})
        if len(results) >= top_k:
            break
    return results


def _search_duckduckgo(query: str, top_k: int) -> list[dict[str, str]]:
    try:
        from ddgs import DDGS
    except ImportError:
        from duckduckgo_search import DDGS  # type: ignore

    results: list[dict[str, str]] = []
    with DDGS(timeout=8) as ddgs:
        for item in ddgs.text(query, max_results=top_k, region="cn-zh"):
            results.append(
                {
                    "title": str(item.get("title") or ""),
                    "url": str(item.get("href") or item.get("link") or ""),
                    "snippet": str(item.get("body") or item.get("snippet") or ""),
                }
            )
    return results


def search_web(query: str, top_k: int = SEARCH_TOP_K) -> str:
    """按可用密钥选择搜索提供商，返回可直接给模型阅读的文本。"""
    query = (query or "").strip()
    if not query:
        return "搜索关键词为空。"

    top_k = max(1, min(top_k, 10))
    errors: list[str] = []

    providers: list[tuple[str, Callable[[str, int], list[dict[str, str]]]]] = []
    if TAVILY_API_KEY:
        providers.append(("tavily", _search_tavily))
    if BOCHA_API_KEY:
        providers.append(("bocha", _search_bocha))
    if SERPER_API_KEY:
        providers.append(("serper", _search_serper))
    # 国内默认优先 Bing，DuckDuckGo 经常超时
    providers.append(("bing", _search_bing))
    providers.append(("duckduckgo", _search_duckduckgo))

    for name, provider in providers:
        try:
            results = provider(query, top_k)
            if results:
                header = f"【联网搜索结果 · {name}】关键词：{query}\n\n"
                return header + _format_results(results)
            errors.append(f"{name}: 无结果")
        except Exception as e:
            errors.append(f"{name}: {e}")
            print(f"联网搜索失败 ({name}): {e}")

    return "联网搜索失败：" + "；".join(errors)
