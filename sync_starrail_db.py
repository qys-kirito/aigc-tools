# -*- coding: utf-8 -*-
"""
米游社 + BWiki 双源同步：版本资讯 / 深渊 Buff / 高难副本 → MySQL。

用法：
  python init_starrail_db.py --seed
  python sync_starrail_db.py                    # 双源同步（默认每关键词 3 条）
  python sync_starrail_db.py --per-query 5      # 加大抓取量
  python sync_starrail_db.py --dry-run
  python sync_starrail_db.py --source mihoyo    # 仅米游社
  python sync_starrail_db.py --source bwiki     # 仅 BWiki
  python sync_starrail_db.py --use-llm

环境变量：db_config.py / .env（STARAIL_DB_HOST=192.168.34.21）
"""
from __future__ import annotations

import argparse
import json
import re
import time
import random
from datetime import datetime, timedelta
from typing import Callable
from urllib.parse import quote

try:
    import pymysql
except ImportError:
    pymysql = None  # type: ignore

try:
    from bs4 import BeautifulSoup
except ImportError:
    BeautifulSoup = None  # type: ignore

try:
    from curl_cffi import requests as curl_requests
except ImportError:
    curl_requests = None  # type: ignore

import requests as std_requests

from crawler import MihoyoWikiCrawler, load_cookie, BWikiBaseCrawler
from db_config import DB_HOST, DB_NAME, as_pymysql_kwargs

BWKI_API = "https://wiki.biligame.com/sr/api.php"
BWKI_BASE = "https://wiki.biligame.com/sr/"

# 已废弃副本类型（同步前停用）
DEPRECATED_DUNGEON_TYPES = ("差分宇宙", "历战余响")

# ---------- 搜索关键词（双源共用） ----------
SCHEDULE_QUERIES = [
    ("卡池", "崩坏星穹铁道 角色跃迁"),
    ("卡池", "崩坏星穹铁道 光锥跃迁"),
    ("活动", "崩坏星穹铁道 限时活动"),
    ("活动", "崩坏星穹铁道 巡星之礼"),
    ("版本", "崩坏星穹铁道 版本更新说明"),
]

ABYSS_QUERIES = [
    ("混沌回忆", "崩坏星穹铁道 混沌回忆 记忆曲线"),
    ("混沌回忆", "崩坏星穹铁道 混沌回忆 环境异常"),
    ("虚构叙事", "崩坏星穹铁道 虚构叙事 深眠"),
    ("虚构叙事", "崩坏星穹铁道 虚构叙事 环境异常"),
    ("末日幻影", "崩坏星穹铁道 末日幻影 环境异常"),
    ("末日幻影", "崩坏星穹铁道 末日幻影 当期"),
]

DUNGEON_QUERIES = [
    ("混沌回忆", "崩坏星穹铁道 混沌回忆 攻略"),
    ("混沌回忆", "崩坏星穹铁道 混沌回忆 12层"),
    ("虚构叙事", "崩坏星穹铁道 虚构叙事 攻略"),
    ("异相仲裁", "崩坏星穹铁道 异相仲裁 攻略"),
    ("异相仲裁", "崩坏星穹铁道 异相仲裁 骑士 王棋"),
    ("异相仲裁", "崩坏星穹铁道 异相仲裁 裁决象限"),
    ("末日幻影", "崩坏星穹铁道 末日幻影 攻略"),
    ("末日幻影", "崩坏星穹铁道 末日幻影 难度4"),
    ("末日幻影", "崩坏星穹铁道 末日幻影 满星"),
]

# BWiki 优先抓取的官方/一览页（保证最新机制说明）
BWKI_PRIORITY_PAGES = [
    ("异相仲裁", "异相仲裁"),
    ("异相仲裁", "异相仲裁一览"),
    ("末日幻影", "末日幻影"),
    ("末日幻影", "末日幻影一览"),
    ("混沌回忆", "混沌回忆"),
    ("虚构叙事", "虚构叙事"),
]

ELEMENTS = "风火雷冰物理虚数量子"
PATHS = "毁灭巡猎智识同谐虚无存护丰饶记忆"
DUNGEON_TYPE_ALIASES = {
    "异相仲裁": "异相仲裁",
    "异象仲裁": "异相仲裁",
    "末日幻影": "末日幻影",
    "混沌回忆": "混沌回忆",
    "虚构叙事": "虚构叙事",
}


class BWikiSearchClient:
    """BWiki MediaWiki 全站搜索（按最近更新排序）。"""

    def __init__(self):
        self.session = curl_requests.Session(impersonate="chrome") if curl_requests else std_requests.Session()
        self.wiki = BWikiBaseCrawler()

    def search(self, keyword: str, limit: int = 10) -> list[dict]:
        params = {
            "action": "query",
            "list": "search",
            "srsearch": keyword,
            "srlimit": min(limit, 50),
            "srsort": "last_edit",
            "format": "json",
        }
        try:
            time.sleep(1.5 + random.uniform(0.3, 0.8))
            resp = self.session.get(BWKI_API, params=params, timeout=20)
            data = resp.json()
            hits = data.get("query", {}).get("search", [])
            out = []
            for h in hits:
                title = h.get("title", "")
                if not title or title.startswith("特殊:"):
                    continue
                snippet = re.sub(r"<[^>]+>", "", h.get("snippet", ""))
                out.append({
                    "page_title": title,
                    "subject": title,
                    "snippet": snippet,
                    "timestamp": h.get("timestamp", ""),
                    "source_site": "bwiki",
                })
            return out
        except Exception as e:
            print(f"[bwiki] search failed: {keyword} -> {e}")
            return []

    def fetch_page(self, page_title: str) -> dict | None:
        path = "/" + quote(page_title.replace(" ", "_"), safe="/")
        soup = self.wiki._fetch_page(path)
        if not soup:
            return None
        title_el = soup.select_one("#firstHeading") or soup.select_one("h1")
        title = title_el.get_text(strip=True) if title_el else page_title
        content = soup.select_one("#mw-content-text") or soup.select_one(".mw-parser-output")
        if not content:
            return None
        for tag in content.select("script, style, .navbox, .toc"):
            tag.decompose()
        text = content.get_text("\n", strip=True)
        rev = soup.select_one("#footer-info-lastmod")
        modified = rev.get_text(strip=True) if rev else ""
        return {
            "post_id": f"bwiki:{page_title}",
            "subject": title,
            "content": text,
            "structured_content": "",
            "modified": modified,
            "source_site": "bwiki",
            "page_title": page_title,
        }


def _normalize_dungeon_type(name: str) -> str:
    for alias, canonical in DUNGEON_TYPE_ALIASES.items():
        if alias in name:
            return canonical
    return name


def _post_text(post: dict) -> str:
    html = post.get("content") or ""
    structured = post.get("structured_content") or ""
    plain = MihoyoWikiCrawler.parse_structured_content(structured)
    if plain:
        return plain
    if html and "<" in html:
        return MihoyoWikiCrawler.parse_html_content(html)
    return html or post.get("snippet") or ""


def _parse_dates(text: str) -> tuple[str, str]:
    patterns = [
        r"(\d{4})[./年-](\d{1,2})[./月-](\d{1,2})[\s日]*(?:\s*(\d{1,2}):(\d{2}))?",
        r"(\d{1,2})[./月-](\d{1,2})[\s日]*(?:\s*(\d{1,2}):(\d{2}))?",
    ]
    found: list[datetime] = []
    now = datetime.now()
    for pat in patterns:
        for m in re.finditer(pat, text):
            g = m.groups()
            try:
                if len(g) >= 3 and g[0] and len(str(g[0])) == 4:
                    y, mo, d = int(g[0]), int(g[1]), int(g[2])
                    hh = int(g[3]) if g[3] else 4
                    mm = int(g[4]) if g[4] else 0
                elif len(g) >= 2 and g[0]:
                    y = now.year
                    mo, d = int(g[0]), int(g[1])
                    hh = int(g[2]) if len(g) > 2 and g[2] else 4
                    mm = int(g[3]) if len(g) > 3 and g[3] else 0
                else:
                    continue
                found.append(datetime(y, mo, d, hh, mm))
            except (ValueError, TypeError):
                continue
    if len(found) >= 2:
        found.sort()
        return found[0].strftime("%Y-%m-%d %H:%M:%S"), found[-1].strftime("%Y-%m-%d %H:%M:%S")
    if len(found) == 1:
        start = found[0]
        return start.strftime("%Y-%m-%d %H:%M:%S"), (start + timedelta(days=14)).strftime("%Y-%m-%d %H:%M:%S")
    start = now.replace(hour=4, minute=0, second=0, microsecond=0)
    end = start + timedelta(days=14)
    return start.strftime("%Y-%m-%d %H:%M:%S"), end.strftime("%Y-%m-%d %H:%M:%S")


def _extract_elements(text: str) -> str:
    hits = [c for c in ELEMENTS if c in text]
    if hits:
        return ",".join(dict.fromkeys(hits))
    m = re.search(r"弱点[：:\s]*([风火雷冰物理虚数量子、,/\s]+)", text)
    return re.sub(r"[、/\s]+", ",", m.group(1)).strip(",") if m else "虚数"


def _extract_paths(text: str) -> str:
    hits = [p for p in PATHS if p in text]
    return ",".join(dict.fromkeys(hits)) if hits else ""


def _extract_level(text: str, dungeon_type: str = "") -> str:
    if "王棋" in text:
        return "王棋关卡"
    if "骑士" in text and "异相" in (dungeon_type + text):
        m = re.search(r"骑士\s*[一二三123]", text)
        if m:
            return m.group(0)
        return "骑士关卡"
    m = re.search(r"难度\s*(\d+)", text)
    if m:
        return f"难度{m.group(1)}"
    m = re.search(r"第\s*(\d+)\s*层", text)
    if m:
        return f"第{m.group(1)}层"
    if "本期" in text or "当期" in text:
        return "当期"
    return "未知层"


def _extract_boss(subject: str, text: str) -> str:
    for src in (subject, text[:300]):
        if "王棋" in src:
            return "王棋"
        m = re.search(r"(?:Boss|boss|首领|领主|「(.+?)」)[：:\s]*([^\s，,。；;]{2,12})", src)
        if m:
            return (m.group(2) or m.group(1) or "未知Boss").strip("「」")
        m2 = re.search(r"第\d+层[：:\s]*([^\s，,。；;]{2,10})", src)
        if m2:
            return m2.group(1)
    return subject[:20] or "未知Boss"


def _extract_mechanic(text: str, max_len: int = 800) -> str:
    for kw in ("机制", "记忆曲线", "环境异常", "裁决象限", "Buff", "特性", "骑士", "王棋", "玩法"):
        idx = text.find(kw)
        if idx >= 0:
            return text[idx : idx + max_len].strip()
    return text[:max_len].strip() or "详见原文"


def _extract_tags(text: str) -> str:
    tags = []
    for t in (
        "击破", "追加攻击", "群攻", "生存", "护盾", "巡猎", "毁灭", "智识", "虚无", "丰饶", "存护",
        "多队", "骑士", "王棋", "裁决象限", "单体爆发",
    ):
        if t in text:
            tags.append(t)
    return ";".join(dict.fromkeys(tags))


def _heuristic_schedule(post: dict, schedule_type: str) -> dict | None:
    subject = (post.get("subject") or "").strip()
    text = _post_text(post)
    if not subject:
        return None
    start_at, end_at = _parse_dates(subject + "\n" + text)
    subtitle = ""
    m = re.search(r"[「【]([^」】]{2,8})[」】]", subject)
    if m:
        subtitle = m.group(1)
    src_id = post.get("post_id") or post.get("page_title", "")
    return {
        "schedule_type": schedule_type,
        "title": subject[:128],
        "subtitle": subtitle[:128],
        "start_at": start_at,
        "end_at": end_at,
        "detail": text[:2000],
        "tags": _extract_tags(subject + text),
        "source_post_id": str(src_id)[:32],
    }


def _fix_abyss_enemy_info(text: str) -> str:
    em = re.search(r"第\s*\d+\s*层[^。\n]{0,60}", text)
    return em.group(0) if em else ""


def _heuristic_abyss(post: dict, mode: str) -> dict | None:
    subject = (post.get("subject") or "").strip()
    text = _post_text(post)
    mode = _normalize_dungeon_type(mode)
    if mode not in subject and mode not in text:
        return None
    start_at, end_at = _parse_dates(text)
    period = "当期"
    m = re.search(r"(\d+\.\d+)\s*([上下]期)", subject + text)
    if m:
        period = f"{m.group(1)} {m.group(2)}"
    em = re.search(r"第\s*\d+\s*层[^。\n]{0,60}", text)
    return {
        "mode": mode if mode in ("混沌回忆", "虚构叙事") else "混沌回忆",
        "period_label": period[:64],
        "start_at": start_at,
        "end_at": end_at,
        "floor_buff": _extract_mechanic(text, 800),
        "enemy_info": em.group(0) if em else "",
        "recommended_tags": _extract_tags(text),
        "source_post_id": str(post.get("post_id") or post.get("page_title", ""))[:32],
        "is_current": True,
    }


def _heuristic_abyss_fixed(post: dict, mode: str) -> dict | None:
    row = _heuristic_abyss(post, mode)
    if not row:
        return None
    if mode == "末日幻影":
        text = _post_text(post)
        row["mode"] = "虚构叙事"
        row["period_label"] = ("末日幻影 " + row["period_label"])[:64]
        row["floor_buff"] = "[末日幻影] " + row["floor_buff"]
        row["enemy_info"] = _fix_abyss_enemy_info(text)
    return row


def _heuristic_dungeon(post: dict, dungeon_type: str) -> dict | None:
    subject = (post.get("subject") or "").strip()
    text = _post_text(post)
    dungeon_type = _normalize_dungeon_type(dungeon_type)
    combined = subject + "\n" + text
    if dungeon_type not in combined and not any(k in combined for k in ("攻略", "层", "Boss", "boss", "王棋", "骑士", "难度")):
        return None
    src = post.get("post_id") or post.get("page_title", "")
    site = post.get("source_site", "mihoyo")
    return {
        "dungeon_type": dungeon_type,
        "level_no": _extract_level(combined, dungeon_type),
        "boss_name": _extract_boss(subject, text)[:64],
        "weakness_element": _extract_elements(combined),
        "weakness_path": _extract_paths(combined),
        "key_mechanic": _extract_mechanic(text),
        "recommended_team_tags": _extract_tags(text),
        "notes": f"来源：{site} {src}"[:200],
        "source_post_id": str(src)[:32],
    }


def _source_key(post: dict) -> str:
    site = post.get("source_site", "mihoyo")
    pid = post.get("post_id") or post.get("page_title", "")
    return f"{site}:{pid}"


def _already_synced(cur, key: str) -> bool:
    cur.execute("SELECT 1 FROM starrail_sync_log WHERE source_key=%s", (key,))
    return cur.fetchone() is not None


def _log_sync(cur, post: dict, category: str) -> None:
    key = _source_key(post)
    site = post.get("source_site", "mihoyo")
    cur.execute(
        """
        INSERT INTO starrail_sync_log (source_key, source_site, category, subject)
        VALUES (%s, %s, %s, %s)
        ON DUPLICATE KEY UPDATE category=VALUES(category), subject=VALUES(subject)
        """,
        (key, site, category, (post.get("subject") or "")[:256]),
    )


def upsert_schedule(cur, row: dict) -> None:
    cur.execute(
        """
        INSERT INTO game_schedule
        (game, schedule_type, title, subtitle, start_at, end_at, detail, tags, source_post_id, is_active)
        VALUES ('hsr', %s, %s, %s, %s, %s, %s, %s, %s, 1)
        ON DUPLICATE KEY UPDATE
          subtitle=VALUES(subtitle), end_at=VALUES(end_at), detail=VALUES(detail),
          tags=VALUES(tags), source_post_id=VALUES(source_post_id), is_active=1
        """,
        (
            row["schedule_type"], row["title"], row.get("subtitle") or "",
            row["start_at"], row["end_at"], row.get("detail") or "",
            row.get("tags") or "", row.get("source_post_id"),
        ),
    )


def upsert_abyss(cur, row: dict) -> None:
    if row.get("is_current") and row["mode"] in ("混沌回忆", "虚构叙事"):
        cur.execute(
            "UPDATE abyss_rotation SET is_current = 0 WHERE game = 'hsr' AND mode = %s",
            (row["mode"],),
        )
    cur.execute(
        """
        INSERT INTO abyss_rotation
        (game, mode, period_label, start_at, end_at, floor_buff, enemy_info,
         recommended_tags, source_post_id, is_current)
        VALUES ('hsr', %s, %s, %s, %s, %s, %s, %s, %s, %s)
        ON DUPLICATE KEY UPDATE
          end_at=VALUES(end_at), floor_buff=VALUES(floor_buff),
          enemy_info=VALUES(enemy_info), recommended_tags=VALUES(recommended_tags),
          source_post_id=VALUES(source_post_id), is_current=VALUES(is_current)
        """,
        (
            row["mode"], row["period_label"], row["start_at"], row["end_at"],
            row["floor_buff"], row.get("enemy_info") or "", row.get("recommended_tags") or "",
            row.get("source_post_id"), 1 if row.get("is_current") else 0,
        ),
    )


def upsert_dungeon(cur, row: dict) -> None:
    row["dungeon_type"] = _normalize_dungeon_type(row["dungeon_type"])
    if row["dungeon_type"] in DEPRECATED_DUNGEON_TYPES:
        return
    cur.execute(
        """
        INSERT INTO endgame_dungeon
        (dungeon_type, level_no, boss_name, weakness_element, weakness_path,
         key_mechanic, recommended_team_tags, notes, source_post_id, is_active)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, 1)
        ON DUPLICATE KEY UPDATE
          weakness_element=VALUES(weakness_element), weakness_path=VALUES(weakness_path),
          key_mechanic=VALUES(key_mechanic), recommended_team_tags=VALUES(recommended_team_tags),
          notes=VALUES(notes), source_post_id=VALUES(source_post_id), is_active=1
        """,
        (
            row["dungeon_type"], row["level_no"], row["boss_name"],
            row["weakness_element"], row.get("weakness_path") or "",
            row["key_mechanic"], row.get("recommended_team_tags") or "",
            row.get("notes") or "", row.get("source_post_id"),
        ),
    )


def deactivate_deprecated(cur) -> None:
    cur.execute(
        "UPDATE endgame_dungeon SET is_active = 0 WHERE dungeon_type IN (%s, %s)",
        DEPRECATED_DUNGEON_TYPES,
    )
    try:
        cur.execute(
            "DELETE FROM endgame_dungeon WHERE dungeon_type IN (%s, %s)",
            DEPRECATED_DUNGEON_TYPES,
        )
    except Exception:
        pass


def _search_mihoyo(wiki: MihoyoWikiCrawler, keyword: str, limit: int) -> list[dict]:
    posts = wiki.try_search_posts(keyword, page_size=min(limit, 20), max_pages=3)
    seen = set()
    out = []
    for p in posts:
        pid = p.get("post_id")
        if not pid or pid in seen:
            continue
        seen.add(pid)
        out.append({**p, "source_site": "mihoyo"})
        if len(out) >= limit:
            break
    return out


def _fetch_mihoyo_full(wiki: MihoyoWikiCrawler, item: dict) -> dict | None:
    full = wiki.get_post_full(item["post_id"])
    if full:
        full["source_site"] = "mihoyo"
    return full


def sync_all(
    wiki: MihoyoWikiCrawler,
    bwiki: BWikiSearchClient | None,
    *,
    per_query: int = 3,
    sources: set[str] | None = None,
    dry_run: bool = False,
) -> dict[str, int]:
    sources = sources or {"mihoyo", "bwiki"}
    stats = {"schedule": 0, "abyss": 0, "dungeon": 0, "skipped": 0, "errors": 0}

    if pymysql is None and not dry_run:
        raise SystemExit("pip install pymysql")

    conn = None if dry_run else pymysql.connect(**as_pymysql_kwargs())
    try:
        cur = conn.cursor() if conn else None
        if cur:
            deactivate_deprecated(cur)

        def ingest(post: dict, category: str, parser_fn: Callable, upsert_fn: Callable, type_arg: str) -> None:
            key = _source_key(post)
            if cur and _already_synced(cur, key):
                stats["skipped"] += 1
                return
            row = parser_fn(post, type_arg)
            if not row:
                stats["skipped"] += 1
                return
            if dry_run:
                print(f"[{category}|{post.get('source_site')}] {post.get('subject', '')[:60]}")
                print(json.dumps(row, ensure_ascii=False, indent=2)[:1200])
            else:
                upsert_fn(cur, row)
                _log_sync(cur, post, category)
            stats[category] += 1

        def run_queries(queries, category, parser, upsert, search_kw_fn):
            for type_arg, kw in queries:
                print(f"\n[search] {category} | {kw}")
                items: list[dict] = []
                if "mihoyo" in sources:
                    items.extend(_search_mihoyo(wiki, kw, per_query))
                if "bwiki" in sources and bwiki:
                    for hit in bwiki.search(kw, limit=per_query):
                        full = bwiki.fetch_page(hit["page_title"])
                        if full:
                            items.append(full)
                for item in items:
                    if item.get("source_site") == "mihoyo" and "post_id" in item and not item.get("content"):
                        full = _fetch_mihoyo_full(wiki, item)
                        if not full:
                            stats["errors"] += 1
                            continue
                        item = full
                    ingest(item, category, parser, upsert, type_arg)

        run_queries(SCHEDULE_QUERIES, "schedule", _heuristic_schedule, upsert_schedule, "")
        run_queries(ABYSS_QUERIES, "abyss", _heuristic_abyss_fixed, upsert_abyss, "")
        run_queries(DUNGEON_QUERIES, "dungeon", _heuristic_dungeon, upsert_dungeon, "")

        if "bwiki" in sources and bwiki:
            print("\n[bwiki] priority pages")
            for dtype, page_title in BWKI_PRIORITY_PAGES:
                full = bwiki.fetch_page(page_title)
                if not full:
                    stats["errors"] += 1
                    continue
                ingest(full, "dungeon", _heuristic_dungeon, upsert_dungeon, dtype)

        if conn:
            conn.commit()
    finally:
        if conn:
            conn.close()
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="米游社 + BWiki -> MySQL")
    parser.add_argument("--per-query", type=int, default=3)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--source", choices=("both", "mihoyo", "bwiki"), default="both")
    parser.add_argument("--cookie", default="")
    args = parser.parse_args()

    sources = {"mihoyo", "bwiki"} if args.source == "both" else {args.source}
    cookie = args.cookie or load_cookie()
    wiki = MihoyoWikiCrawler(cookie=cookie)
    bwiki = BWikiSearchClient() if "bwiki" in sources else None

    if "mihoyo" in sources and not cookie:
        print("[warn] no mihoyo cookie; search may still work for some keywords")

    print(f"[db] target: {DB_HOST} / {DB_NAME} | sources: {sorted(sources)}")
    stats = sync_all(wiki, bwiki, per_query=args.per_query, sources=sources, dry_run=args.dry_run)
    print(
        f"\n[done] schedule={stats['schedule']} abyss={stats['abyss']} "
        f"dungeon={stats['dungeon']} skipped={stats['skipped']} errors={stats['errors']}"
    )


if __name__ == "__main__":
    main()
