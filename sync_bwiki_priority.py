# -*- coding: utf-8 -*-
"""单独抓 BWiki 官方/一览页写入 MySQL（异相仲裁/末日幻影/混沌/虚构）。

每次写入立即 commit，避免长事务死锁。
"""
from __future__ import annotations

import re
from pathlib import Path

try:
    import pymysql
except ImportError:
    pymysql = None

from crawler import BWikiBaseCrawler
from db_config import as_pymysql_kwargs
from sync_starrail_db import (
    BWKI_PRIORITY_PAGES,
    _heuristic_dungeon,
    _source_key,
    _normalize_dungeon_type,
    DEPRECATED_DUNGEON_TYPES,
)

BWKI = BWikiBaseCrawler()


def fetch(title: str) -> dict | None:
    from urllib.parse import quote
    path = "/" + quote(title.replace(" ", "_"), safe="/")
    soup = BWKI._fetch_page(path)
    if not soup:
        return None
    title_el = soup.select_one("#firstHeading") or soup.select_one("h1")
    real_title = title_el.get_text(strip=True) if title_el else title
    content = soup.select_one("#mw-content-text") or soup.select_one(".mw-parser-output")
    if not content:
        return None
    for tag in content.select("script, style, .navbox, .toc, table.navbox"):
        tag.decompose()
    text = content.get_text("\n", strip=True)
    return {
        "post_id": f"bwiki:{title}",
        "subject": real_title,
        "content": text,
        "structured_content": "",
        "source_site": "bwiki",
        "page_title": title,
    }


def main() -> None:
    if pymysql is None:
        raise SystemExit("pip install pymysql")
    conn = pymysql.connect(**as_pymysql_kwargs(), autocommit=True)
    n_ok = n_skip = n_err = 0
    try:
        cur = conn.cursor()
        cur.execute(
            "DELETE FROM endgame_dungeon WHERE dungeon_type IN (%s, %s)",
            DEPRECATED_DUNGEON_TYPES,
        )
        for dtype, page_title in BWKI_PRIORITY_PAGES:
            print(f"\n[bwiki] {dtype} <- {page_title}")
            post = fetch(page_title)
            if not post:
                print(f"  [warn] fetch failed: {page_title}")
                n_err += 1
                continue
            row = _heuristic_dungeon(post, dtype)
            if not row:
                print(f"  [warn] parse empty: {page_title}")
                n_skip += 1
                continue
            row["dungeon_type"] = _normalize_dungeon_type(row["dungeon_type"])
            if row["dungeon_type"] in DEPRECATED_DUNGEON_TYPES:
                n_skip += 1
                continue
            key = _source_key(post)
            cur.execute("SELECT 1 FROM starrail_sync_log WHERE source_key=%s", (key,))
            if cur.fetchone():
                print(f"  [skip] already synced: {key}")
                n_skip += 1
                continue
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
            cur.execute(
                """
                INSERT INTO starrail_sync_log (source_key, source_site, category, subject)
                VALUES (%s, 'bwiki', 'dungeon', %s)
                ON DUPLICATE KEY UPDATE category=VALUES(category), subject=VALUES(subject)
                """,
                (key, (post.get("subject") or "")[:256]),
            )
            print(f"  [ok] {row['dungeon_type']} | {row['level_no']} | {row['boss_name'][:30]} | mech {len(row['key_mechanic'])}字")
            n_ok += 1
    finally:
        conn.close()
    print(f"\n[done] ok={n_ok} skip={n_skip} err={n_err}")


if __name__ == "__main__":
    main()
