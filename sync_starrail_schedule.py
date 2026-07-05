# -*- coding: utf-8 -*-
"""
崩铁版本资讯表维护脚本。
用法：
  1. 编辑同目录 schedule_data.csv 后执行：python sync_starrail_schedule.py
  2. 或仅打印 SQL：python sync_starrail_schedule.py --dry-run

CSV 统一列（按 table 列区分写入哪张表）：
  table,schedule_type,title,subtitle,start_at,end_at,detail,tags,is_active,
  mode,period_label,floor_buff,enemy_info,recommended_tags,is_current

  game_schedule 行：填 schedule_type~is_active，深渊列留空
  abyss_rotation 行：填 mode~is_current，日程列留空
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

try:
    import pymysql
except ImportError:
    pymysql = None  # type: ignore

from db_config import DB_HOST, DB_NAME, DB_PASSWORD, DB_PROPERTIES, as_pymysql_kwargs

CSV_PATH = Path(__file__).with_name("schedule_data.csv")

DB_CONFIG = as_pymysql_kwargs()


def load_rows(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"请先创建 {path}，可参考脚本内示例行")
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def upsert_schedule(cur, row: dict) -> None:
    cur.execute(
        """
        INSERT INTO game_schedule
        (game, schedule_type, title, subtitle, start_at, end_at, detail, tags, is_active)
        VALUES ('hsr', %s, %s, %s, %s, %s, %s, %s, %s)
        ON DUPLICATE KEY UPDATE
          subtitle=VALUES(subtitle), start_at=VALUES(start_at), end_at=VALUES(end_at),
          detail=VALUES(detail), tags=VALUES(tags), is_active=VALUES(is_active)
        """,
        (
            row["schedule_type"],
            row["title"],
            row.get("subtitle") or "",
            row["start_at"],
            row["end_at"],
            row.get("detail") or "",
            row.get("tags") or "",
            1 if str(row.get("is_active", "1")).strip() in ("1", "true", "True") else 0,
        ),
    )


def upsert_abyss(cur, row: dict) -> None:
    is_current = str(row.get("is_current", "0")).strip() in ("1", "true", "True")
    if is_current:
        cur.execute(
            "UPDATE abyss_rotation SET is_current = 0 WHERE game = 'hsr' AND mode = %s",
            (row["mode"],),
        )
    cur.execute(
        """
        INSERT INTO abyss_rotation
        (game, mode, period_label, start_at, end_at, floor_buff, enemy_info, recommended_tags, is_current)
        VALUES ('hsr', %s, %s, %s, %s, %s, %s, %s, %s)
        """,
        (
            row["mode"],
            row["period_label"],
            row["start_at"],
            row["end_at"],
            row["floor_buff"],
            row.get("enemy_info") or "",
            row.get("recommended_tags") or "",
            is_current,
        ),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default=str(CSV_PATH))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    rows = load_rows(Path(args.csv))
    if args.dry_run:
        for r in rows:
            print(r)
        print(f"共 {len(rows)} 行（未写入数据库）")
        return

    if pymysql is None:
        raise SystemExit("请先安装：pip install pymysql")

    conn = pymysql.connect(**DB_CONFIG)
    try:
        with conn.cursor() as cur:
            for row in rows:
                table = row.get("table", "").strip()
                if table == "game_schedule":
                    upsert_schedule(cur, row)
                elif table == "abyss_rotation":
                    upsert_abyss(cur, row)
                else:
                    raise ValueError(f"未知 table: {table}")
        conn.commit()
        print(f"已同步 {len(rows)} 行到 {DB_CONFIG['database']}")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
