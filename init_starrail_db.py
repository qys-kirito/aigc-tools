# -*- coding: utf-8 -*-
"""在远程 MySQL 初始化 starrail_assistant 库表。"""
from __future__ import annotations

import argparse
from pathlib import Path

try:
    import pymysql
except ImportError:
    pymysql = None  # type: ignore

from db_config import DB_HOST, DB_NAME, DB_PASSWORD, DB_PORT, DB_USER, as_pymysql_kwargs

SCHEMA_FILE = Path(__file__).with_name("starrail_assistant_schema.sql")
MIGRATE_FILE = Path(__file__).with_name("starrail_migrate_dungeon_types.sql")
SEED_FILES = [
    Path(__file__).with_name("starrail_schedule.sql"),
    Path(__file__).with_name("starrail_endgame_dungeon.sql"),
]


def _split_sql(text: str) -> list[str]:
    statements = []
    buf: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("--"):
            continue
        buf.append(line)
        if stripped.endswith(";"):
            stmt = "\n".join(buf).strip()
            if stmt:
                statements.append(stmt)
            buf = []
    tail = "\n".join(buf).strip()
    if tail:
        statements.append(tail)
    return statements


def run_sql_file(conn, path: Path, skip_create_db: bool = False) -> int:
    sql = path.read_text(encoding="utf-8")
    count = 0
    with conn.cursor() as cur:
        for stmt in _split_sql(sql):
            upper = stmt.upper()
            if skip_create_db and upper.startswith("CREATE DATABASE"):
                continue
            if skip_create_db and upper.startswith("USE "):
                continue
            cur.execute(stmt)
            count += 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", action="store_true", help="额外导入 schedule/dungeon 示例种子数据")
    parser.add_argument("--host", default=DB_HOST)
    parser.add_argument("--port", type=int, default=DB_PORT)
    parser.add_argument("--user", default=DB_USER)
    parser.add_argument("--password", default=DB_PASSWORD)
    args = parser.parse_args()

    if pymysql is None:
        raise SystemExit("请先安装：pip install pymysql")

    if not SCHEMA_FILE.exists():
        raise SystemExit(f"缺少 schema 文件：{SCHEMA_FILE}")

    print(f"[init] 连接 MySQL {args.host}:{args.port} ...")
    conn = pymysql.connect(
        host=args.host,
        port=args.port,
        user=args.user,
        password=args.password,
        charset="utf8mb4",
        autocommit=True,
    )
    try:
        n = run_sql_file(conn, SCHEMA_FILE, skip_create_db=False)
        print(f"[ok] schema 执行 {n} 条语句 -> 库 {DB_NAME}")

        conn.select_db(DB_NAME)
        if MIGRATE_FILE.exists():
            mn = run_sql_file(conn, MIGRATE_FILE, skip_create_db=True)
            print(f"[ok] migrate {MIGRATE_FILE.name} {mn} statements")
        if args.seed:
            for seed in SEED_FILES:
                if not seed.exists():
                    print(f"[warn] 跳过不存在的种子文件：{seed}")
                    continue
                sn = run_sql_file(conn, seed, skip_create_db=True)
                print(f"[ok] 种子 {seed.name} 执行 {sn} 条")
    finally:
        conn.close()

    print(f"[done] Dify Workflow db_host 请设为：{args.host}")


if __name__ == "__main__":
    main()
