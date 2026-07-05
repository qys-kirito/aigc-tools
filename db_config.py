# -*- coding: utf-8 -*-
"""MySQL 连接配置（Dify Workflow / 同步脚本共用）。"""
import os

try:
    import config  # noqa: F401 — 加载 .env
except ImportError:
    pass

DB_HOST = os.environ.get("STARAIL_DB_HOST", os.environ.get("DB_HOST", "192.168.34.21"))
DB_PORT = int(os.environ.get("STARAIL_DB_PORT", os.environ.get("DB_PORT", "3306")))
DB_USER = os.environ.get("STARAIL_DB_USER", os.environ.get("DB_USER", "root"))
DB_PASSWORD = os.environ.get("STARAIL_DB_PASSWORD", os.environ.get("DB_PASSWORD", "123456"))
DB_NAME = os.environ.get("STARAIL_DB_NAME", os.environ.get("DB_NAME", "starrail_assistant"))
DB_CHARSET = os.environ.get("STARAIL_DB_CHARSET", "utf8mb4")

DB_PROPERTIES = os.environ.get(
    "STARAIL_DB_PROPERTIES",
    "charset=utf8mb4&collation=utf8mb4_0900_ai_ci",
)


def as_pymysql_kwargs() -> dict:
    return {
        "host": DB_HOST,
        "port": DB_PORT,
        "user": DB_USER,
        "password": DB_PASSWORD,
        "database": DB_NAME,
        "charset": DB_CHARSET,
    }
