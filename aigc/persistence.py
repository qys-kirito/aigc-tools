"""图片 / 参数文件的安全落盘，以及批量任务断点记录。

改这里常见用途：
  - atomic_save_image / atomic_write_*
      → 崩溃时不想留下半截坏文件（先写 .tmp 再替换）
  - append_manifest / read_manifest / successful_batch_keys
      → 文件夹批量生图的「跳过已完成项」逻辑
      → 改 manifest 字段名时，读写两边要一起改

被谁用：AIGC_Unified.save_generation_info、batch_generate_from_folder。
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Iterable


def atomic_write_text(path: str | os.PathLike[str], text: str) -> None:
    """写文本 sidecar（如同名 .txt）；中途失败不会覆盖已有好文件。"""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=target.parent
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(temp_name, target)
    except BaseException:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
        raise


def atomic_write_json(path: str | os.PathLike[str], value: Any) -> None:
    """写机器可读参数（同名 .json），便于以后脚本复现。"""
    atomic_write_text(
        path,
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
    )


def atomic_save_image(image: Any, path: str | os.PathLike[str]) -> None:
    """保存 PIL 图：同扩展名临时文件写完再 replace，避免半截 PNG。"""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    suffix = target.suffix or ".png"
    fd, temp_name = tempfile.mkstemp(
        prefix=f".{target.stem}.", suffix=suffix, dir=target.parent
    )
    os.close(fd)
    try:
        image.save(temp_name)
        os.replace(temp_name, target)
    except BaseException:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
        raise


def append_manifest(path: str | os.PathLike[str], record: dict[str, Any]) -> None:
    """往 manifest.jsonl 追加一行；批量跑一张记一张，方便断点续跑。"""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def read_manifest(path: str | os.PathLike[str]) -> list[dict[str, Any]]:
    """读回断点记录；最后一行若因崩溃写坏则跳过。"""
    target = Path(path)
    if not target.is_file():
        return []
    records: list[dict[str, Any]] = []
    lines = target.read_text(encoding="utf-8").splitlines()
    for line_number, raw in enumerate(lines, start=1):
        raw = raw.strip()
        if not raw:
            continue
        try:
            value = json.loads(raw)
        except json.JSONDecodeError:
            if line_number == len(lines):
                break
            raise
        if isinstance(value, dict):
            records.append(value)
    return records


def successful_batch_keys(records: Iterable[dict[str, Any]]) -> set[tuple[str, int]]:
    """从 manifest 抽出已成功的 (源图绝对路径, 第几张) 集合，供批量跳过。"""
    return {
        (os.path.normcase(os.path.abspath(str(item["source_path"]))), int(item["batch_index"]))
        for item in records
        if item.get("status") == "success"
        and item.get("source_path")
        and item.get("batch_index") is not None
    }
