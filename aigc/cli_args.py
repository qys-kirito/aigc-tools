"""命令行参数定义（不加载 torch，所以 -h 也能很快出来）。

改这里常见用途：
  - 给 local-generate / tag / cloud-generate 加新参数
      → 这里加 argparse，再在 AIGC_Unified.main() 里接上逻辑
  - 改子命令名字或 help 文案
      → 只影响 `python AIGC_Unified.py -h` 的说明

真正执行仍在 AIGC_Unified.main()；本文件只管「怎么解析 argv」。
"""

from __future__ import annotations

import argparse


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="AIGC 综合工具：本地 SD / WD Tagger / 云端生图",
    )
    parser.add_argument(
        "--menu",
        action="store_true",
        help="强制进入交互主菜单（默认无子命令时也是菜单）",
    )
    sub = parser.add_subparsers(dest="command")

    # JSON 预设一键生图（不进问答菜单）
    local = sub.add_parser("local-generate", help="使用 JSON 预设非交互本地生图")
    local.add_argument("--config", required=True, help="GenerationConfig JSON 路径")
    local.add_argument("--prompt", default=None, help="覆盖预设中的提示词")
    local.add_argument("--seed", type=int, default=None, help="覆盖预设种子")
    local.add_argument("--batch-count", type=int, default=None, help="覆盖批量数量")

    batch = sub.add_parser("batch-folder", help="进入文件夹批量交互流程")
    batch.add_argument(
        "--yes",
        action="store_true",
        help="预留：跳过最终确认（当前仍进入交互选参）",
    )

    tag = sub.add_parser("tag", help="WD 1.4 Tagger 交互打标")
    tag.add_argument("--image", default=None, help="图片路径（省略则交互询问）")

    batch_tag = sub.add_parser(
        "batch-tag",
        help="批量 WD 打标：文件夹内图片 → 同名 .txt（Kohya caption）",
    )
    batch_tag.add_argument(
        "--folder",
        required=True,
        help="图片文件夹路径（.txt 写在同目录）",
    )
    batch_tag.add_argument(
        "--model",
        default=None,
        help="WD 模型名（不含扩展名；默认优先 wd-v1-4-moat-tagger-v2）",
    )
    batch_tag.add_argument(
        "--threshold",
        type=float,
        default=0.35,
        help="一般标签阈值（默认 0.35）",
    )
    batch_tag.add_argument(
        "--character-threshold",
        type=float,
        default=0.50,
        help="角色标签阈值（默认 0.50）",
    )
    batch_tag.add_argument(
        "--trigger",
        default="",
        help="触发词，写入 caption 开头（如 sandrone；空则不加）",
    )
    batch_tag.add_argument(
        "--overwrite",
        action="store_true",
        help="覆盖已存在的同名 .txt（默认跳过）",
    )

    cloud = sub.add_parser("cloud-generate", help="百炼云端生图交互流程")
    cloud.add_argument("--prompt", default=None, help="提示词（省略则交互询问）")

    return parser
