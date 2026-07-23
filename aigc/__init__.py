"""AIGC 工具的可复用核心包（不依赖 torch / diffusers）。

文件分工（改哪里看哪里）：
  settings.py     — 本机模型路径、生成参数结构
  persistence.py  — 图片/参数怎么落盘、批量断点
  geometry.py     — ADetailer 检测框计算
  prompting.py    — CLIP Skip、云端敏感词
  seeds.py        — 随机种子、输出文件名编号
  cli_args.py     — 命令行子命令定义
  local_runner.py — 非交互生图的参数校验入口

真正加载 SD 模型、出图仍在仓库根目录的 AIGC_Unified.py。
"""

from .settings import GenerationConfig, LocalPaths, load_local_paths
from .prompting import resolve_clip_skip, sanitize_prompt, to_diffusers_clip_skip
from .seeds import build_output_paths, next_batch_seed, resolve_seed

__all__ = [
    "GenerationConfig",
    "LocalPaths",
    "load_local_paths",
    "resolve_clip_skip",
    "sanitize_prompt",
    "to_diffusers_clip_skip",
    "build_output_paths",
    "next_batch_seed",
    "resolve_seed",
]
