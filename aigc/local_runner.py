"""非交互本地生图的薄封装：校验预设、套用 CLI 覆盖项。

改这里常见用途：
  - apply_cli_overrides
      → --prompt / --seed 等命令行覆盖要作用到哪些字段
  - run_local_from_config 的必填检查
      → 缺 model_path / prompt 时提前报错，避免加载完模型才发现

真正出图函数由 AIGC_Unified.aigc_generate_from_config 注入（runner），
本文件故意不 import torch，方便单独测参数逻辑。
"""

from __future__ import annotations

from typing import Any, Callable

from .settings import GenerationConfig


def apply_cli_overrides(cfg: GenerationConfig, args: Any) -> GenerationConfig:
    """把 argparse 结果盖到 GenerationConfig 上（只覆盖显式传入的项）。"""
    data = cfg.to_dict()
    if getattr(args, "prompt", None):
        data["prompt"] = args.prompt
    if getattr(args, "seed", None) is not None:
        data["seed"] = int(args.seed)
    if getattr(args, "batch_count", None) is not None:
        data["batch_count"] = int(args.batch_count)
    return GenerationConfig.from_dict(data)


def run_local_from_config(
    cfg: GenerationConfig,
    *,
    runner: Callable[[GenerationConfig], None],
) -> None:
    """校验后调用 runner(cfg)。runner 由重型模块提供。"""
    if not cfg.model_path:
        raise ValueError("预设缺少 model_path")
    if not cfg.prompt:
        raise ValueError("预设缺少 prompt")
    runner(cfg)
