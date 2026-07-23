"""随机种子与输出文件名编号。

改这里常见用途：
  - resolve_seed / next_batch_seed
      → -1 随机还是固定种子递增；影响「同参能否复现」
  - next_output_index / build_output_paths
      → 输出叫 img_1.png、img_2.png… 怎么避开已有文件不覆盖

批量文件夹模式另有自己的 `{源图名}_gen_{n}.png` 命名，不走这里。
"""

from __future__ import annotations

import os
import random

MAX_SEED = 2**32 - 1


def random_seed() -> int:
    return random.randint(0, MAX_SEED)


def resolve_seed(seed: int) -> int:
    """交互里填的种子：-1 抽一个随机数并打印，否则原样返回。"""
    if seed == -1:
        seed = random_seed()
        print(f" 使用随机种子: {seed}")
    else:
        print(f" 使用指定种子: {seed}")
    return seed


def next_batch_seed(base_seed: int, batch_index: int, use_random: bool) -> int:
    """同一批第 N 张用哪个种子。

    use_random=True：每张独立随机；
    False：base_seed、base_seed+1、base_seed+2… 便于网格对比。
    """
    if use_random:
        return random_seed()
    return base_seed + batch_index


def next_output_index(directory: str, name: str, ext: str) -> int:
    """扫描目录里已有 `{name}_{数字}{ext}`，返回下一个可用序号。"""
    if not os.path.isdir(directory):
        return 1

    max_index = 0
    prefix = f"{name}_"
    for filename in os.listdir(directory):
        if not filename.startswith(prefix) or not filename.endswith(ext):
            continue
        suffix = filename[len(prefix) : -len(ext)]
        if suffix.isdigit():
            max_index = max(max_index, int(suffix))
    return max_index + 1


def build_output_paths(base_path: str, count: int) -> list[str]:
    """按 OUTPUT_NAME 生成一批不覆盖旧图的路径，如 img_3.png、img_4.png。"""
    directory = os.path.dirname(base_path)
    name, ext = os.path.splitext(os.path.basename(base_path))
    start_index = next_output_index(directory, name, ext)
    return [
        os.path.join(directory, f"{name}_{start_index + i}{ext}")
        for i in range(count)
    ]
