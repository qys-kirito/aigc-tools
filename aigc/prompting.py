"""提示词相关：CLIP Skip 约定、云端敏感词替换。

改这里常见用途：
  - _CLIP_SKIP_2_KEYWORDS
      → 哪些底模文件名自动用 clip_skip=2（动漫/NAI 系）
  - to_diffusers_clip_skip
      → WebUI 数字换成 diffusers 参数；搞错会导致画风飘
  - SENSITIVE_REPLACEMENTS
      → 百炼 API 被绿网拦时，在这里加/改替换词

本地 SD 长 prompt 分块编码仍在 AIGC_Unified.py。
"""

from __future__ import annotations

import os
import re

# 文件名命中任一关键词 → 默认 clip_skip=2
_CLIP_SKIP_2_KEYWORDS = (
    "animefull",
    "novelai",
    "nai-anime",
    "nai_anime",
    "anylora",
    "anything",
    "counterfeit",
)


def resolve_clip_skip(model_path: str | None = None, override: int = 0) -> int:
    """WebUI/Kohya 风格 clip_skip。override>0 时强制用该值（忽略文件名猜测）。"""
    if override and override > 0:
        return int(override)
    name = os.path.basename(model_path or "").lower()
    if any(keyword in name for keyword in _CLIP_SKIP_2_KEYWORDS):
        return 2
    return 1


def to_diffusers_clip_skip(webui_clip_skip: int | None) -> int | None:
    """WebUI clip_skip=2 → diffusers 传 1（取倒数第二层 hidden state）。

    返回 None 表示走模型默认（不传 clip_skip）。
    """
    if webui_clip_skip is None or webui_clip_skip <= 1:
        return None
    return webui_clip_skip - 1


# WD Tagger 常见标签 → 云端相对安全的说法（仅用于 DashScope）
SENSITIVE_REPLACEMENTS = {
    # 身体部位类
    "breasts":       "chest",
    "breast":        "chest",
    "cleavage":      "collar",
    "collarbone":    "shoulder",
    "upper body":    "portrait",
    "midriff":       "waist",
    "navel":         "waist",
    "thighs":        "legs",
    "thigh":         "leg",
    # 表情/动作类
    "parted lips":   "closed mouth",
    "open mouth":    "slightly open mouth",
    "blush":         "rosy cheeks",
    ":o":            "surprised expression",
    "pout":          "serious expression",
    # 服装类
    "see through":   "translucent fabric",
    "wet":           "damp",
    "lingerie":      "elegant dress",
    "underwear":     "casual wear",
    "bikini":        "swimwear outfit",
    "swimsuit":      "sport outfit",
    # 其他
    "nude":          "minimal clothing",
    "naked":         "minimal clothing",
    "topless":       "shirtless",
}


def sanitize_prompt(prompt: str) -> tuple[str, list[str]]:
    """替换可能触发审核的词；返回 (净化后文本, 被替换的原词列表)。"""
    replaced = []
    result = prompt
    # 长词优先，避免 short 词先替换破坏 long 词匹配
    for bad, good in sorted(SENSITIVE_REPLACEMENTS.items(), key=lambda x: -len(x[0])):
        pattern = re.compile(re.escape(bad), re.IGNORECASE)
        if pattern.search(result):
            replaced.append(bad)
            result = pattern.sub(good, result)
    return result, replaced
