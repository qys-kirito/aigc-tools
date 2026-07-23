"""ADetailer 用的检测框几何（人脸 / 手部共用）。

改这里常见用途：
  - clamp_box 里的最小边长 8
      → 太小的框直接丢弃，避免对噪声小框做局部重绘
  - box_iou / nms_boxes
      → 手部多检、重叠框去重；调 iou_thresh / max_keep 影响「修几只手」
  - round_dim
      → 局部重绘分辨率对齐到 8 的倍数（SD UNet 要求）

不负责检测本身；YOLO / MediaPipe 仍在 AIGC_Unified.py。
"""

from __future__ import annotations

Box = tuple[int, int, int, int]


def clamp_box(x1: int, y1: int, x2: int, y2: int, width: int, height: int) -> Box:
    """裁进图像边界；宽或高 < 8 视为无效，返回 (0,0,0,0)。"""
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(width, x2), min(height, y2)
    if x2 - x1 < 8 or y2 - y1 < 8:
        return (0, 0, 0, 0)
    return (x1, y1, x2, y2)


def box_iou(a: Box, b: Box) -> float:
    """两框交并比；NMS 用来判断「是不是同一只手/脸」。"""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def nms_boxes(
    scored_boxes: list[tuple[Box, float]],
    iou_thresh: float,
    max_keep: int,
) -> list[Box]:
    """按置信度做非极大抑制；max_keep 限制最多修几个区域。"""
    ordered = sorted(scored_boxes, key=lambda x: x[1], reverse=True)
    kept: list[tuple[Box, float]] = []
    for box, score in ordered:
        if any(box_iou(box, k[0]) >= iou_thresh for k in kept):
            continue
        kept.append((box, score))
        if len(kept) >= max_keep:
            break
    return [b for b, _ in kept]


def round_dim(value: int, multiple: int = 8) -> int:
    """把裁切边长收到 8 的倍数，避免 img2img 尺寸报错。"""
    return max(multiple, (value // multiple) * multiple)
