# 木偶桑多涅 LoRA

角色一致性 LoRA（触发词 `sandrone`）的作品集分册。另一个角色绫华见 [`../ayaka/`](../ayaka/README.md)。

与绫华分册同一套写法：先记录数据与计划参数，训完再补真实超参、公平对比与 ControlNet 出图。

## 文档

| 文档 | 内容 |
|------|------|
| [training_notes.md](training_notes.md) | 训练卡片（当前计划 / 迭代中） |
| [v1_snapshot_training_notes.md](v1_snapshot_training_notes.md) | v1 训练快照（已训完归档） |
| [v1_snapshot_训练参数.txt](v1_snapshot_训练参数.txt) | v1 Kohya 超参原文 |
| [eval_sheet.md](eval_sheet.md) | v1 一致性评测（6 条 + 打分） |
| [retrain.md](retrain.md) | v2 重训方案（对照绫华后的修正） |
| [fair_ab_checklist.md](fair_ab_checklist.md) | 公平对比方法：同 Prompt/Seed 开闭 LoRA |
| [controlnet_checklist.md](controlnet_checklist.md) | 线稿 / 姿态可控 Demo |

## 当前进度

| 项 | 状态 |
|----|------|
| 数据准备（筛图、去 logo、768×1024） | 已完成 |
| WD1.4 打标 + 冗余清理 | 已完成 |
| Kohya 训练（v1） | 已完成，见 v1 snapshot |
| 公平 A/B / 一致性评测（v1） | 已完成，见 `eval_sheet.md` |
| v2 重训 | 方案已定，见 `retrain.md` |
| ControlNet Demo | 待 v2 训完补图 |

## 数据集（v1）

| 文件夹 | repeats | 张数 | 内容 |
|--------|---------|------|------|
| `12_sandrone` | 12 | 59 | 游戏截图 + 少量黑底 3D 展示 |
| `5_sandrone art` | 5 | 14 | 二创插画（低权重，防画风盖过模组脸） |

折合约 **778 张/epoch**（59×12 + 14×5）。触发词：`sandrone`。数据仅本地保存，不入库。

## 公平 A/B（训完后贴图）

| 无 LoRA | 有 LoRA |
|---------|---------|
| ![无](sandrone_without_lora_web.jpg) | ![有](sandrone_with_lora_web.jpg) |

参数见 `sandrone_without_lora.txt` / `sandrone_with_lora.txt`（模板已就位，出图后回填数字）。

## ControlNet（训完后贴图）

Lineart / OpenPose 占位：`controlnet_*_web.jpg` + 对应 `.txt`。方法见 [controlnet_checklist.md](controlnet_checklist.md)。

## 要点

1. 触发词 `sandrone` 放 caption 开头；Kohya 开 `keep_tokens=1`
2. 验收须同底模、同 Prompt、同 Seed，只开关 LoRA
3. 推理尽量用训练同款底模；换 Anything / AnyOrangeMix 也能看，但需在笔记注明「训 ≠ 推」
