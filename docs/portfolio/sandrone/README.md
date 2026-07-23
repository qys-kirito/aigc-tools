# 木偶桑多涅 LoRA（Sandrone）

本目录是桑多涅作品集分册。绫华见 [`../ayaka/`](../ayaka/README.md)。

跟绫华那套同一套写法：先把**数据与计划参数**记清楚，训完再补真实超参、公平 A/B、ControlNet。

## 文档

| 文档 | 用途 |
|------|------|
| [training_notes.md](training_notes.md) | 训练卡片（已填数据；超参等训完回填） |
| [fair_ab_checklist.md](fair_ab_checklist.md) | 同 Prompt/Seed 开闭 LoRA |
| [controlnet_checklist.md](controlnet_checklist.md) | 线稿 / 姿态可控 Demo |
| [eval_sheet.md](eval_sheet.md) | 一致性打分表 |

## 当前进度

| 项 | 状态 |
|----|------|
| 数据准备（筛图、去 logo、768×1024） | 已完成 |
| WD1.4 打标 + 冗余清理 | 已完成 |
| Kohya 训练 | 待你跑 |
| 公平 A/B 出图 | 待训完补 |
| ControlNet Demo | 待训完补 |

数据根目录：`F:\AItrain_data`

| 文件夹 | repeats | 张数 | 内容 |
|--------|---------|------|------|
| `12_sandrone` | 12 | 59 | 游戏截图 + 少量黑底 3D 展示 |
| `5_sandrone art` | 5 | 14 | 二创插画（低权重，防画风盖过模组脸） |

折合约 **778 张/epoch**（59×12 + 14×5）。触发词：`sandrone`。

## 公平 A/B（训完后贴图）

| 无 LoRA | 有 LoRA |
|---------|---------|
| ![无](sandrone_without_lora_web.jpg) | ![有](sandrone_with_lora_web.jpg) |

参数见 `sandrone_without_lora.txt` / `sandrone_with_lora.txt`（模板已放好，出图后改数字）。

## ControlNet（训完后贴图）

### Lineart / OpenPose

占位：`controlnet_*_web.jpg` + 对应 `.txt`。清单见 [controlnet_checklist.md](controlnet_checklist.md)。

## 要点（先记住这三条）

1. 触发词 `sandrone` 放 caption 开头；Kohya 开 `keep_tokens=1`
2. 验收必须**同底模、同 Prompt、同 Seed**，只开关 LoRA
3. 推理尽量用**训练同款底模**；换 Anything / AnyOrangeMix 也能看，但要在笔记里写明「训 ≠ 推」
