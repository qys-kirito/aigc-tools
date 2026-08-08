# 神里绫华 LoRA

角色一致性 LoRA（触发词 `kamisato ayaka`）的训练记录、公平对比与可控生成 Demo。  
另一个角色桑多涅见 [`../sandrone/`](../sandrone/README.md)。

## 文档

| 文档 | 内容 |
|------|------|
| [training_notes.md](training_notes.md) | 训练卡片：底模、超参、数据集（来自权重 `ss_*` 元数据） |
| [fair_ab_checklist.md](fair_ab_checklist.md) | 公平对比方法：同 Prompt/Seed 开闭 LoRA |
| [controlnet_checklist.md](controlnet_checklist.md) | ControlNet 可控生成 Demo（Lineart / OpenPose） |
| [eval_sheet.md](eval_sheet.md) / [eval_sheet_v2.md](eval_sheet_v2.md) | 多 Prompt 一致性评测（oukaStar 推理，v2 为重看修订） |
| [eval_sheet_animefull.md](eval_sheet_animefull.md) | 同 Prompt 换训练底模 `animefull-latest` 推理对照 |
| [retrain_guide.md](retrain_guide.md) | 下一轮迭代方案 |
| [fix_checklist.md](fix_checklist.md) | 出图质检与后期修复规范 |

## 成品图

| 文件 | 说明 |
|------|------|
| `ayaka_without_lora_web.jpg` / `ayaka_with_lora_web.jpg` | 公平 A/B（无 / 有 LoRA，权重 0.5） |
| `ayaka_*.txt` | 生成参数（两轮除 LoRA 行外完全一致） |
| `controlnet_lineart_*_web.jpg` | Lineart Anime：线稿输入 / 预处理 / 成图 |
| `controlnet_openpose_*_web.jpg` | OpenPose：参考图 / 骨架 / 成图 |
| `controlnet_*.txt` | ControlNet 参数 |

## 公平 A/B（LoRA 开 / 关）

| 无 LoRA | 有 LoRA（权重 0.5） |
|---------|---------------------|
| ![无](ayaka_without_lora_web.jpg) | ![有](ayaka_with_lora_web.jpg) |

底模 `oukaStar` + VAE `animevae`，Seed `4165327690`，其余参数两轮完全一致。  
无 LoRA 偏「通用蓝发少女」，有 LoRA 更贴近绫华立绘的发型、服装与气质。详见 [`fair_ab_checklist.md`](fair_ab_checklist.md)。

## ControlNet Demo

### Lineart Anime

| 线稿输入 | 预处理预览 | 成图 |
|----------|------------|------|
| ![input](controlnet_lineart_input_web.jpg) | ![preprocess](controlnet_lineart_preprocess_web.jpg) | ![output](controlnet_lineart_output_web.jpg) |

### OpenPose

| 参考图 | 骨架预览 | 成图 |
|--------|----------|------|
| ![input](controlnet_openpose_input_web.jpg) | ![skeleton](controlnet_openpose_skeleton_web.jpg) | ![output](controlnet_openpose_output_web.jpg) |

参数见对应 `.txt`，方法见 [`controlnet_checklist.md`](controlnet_checklist.md)。

## 概要

- **训练**：Kohya / sd-scripts，底模 `animefull-latest.ckpt`，约 114 张三皮混训，dim 128 / alpha 64，1350 steps
- **验证**：同底模 / Prompt / Seed 开闭 LoRA；当前交付用 `oukaStar + animevae`（权重 0.5），理想推理底模仍为训练同款 `animefull-latest`
- **可控推理**：Lineart Anime 与 OpenPose 均已交付；推理推荐 `anything-v5` + `animevae`（与训练底模同系）
- **工程**：推理与评测均通过仓库根目录 `AIGC_Unified.py` 完成
