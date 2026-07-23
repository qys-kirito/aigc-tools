# 神里绫华 LoRA（kamisato ayaka）

本目录是绫华作品集分册（训练记录、公平 A/B、ControlNet）。桑多涅见 [`../sandrone/`](../sandrone/README.md)。

## 文档

| 文档 | 用途 |
|------|------|
| [training_notes.md](training_notes.md) | LoRA 训练记录（超参、实验） |
| [fair_ab_checklist.md](fair_ab_checklist.md) | 同 Prompt/Seed 开闭 LoRA |
| [controlnet_checklist.md](controlnet_checklist.md) | ControlNet 可控生成 Demo |
| [retrain_guide.md](retrain_guide.md) | 重训参考 |
| [eval_sheet.md](eval_sheet.md) | 一致性评测表模板 |
| [fix_checklist.md](fix_checklist.md) | 成图瑕疵修复清单 |

## 文件

| 文件 | 说明 |
|------|------|
| `ayaka_without_lora_web.jpg` / `ayaka_with_lora_web.jpg` | 公平 A/B（无 / 有 LoRA，权重 0.5） |
| `ayaka_*.txt` | 生成参数（除 LoRA 行外一致） |
| `controlnet_lineart_*_web.jpg` | 方案 A：线稿输入 / 预处理预览 / 成图 |
| `controlnet_lineart.txt` | 方案 A 参数 |
| `controlnet_openpose_*_web.jpg` | 方案 B：参考图 / 骨架预览 / 成图 |
| `controlnet_openpose.txt` | 方案 B 参数 |

原始大图 `*.png` 默认 gitignore；对外用 `*_web.jpg`。

## 公平 A/B（LoRA 开 / 关）

| 无 LoRA | 有 LoRA（权重 0.5） |
|---------|---------------------|
| ![无](ayaka_without_lora_web.jpg) | ![有](ayaka_with_lora_web.jpg) |

底模 `oukaStar` + VAE `animevae`，Seed `4165327690`。参数见 `ayaka_*.txt`；清单见 [`fair_ab_checklist.md`](fair_ab_checklist.md)。

## ControlNet Demo

### 方案 A · Lineart Anime

| 线稿输入 | 预处理预览 | 成图 |
|----------|------------|------|
| ![input](controlnet_lineart_input_web.jpg) | ![preprocess](controlnet_lineart_preprocess_web.jpg) | ![output](controlnet_lineart_output_web.jpg) |

参数见 [`controlnet_lineart.txt`](controlnet_lineart.txt)。

### 方案 B · OpenPose

| 参考图 | 骨架预览 | 成图 |
|--------|----------|------|
| ![input](controlnet_openpose_input_web.jpg) | ![skeleton](controlnet_openpose_skeleton_web.jpg) | ![output](controlnet_openpose_output_web.jpg) |

参数见 [`controlnet_openpose.txt`](controlnet_openpose.txt)。清单见 [`controlnet_checklist.md`](controlnet_checklist.md)。

## 要点

1. LoRA：Kohya，触发词 `kamisato ayaka`；训练底模 `animefull-latest`，约 114 张三皮混训（见 training_notes）
2. 验证：同底模 / Prompt / Seed，仅开关 LoRA（当前交付：oukaStar + animevae，权重 0.5；理想底模仍为训练同款 animefull）
3. 可控推理：Lineart Anime 与 OpenPose 均已交付；推理推荐 `anything-v5` + `animevae`
4. 推理工程：仓库根目录 `AIGC_Unified.py`
