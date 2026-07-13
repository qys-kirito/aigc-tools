# 作品集说明

本目录存放 **可公开** 的 AIGC 效果与可复现参数。

## 文档

| 文档 | 用途 |
|------|------|
| [training_notes.md](training_notes.md) | LoRA 训练记录（超参、实验） |
| [fair_ab_checklist.md](fair_ab_checklist.md) | 同 Prompt/Seed 开闭 LoRA |
| [controlnet_checklist.md](controlnet_checklist.md) | ControlNet 可控生成 Demo |
| [retrain_guide.md](retrain_guide.md) | 重训参考 |
| [eval_sheet.md](eval_sheet.md) | 一致性评测表模板 |

## 文件

| 文件 | 说明 |
|------|------|
| `ayaka_without_lora_web.jpg` | 无 LoRA |
| `ayaka_with_lora_web.jpg` | 有 LoRA，权重 1.0 |
| `ayaka_*.txt` | 生成参数（目标：除 LoRA 行外一致） |
| `controlnet_lineart.txt` | ControlNet 参数占位；出图后补 `*_web.jpg` |

原始大图 `*.png` 默认 gitignore；对外使用 `*_web.jpg`。

## 要点

1. LoRA：PAI + Kohya，触发词 `kamisato ayaka`，数据集 28 张起步  
2. 验证：同底模 / Prompt / Seed，仅开关 LoRA  
3. 推理工程：仓库根目录 `AIGC_Unified.py`
