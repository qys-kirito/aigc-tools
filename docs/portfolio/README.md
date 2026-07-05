# 作品集说明

本目录用于存放 **可公开** 的 AIGC 效果展示，便于 GitHub / 简历链接。

## 当前文件

| 文件 | 说明 |
|------|------|
| `ayaka_without_lora.png` | 同一底模 anything-v5，**未加载 LoRA** |
| `ayaka_with_lora.png` | 加载 `kamisato ayaka.safetensors`，权重 1.0 |
| `*.txt` | 对应生成参数（Prompt、种子、采样器） |

## 面试可讲要点

1. LoRA 在阿里云 PAI + Kohya_ss 上训练，数据集 28 张  
2. 触发词：`kamisato ayaka`  
3. 对比验证：开/关 LoRA 角色特征差异明显  
4. 完整推理管线见项目根目录 `AIGC_Unified.py`

## 可自行补充

- 更多角度/服装的 LoRA 出图  
- ControlNet 线稿/姿态控制对比  
- Dify 电商工作流截图（另存为 `dify_ecommerce_workflow.png`）
