# ControlNet 可控生成 Demo（桑多涅）

展示角色 LoRA 与可控生成结合：线稿 / 姿态约束构图，再叠角色 LoRA——不只是盲抽卡。

## 状态

**待训完再做。** 建议最少做一个；有时间两个都做。

### 方案 A · Lineart Anime

1. 准备线稿控制图  
2. `AIGC_Unified.py`：ControlNet `Lineart Anime`，scale 约 `0.7`  
3. 加载 `sandrone` LoRA（权重可先 0.8）  
4. 底模尽量与训练同系；落盘：

| 文件 | 内容 |
|------|------|
| `controlnet_lineart_input_web.jpg` | 线稿 |
| `controlnet_lineart_preprocess_web.jpg` | 预处理预览 |
| `controlnet_lineart_output_web.jpg` | 成图 |
| `controlnet_lineart.txt` | 参数（模板见下） |

### 方案 B · OpenPose

同上，ControlNet 换 `OpenPose`，scale 约 `0.75`。落盘 `controlnet_openpose_*`。

## 参数模板

```
提示词: sandrone, 1girl, solo, ...（可与 A/B 相近，可改动作）
负面词: EasyNegative, badhandv4, blurry, ugly, deformed, EasyNegativeV2
模型: 【与训练同系或写明差异】
VAE: 【待填】
LoRA: sandrone.safetensors (权重=0.8)
ControlNet: Lineart Anime 或 OpenPose
ControlNet scale: 0.7 / 0.75
种子: 【固定】
采样器: DPMSolverMultistep
步数: 20
CFG: 7.0
分辨率: 768x1024
```

游戏向作品集更吃「给定姿势/线稿还能认出是桑多涅」这一句。
