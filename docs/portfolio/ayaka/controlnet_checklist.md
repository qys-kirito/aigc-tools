# ControlNet 可控生成 Demo

展示角色 LoRA 与可控推理的结合：用线稿或姿态约束构图，再叠加角色 LoRA，按给定控制信号出概念图——这是游戏管线更需要的能力，而非盲抽卡。

## Demo 概览（二选一即可，本作两个都做）

### 方案 A · Lineart Anime 线稿控制

更贴概念图输入。状态：**已完成**（2026-07-21）

- 控制图：角色线稿
- ControlNet：`Lineart Anime`，scale `0.7`
- 角色 LoRA：`kamisato ayaka`，权重 `0.8`
- 底模：`anything-v5` + 外置 VAE `animevae.pt`（与 LoRA 训练路线匹配，避免 oukaStar 暖色偏色）
- 产出：`controlnet_lineart_input_web.jpg`（线稿）、`controlnet_lineart_preprocess_web.jpg`（预处理）、`controlnet_lineart_output_web.jpg`（成图）、`controlnet_lineart.txt`（参数）

### 方案 B · OpenPose 姿态控制

更贴动作 / 立绘摆姿。状态：**已完成**（2026-07-21）

- 对参考图跑 OpenPose 预处理
- ControlNet：`OpenPose`，scale `0.75`
- 角色 LoRA：`kamisato ayaka`，权重 `0.8`
- 产出：`controlnet_openpose_input_web.jpg`（参考图）、`controlnet_openpose_skeleton_web.jpg`（骨架）、`controlnet_openpose_output_web.jpg`（成图）、`controlnet_openpose.txt`（参数）

## 参数记录格式（`controlnet_*.txt`）

```
提示词: [与公平 A/B 可相同或略改动作描述]
负面词: EasyNegative,badhandv4, blurry, ugly, deformed,EasyNegativeV2
模型: anything-v5.safetensors
VAE: animevae.pt
LoRA: kamisato ayaka.safetensors (权重=0.8) 或 无
ControlNet: Lineart Anime / OpenPose / Canny
ControlNet scale: 0.7
种子: [固定]
采样器: DPMSolverMultistep
步数: 20
CFG: 7.0
分辨率: 768x1024
说明: 展示可控生成；输入控制图见同名前缀 *_input_web.jpg
```

## 要点

游戏侧更关心可控性：用线稿/姿态约束构图，再叠角色 LoRA，便于按给定姿态出概念图。角色 LoRA 优先配 **anything-v5 + animevae**（与训练底模同系），跨底模易偏色。
