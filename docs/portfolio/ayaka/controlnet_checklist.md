# ControlNet 可控生成 Demo 清单

目标：证明你不只会训角色 LoRA，还会做 **游戏管线更需要的可控推理**（线稿 / 姿态 → 成图）。

## 推荐最小 Demo（二选一即可，有时间两个都做）

### 方案 A：Lineart Anime 线稿控制（更贴概念图）

状态：**已完成**（2026-07-21）

1. 准备角色线稿作为控制图
2. 使用 `AIGC_Unified.py`：ControlNet `Lineart Anime`，scale `0.7`
3. 加载角色 LoRA `kamisato ayaka` 权重 `0.8`
4. 底模 `anything-v5` + 外置 VAE `animevae.pt`（与 LoRA 训练路线匹配，避免 oukaStar 暖色偏色）
5. 已落盘：`controlnet_lineart_input_web.jpg`（线稿）、`controlnet_lineart_preprocess_web.jpg`（预处理预览）、`controlnet_lineart_output_web.jpg`（成图）、`controlnet_lineart.txt`（参数）

### 方案 B：OpenPose 姿态控制（更贴动作 / 立绘摆姿）

状态：**已完成**（2026-07-21）

1. 对参考图跑 OpenPose 预处理
2. ControlNet 选 `OpenPose`，scale `0.75`
3. 加载角色 LoRA `kamisato ayaka` 权重 `0.8`
4. 已落盘：`controlnet_openpose_input_web.jpg`（参考图）、`controlnet_openpose_skeleton_web.jpg`（骨架预览）、`controlnet_openpose_output_web.jpg`（成图）、`controlnet_openpose.txt`（参数）

## 参数记录模板（`controlnet_*.txt`）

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
