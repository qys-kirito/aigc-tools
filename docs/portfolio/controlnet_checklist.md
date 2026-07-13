# ControlNet 可控生成 Demo 清单

目标：证明你不只会训角色 LoRA，还会做 **游戏管线更需要的可控推理**（线稿 / 姿态 → 成图）。

## 推荐最小 Demo（二选一即可，有时间两个都做）

### 方案 A：Lineart / Canny 线稿控制（更贴概念图）

1. 准备一张角色线稿或对成图跑 Lineart / Canny 预处理  
2. 使用 `AIGC_Unified.py`：选 ControlNet `Lineart` 或 `Canny`，scale 约 `0.6～0.8`  
3. 加载或不加载角色 LoRA（建议 **加载**，展示「可控 + 角色」）  
4. 固定 Seed，保存：
   - `controlnet_lineart_input_web.jpg`（控制图）
   - `controlnet_lineart_output_web.jpg`（成图）
   - `controlnet_lineart.txt`（参数）

### 方案 B：OpenPose 姿态控制（更贴动作 / 立绘摆姿）

1. 姿态图或对参考图跑 OpenPose  
2. ControlNet 选 `OpenPose`，scale 约 `0.5～0.7`  
3. 保存：
   - `controlnet_openpose_input_web.jpg`
   - `controlnet_openpose_output_web.jpg`
   - `controlnet_openpose.txt`

## 参数记录模板（`controlnet_*.txt`）

```
提示词: [与公平 A/B 可相同或略改动作描述]
负面词: EasyNegative,badhandv4, blurry, ugly, deformed,EasyNegativeV2
模型: anything-v5.safetensors
LoRA: kamisato ayaka.safetensors (权重=0.8) 或 无
ControlNet: Lineart / OpenPose / Canny
ControlNet scale: 0.7
种子: [固定]
采样器: DPMSolverMultistep
步数: 20
CFG: 7.0
分辨率: 768x768
说明: 展示可控生成；输入控制图见同名前缀 *_input_web.jpg
```

## 说明（可写进 README）

游戏侧更关心可控性：用线稿/姿态约束构图，再叠角色 LoRA，便于按给定姿态出概念图。

## 文件落盘后

更新本目录 [`README.md`](README.md) 表格，把「待补」改成实际文件名。
