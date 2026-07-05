# AIGC 实习面试问答（整理版）

## 项目概述

**问：介绍一下你的 AIGC 经验。**

> 三块：① 阿里云 PAI + Kohya_ss 训练原神角色 LoRA（神里绫华，28 张图）；② `AIGC_Unified.py` 本地 SD 推理（ControlNet、WD Tagger、批量管线）；③ Dify 电商商品图工作流（LLM 分析 + 千问图生图）。整体是训练 → 验证 → 生产落地。

---

## LoRA 训练

**问：怎么训练的？**  
> PAI + Kohya_ss，28 张图打 tag，导出 safetensors，本地 anything-v5 验证。

**问：底模和参数？**  
> 底模应为 anything-v5（与推理一致）；lr/epoch/dim 记不清，用 Kohya 默认范围，重效果验证。

**问：28 张够吗？**  
> 够出效果，偏少；靠 repeat + 准确 tag；多角度会更稳。

**问：LoRA 原理？**  
> 低秩矩阵 ΔW=A×B，只训少量参数，推理时 fuse 到底模。

**问：怎么验证？**  
> 同 Prompt 开/关 LoRA 对比；保存 `.txt` 参数便于复现。

---

## Diffusion / SD

**问：SD 和 Diffusion？**  
> SD = Latent Diffusion，在 VAE latent 空间扩散，再解码成图。

**问：CFG？**  
> 有条件与无条件预测差值放大，guidance_scale 越大越贴 Prompt。

**问：ControlNet？**  
> 条件分支约束构图，支持 Canny/Depth/OpenPose 等。

**问：推理优化？**  
> xformers/SDPA、VAE Tiling、TF32、长 Prompt 分块编码。

---

## 工程与游戏

**问：AIGC 怎么进游戏管线？**  
> 概念图/贴图辅助 → 美术审核 → 导入 Unity 等引擎；我在补引擎导入 Demo。

**问：3D/视频？**  
> 未深入做项目；了解 Tripo、AnimateDiff 方向，愿意实习中学习。

---

## 弱项答法

| 情况 | 说法 |
|------|------|
| 参数记不清 | 可回 PAI 查日志 |
| 没做过 3D | 了解工具，静态图有落地 |
| 没 Unity 经验 | 正在做导入 Demo |
