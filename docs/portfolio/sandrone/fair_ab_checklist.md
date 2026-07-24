# 公平对比方法（桑多涅 LoRA 开 / 关）

目的：证明 LoRA 有用，不是两张无关好看图。

## 状态

参数已按「避手 + 精简负面」更新。出图后落盘：

- `sandrone_without_lora_web.jpg` + `sandrone_without_lora.txt`
- `sandrone_with_lora_web.jpg` + `sandrone_with_lora.txt`

## 规则（缺一不可）

两轮完全相同：底模、VAE、Prompt、Negative、Seed、采样器、步数、CFG、分辨率、CLIP Skip。  
**唯一变量**：是否加载 `sandrone_v1-000016.safetensors`（权重 0.7）。

- 训练 / 推理底模：`anything_v5`
- 不应一轮 Anything、一轮别的底模混比
- 不应只给有 LoRA 那张开 ADetailer

## 当前固定参数

```
底模: anything_v5.safetensors
VAE: animevae.pt
采样器: DPMSolverMultistep
步数: 20
CFG: 7.0
宽高: 768 x 1024
Seed: 4165327690
CLIP Skip: 2

Prompt:
sandrone, 1girl, solo, brown hair, blue eyes, bangs, hair bun, maid headdress, dress, looking at viewer, upper body, portrait, bust shot, hands out of frame, masterpiece, best quality

Negative:
EasyNegativeV2, badhandv4, blurry, ugly, deformed, bad anatomy, extra fingers, mutated hands

LoRA: 无
（有 LoRA 轮: sandrone_v1-000016.safetensors，权重=0.7）
```

相对上一版的改动：正面去掉 `white gloves`；加 `portrait, bust shot, hands out of frame`；负面去掉叠用的 `EasyNegative`，保留 `EasyNegativeV2` + `badhandv4`，并补手部文字负面。

## 复现（`AIGC_Unified.py`）

1. 本地 SD 生图 → 上述参数  
2. A 轮：不选 LoRA → 存 without  
3. B 轮：只加 `sandrone_v1-000016`，权重 0.7 → 存 with  
4. 或有 LoRA 轮：`python AIGC_Unified.py local-generate --config presets/sandrone_local.json`（无 LoRA 轮把预设里 `loras` 改成 `[]` 再跑同一 seed）
