# 公平 A/B（桑多涅 LoRA 开 / 关）

目标：证明 LoRA 有用，不是两张无关好看图。

## 状态

**待训完出图。** 下面参数先当模板；你定底模/Seed 后改掉「待填」，并落盘：

- `sandrone_without_lora_web.jpg` + `sandrone_without_lora.txt`
- `sandrone_with_lora_web.jpg` + `sandrone_with_lora.txt`

## 规则（缺一不可）

两轮完全相同：底模、VAE、Prompt、Negative、Seed、采样器、步数、CFG、分辨率。  
**唯一变量**：是否加载 `sandrone.safetensors`（及权重）。

- 理想：推理底模 = 训练底模  
- 若没有训练同款：两轮仍须用**同一个** SD1.5 动漫底模，并在 txt 写「训=xxx，推=yyy」  
- 不要一轮 Anything、一轮 Orange 混比

建议先扫权重 **0.6 / 0.8 / 1.0**，选「最像且不蜡」的一档写进作品集（绫华交付用过 0.5，桑多涅可另定）。

## 参数模板（复制后改）

```
底模: 【待填，两轮相同】
VAE: 【待填】
采样器: DPMSolverMultistep
步数: 20
CFG: 7.0
宽高: 768 x 1024
Seed: 【待填，两轮相同】

Prompt:
sandrone, 1girl, solo, brown hair, blue eyes, bangs, hair bun, maid headdress, dress, white gloves, looking at viewer, upper body, masterpiece, best quality

Negative:
EasyNegative, badhandv4, blurry, ugly, deformed, EasyNegativeV2

LoRA: 无
（有 LoRA 轮改为 sandrone.safetensors，权重=【待填】）
```

外貌词可以保留一点（蓝眼/头饰），对比看的是**整体像不像模组角色**，不是「无 LoRA 必须完全不像」。

## 用 `AIGC_Unified.py` 怎么做

1. 本地 SD 生图 → 固定底模 / VAE / Seed / 上面 Prompt  
2. A 轮：不选 LoRA，不选 ControlNet，关 ADetailer → 存 without  
3. B 轮：只加桑多涅 LoRA → 存 with  
4. 更新两个 `.txt`，把图缩成 `*_web.jpg` 放进本目录  

手崩时：两轮一起改 Prompt（如 `hands out of frame`）或一起换 Seed；**不要**只给有 LoRA 那张开 ADetailer。
