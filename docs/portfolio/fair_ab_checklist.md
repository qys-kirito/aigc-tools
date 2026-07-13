# 公平 A/B 对比操作清单（LoRA 开 / 关）

目标：用可复现实验证明「LoRA 真的生效」，而不是两张无关好看图。

## 固定参数（两轮必须完全一致）

复制下面整段到两次生成（仅第二轮加载 LoRA）：

```
底模: anything-v5.safetensors
采样器: DPMSolverMultistep
步数: 20
CFG / guidance_scale: 7.0
宽高: 768 x 768
Seed: 4165327690
（任选一个固定 seed，两轮共用；不要用 -1 随机）

Prompt:
kamisato ayaka, 1girl, solo, long hair, looking at viewer, blush, bangs, blue eyes,
hair ornament, long sleeves, blue hair, hair ribbon, upper body, ponytail, sidelocks,
blunt bangs, mole under eye, masterpiece, best quality

Negative:
EasyNegative, badhandv4, blurry, ugly, deformed, EasyNegativeV2
```

## 操作步骤（用 `AIGC_Unified.py`）

### A. 无 LoRA

1. 运行 `python AIGC_Unified.py` → 选本地 SD 生图  
2. 选底模 `anything-v5`  
3. **不选择任何 LoRA**（直接回车跳过）  
4. 不选 ControlNet（或本轮不做可控）  
5. Seed 输入 `4165327690`（或你选定的固定值）  
6. 保存输出图为：
   - `docs/portfolio/ayaka_without_lora.png`（可选原图，gitignore 可能忽略 png）
   - 压缩 web 图：`docs/portfolio/ayaka_without_lora_web.jpg`
7. 更新 `ayaka_without_lora.txt`（见下方模板）

### B. 有 LoRA

1. 重复上述，**唯一区别**：加载 `kamisato ayaka.safetensors`，权重 `1.0`（或你最终采用的权重，如 0.8）  
2. Seed / Prompt / 采样器等全部不变  
3. 保存为 `ayaka_with_lora.png` / `ayaka_with_lora_web.jpg`  
4. 更新 `ayaka_with_lora.txt`

### C. 提交前自检

- [ ] 两个 `.txt` 里 Prompt、Negative、Seed、采样器、底模完全一致  
- [ ] 两个 `.txt` 仅 LoRA 行不同  
- [ ] README 表格左右图已换成新 jpg  
- [ ] 文案改为「同条件对比」而非夸大「差异明显」

## `.txt` 模板（两文件除 LoRA 行外应相同）

```
提示词: kamisato ayaka, 1girl, solo, long hair, looking at viewer, blush, bangs, blue eyes, hair ornament, long sleeves, blue hair, hair ribbon, upper body, ponytail, sidelocks, blunt bangs, mole under eye, masterpiece, best quality
负面词: EasyNegative,badhandv4, blurry, ugly, deformed,EasyNegativeV2
模型: anything-v5.safetensors
LoRA: 无
ControlNet 强度: 无
种子: 4165327690
采样器: DPMSolverMultistep
步数: 20
CFG: 7.0
分辨率: 768x768
说明: 公平 A/B；与有 LoRA 图仅 LoRA 开关不同
```

有 LoRA 时把 `LoRA:` 改成：

```
LoRA: kamisato ayaka.safetensors (权重=1.0)
```

## 现状说明（仓库当前图）

历史对比图 **Prompt / Seed 不一致**，已标记为待替换。在你完成本清单出图并替换 jpg/txt 之前，对外表述请用：

> 「仓库内为历史效果示意；正式公平 A/B 按本清单复现。」
