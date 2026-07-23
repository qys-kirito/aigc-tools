# 公平 A/B 对比操作清单（LoRA 开 / 关）

目标：用可复现实验证明「LoRA 真的生效」，而不是两张无关好看图。

## 当前仓库交付（2026-07-21）

| 项 | 值 |
|----|-----|
| 底模 | `oukaStar_v1.0.safetensors`（两轮相同；训练底模仍为 `animefull-latest`） |
| VAE | `animevae.pt` |
| Prompt / Negative / Seed | 两轮完全一致（Seed `4165327690`） |
| 分辨率 | `768×1024` |
| 无 LoRA | `ayaka_without_lora_web.jpg` + `ayaka_without_lora.txt` |
| 有 LoRA | `ayaka_with_lora_web.jpg` + `ayaka_with_lora.txt`（权重 **0.5**） |
| ControlNet / ADetailer | 均未使用 |

目视差异：无 LoRA 偏「通用蓝发少女」；有 LoRA 更接近神里绫华立绘习惯（发型/服装/气质）。

> 说明：理想推理底模仍是训练同款 `animefull-latest`；本交付两轮共用 oukaStar，满足「仅 LoRA 不同」的公平性，对外请写明推理底模。

## 底模必须对（复现时）

权重元数据已核实：训练底模是 **`animefull-latest.ckpt`**，**不是** anything-v5。详见 [`training_notes.md`](training_notes.md)。

- 理想推理底模：`animefull-latest.ckpt`（与训练一致）
- 若本地没有：两轮仍须用**同一个** SD1.5 动漫底模；txt 写明「训练=animefull，推理=xxx」
- 不要：一轮 oukaStar、一轮 anything 混比；或声称「与训练底模一致」却用 anything-v5

换底模后「无 LoRA 也像绫华」很常见。`output` 目录只说明保存位置，不代表用了哪个 ckpt。

## 固定参数（两轮必须完全一致）

复制后仅第二轮加载 LoRA：

```
底模: oukaStar_v1.0.safetensors
VAE: animevae.pt
采样器: DPMSolverMultistep
步数: 20
CFG / guidance_scale: 7.0
宽高: 768 x 1024
Seed: 4165327690

Prompt:
kamisato ayaka, 1girl, solo, long hair, looking at viewer, blush, bangs, blue eyes, hair ornament, long sleeves, blue hair, hair ribbon, upper body, ponytail, sidelocks, blunt bangs, mole under eye, masterpiece, best quality

Negative:
EasyNegative,badhandv4, blurry, ugly, deformed,EasyNegativeV2

LoRA: 无   ← 有 LoRA 轮改成 kamisato ayaka.safetensors (权重=0.5)
```

**关于外貌标签：** 本交付 Prompt 含 `blue hair / mole under eye` 等，无 LoRA 也会偏「像绫华的女孩」。对比重点看服装、发型结构、整体气质是否更贴角色，而非「一边完全不像」。若要做更强对比实验，可另出一轮少外貌剧透的 Prompt（两轮仍须相同）。

## 手崩时怎么处理（仍保持公平）

| 做法 | 是否破坏公平 A/B | 说明 |
|------|------------------|------|
| 改 Prompt 避手（推荐） | 否（两轮用同一新 Prompt） | 加 `portrait, bust shot, hands out of frame` |
| 换固定 Seed | 否（两轮共用新 Seed） | 当前 Seed 构图刚好把手摆烂时最有效 |
| LoRA 权重 0.5～0.9 | 否（只影响有 LoRA 轮） | 本交付用 0.5；权重过高有时会加重畸形 |
| 只开 ADetailer 修有 LoRA 那张 | **是，不要** | 单边开修复会破坏「仅 LoRA 不同」 |
| 后期 P 图只修手 | 作品集慎用 | 对比图应用原生成；修手可另存「展示用精修」，勿冒充公平 A/B |

## 操作步骤（用 `AIGC_Unified.py`）

### A. 无 LoRA

1. 运行 `python AIGC_Unified.py` → 选本地 SD 生图
2. 选底模：两轮固定同一底模（理想 `animefull-latest`；本交付为 `oukaStar`）
3. VAE 选 `animevae.pt`（两轮相同）
4. **不选择任何 LoRA**
5. 不选 ControlNet；ADetailer 关
6. Seed 输入固定值（本交付 `4165327690`）
7. 保存为 `ayaka_without_lora_web.jpg`，更新 `ayaka_without_lora.txt`

### B. 有 LoRA

重复上述，**唯一区别**：加载 `kamisato ayaka.safetensors`（本交付权重 `0.5`）。其余全部不变。保存为 `ayaka_with_lora_web.jpg`，更新 `ayaka_with_lora.txt`。

### C. 提交前自检

- [x] 两个 `.txt` 里 Prompt、Negative、Seed、采样器、底模、VAE 完全一致
- [x] 两个 `.txt` 仅 LoRA 行不同
- [x] README 表格左右图已换成新 jpg
- [x] 文案写明权重与推理底模，不夸大「与训练底模一致」
