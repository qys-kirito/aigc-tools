# LoRA 训练卡片（神里绫华 / kamisato ayaka）

> 用途：训练可复现记录。  
> **来源：** 权重内嵌 Kohya `ss_*` 元数据（已核对，非猜测）。

## 1. 基本信息

| 项 | 值 |
|----|-----|
| 触发词 | `kamisato ayaka`（`ss_keep_tokens=1`，shuffle 时保留首 token） |
| 任务类型 | 角色一致性 LoRA（动漫角色，多服装） |
| 训练工具 | Kohya / sd-scripts（`networks.lora`） |
| 底模（训练） | **`animefull-latest.ckpt`**（`ss_sd_model_name`；**不是** anything-v5） |
| VAE（训练） | `animefull-latest.vae.pt` |
| 底模（推理建议） | 优先同系 `animefull-latest`；若本地没有，可用 SD1.5 动漫底模做验证，但须写明「训练底模 ≠ 推理底模」 |
| 数据集 | 3 个子目录，共 **114** 张原图；按 repeat 折合 **538** 张/epoch |
| 输出名 | `kamisato ayaka`（`.safetensors`） |
| 本地验证工具 | `AIGC_Unified.py`（diffusers） |

### 数据目录（`ss_dataset_dirs`）

| 文件夹 | repeats | 张数 |
|--------|---------|------|
| `4_kamisato ayaka (springbloom missive)` | 4 | 55 |
| `5_kamisato ayaka (flawless radiance)` | 5 | 36 |
| `6_kamisato ayaka (heytea)` | 6 | 23 |

## 2. 超参数（来自 `ss_*`）

| 参数 | 值 | 备注 |
|------|-----|------|
| `network_dim` | **128** | 偏高，角色强但易过拟合/畸形 |
| `network_alpha` | **64** | alpha = dim/2 |
| `unet_lr` / `ss_learning_rate` | **1.7e-4** | |
| `text_encoder_lr` | **5e-5** | 有训 TE |
| `optimizer` | AdamW8bit | `bitsandbytes...AdamW8bit` |
| `lr_scheduler` | `cosine_with_restarts` | warmup 0 |
| `max_train_steps` | **1350** | |
| `num_epochs` | **10** | `ss_num_batches_per_epoch=135` |
| `train_batch_size` | **4** | per device；total batch 4 |
| `resolution` | **(768, 1024)** | bucket 开启；min 256 / max 1344 |
| `mixed_precision` | **bf16** | |
| `seed`（训练） | **31337** | |
| `clip_skip` | **2** | |
| `noise_offset` | **0.1** | |
| `shuffle_caption` | True | |
| `ss_v2` | False | SD1.5 系 |

## 3. 数据与打标

| 项 | 说明 |
|----|------|
| 服装覆盖 | 神里绫华·花时来信 / 素袖金螭 / 喜茶联动等官方/联动皮 |
| 打标 | 含角色名、服装名与 WD 类标签；触发词 `kamisato ayaka` 高频出现 |
| 已知问题 | dim=128 偏大；多皮混训时单皮一致性需单独评测 |

## 4. 验证方法（必须公平）

对比规则（缺一不可）：同一推理底模、同一 Prompt / Negative、同一 Seed / 采样器 / 步数 / CFG / 分辨率，**唯一变量**是是否加载 `kamisato ayaka.safetensors`（及权重）。操作清单见 [`fair_ab_checklist.md`](fair_ab_checklist.md)。

> 历史文档曾写「底模 anything-v5 / 28 张」——与元数据不符，以本页为准。

## 5. 结论与迭代

元数据已核实：训练底模为 **animefull-latest**，约 114 张、dim 128。用 anything-v5 / oukaStar 做开闭对比时，「无 LoRA 也像」或效果飘，可能来自底模不匹配，不一定是 LoRA 没学到。

迭代方向：

1. 推理侧尽量找到 `animefull-latest.ckpt` 做正式 A/B
2. 若重训：可降 dim（如 32/64）、按单皮拆分或加正则图
3. 推理侧 ControlNet 提升可控性
4. 失败实验记入下表

## 6. 实验记录（按时间追加）

| 日期 | 改动 | 结果 | 备注 |
|------|------|------|------|
| 训练任务（元数据） | animefull + dim128 + 114 张混皮 | — | `ss_training_finished_at` ≈ 2023-02 |
| 2026-07 | 从权重 `ss_*` 回填本卡片 | 纠正「anything-v5 / 28 张」误记 | |

## 7. 一句话摘要

> Kohya LoRA（触发词 `kamisato ayaka`）：底模 **animefull-latest.ckpt**，约 114 张三皮混训，dim 128 / alpha 64，1350 steps；公平对比应同底模开闭 LoRA，优先 animefull 而非 anything-v5。
