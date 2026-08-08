<!--
  v1 快照存档（2026-07-24 从 git commit 68a2e2c 提取）
  用途：和 v2 迭代对比。v1 实际结果：出图发灰塑料感、3D 渲染风压过 2D。
  v2 改动见当前 training_notes.md 实验记录。
  此文件只读存档，请勿编辑。
-->

# 木偶桑多涅 LoRA · 训练卡片

> 数据与打标已落实；训练超参以 Kohya 跑完后的 `ss_*` 回填为准。  
> 写法对齐绫华卡片，未跑出的数字先不填。

## 1. 基本信息

| 项 | 值 |
|----|-----|
| 触发词 | `sandrone`（建议 `keep_tokens=1`） |
| 任务 | 角色一致性 LoRA（原神「木偶」桑多涅；游戏模组为主 + 少量二创） |
| 工具 | Kohya / sd-scripts（`networks.lora`） |
| 底模（训练） | **待填**（候选：`animefull-latest` / `AnyOrangeMix`；选定后不再更改） |
| VAE（训练） | **待填**（随底模；常见 `animevae` / 底模自带） |
| 底模（推理） | 优先与训练同款；若不同，A/B 文档写清楚 |
| 数据集 | 2 个子目录，共 **73** 张；按 repeat 折合 **≈778** 张/epoch |
| 图片分辨率 | 统一 **768×1024**（3:4；去 logo 后居中裁切/等比垫边） |
| 输出名 | 建议 `sandrone`（`.safetensors`） |
| 本地验证 | `AIGC_Unified.py` |

### 数据目录

| 文件夹 | repeats | 张数 | 说明 |
|--------|---------|------|------|
| `12_sandrone` | 12 | 59 | 游戏内截图为主（正侧背、全身、服装特写）+ 黑底 3D 展示 |
| `5_sandrone art` | 5 | 14 | 二创；repeats 低于截图，避免插画风压过模组脸 |

路径：`F:\AItrain_data\...`

## 2. 计划超参（开训起点，训完改实绩）

对齐绫华重训建议，首轮偏保守（绫华历史 dim128 偏猛）：

| 参数 | 计划值 | 训完实绩 |
|------|--------|----------|
| `network_dim` | 32 | |
| `network_alpha` | 16 | |
| `unet_lr` | 1e-4 | |
| `text_encoder_lr` | 关掉，或 5e-5 | |
| `optimizer` | AdamW8bit | |
| `lr_scheduler` | cosine_with_restarts | |
| `num_epochs` | 10～15（蜡了就减） | |
| `max_train_steps` | 可先不锁死，跟 epoch | |
| `train_batch_size` | 按显存（2 或 4） | |
| `resolution` | 768（bucket 可开，数据已是 768×1024） | |
| `mixed_precision` | bf16 / fp16 | |
| `clip_skip` | 2 | |
| `noise_offset` | 0.1 | |
| `shuffle_caption` | True | |
| `seed` | 自定并记下 | |

粗算：≈778 张/epoch，batch=4 时约 **~195 step/epoch**；10 epoch ≈ **2000 steps** 量级。

## 3. 数据与打标（已完成）

| 项 | 说明 |
|----|------|
| 来源 | 游戏截图筛近重复；二创剔错角色（娜维娅/荧等） |
| 处理 | 裁掉「原神」logo；统一 768×1024 |
| 打标 | `AIGC_Unified.py` → `batch-tag` / WD1.4 moat；阈值 general 0.35 / character 0.50 |
| 清理 | 去掉成对冗余（如有 `white gloves` 则删 `gloves`）、紫蓝眼冲突、signature/border 等噪声 |
| caption | 纯逗号标签，首词 `sandrone`；同名 `.txt` 与图同目录 |

## 4. 验证（训完做）

同底模、同 Prompt/Negative、同 Seed/采样器/步数/CFG/分辨率，**只改 LoRA 有无与权重**。  
方法见 [fair_ab_checklist.md](fair_ab_checklist.md)。

## 5. 实验记录

| 日期 | 改动 | 结果 | 备注 |
|------|------|------|------|
| 2026-07-23 | 数据 73 张 + WD 打标清理 | 待训 | 本地 `F:\AItrain_data` |
| | 首轮 Kohya | | 回填 dim/steps/底模 |

## 6. 一句话摘要

> 桑多涅 LoRA：触发词 `sandrone`，73 张（游戏 59×12 + 二创 14×5），图已 768×1024；首轮建议 dim32/alpha16，训完用同底模做开闭 LoRA 对比。
