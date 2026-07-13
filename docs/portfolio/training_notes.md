# LoRA 训练卡片（神里绫华 / kamisato ayaka）

> 用途：训练可复现记录。  
> **请从阿里云 PAI 训练日志补全标为 `[待填]` 的字段**（控制台 → 任务详情 / Kohya 配置导出）。

## 1. 基本信息

| 项 | 值 |
|----|-----|
| 触发词 | `kamisato ayaka` |
| 任务类型 | 角色一致性 LoRA（动漫角色） |
| 训练平台 | 阿里云 PAI |
| 训练工具 | Kohya_ss |
| 底模（训练） | anything-v5（需与推理一致） |
| 底模（推理验证） | anything-v5.safetensors |
| 数据集规模 | 28 张（首轮）；目标迭代至 50～80 张 |
| 输出格式 | `.safetensors` |
| 本地验证工具 | `AIGC_Unified.py`（diffusers） |

## 2. 超参数（从 PAI / Kohya 回查后填写）

| 参数 | 值 | 备注 |
|------|-----|------|
| `network_dim` | `[待填]` | 常见起步 16 / 32 |
| `network_alpha` | `[待填]` | 常取 dim 的一半，如 8 / 16 |
| 学习率 `unet_lr` / `text_encoder_lr` | `[待填]` | 常见量级 `1e-4` |
| `optimizer` | `[待填]` | 如 AdamW8bit / Lion |
| `lr_scheduler` | `[待填]` | 如 cosine / constant |
| `max_train_epochs` 或 `max_train_steps` | `[待填]` | |
| `train_batch_size` | `[待填]` | |
| `resolution` | `[待填]` | 如 512 或 768 |
| `repeats`（每图重复） | `[待填]` | 小数据集常 10～20 |
| `mixed_precision` | `[待填]` | fp16 / bf16 |
| `seed`（训练） | `[待填]` | |
| 是否训 Text Encoder | `[待填]` | yes / no |

**回查步骤（PAI）：**

1. 打开当时训练任务 → 查看启动命令 / 配置 JSON / 日志开头超参打印  
2. 若有 `config.toml` 或 Kohya UI 截图，导出到本目录（勿提交含密钥的文件）  
3. 填完上表后，对外介绍时直接用具体数字

## 3. 数据与打标

| 项 | 说明 |
|----|------|
| 来源 | 角色立绘 / 官方或公开二创图（注意版权，仓库只放生成对比，不放数据集） |
| 预处理 | 裁剪、去水印、尽量统一构图与清晰度 |
| 打标 | WD14 / 手动校对；触发词固定写入 |
| 已知问题 | 样本量偏少 → 多角度/多服装不足；首轮画质一般属预期 |

## 4. 验证方法（必须公平）

对比规则（缺一不可）：

1. 同一底模：`anything-v5`  
2. 同一 Prompt、同一 Negative Prompt  
3. 同一 Seed、同一采样器、步数、CFG、分辨率  
4. **唯一变量**：是否加载 `kamisato ayaka.safetensors`（及权重）

操作清单见 [`fair_ab_checklist.md`](fair_ab_checklist.md)。

## 5. 首轮结论与迭代计划（约 3 个月）

**现状：** 开 LoRA 后角色特征可辨，但一致性与细节仍有优化空间（28 张 + 首轮参数）。

**迭代方向：**

1. 扩数据至 50～80 张，补多角度 / 表情 / 半身全身  
2. 网格搜：dim、lr、epoch；用固定 5～10 个 seed 做一致性打分  
3. 推理侧用 ControlNet（线稿 / OpenPose）提升可控性（游戏管线更相关）  
4. 记录失败实验（过拟合蜡化、不像脸、服装漂）到本文件「实验记录」节

## 6. 实验记录（按时间追加）

| 日期 | 改动 | 结果 | 备注 |
|------|------|------|------|
| 首轮 | 28 张 + Kohya 默认范围 | 特征可辨，细节一般 | 参数待从 PAI 回填 |
| | | | |

## 7. 一句话摘要

> PAI + Kohya 训练角色 LoRA（28 张起步，底模 anything-v5）；本地 diffusers 管线做同 seed 开/关对比验证；后续按一致性继续迭代数据与超参。
