# LoRA 重训指南（P1，约 Month 1–2）

在三个月窗口内，**重训一版**比追求完美更重要。目标：同 seed 下角色一致性明显好于首轮即可。

## 1. 数据

| 项 | 建议 |
|----|------|
| 数量 | 50～80 张（从 28 张扩） |
| 构成 | 正脸 / 侧脸 / 半身 / 全身；2～3 套常见服装；简洁背景为主 |
| 剔除 | 模糊、遮挡脸、过大水印、风格冲突图 |
| 打标 | WD14 + 人工：保留触发词 `kamisato ayaka`；校对发色/眼睛/关键饰品 |

## 2. 起步超参（Kohya，可按显存改）

| 参数 | 建议起点 |
|------|----------|
| 底模 | anything-v5（与推理一致） |
| network_dim | 32 |
| network_alpha | 16 |
| unet_lr | 1e-4 |
| text_encoder | 可先关掉或 lr 更低（如 5e-5） |
| resolution | 512 或 768（与数据一致） |
| repeats | 10～15（图少则略高） |
| epochs | 10～20，出图蜡化则减 |
| batch | 按显存，宁可小 batch + 累计梯度 |

训完把真实数字写回 [`portfolio/training_notes.md`](portfolio/training_notes.md)。

## 3. 验收（固定）

用 [`fair_ab_checklist.md`](portfolio/fair_ab_checklist.md) 的 **同一 Prompt + Seed**：

- 无 LoRA / 权重 0.6 / 0.8 / 1.0 各一张  
- 选「最像且不蜡」的权重作为 portfolio 默认  
- 在实验记录表写：过拟合？不像？服装漂？

## 4. 时间盒

- 扩数据 + 打标：3～5 天  
- 训练 + 出图验收：1～2 天（含 PAI 排队）  
- 文档与 GitHub 更新：半天  

不要无限重训；**两轮实验写进 notes 就够面试讲「我会迭代」**。
