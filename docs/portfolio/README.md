# AIGC 作品集

这里存放可公开的角色 LoRA 训练记录与可控生成 Demo，每个角色一套，含数据、超参、公平对比与 ControlNet 出图。

## 角色

| 角色 | 触发词 | 目录 |
|------|--------|------|
| 神里绫华（Kamisato Ayaka） | `kamisato ayaka` | [`ayaka/`](ayaka/README.md) |
| 木偶桑多涅（Sandrone） | `sandrone` | [`sandrone/`](sandrone/README.md) |

## 通用说明

- 推理工程：仓库根目录 `AIGC_Unified.py`（基于 diffusers 的本地生图 / 批量打标 / ControlNet 调用 CLI）
- 公平对比规则：同底模、同 Prompt、同 Seed、同采样参数，唯一变量是是否加载角色 LoRA
- 原始大图 `*.png` 默认 gitignore，对外展示用压缩后的 `*_web.jpg`
