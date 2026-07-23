# AIGC 综合工具 / Python 项目

个人 Python 项目，核心是 **AIGC 图像生成管线**（Stable Diffusion + LoRA + ControlNet），适用于游戏角色概念图、风格化资产生成等场景。

## 亮点项目：AIGC_Unified.py

基于 **PyTorch + diffusers** 的本地 AIGC 推理工具：

| 功能 | 说明 |
|------|------|
| Stable Diffusion 文生图 | 多底模、多采样器、批量出图 |
| LoRA 融合 | 多 LoRA 权重加载与 fuse |
| ControlNet | 14 种控制类型（Canny / OpenPose / Depth / Lineart 等） |
| WD 1.4 Tagger | 自动打标 → 生成 Prompt |
| 批量管线 | 文件夹 → 打标 → 生图 → 保存参数 |
| 推理优化 | xformers / SDPA、VAE Tiling、长 Prompt 编码 |
| 云端生图 | 百炼 DashScope（wanx 系列） |

### LoRA 训练经验

- **平台**：阿里云 PAI；**工具**：Kohya_ss
- **案例**：神里绫华角色 LoRA（触发词 `kamisato ayaka`），约 114 张三皮混训，训练底模 `animefull-latest` → [`docs/portfolio/ayaka/`](docs/portfolio/ayaka/README.md)
- **进行中**：木偶桑多涅 LoRA（触发词 `sandrone`）→ [`docs/portfolio/sandrone/`](docs/portfolio/sandrone/README.md)
- **训练记录（绫华）**：[`docs/portfolio/ayaka/training_notes.md`](docs/portfolio/ayaka/training_notes.md)
- **公平验证（绫华）**：同底模 / Prompt / Seed 开闭 LoRA，见 [`docs/portfolio/ayaka/fair_ab_checklist.md`](docs/portfolio/ayaka/fair_ab_checklist.md)

### 效果对比

| 无 LoRA | 有 LoRA（权重 0.5） |
|---------|---------------------|
| ![无 LoRA](docs/portfolio/ayaka/ayaka_without_lora_web.jpg) | ![有 LoRA](docs/portfolio/ayaka/ayaka_with_lora_web.jpg) |

同底模 `oukaStar` + `animevae`、同 Prompt / Seed `4165327690`，仅开关 LoRA。更多对比与参数见 [`docs/portfolio/ayaka/`](docs/portfolio/ayaka/)。

### ControlNet 可控生成

线稿 / 姿态约束构图，再叠角色 LoRA，展示游戏向「可控构图 + 角色一致」。

#### 方案 A · Lineart Anime

| 线稿输入 | 预处理预览 | 成图 |
|----------|------------|------|
| ![input](docs/portfolio/ayaka/controlnet_lineart_input_web.jpg) | ![preprocess](docs/portfolio/ayaka/controlnet_lineart_preprocess_web.jpg) | ![output](docs/portfolio/ayaka/controlnet_lineart_output_web.jpg) |

参数见 [`docs/portfolio/ayaka/controlnet_lineart.txt`](docs/portfolio/ayaka/controlnet_lineart.txt)。

#### 方案 B · OpenPose

| 参考图 | 骨架预览 | 成图 |
|--------|----------|------|
| ![input](docs/portfolio/ayaka/controlnet_openpose_input_web.jpg) | ![skeleton](docs/portfolio/ayaka/controlnet_openpose_skeleton_web.jpg) | ![output](docs/portfolio/ayaka/controlnet_openpose_output_web.jpg) |

参数见 [`docs/portfolio/ayaka/controlnet_openpose.txt`](docs/portfolio/ayaka/controlnet_openpose.txt)，清单见 [`docs/portfolio/ayaka/controlnet_checklist.md`](docs/portfolio/ayaka/controlnet_checklist.md)。

更多对比与复现步骤见 [`docs/portfolio/`](docs/portfolio/)。

## 引擎集成

将 AIGC 产出的图片导入游戏引擎：

| 文件 | 用途 |
|------|------|
| [`import_to_unreal.py`](import_to_unreal.py) | 把 ComfyUI 生成图复制到虚幻工程 `Content/` 目录 |
| [`unity_tools/AigcSpriteSetup.cs`](unity_tools/AigcSpriteSetup.cs) | Unity Editor 菜单：一键将选中纹理设为 Sprite |

## 快速开始

```bash
python -m venv .venv
.venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements-aigc.txt
```

> GPU 推荐 CUDA 版 PyTorch。SD 主模型与 LoRA 权重可通过 `aigc.local.json` / 环境变量配置，不必改代码。

云端生图可选，配置密钥：

```bash
copy .env.example .env
# 编辑 .env，填入 DASHSCOPE_API_KEY
```

本地路径（可选）：在项目根创建 `aigc.local.json`（已被 gitignore），或设置环境变量如 `AIGC_OUTPUT_DIR`、`AIGC_COMFYUI_ROOT`。

运行：

```bash
python AIGC_Unified.py
```

菜单：`[1]` 本地 SD 生图 · `[2]` WD 1.4 打标 · `[3]` 打标 + 生图 · `[4]` 文件夹批量生成 · `[5]` 百炼云端生图 · `[6]` 快捷工具 · `[7]` 批量打标写同名 txt

批量文件夹模式支持 `manifest.jsonl` 断点续跑：已成功的输出会自动跳过。也可用 `python AIGC_Unified.py -h` 查看 CLI 子命令（含 `batch-tag`）。

## 辅助检测模型（`models/`）

`AIGC_Unified.py` 的 ADetailer / 手部修复依赖以下预训练检测模型，**已 gitignore，需自行下载**放到 `models/`：

| 路径 | 来源 |
|------|------|
| `models/adetailer/hand_yolov8n.pt` | ADetailer 官方仓库 |
| `models/mediapipe/blaze_face_short_range.tflite` | MediaPipe 官方 |
| `models/mediapipe/hand_landmarker.task` | MediaPipe 官方 |

下载后保持上述目录结构即可。

## 项目结构

```
├── AIGC_Unified.py           # 主入口（菜单 + CLI）
├── aigc/                     # 主脚本依赖的核心模块（须一并保留）
├── config.py                 # 云端生图密钥（从 .env 读取）
├── import_to_unreal.py       # AIGC 图导入虚幻
├── unity_tools/              # Unity Editor 工具
├── requirements-aigc.txt     # AIGC 推理依赖
├── docs/portfolio/           # 作品集索引
│   ├── ayaka/                # 神里绫华 LoRA 案例
│   └── sandrone/             # 木偶桑多涅 LoRA（进行中）
└── .env.example
```

## 技术栈

- **训练**：Kohya_ss、LoRA、阿里云 PAI
- **推理**：PyTorch、diffusers、ControlNet、Embedding
- **辅助**：WD 1.4 Tagger（ONNX）、百炼 DashScope、MediaPipe、ADetailer
- **引擎集成**：Unreal Engine、Unity
- **工程**：Python 3.12、Git

## 注意事项

- **不要**将 `.env`、`aigc.local.json`、`.safetensors`、大模型权重提交到 Git
- 本机路径优先写在 `aigc.local.json` 或环境变量（`AIGC_OUTPUT_DIR` 等）
- LoRA 权重文件体积大且可能涉及版权，仅展示生成效果图

## License

个人学习项目，仅供 portfolio 展示。

<!-- cache-bust: 2026-07-23 -->
