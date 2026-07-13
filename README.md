# AIGC 综合工具 / Python 项目

个人 Python 项目集合，核心模块为 **AIGC 图像生成管线**（Stable Diffusion + LoRA + ControlNet），适用于游戏角色概念图、风格化资产生成等场景。

## 亮点项目：AIGC_Unified.py

基于 **PyTorch + diffusers** 的本地 AIGC 推理工具，支持：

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

- **平台**：阿里云 PAI  
- **工具**：Kohya_ss  
- **案例**：神里绫华角色 LoRA（`kamisato ayaka`），数据集 28 张，底模 anything-v5  
- **验证**：同底模 / Prompt / Seed 开闭 LoRA（见 `docs/portfolio/`）  
- **训练记录**：[`docs/portfolio/training_notes.md`](docs/portfolio/training_notes.md)

### 效果对比

| 无 LoRA | 有 LoRA（kamisato ayaka, 权重 1.0） |
|---------|-------------------------------------|
| ![无 LoRA](docs/portfolio/ayaka_without_lora_web.jpg) | ![有 LoRA](docs/portfolio/ayaka_with_lora_web.jpg) |

参数记录见 `docs/portfolio/ayaka_*.txt`。公平对比步骤见 [`docs/portfolio/fair_ab_checklist.md`](docs/portfolio/fair_ab_checklist.md)。

## 快速开始

### 1. 环境

```bash
python -m venv .venv
.venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements-aigc.txt
pip install -r requirements.txt
```

> GPU 推荐 CUDA 版 PyTorch。模型文件需自行放置到 ComfyUI 目录或修改 `AIGC_Unified.py` 中的路径配置。

### 2. 配置密钥（云端生图可选）

```bash
copy .env.example .env
# 编辑 .env，填入 DASHSCOPE_API_KEY
```

### 3. 运行

```bash
python AIGC_Unified.py
```

菜单选项：

- `[1]` 本地 SD 生图  
- `[2]` WD 1.4 打标  
- `[3]` 打标 + 生图  
- `[4]` 文件夹批量生成  
- `[5]` 百炼云端生图  

## 项目结构

```
├── AIGC_Unified.py           # AIGC 主程序（SD / LoRA / ControlNet / Tagger）
├── config.py                 # 配置（API Key 等，从 .env 读取）
├── requirements-aigc.txt     # AIGC 推理依赖
├── requirements.txt          # 其他模块依赖
├── docs/portfolio/           # 效果对比、训练记录、复现清单
├── .env.example
└── ...
```

## 技术栈

- **训练**：Kohya_ss、LoRA、阿里云 PAI  
- **推理**：PyTorch、diffusers、ControlNet、Embedding  
- **辅助**：WD 1.4 Tagger（ONNX）、百炼 DashScope  
- **工程**：Python 3.12、Git  

## 其他模块

仓库中还包含崩铁助手相关脚本（数据库同步、RAG、文案生成等），与 AIGC 模块独立。

## 注意事项

- **不要**将 `.env`、`.safetensors`、大模型权重提交到 Git  
- 本地模型路径在 `AIGC_Unified.py` 顶部配置，按你的 ComfyUI 安装路径修改  
- LoRA 权重文件体积大且可能涉及版权，仅展示生成效果图  

## License

个人学习项目，仅供 portfolio 展示。
