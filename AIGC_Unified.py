# ==========================================
# AIGC 综合工具 - Stable Diffusion 图片生成 + WD 1.4 Tagger 标签分析
# 功能：
#   1. Stable Diffusion 图片生成（支持 LoRA / ControlNet / Embedding / ADetailer）
#   2. WD 1.4 Tagger 图片标签分析（使用 ComfyUI 本地模型）
#   3. 云端文生图（百炼 DashScope 专用 HTTP API，非 llm_client）
# 若需文本 LLM（对话/摘要等），请使用 llm_client.py
# ==========================================

# [WARN] 屏蔽 xformers 的 triton 警告（必须在所有导入之前）
# xformers 在导入时会直接 print 警告到 stderr，不是 warnings，所以需要重定向 stderr
import os as _os
import sys as _sys

class _SuppressibleStderr:
    """持久包装 stderr：导入库时临时丢弃输出，但不关闭 handler 绑定的流对象。"""
    def __init__(self, real_stderr):
        self._real = real_stderr
        self._devnull = open(_os.devnull, "w")
        self._active = real_stderr

    def suppress(self):
        self._active = self._devnull

    def restore(self):
        self._active = self._real

    def write(self, data):
        return self._active.write(data)

    def flush(self):
        self._active.flush()

    def fileno(self):
        return self._active.fileno()

    def isatty(self):
        return self._active.isatty()

    @property
    def closed(self):
        return False

    def __getattr__(self, name):
        return getattr(self._active, name)


class _TritonWarningSuppressor:
    """临时屏蔽 stderr 输出（triton 警告等）"""
    def __enter__(self):
        _sys.stderr.suppress()
        return self

    def __exit__(self, *args):
        _sys.stderr.restore()


_sys.stderr = _SuppressibleStderr(_sys.stderr)

# 在导入 diffusers（会触发 xformers）时屏蔽 stderr
with _TritonWarningSuppressor():
    import warnings
    warnings.filterwarnings("ignore", message=".*Triton.*")
    warnings.filterwarnings("ignore", message=".*triton.*")
    
    import csv
    import os
    import re
    import sys
    import traceback
    from datetime import datetime
    from typing import Any
    
    import numpy as np
    import torch
    from diffusers import (
        ControlNetModel,
        DDPMScheduler,
        DPMSolverMultistepScheduler,
        EulerAncestralDiscreteScheduler,
        EulerDiscreteScheduler,
        LMSDiscreteScheduler,
        PNDMScheduler,
        StableDiffusionControlNetPipeline,
        StableDiffusionPipeline,
        UniPCMultistepScheduler,
    )
    from PIL import Image, ImageFilter
    from safetensors.torch import load_file

from config import CLOUD_IMG_API_KEY as _CONFIG_CLOUD_IMG_KEY, CLOUD_IMG_MODEL as _CONFIG_CLOUD_IMG_MODEL

# 运行时可更新（交互输入 Key 时）
CLOUD_IMG_API_KEY = _CONFIG_CLOUD_IMG_KEY

# ======================
# SD 路径配置
# ======================
SD_MODEL_LIST = [
    r"F:\software\ComfyUI-aki\ComfyUI-aki-v3\ComfyUI\models\checkpoints\anything-v5.safetensors",
    r"F:\software\ComfyUI-aki\ComfyUI-aki-v3\ComfyUI\models\checkpoints\flat2DAnimerge_v3.0.safetensors",
    r"F:\software\ComfyUI-aki\ComfyUI-aki-v3\ComfyUI\models\checkpoints\oukaStar_v1.0.safetensors",
]

LORA_LIST = [
    r"F:\software\ComfyUI-aki\ComfyUI-aki-v3\ComfyUI\models\loras\kamisato ayaka.safetensors",
    r"F:\software\ComfyUI-aki\ComfyUI-aki-v3\ComfyUI\models\loras\(v2)nilou-000004.safetensors",
    r"F:\software\ComfyUI-aki\ComfyUI-aki-v3\ComfyUI\models\loras\hutaonew-v3-v100-000026.safetensors",
    r"F:\software\ComfyUI-aki\ComfyUI-aki-v3\ComfyUI\models\loras\ganyu-v100.safetensors",
]

# ControlNet 配置: path=模型路径, config=diffusers配置仓库, preprocess=预处理方式, scale=可选单独强度
CN_BASE = r"F:\software\ComfyUI-aki\ComfyUI-aki-v3\ComfyUI\models\controlnet"
CONTROLNET_LIST = [
    {"name": "Canny 线稿",    "path": f"{CN_BASE}\\control_v11p_sd15_canny_fp16.safetensors",         "config": "lllyasviel/sd-controlnet-canny",       "preprocess": "canny",         "scale": 0.7},
    {"name": "OpenPose 姿态",  "path": f"{CN_BASE}\\control_v11p_sd15_openpose_fp16.safetensors",      "config": "lllyasviel/sd-controlnet-openpose",    "preprocess": "openpose",      "scale": 0.5},
    {"name": "Depth 深度",     "path": f"{CN_BASE}\\control_v11f1p_sd15_depth_fp16.safetensors",       "config": "lllyasviel/sd-controlnet-depth",       "preprocess": "depth",         "scale": 0.2},
    {"name": "NormalBae 法线","path": f"{CN_BASE}\\control_v11p_sd15_normalbae_fp16.safetensors",      "config": "lllyasviel/sd-controlnet-normalbae",   "preprocess": "normalbae",     "scale": 0.6},
    {"name": "Lineart 线稿",   "path": f"{CN_BASE}\\control_v11p_sd15_lineart_fp16.safetensors",       "config": "lllyasviel/control_v11p_sd15_lineart",     "preprocess": "lineart",       "scale": 0.3},
    {"name": "Lineart Anime",  "path": f"{CN_BASE}\\control_v11p_sd15s2_lineart_anime_fp16.safetensors","config": "lllyasviel/control_v11p_sd15s2_lineart_anime","preprocess": "lineart_anime", "scale": 0.7},
    {"name": "Scribble 涂鸦",  "path": f"{CN_BASE}\\control_v11p_sd15_scribble_fp16.safetensors",      "config": "lllyasviel/control_v11p_sd15_scribble",    "preprocess": "scribble",      "scale": 0.6},
    {"name": "SoftEdge 柔边",  "path": f"{CN_BASE}\\control_v11p_sd15_softedge_fp16.safetensors",      "config": "lllyasviel/control_v11p_sd15_softedge",    "preprocess": "softedge",      "scale": 0.6},
    {"name": "MLSD 线段",      "path": f"{CN_BASE}\\control_v11p_sd15_mlsd_fp16.safetensors",          "config": "lllyasviel/control_v11p_sd15_mlsd",        "preprocess": "mlsd",          "scale": 0.5},
    {"name": "Seg 语义分割",   "path": f"{CN_BASE}\\control_v11p_sd15_seg_fp16.safetensors",           "config": "lllyasviel/control_v11p_sd15_seg",         "preprocess": "seg",           "scale": 0.6},
    {"name": "Tile 分块",      "path": f"{CN_BASE}\\control_v11f1e_sd15_tile_fp16.safetensors",        "config": "lllyasviel/control_v11f1e_sd15_tile",  "preprocess": "tile",          "scale": 0.4},
    {"name": "Inpaint 重绘",   "path": f"{CN_BASE}\\control_v11p_sd15_inpaint_fp16.safetensors",       "config": "lllyasviel/control_v11p_sd15_inpaint", "preprocess": "none",          "scale": 1.0},
    {"name": "Shuffle 重组",   "path": f"{CN_BASE}\\control_v11e_sd15_shuffle_fp16.safetensors",       "config": "lllyasviel/control_v11e_sd15_shuffle", "preprocess": "none",          "scale": 0.6},
    {"name": "IP2P 指令编辑",  "path": f"{CN_BASE}\\control_v11e_sd15_ip2p_fp16.safetensors",          "config": "lllyasviel/control_v11e_sd15_ip2p",    "preprocess": "none",          "scale": 0.6},
]

# 控制图列表（参考图/线稿/姿态图等，按 ControlNet 类型预处理）
CONTROL_IMAGE_LIST = [
    r"F:\software\ComfyUI-aki\ComfyUI-aki-v3\ComfyUI\output\ayaka_out_20260607_144737_seed3208092386_batch1.png",
]

# 生成带时间戳的输出文件名,防止被覆盖
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
OUTPUT_NAME = rf"F:\software\ComfyUI-aki\ComfyUI-aki-v3\ComfyUI\output\img_{timestamp}.png"
EMB_PATH = r"F:\software\ComfyUI-aki\ComfyUI-aki-v3\ComfyUI\models\embeddings"
BASE_CONFIG_REPO = "runwayml/stable-diffusion-v1-5"

# ======================
# 采样器配置
# ======================
DEFAULT_SCHEDULER_TYPE = "DPMSolverMultistep"  # 默认采样器类型
NUM_INFERENCE_STEPS = 20
GUIDANCE_SCALE = 7.0
SEED = -1
WIDTH = 768
HEIGHT = 768
UPSCALE_SIZE = 0       # 放大目标尺寸（0 = 不放大，直接输出原始尺寸；填 1536 才启用放大）
BATCH_COUNT = 1
CONTROLNET_SCALE = 1.0
IMG2IMG_STRENGTH = 0.55  # 图生图重绘强度 (0.0-1.0), 1.0=完全重绘, 0.0=保持原图

# ======================
# 显存优化配置
# ======================
ENABLE_VAE_TILING = True   # VAE分块解码，降低显存（推荐开启；已自动禁用冗余的 vae_slicing）
ENABLE_SEQUENTIAL_CPU_OFFLOAD = False  # 顺序CPU卸载，极大降低显存但速度较慢
ENABLE_TORCH_COMPILE = False  # torch.compile UNet 加速（首次编译约 1-2 分钟，之后每步快 20-40%）
                               # [WARN] Windows 不支持 triton，必须保持 False，否则直接报错崩溃

# ======================
# ADetailer 配置(面部/手部修复)
# ======================
DEFAULT_ENABLE_ADETAILER = False  # 默认是否启用 ADetailer 修复
ADETAILER_PROMPT = "masterpiece, best quality, detailed face, detailed hands"  # 修复用的提示词
ADETAILER_NEGATIVE_PROMPT = "blurry, deformed, distorted, disfigured, bad hands, bad face"  # 负面提示词
ADETAILER_DENOISING_STRENGTH = 0.2  # 重绘强度 (0.1-0.5),越高变化越大
ADETAILER_INPAINT_PADDING = 32  # 检测框填充像素数
FACE_DETECTION_CONFIDENCE = 0.2  # 面部检测置信度阈值

PROMPT = (
    '1girl, Chihaya Anon, BanG Dream! style, medium pink hair, twin tails, amber eyes, gentle expression, slight awkward smile, school uniform, white shirt, gray pleated skirt, standing pose, upper body, soft studio lighting, rim light, soft shadow, clean line art, vibrant color, high saturation, anime key visual, masterpiece, best quality, ultra detailed, 8k, sharp focus, cinematic composition, depth of field, soft texture, delicate facial features'
)
NEGATIVE_PROMPT = "EasyNegative,badhandv4, blurry, ugly, deformed,EasyNegativeV2"

SCHEDULER_MAP = {
    "DDPM": DDPMScheduler,
    "PNDM": PNDMScheduler,
    "LMSDiscrete": LMSDiscreteScheduler,
    "EulerDiscrete": EulerDiscreteScheduler,
    "EulerAncestralDiscrete": EulerAncestralDiscreteScheduler,
    "DPMSolverMultistep": DPMSolverMultistepScheduler,
    "UniPCMultistep": UniPCMultistepScheduler,
}

# 采样器描述信息(用于展示给用户)
SCHEDULER_DESCRIPTIONS = {
    "DDPM": "基础采样器，稳定但较慢",
    "PNDM": "快速采样器，适合快速生成",
    "LMSDiscrete": "线性多步法，平衡速度和质量",
    "EulerDiscrete": "欧拉采样器，速度快",
    "EulerAncestralDiscrete": "欧拉祖先采样器，有随机性",
    "DPMSolverMultistep": "DPM多步采样器，推荐默认选项",
    "UniPCMultistep": "统一预测校正器，高质量",
}

# ======================
# WD Tagger 配置
# ======================
COMFYUI_MODEL_DIR = "F:/software/ComfyUI-aki/ComfyUI-aki-v3/ComfyUI/custom_nodes/ComfyUI-WD14-Tagger/models"


# ============================================================
#                     通用辅助函数
# ============================================================
def _print_section(title: str) -> None:
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


def _prompt_index(
    items: list,
    title: str,
    *,
    allow_empty: bool = False,
    empty_label: str = "",
    multi: bool = False,
    hint: str = "",
    label_fn=None,
) -> list[int]:
    """通用交互式索引选择。"""
    _print_section(title)
    for i, item in enumerate(items):
        label = label_fn(item) if label_fn else os.path.basename(str(item))
        print(f"   [{i}] {label}")
    print("=" * 60)
    if hint:
        print(hint)

    max_index = len(items) - 1
    while True:
        try:
            if multi:
                prompt_text = f"> 请输入编号 (0-{max_index}): "
            elif allow_empty:
                prompt_text = f"> 请输入编号 (0-{max_index}), 或直接按回车{empty_label}: "
            else:
                prompt_text = f"> 请输入编号 (0-{max_index}), 或直接按回车选择默认[0]: "

            user_input = input(prompt_text).strip()
            if not user_input:
                return [] if (multi or allow_empty) else [0]

            indices = [int(x.strip()) for x in user_input.replace(",", " ").split() if x.strip()]
            if all(0 <= idx <= max_index for idx in indices):
                return list(dict.fromkeys(indices))
            print(f"[ERR] 错误: 请输入 0 到 {max_index} 之间的数字")
        except ValueError:
            print("[ERR] 错误: 请输入有效的数字" + ("，多个编号用逗号或空格分隔" if multi else ""))


# ============================================================
#              Stable Diffusion 功能函数
# ============================================================
def select_model() -> str:
    indices = _prompt_index(SD_MODEL_LIST, " 可用模型列表:")
    selected_index = indices[0]
    selected_model = SD_MODEL_LIST[selected_index]
    print(f"\n[OK] 已选择模型 [{selected_index + 1}/{len(SD_MODEL_LIST)}]: {os.path.basename(selected_model)}")
    print("=" * 60 + "\n")
    return selected_model


def select_lora() -> list[dict]:
    if not LORA_LIST:
        print("[WARN] 没有可用的LoRA，跳过选择")
        return []

    while True:
        # 1. 选择 LoRA 编号
        indices = _prompt_index(
            LORA_LIST,
            "可用 LoRA 列表:",
            multi=True,
            hint="提示: 可以选择多个LoRA，用逗号分隔（如: 0,1,2）\n   直接按回车表示不使用LoRA",
        )
        if not indices:
            print("\n[OK] 未选择任何LoRA")
            print("=" * 60 + "\n")
            return []

        # 2. 为每个 LoRA 设置权重
        selected_loras = []
        print(f"\n[OK] 已选择 {len(indices)} 个LoRA，请为每个设置权重:")
        for idx in indices:
            lora_path = LORA_LIST[idx]
            weight = _prompt_lora_weight(lora_path)
            selected_loras.append({"path": lora_path, "weight": weight})

        # 3. 确认选择结果
        print("\n" + "=" * 60)
        print("当前 LoRA 选择:")
        for i, lora_info in enumerate(selected_loras, start=1):
            print(f"   {i}. {os.path.basename(lora_info['path'])}  权重={lora_info['weight']}")
        print("=" * 60)
        print("   [y] 确认选择")
        print("   [r] 重新选择")
        print("   [n] 取消（不使用 LoRA）")

        while True:
            choice = input("> 请确认 (y/r/n, 默认 y): ").strip().lower()
            if choice in ("", "y", "yes"):
                print("[OK] LoRA 选择已确认\n" + "=" * 60 + "\n")
                return selected_loras
            elif choice in ("r",):
                print("... 重新选择 LoRA...\n")
                break  # 跳出内层循环，回到外层 while 重新选择
            elif choice in ("n", "no"):
                print("\n[OK] 已取消 LoRA 选择")
                print("=" * 60 + "\n")
                return []
            else:
                print("[ERR] 错误: 请输入 y（确认）、r（重选）或 n（取消）")


def _prompt_lora_weight(lora_path: str, default: float = 1.0) -> float:
    """交互式询问单个 LoRA 的权重。"""
    while True:
        user_input = input(
            f"  > {os.path.basename(lora_path)} 权重 (0.0-2.0, 默认 {default}): "
        ).strip()
        if not user_input:
            return default
        try:
            w = float(user_input)
            if 0.0 <= w <= 2.0:
                return w
            print("  [ERR] 错误: 请输入 0.0 到 2.0 之间的数值")
        except ValueError:
            print("  [ERR] 错误: 请输入有效的数字")


def select_controlnets() -> list[dict]:
    if not CONTROLNET_LIST:
        print("[WARN] 没有可用的 ControlNet，跳过")
        return []

    indices = _prompt_index(
        CONTROLNET_LIST,
        " 可用 ControlNet 列表:",
        multi=True,
        label_fn=lambda item: f"{item['name']}  scale={item.get('scale', CONTROLNET_SCALE)}  ({os.path.basename(item['path'])})",
        hint="Tip: 可选择多个 ControlNet，用逗号分隔（如: 0,1,2）\n   直接按回车表示不使用 ControlNet",
    )
    if not indices:
        print("\n[OK] 未使用 ControlNet")
        print("=" * 60 + "\n")
        return []

    selected_controlnets = [CONTROLNET_LIST[idx] for idx in indices]
    print(f"\n[OK] 已选择 {len(selected_controlnets)} 个 ControlNet:")
    for idx, cn in zip(indices, selected_controlnets):
        print(f"   [{idx}] {cn['name']}  scale={cn.get('scale', CONTROLNET_SCALE)}")
    print("=" * 60 + "\n")
    return selected_controlnets


def select_control_image() -> str:
    indices = _prompt_index(CONTROL_IMAGE_LIST, "Image 控制图列表:")
    selected = CONTROL_IMAGE_LIST[indices[0]]
    print(f"\n[OK] 已选择控制图: {os.path.basename(selected)}")
    print("=" * 60 + "\n")
    return selected


def prompt_batch_count() -> int:
    while True:
        user_input = input(f"> 请输入批量生成数量 (默认 {BATCH_COUNT}): ").strip()
        if not user_input:
            return BATCH_COUNT
        try:
            count = int(user_input)
            if count >= 1:
                print(f"[OK] 将批量生成 {count} 张图片\n")
                return count
        except ValueError:
            pass
        print("[ERR] 错误: 请输入大于等于 1 的整数")


def prompt_img2img_strength() -> float:
    """交互式询问图生图重绘强度。"""
    while True:
        user_input = input(f"> 请输入图生图重绘强度 (0.0-1.0, 默认 {IMG2IMG_STRENGTH}): ").strip()
        if not user_input:
            print(f"[OK] 使用默认重绘强度: {IMG2IMG_STRENGTH}\n")
            return IMG2IMG_STRENGTH
        try:
            strength = float(user_input)
            if 0.0 <= strength <= 1.0:
                print(f"[OK] 设置重绘强度为: {strength}")
                if strength < 0.3:
                    print("   提示: 较低的值会更多保留原图特征")
                elif strength > 0.7:
                    print("   提示: 较高的值会产生更大的变化")
                print()
                return strength
            else:
                print("[ERR] 错误: 请输入 0.0 到 1.0 之间的数值")
        except ValueError:
            print("[ERR] 错误: 请输入有效的数字")


def select_scheduler() -> str:
    """交互式选择采样器。"""
    _print_section(" 可用采样器列表:")
    scheduler_names = list(SCHEDULER_MAP.keys())
    for i, name in enumerate(scheduler_names):
        desc = SCHEDULER_DESCRIPTIONS.get(name, "")
        default_mark = " ⭐ 默认" if name == DEFAULT_SCHEDULER_TYPE else ""
        print(f"   [{i}] {name}{default_mark}")
        if desc:
            print(f"       {desc}")
    print("=" * 60)
    print(f"提示: 直接按回车使用默认采样器 [{DEFAULT_SCHEDULER_TYPE}]")
    
    max_index = len(scheduler_names) - 1
    while True:
        try:
            user_input = input(f"> 请输入编号 (0-{max_index}), 或直接按回车选择默认[{DEFAULT_SCHEDULER_TYPE}]: ").strip()
            if not user_input:
                selected_name = DEFAULT_SCHEDULER_TYPE
                selected_index = scheduler_names.index(DEFAULT_SCHEDULER_TYPE)
                print(f"\n[OK] 已选择采样器 [{selected_index + 1}/{len(scheduler_names)}]: {selected_name}")
                print("=" * 60 + "\n")
                return selected_name
            
            index = int(user_input)
            if 0 <= index <= max_index:
                selected_name = scheduler_names[index]
                print(f"\n[OK] 已选择采样器 [{index + 1}/{len(scheduler_names)}]: {selected_name}")
                print("=" * 60 + "\n")
                return selected_name
            else:
                print(f"[ERR] 错误: 请输入 0 到 {max_index} 之间的数字")
        except ValueError:
            print("[ERR] 错误: 请输入有效的数字")


def get_controlnet_scales(controlnets: list[dict]) -> list[float]:
    return [cn.get("scale", CONTROLNET_SCALE) for cn in controlnets]


def validate_paths(
    model_path: str,
    loras: list[dict],
    controlnets: list[dict] | None = None,
    control_image_path: str | None = None,
) -> bool:
    paths = {
        "模型文件": model_path,
        "Embedding文件夹": EMB_PATH,
    }
    for i, lora_info in enumerate(loras, start=1):
        paths[f"LoRA文件[{i}]"] = lora_info["path"]
    for i, controlnet in enumerate(controlnets or [], start=1):
        paths[f"ControlNet模型[{i}]"] = controlnet["path"]
    if control_image_path:
        paths["控制图"] = control_image_path

    for name, path in paths.items():
        if not os.path.exists(path):
            print(f"[ERR] 错误：{name} 路径不存在: {path}")
            return False

    output_dir = os.path.dirname(OUTPUT_NAME)
    os.makedirs(output_dir, exist_ok=True)
    return True


def get_device() -> str:
    """检测运行设备，区分 GPU/CPU 版本 torch 并给出明确提示。"""
    # 1. 检查 CUDA 是否可用
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        cuda_version = torch.version.cuda or "N/A"
        print(f" 使用设备: cuda ({gpu_name}, CUDA {cuda_version})")
        return "cuda"

    # 2. CUDA 不可用 — 诊断原因
    print("\n" + "=" * 60)
    print("[WARN] 未检测到 GPU 加速！")
    print("=" * 60)

    # 2a. 检查是否是 CPU 版 torch
    torch_version = torch.__version__
    if "+cpu" in torch_version:
        print(f"[INFO] 当前安装的是 CPU 版 torch ({torch_version})")
        print("   CPU 版不支持 CUDA，需要替换为 GPU 版。")
        print()
        print("修复命令（RTX 3060 专用）:")
        print("   pip install torch==2.5.1+cu124 "
              "--index-url https://download.pytorch.org/whl/cu124 --no-deps")
    else:
        # 2b. GPU 版 torch 但 CUDA 仍不可用 — 驱动问题
        print(f"[INFO] 当前 torch 版本: {torch_version}（非 CPU 版）")
        print("   但 CUDA 仍不可用，可能原因:")
        print("   1. NVIDIA 驱动未安装或版本过旧")
        print("   2. 系统中无 NVIDIA GPU")
        print("   3. CUDA Toolkit 版本不匹配")
        print()
        print("排查命令:")
        print("   nvidia-smi          # 检查驱动和 GPU")
        print("   python -c \"import torch; print(torch.version.cuda)\"")

    print("=" * 60)
    print("[WARN] 将使用 CPU 生成，速度会非常慢！")
    print("=" * 60 + "\n")
    return "cpu"


def load_pipeline(model_path: str, device: str, controlnets: list[dict] | None = None) -> Any:
    print("... 正在加载模型...")
    dtype = torch.float16 if device == "cuda" else torch.float32
    common_kwargs = {
        "torch_dtype": dtype,
        "safety_checker": None,
        "use_safetensors": True,
        "config": BASE_CONFIG_REPO,
        "local_files_only": False,  # 允许从网络下载缺失的配置文件
    }

    if controlnets:
        print(f"... 正在加载 {len(controlnets)} 个 ControlNet...")
        cn_models = []
        for i, controlnet in enumerate(controlnets, start=1):
            cn_model = ControlNetModel.from_single_file(
                controlnet["path"],
                torch_dtype=dtype,
                config=controlnet["config"],
                local_files_only=False,  # 允许从网络下载缺失的配置文件
            )
            cn_models.append(cn_model)
            print(f"[OK] ControlNet [{i}/{len(controlnets)}] 已加载: {controlnet['name']}")

        controlnet_arg = cn_models[0] if len(cn_models) == 1 else cn_models
        pipe = StableDiffusionControlNetPipeline.from_single_file(
            model_path,
            controlnet=controlnet_arg,
            **common_kwargs,
        ).to(device)
        return pipe

    return StableDiffusionPipeline.from_single_file(model_path, **common_kwargs).to(device)


def setup_scheduler(pipe: Any, scheduler_type: str) -> None:
    print(f"... 设置采样器: {scheduler_type}")
    scheduler_cls = SCHEDULER_MAP.get(scheduler_type)
    if scheduler_cls is None:
        print(f"[WARN] 未知的采样器类型: {scheduler_type}，使用默认采样器")
        return
    pipe.scheduler = scheduler_cls.from_config(pipe.scheduler.config)
    print(f"[OK] 采样器已设置为: {scheduler_type}")


def optimize_pipeline(pipe: Any, device: str) -> None:
    if device == "cuda":
        # [OK] cuDNN benchmark：固定分辨率时自动选最快卷积算法（提速 5-15%）
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True  # 同时开 cuDNN TF32（对 Ampere 架构有效）

        # [OK] 注意力加速优先级：xformers > SDPA（PyTorch内置）> attention_slicing
        xformers_ok = False
        try:
            pipe.enable_xformers_memory_efficient_attention()
            print("[OK] xformers 内存高效注意力已启用（速度最优）")
            xformers_ok = True
        except Exception as e:
            print(f"ℹ xformers 不可用（{str(e)[:60]}）")

        if not xformers_ok:
            # SDPA：PyTorch 2.0+ 内置，无需额外安装，速度接近 xformers
            # diffusers >= 0.21 支持 enable_flash_attention / 默认已用 SDPA
            try:
                # diffusers 0.21+ 的正式 SDPA 开关
                pipe.enable_flash_attention()
                print("[OK] Flash Attention（SDPA）已启用（PyTorch 内置，无需 xformers）")
            except AttributeError:
                # 旧版 diffusers 无此接口，但 PyTorch 2.0+ 的 SDPA 已自动生效
                # 此时只需关闭 attention_slicing 让模型走默认的 SDPA 路径
                try:
                    pipe.disable_attention_slicing()
                except Exception:
                    pass
                print("[OK] PyTorch SDPA 自动生效（PyTorch 2.0+ 内置加速，无需 xformers）")
            except Exception:
                # 最终兜底：attention_slicing
                pipe.enable_attention_slicing()
                print("[OK] Attention Slicing 已启用（兜底方案）")
    else:
        pipe.enable_attention_slicing()
        print("[OK] CPU 模式优化已启用")

    # VAE 优化：Tiling 和 Slicing 二选一，同时开会增加调度开销
    # - VAE Tiling：分块解码，适合高分辨率（≥768），显存优先
    # - VAE Slicing：逐批解码，适合批量生成，这里批量=1无意义
    if ENABLE_VAE_TILING:
        pipe.vae.enable_tiling()
        #  不再同时调用 enable_slicing()：Tiling 已覆盖其功能，同时开反而更慢
        print("[OK] VAE Tiling 已启用（分块解码，适合高分辨率）")
    else:
        # 不开 Tiling 时才开 Slicing（批量生成时有用）
        pipe.vae.enable_slicing()
        print("ℹ VAE Tiling 已禁用，启用 VAE Slicing")

    # Sequential CPU Offload（最后开，会覆盖上面的注意力设置）
    if ENABLE_SEQUENTIAL_CPU_OFFLOAD and device == "cuda":
        try:
            pipe.enable_sequential_cpu_offload()
            print("[OK] Sequential CPU Offload 已启用（极大降低显存，速度较慢）")
        except Exception as e:
            print(f"[WARN] Sequential CPU Offload 失败: {str(e)[:50]}")

    # torch.compile UNet（可选，首次慢但后续每步快 20-40%）
    if ENABLE_TORCH_COMPILE and device == "cuda":
        try:
            pipe.unet = torch.compile(pipe.unet, mode="reduce-overhead", fullgraph=True)
            print("[OK] torch.compile UNet 已启用（首次推理需要额外编译时间）")
        except Exception as e:
            print(f"[WARN] torch.compile 失败（可忽略）: {str(e)[:60]}")


def load_embedding(pipe: Any, embedding_folder: str, device: str) -> None:
    if not os.path.isdir(embedding_folder):
        print(f"[WARN] Embedding 文件夹不存在: {embedding_folder}")
        return

    loaded_count = 0
    failed_count = 0
    skipped_count = 0
    
    for file in os.listdir(embedding_folder):
        if not file.endswith((".safetensors", ".pt")):
            continue

        emb_path = os.path.join(embedding_folder, file)
        print(f"\n 处理文件: {file}")
        
        try:
            # 加载 embedding 文件
            if file.endswith(".safetensors"):
                emb = load_file(emb_path)
                print(f"  [OK] safetensors 加载成功，包含 {len(emb)} 个 keys")
            else:
                # .pt 文件加载 - 不使用 weights_only 以兼容旧格式
                try:
                    emb = torch.load(emb_path, map_location=device, weights_only=False)
                except Exception:
                    # 如果失败，尝试使用 weights_only=True
                    emb = torch.load(emb_path, map_location=device, weights_only=True)
                print(f"  [OK] pt 文件加载成功，包含 {len(emb) if isinstance(emb, dict) else '非dict'} 个 keys")

                # [OK] 兼容 A1111 WebUI 格式：string_to_param 嵌套结构
                # 格式：{"string_to_token": {token: id}, "string_to_param": {token: Tensor}, ...}
                if isinstance(emb, dict) and "string_to_param" in emb:
                    raw = emb["string_to_param"]
                    # string_to_param 可能是 dict 或 ParameterDict（.data 属性）
                    if hasattr(raw, "items"):
                        items = dict(raw.items())
                    else:
                        items = {k: raw[k] for k in raw}
                    # 将 ParameterDict 中的 Parameter 转为普通 Tensor
                    emb = {k: (v.data if hasattr(v, 'data') and not isinstance(v, torch.Tensor) else v)
                           for k, v in items.items()}
                    print(f"  ... 检测到 A1111 格式，已解析 string_to_param，共 {len(emb)} 个 token")
            
            # 检查是否为字典格式
            if not isinstance(emb, dict):
                print(f"  >> 跳过：非字典格式 (类型: {type(emb).__name__})")
                skipped_count += 1
                continue

            # 显示所有 keys 用于调试
            print(f"  [INFO] Keys: {list(emb.keys())[:5]}{'...' if len(emb) > 5 else ''}")

            # 遍历 embedding 中的每个 token
            file_loaded = 0
            for token_name, tensor in emb.items():
                # 关键：检查是否为 Tensor 类型
                if not isinstance(tensor, torch.Tensor):
                    print(f"  >> 跳过非Tensor数据: {token_name} (类型: {type(tensor).__name__})")
                    skipped_count += 1
                    continue
                    
                if token_name in pipe.tokenizer.get_vocab():
                    print(f"  >> 跳过：'{token_name}' 已存在于词表中")
                    skipped_count += 1
                    continue

                tokens_added = pipe.tokenizer.add_tokens(token_name)
                if tokens_added <= 0:
                    print(f"  [WARN] 警告：'{token_name}' 添加token失败 (返回值: {tokens_added})")
                    skipped_count += 1
                    continue

                pipe.text_encoder.resize_token_embeddings(len(pipe.tokenizer))
                token_id = pipe.tokenizer.convert_tokens_to_ids(token_name)

                with torch.no_grad():
                    # 处理不同维度的 tensor
                    if tensor.dim() == 1:
                        tensor = tensor.unsqueeze(0)
                    pipe.text_encoder.get_input_embeddings().weight.data[token_id] = tensor[0].to(device)

                loaded_count += 1
                file_loaded += 1
                print(f"  [OK] 加载成功: '{token_name}' (token_id: {token_id}, shape: {tensor.shape})")
            
            if file_loaded == 0:
                print(f"  [WARN] 该文件没有成功加载任何 embedding")
                
        except Exception as e:
            failed_count += 1
            print(f"  [ERR] 加载失败: {str(e)}")
            traceback.print_exc()

    print(f"\n{'='*60}")
    print(f" Embedding 加载统计:")
    print(f"   [OK] 成功加载: {loaded_count} 个")
    print(f"   >> 跳过: {skipped_count} 个")
    print(f"   [ERR] 失败: {failed_count} 个")
    print(f"{'='*60}")


def load_loras(pipe: Any, loras: list[dict]) -> None:
    """加载多个 LoRA 并设置权重。
    loras: [{"path": ..., "weight": ...}, ...]
    """
    if not loras:
        print("[WARN] 未加载任何LoRA")
        return

    print(f"... 正在加载 {len(loras)} 个LoRA...")
    adapter_names = []
    adapter_scales = []

    for i, lora_info in enumerate(loras, start=1):
        lora_path = lora_info["path"]
        weight = lora_info["weight"]
        # 每个 LoRA 必须使用独立的 adapter_name（项目规范）
        adapter_name = f"lora_{i}"
        try:
            pipe.load_lora_weights(lora_path, adapter_name=adapter_name)
            adapter_names.append(adapter_name)
            adapter_scales.append(weight)
            print(
                f"[OK] LoRA [{i}/{len(loras)}] 加载成功: "
                f"{os.path.basename(lora_path)}  权重={weight}  adapter={adapter_name}"
            )
        except Exception as e:
            print(f"[ERR] LoRA [{i}] 加载失败: {os.path.basename(lora_path)}")
            print(f"   错误信息: {e}")
            sys.exit(1)

    # 设置各 adapter 的权重并融合
    pipe.set_adapters(adapter_names, adapter_weights=adapter_scales)
    pipe.fuse_lora()  # 必须 fuse 才能生效（项目规范）
    print(f"[OK] 已融合 {len(adapter_names)} 个 LoRA，权重: {dict(zip(adapter_names, adapter_scales))}")


def preprocess_control_image(image: Image.Image, preprocess_type: str) -> Image.Image:
    """根据 ControlNet 类型预处理控制图。"""
    if preprocess_type == "none":
        return image.convert("RGB")

    try:
        from controlnet_aux import (
            CannyDetector,
            HEDdetector,
            LineartAnimeDetector,
            LineartDetector,
            MidasDetector,
            MLSDdetector,
            NormalBaeDetector,
            OpenposeDetector,
            PidiNetDetector,
            SamDetector,
            ZoeDetector,
        )

        DETECTOR_MAP = {
            "canny": lambda: CannyDetector()(image),
            "depth": lambda: MidasDetector.from_pretrained("lllyasviel/Annotators")(image),
            "openpose": lambda: OpenposeDetector.from_pretrained("lllyasviel/Annotators")(image),
            "normalbae": lambda: NormalBaeDetector.from_pretrained("lllyasviel/Annotators")(image),
            "lineart": lambda: LineartDetector.from_pretrained("lllyasviel/Annotators")(image),
            "lineart_anime": lambda: LineartAnimeDetector.from_pretrained("lllyasviel/Annotators")(image),
            "scribble": lambda: HEDdetector.from_pretrained("lllyasviel/Annotators")(image, scribble=True),
            "softedge": lambda: PidiNetDetector.from_pretrained("lllyasviel/Annotators")(image),
            "mlsd": lambda: MLSDdetector.from_pretrained("lllyasviel/Annotators")(image),
            "seg": lambda: SamDetector.from_pretrained("ybelkada/segment-anything", subfolder="checkpoints")(image),
            "tile": lambda: ZoeDetector.from_pretrained("lllyasviel/Annotators")(image),
        }

        detector_fn = DETECTOR_MAP.get(preprocess_type)
        if detector_fn:
            return detector_fn()
        print(f"[WARN] 未知的预处理类型: {preprocess_type}，使用原图")
    except ImportError:
        print("[WARN] 未安装 controlnet_aux，将直接使用原图作为控制图")
        print("   安装命令: pip install controlnet_aux")
    except Exception as e:
        print(f"[WARN] 控制图预处理失败 ({preprocess_type}): {e}")
        print("   将直接使用原图作为控制图")

    return image.convert("RGB")


def prepare_control_images(
    control_image_path: str,
    controlnets: list[dict],
    width: int,
    height: int,
) -> list[Image.Image]:
    print(f"... 正在预处理控制图: {os.path.basename(control_image_path)}")
    source_image = Image.open(control_image_path).convert("RGB")
    control_images = []

    for i, controlnet in enumerate(controlnets, start=1):
        control_image = preprocess_control_image(source_image, controlnet["preprocess"])
        control_image = control_image.resize((width, height), Image.Resampling.LANCZOS)
        control_images.append(control_image)
        print(
            f"[OK] ControlNet [{i}/{len(controlnets)}] 控制图就绪 "
            f"({controlnet['name']}, {controlnet['preprocess']}) -> {width}x{height}"
        )

    return control_images


def prompt_seed() -> int:
    """交互式询问种子值。"""
    print(f"\n 种子设置")
    print(f"   种子用于控制生成的随机性，相同种子+相同参数=相同结果")
    print(f"   范围: 0 ~ 4294967295 (2^32-1)")
    while True:
        user_input = input(f"> 请输入种子 (-1 = 随机, 默认 {SEED}): ").strip()
        if not user_input:
            print(f"[OK] 使用默认种子: {SEED} ({'随机' if SEED == -1 else '固定值'})\n")
            return SEED
        try:
            seed = int(user_input)
            if seed == -1:
                print(f"[OK] 已设置: 随机种子 (每次生成不同)\n")
                return -1
            elif 0 <= seed <= 4294967295:
                print(f"[OK] 已设置种子: {seed} (固定值，可复现结果)\n")
                return seed
            else:
                print(f"[ERR] 错误: 种子值必须在 0 ~ 4294967295 之间，或 -1 表示随机")
        except ValueError:
            print(f"[ERR] 错误: 请输入有效的整数")


def resolve_seed(seed: int) -> int:
    if seed == -1:
        seed = torch.randint(0, 2**32 - 1, (1,)).item()
        print(f" 使用随机种子: {seed}")
    else:
        print(f" 使用指定种子: {seed}")
    return seed


def next_batch_seed(base_seed: int, batch_index: int, use_random: bool) -> int:
    if use_random:
        return torch.randint(0, 2**32 - 1, (1,)).item()
    return base_seed + batch_index


def _next_output_index(directory: str, name: str, ext: str) -> int:
    """根据已有文件计算下一个可用序号。"""
    if not os.path.isdir(directory):
        return 1

    max_index = 0
    prefix = f"{name}_"
    for filename in os.listdir(directory):
        if not filename.startswith(prefix) or not filename.endswith(ext):
            continue
        suffix = filename[len(prefix) : -len(ext)]
        if suffix.isdigit():
            max_index = max(max_index, int(suffix))
    return max_index + 1


def build_output_paths(base_path: str, count: int) -> list[str]:
    """生成简洁输出路径,如 img_1.png、img_2.png。"""
    directory = os.path.dirname(base_path)
    name, ext = os.path.splitext(os.path.basename(base_path))
    start_index = _next_output_index(directory, name, ext)
    return [
        os.path.join(directory, f"{name}_{start_index + i}{ext}")
        for i in range(count)
    ]


def _encode_long_prompt(pipe: Any, prompt: str, negative_prompt: str, device: str):
    """
    处理超过 77 token 的长提示词（CLIP 硬限制）。
    原理：按逗号分割标签，按 75 token 分组编码，保证标签完整性。
    支持 SD1.5 / ControlNet pipeline，无需额外安装 compel。
    """
    tokenizer = pipe.tokenizer
    text_encoder = pipe.text_encoder
    max_len = tokenizer.model_max_length  # 通常是 77
    chunk_token_limit = max_len - 2  # 留出 BOS/EOS，实际 75

    def split_by_commas(text: str) -> list[str]:
        """按逗号分割，保留逗号后的空格"""
        # 先按逗号分割，然后去除每个标签的首尾空格
        parts = [p.strip() for p in text.split(',')]
        # 过滤空字符串
        return [p for p in parts if p]

    def build_chunks_from_tags(tags: list[str]) -> list[list[str]]:
        """将标签列表按 token 限制分组，保证不切开单个标签"""
        chunks = []
        current_chunk = []
        current_tokens = 0

        for tag in tags:
            # 计算当前标签的 token 数（含逗号分隔符）
            tag_text = tag if not current_chunk else f", {tag}"
            tag_tokens = len(tokenizer.encode(tag_text, add_special_tokens=False))

            # 如果当前块加上新标签会超限，且当前块不为空，则保存当前块
            if current_tokens + tag_tokens > chunk_token_limit and current_chunk:
                chunks.append(current_chunk)
                current_chunk = [tag]
                current_tokens = len(tokenizer.encode(tag, add_special_tokens=False))
            else:
                current_chunk.append(tag)
                current_tokens += tag_tokens

        # 添加最后一个块
        if current_chunk:
            chunks.append(current_chunk)

        return chunks

    def encode_chunks(text: str):
        # 先尝试完整 tokenize 检查长度
        token_ids = tokenizer.encode(text, add_special_tokens=False)
        
        # 如果不超过限制，直接编码
        if len(token_ids) <= chunk_token_limit:
            ids = [tokenizer.bos_token_id] + token_ids + [tokenizer.eos_token_id]
            ids += [tokenizer.pad_token_id] * (max_len - len(ids))
            ids = ids[:max_len]
            input_ids = torch.tensor([ids], device=device)
            with torch.no_grad():
                return text_encoder(input_ids)[0]

        # 超过限制，按逗号分割后智能分组
        tags = split_by_commas(text)
        print(f"   [NOTE] 提示词过长，按逗号分割为 {len(tags)} 个标签")
        
        tag_chunks = build_chunks_from_tags(tags)
        print(f"    智能分组为 {len(tag_chunks)} 个块（保证标签完整）")

        chunk_embeddings = []
        for i, chunk_tags in enumerate(tag_chunks, 1):
            # 重新组合为字符串
            chunk_text = ', '.join(chunk_tags)
            chunk_token_ids = tokenizer.encode(chunk_text, add_special_tokens=False)
            
            # 手动加 BOS/EOS，padding 到 max_len
            ids = [tokenizer.bos_token_id] + chunk_token_ids + [tokenizer.eos_token_id]
            ids += [tokenizer.pad_token_id] * (max_len - len(ids))
            ids = ids[:max_len]
            input_ids = torch.tensor([ids], device=device)
            
            with torch.no_grad():
                emb = text_encoder(input_ids)[0]  # (1, max_len, 768)
            chunk_embeddings.append(emb)
            
            # 调试信息：显示每个块的标签数量和 token 数
            print(f"      块 {i}: {len(chunk_tags)} 个标签, {len(chunk_token_ids)} tokens")

        # 多块取均值（均值比拼接更稳定，避免维度爆炸）
        if len(chunk_embeddings) == 1:
            return chunk_embeddings[0]
        return torch.stack(chunk_embeddings).mean(dim=0)

    prompt_embeds = encode_chunks(prompt)
    negative_embeds = encode_chunks(negative_prompt)
    return prompt_embeds, negative_embeds


def generate_image(
    pipe: Any,
    *,
    device: str,
    seed: int,
    width: int,
    height: int,
    upscale_size: int,
    control_images: list[Image.Image] | None = None,
    controlnet_scales: list[float] | None = None,
    strength: float = 1.0,
    prompt: str | None = None,
) -> Image.Image:
    generator = torch.Generator(device=device).manual_seed(seed)
    actual_prompt = prompt or PROMPT

    # 检测 prompt 是否超过 77 token，超过则走长提示词编码
    token_count = len(pipe.tokenizer.encode(actual_prompt, add_special_tokens=False))
    neg_count = len(pipe.tokenizer.encode(NEGATIVE_PROMPT, add_special_tokens=False))
    use_long_prompt = token_count > 75 or neg_count > 75  # 留 2 个 BOS/EOS 位

    pipe_kwargs = {
        "num_inference_steps": NUM_INFERENCE_STEPS,
        "guidance_scale": GUIDANCE_SCALE,
        "width": width,
        "height": height,
        "generator": generator,
    }

    if use_long_prompt:
        # 用长提示词编码，传 prompt_embeds 而非 prompt 字符串
        prompt_embeds, negative_prompt_embeds = _encode_long_prompt(
            pipe, actual_prompt, NEGATIVE_PROMPT, device
        )
        pipe_kwargs["prompt_embeds"] = prompt_embeds
        pipe_kwargs["negative_prompt_embeds"] = negative_prompt_embeds
        print(f"   [NOTE] 长提示词模式（{token_count} tokens，已分块编码，无截断）")
    else:
        pipe_kwargs["prompt"] = actual_prompt
        pipe_kwargs["negative_prompt"] = NEGATIVE_PROMPT

    if control_images:
        if len(control_images) == 1:
            pipe_kwargs["image"] = control_images[0]
            pipe_kwargs["controlnet_conditioning_scale"] = controlnet_scales[0]
        else:
            pipe_kwargs["image"] = control_images
            pipe_kwargs["controlnet_conditioning_scale"] = controlnet_scales

    # 如果 strength < 1.0, 添加 strength 参数进行图生图
    if strength < 1.0:
        pipe_kwargs["strength"] = strength

    print(f"... 正在生成图片 ({width}x{height})...")
    if strength < 1.0:
        print(f"   重绘强度: {strength}")

    with torch.inference_mode():
        image = pipe(**pipe_kwargs).images[0]

    # 清理显存
    if device == "cuda":
        torch.cuda.empty_cache()

    # 放大处理（upscale_size <= 0 或等于生成尺寸时跳过，节省时间）
    if upscale_size and upscale_size > 0 and (width != upscale_size or height != upscale_size):
        print(f"... 正在放大图片至 {upscale_size}x{upscale_size}...")
        image = image.convert("RGB")
        image = image.resize((upscale_size, upscale_size), Image.Resampling.LANCZOS)
        print(f"[OK] 图片已从 {width}x{height} 放大至 {upscale_size}x{upscale_size}")

    return image


def generate_batch(
    pipe: Any,
    *,
    device: str,
    base_seed: int,
    batch_count: int,
    width: int,
    height: int,
    upscale_size: int,
    control_images: list[Image.Image] | None = None,
    controlnet_scales: list[float] | None = None,
    scheduler_type: str = DEFAULT_SCHEDULER_TYPE,
    strength: float = 1.0,
    prompt: str | None = None,
) -> list[tuple[Image.Image, int]]:
    use_random_seed = base_seed == -1
    results: list[tuple[Image.Image, int]] = []

    print("开始批量生成图片...")
    print(f"   采样器: {scheduler_type}")
    print(f"   步数: {NUM_INFERENCE_STEPS} | 引导系数: {GUIDANCE_SCALE}")
    if upscale_size and upscale_size > 0 and (width != upscale_size or height != upscale_size):
        print(f"   尺寸: {width}x{height} -> 放大至 {upscale_size}x{upscale_size}")
    else:
        print(f"   尺寸: {width}x{height}（不放大）")
    print(f"   批量数量: {batch_count}")
    if prompt:
        print(f"   提示词: {prompt[:80]}{'...' if len(prompt) > 80 else ''}")
    if strength < 1.0:
        print(f"   重绘强度: {strength} (图生图模式)")
    if control_images:
        if len(control_images) == 1:
            print(f"   ControlNet 强度: {controlnet_scales[0]}")
        else:
            print(f"   ControlNet 数量: {len(control_images)} | 强度: {controlnet_scales}")

    for batch_index in range(batch_count):
        seed = next_batch_seed(base_seed, batch_index, use_random_seed)
        print(f"\n--- 第 {batch_index + 1}/{batch_count} 张 | 种子: {seed} ---")

        image = generate_image(
            pipe,
            device=device,
            seed=seed,
            width=width,
            height=height,
            upscale_size=upscale_size,
            control_images=control_images,
            controlnet_scales=controlnet_scales,
            strength=strength,
            prompt=prompt,
        )
        results.append((image, seed))

        if device == "cuda":
            torch.cuda.empty_cache()

    return results


def save_generation_info(
    output_path: str,
    *,
    prompt: str,
    negative_prompt: str,
    model_path: str,
    loras: list[dict],
    controlnet_scales: list[float] | None,
    seed: int,
    scheduler_type: str,
) -> None:
    """保存生成参数到与图片同名的 .txt 文件。"""
    info_path = os.path.splitext(output_path)[0] + ".txt"

    lines = []
    lines.append(f"提示词: {prompt}")
    lines.append(f"负面词: {negative_prompt}")
    lines.append(f"模型: {os.path.basename(model_path)}")

    if loras:
        lora_strs = [f"{os.path.basename(l['path'])} (权重={l['weight']})" for l in loras]
        lines.append(f"LoRA: {', '.join(lora_strs)}")
    else:
        lines.append("LoRA: 无")

    if controlnet_scales:
        lines.append(f"ControlNet 强度: {controlnet_scales}")
    else:
        lines.append("ControlNet 强度: 无")

    lines.append(f"种子: {seed}")
    lines.append(f"采样器: {scheduler_type}")

    with open(info_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"[OK] 参数已保存: {info_path}")


def save_batch_results(
    results: list[tuple[Image.Image, int]],
    *,
    prompt: str = "",
    negative_prompt: str = "",
    model_path: str = "",
    loras: list[dict] | None = None,
    controlnet_scales: list[float] | None = None,
    scheduler_type: str = DEFAULT_SCHEDULER_TYPE,
) -> None:
    print("\n 正在保存批量结果...")
    output_paths = build_output_paths(OUTPUT_NAME, len(results))
    for batch_index, ((image, _seed), output_path) in enumerate(zip(results, output_paths)):
        image.save(output_path)
        file_size_mb = os.path.getsize(output_path) / (1024 * 1024)
        print(f"[OK] [{batch_index + 1}/{len(results)}] {output_path} ({file_size_mb:.2f} MB)")

        # 自动保存生成参数 .txt
        save_generation_info(
            output_path,
            prompt=prompt,
            negative_prompt=negative_prompt,
            model_path=model_path,
            loras=loras or [],
            controlnet_scales=controlnet_scales,
            seed=_seed,
            scheduler_type=scheduler_type,
        )


def detect_faces(image: Image.Image, confidence_threshold: float = 0.5) -> list[tuple[int, int, int, int]]:
    """检测图像中的人脸区域，返回 [(x1, y1, x2, y2), ...] 人脸边界框列表"""
    try:
        import mediapipe as mp
        mp_face = mp.solutions.face_detection.FaceDetection(
            model_selection=1,
            min_detection_confidence=confidence_threshold
        )
        img_rgb = np.array(image.convert("RGB"))
        results = mp_face.process(img_rgb)
        boxes = []
        if results.detections:
            h, w = img_rgb.shape[:2]
            for detection in results.detections:
                bbox = detection.location_data.relative_bounding_box
                x1 = int(bbox.xmin * w)
                y1 = int(bbox.ymin * h)
                bw = int(bbox.width * w)
                bh = int(bbox.height * h)
                boxes.append((x1, y1, x1 + bw, y1 + bh))
        mp_face.close()
        return boxes
    except ImportError:
        print("[WARN] 未安装 mediapipe，跳过面部检测")
        print("   安装命令: pip install mediapipe")
        return []
    except Exception as e:
        print(f"[WARN] 面部检测失败: {e}")
        return []


def apply_adetailer(
    pipe: Any,
    image: Image.Image,
    device: str,
    seed: int,
    enable_adetailer: bool = False,
) -> Image.Image:
    """应用 ADetailer 修复面部和手部细节"""
    if not enable_adetailer:
        return image

    print("\n[INFO] 正在启动 ADetailer 修复...")
    face_boxes = detect_faces(image, FACE_DETECTION_CONFIDENCE)
    if not face_boxes:
        print("  [WARN] 未检测到人脸，跳过修复")
        return image
    print(f"  [OK] 检测到 {len(face_boxes)} 个人脸区域")
    result_image = image.copy()

    for i, (x1, y1, x2, y2) in enumerate(face_boxes):
        print(f"  ... 修复第 {i+1}/{len(face_boxes)} 个人脸...")
        padding = ADETAILER_INPAINT_PADDING
        x1, y1 = max(0, x1 - padding), max(0, y1 - padding)
        x2, y2 = min(image.width, x2 + padding), min(image.height, y2 + padding)
        face_crop = image.crop((x1, y1, x2, y2))
        mask = Image.new("L", face_crop.size, 255)
        generator = torch.Generator(device=device).manual_seed(seed + i)
        try:
            inpainted = pipe(
                prompt=ADETAILER_PROMPT,
                negative_prompt=ADETAILER_NEGATIVE_PROMPT,
                image=face_crop,
                mask_image=mask,
                strength=ADETAILER_DENOISING_STRENGTH,
                num_inference_steps=NUM_INFERENCE_STEPS,
                guidance_scale=GUIDANCE_SCALE,
                generator=generator,
            ).images[0]
            result_image.paste(inpainted, (x1, y1))
            print(f"  [OK] 第 {i+1} 个人脸修复完成")
        except Exception as e:
            print(f"  [ERR] 第 {i+1} 个人脸修复失败: {e}")
            continue

    if device == "cuda":
        torch.cuda.empty_cache()
    print("[OK] ADetailer 修复完成\n")
    return result_image


def prompt_upscale_size(gen_width: int, gen_height: int) -> int:
    """交互式询问是否放大及目标尺寸。
    返回放大目标尺寸（正整数），0 表示不放大。
    """
    print(f"\nTip: 当前生成尺寸: {gen_width}x{gen_height}")
    print("   放大可提升细节，但需要额外时间（LANCZOS 插值，CPU 处理）")
    print("   常用放大尺寸: 1024 / 1536 / 2048")
    while True:
        user_input = input("> 请输入放大目标尺寸（0 或直接回车 = 不放大）: ").strip()
        if not user_input or user_input == "0":
            print("[OK] 不放大，直接输出原始尺寸\n")
            return 0
        try:
            size = int(user_input)
            if size < 256:
                print("[ERR] 错误: 放大尺寸不能小于 256")
                continue
            if size <= max(gen_width, gen_height):
                print(f"[WARN] 提示: 目标尺寸 {size} 不大于生成尺寸，将直接输出原始图（不放大）")
                print(f"[OK] 已确认尺寸: {size}\n")
            else:
                print(f"[OK] 生成后将放大至 {size}x{size}\n")
            return size
        except ValueError:
            print("[ERR] 错误: 请输入有效的整数")


def prompt_adetailer_config() -> bool:
    """交互式询问是否启用 ADetailer。"""
    while True:
        default_str = "否" if not DEFAULT_ENABLE_ADETAILER else "是"
        user_input = input(f"> 是否启用 ADetailer 面部修复? (y/n, 默认 {default_str}): ").strip().lower()
        if not user_input:
            return DEFAULT_ENABLE_ADETAILER
        if user_input in ['y', 'yes', '是']:
            print("[OK] ADetailer 已启用\n")
            return True
        elif user_input in ['n', 'no', '否']:
            print("[OK] ADetailer 已禁用\n")
            return False
        else:
            print("[ERR] 错误: 请输入 y/n 或直接按回车使用默认值")


# ============================================================
#            Stable Diffusion 图片生成主流程
# ============================================================
def aigc_generate(prompt: str | None = None) -> None:
    """Stable Diffusion 图片生成完整流程。可传入 prompt 覆盖默认提示词。"""
    global PROMPT
    if prompt:
        PROMPT = prompt
        print(f"\n[NOTE] 使用提示词: {prompt[:100]}{'...' if len(prompt) > 100 else ''}")

    model_path = select_model()
    selected_loras = select_lora()
    selected_controlnets = select_controlnets()
    control_image_path = select_control_image() if selected_controlnets else None
    batch_count = prompt_batch_count()
    seed_value = prompt_seed()
    scheduler_type = select_scheduler()
    strength = prompt_img2img_strength() if selected_controlnets else 1.0
    upscale_size = prompt_upscale_size(WIDTH, HEIGHT)
    enable_adetailer = prompt_adetailer_config()

    if not validate_paths(model_path, selected_loras, selected_controlnets, control_image_path):
        return

    device = get_device()
    pipe = load_pipeline(model_path, device, selected_controlnets)
    setup_scheduler(pipe, scheduler_type)
    optimize_pipeline(pipe, device)

    print("... 正在加载 Embedding...")
    load_embedding(pipe, EMB_PATH, device)
    load_loras(pipe, selected_loras)

    control_images = None
    controlnet_scales = None
    if selected_controlnets and control_image_path:
        control_images = prepare_control_images(control_image_path, selected_controlnets, WIDTH, HEIGHT)
        controlnet_scales = get_controlnet_scales(selected_controlnets)

    base_seed = resolve_seed(seed_value)

    try:
        results = generate_batch(
            pipe,
            device=device,
            base_seed=base_seed,
            batch_count=batch_count,
            width=WIDTH,
            height=HEIGHT,
            upscale_size=upscale_size,
            control_images=control_images,
            controlnet_scales=controlnet_scales,
            scheduler_type=scheduler_type,
            strength=strength,
        )
        save_batch_results(
            results,
            prompt=PROMPT,
            negative_prompt=NEGATIVE_PROMPT,
            model_path=model_path,
            loras=selected_loras,
            controlnet_scales=controlnet_scales,
            scheduler_type=scheduler_type,
        )
        print(f"\n 全部完成，共生成 {len(results)} 张图片")
    except Exception as e:
        print(f"[ERR] 生成失败: {e}")
        traceback.print_exc()
        return


# ============================================================
#              WD 1.4 Tagger 标签分析功能
# ============================================================
def check_onnx_runtime():
    """检查ONNX Runtime是否安装"""
    try:
        import onnxruntime as ort
        print(f"[OK] ONNX Runtime: {ort.__version__}")
        print(f"[OK] 可用提供者: {', '.join(ort.get_available_providers())}")
        return True
    except ImportError:
        print("[ERR] ONNX Runtime: 未安装")
        print("\n请运行以下命令安装:")
        print("pip install onnxruntime-gpu  # GPU版本（推荐）")
        print("# 或")
        print("pip install onnxruntime      # CPU版本")
        return False


def get_installed_models():
    """获取已安装的WD Tagger模型列表"""
    if not os.path.exists(COMFYUI_MODEL_DIR):
        print(f"[ERR] 模型目录不存在: {COMFYUI_MODEL_DIR}")
        return []
    models = []
    for file in os.listdir(COMFYUI_MODEL_DIR):
        if file.endswith(".onnx"):
            model_name = file[:-5]
            csv_file = os.path.join(COMFYUI_MODEL_DIR, f"{model_name}.csv")
            if os.path.exists(csv_file):
                models.append(model_name)
                print(f"[OK] 找到模型: {model_name}")
    if not models:
        print("[WARN] 未找到可用的模型文件")
    return models


def _load_wd_onnx_session(model_name: str, *, quiet: bool = False):
    """加载 WD Tagger ONNX 会话（屏蔽 CUDA 检测 stderr 噪音）。"""
    import onnxruntime as ort
    ort.set_default_logger_severity(3)

    model_path = os.path.join(COMFYUI_MODEL_DIR, f"{model_name}.onnx")
    csv_path = os.path.join(COMFYUI_MODEL_DIR, f"{model_name}.csv")
    if not os.path.exists(model_path):
        if not quiet:
            print(f"[ERR] 错误: 模型文件不存在: {model_path}")
        return None, None, None
    if not os.path.exists(csv_path):
        if not quiet:
            print(f"[ERR] 错误: 标签文件不存在: {csv_path}")
        return None, None, None

    if not quiet:
        print(f"\n正在加载模型: {model_name}")
        print("   正在初始化 ONNX Runtime（CUDA 检测中）...")
        sys.stdout.flush()

    old_stderr_fd = os.dup(2)
    devnull_fd = os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull_fd, 2)
    os.close(devnull_fd)
    try:
        session = ort.InferenceSession(model_path, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    finally:
        os.dup2(old_stderr_fd, 2)
        os.close(old_stderr_fd)

    if not quiet:
        if "CUDAExecutionProvider" in session.get_providers():
            print("[OK] 模型加载成功（GPU加速）")
        else:
            print("[OK] 模型加载成功（CPU推理，WD Tagger模型小，CPU也很快）")
        print("  [OK] ONNX 模型加载完成")

    return session, csv_path, model_path


def _load_wd_tag_list(csv_path: str) -> tuple[list[str], int | None, int | None]:
    tags: list[str] = []
    general_index = None
    character_index = None
    with open(csv_path, encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            if general_index is None and row[2] == "0":
                general_index = reader.line_num - 2
            elif character_index is None and row[2] == "4":
                character_index = reader.line_num - 2
            tags.append(row[1].replace("_", " "))
    return tags, general_index, character_index


def _prepare_wd_input(image_path: str, session, *, quiet: bool = False):
    if not os.path.exists(image_path):
        if not quiet:
            print(f"\n[ERR] 错误: 找不到图片文件 '{image_path}'")
        else:
            print(f"  [WARN] 图片不存在: {image_path}")
        return None

    if not quiet:
        print(f"正在加载图片: {image_path}")
    image = Image.open(image_path).convert("RGB")
    if not quiet:
        print(f"图片尺寸: {image.size}")
        print("正在预处理图片...")

    input_tensor = session.get_inputs()[0]
    height = input_tensor.shape[1]
    ratio = float(height) / max(image.size)
    new_size = tuple(int(x * ratio) for x in image.size)
    image = image.resize(new_size, Image.LANCZOS)
    square = Image.new("RGB", (height, height), (255, 255, 255))
    square.paste(image, ((height - new_size[0]) // 2, (height - new_size[1]) // 2))
    image_array = np.array(square).astype(np.float32)
    image_array = image_array[:, :, ::-1]
    return input_tensor, np.expand_dims(image_array, 0)


def _run_wd_tagger(
    image_path: str,
    model_name: str = "wd-v1-4-moat-tagger-v2",
    threshold: float = 0.25,
    character_threshold: float = 0.50,
    *,
    quiet: bool = False,
    debug_top_n: int = 20,
) -> dict | None:
    """WD 1.4 Tagger 核心推理；quiet=True 时减少日志。"""
    session, csv_path, _ = _load_wd_onnx_session(model_name, quiet=quiet)
    if session is None:
        if quiet:
            print(f"  [WARN] WD模型文件缺失: {model_name}")
        return None

    prepared = _prepare_wd_input(image_path, session, quiet=quiet)
    if prepared is None:
        return None
    input_tensor, image_array = prepared

    if not quiet:
        print("正在读取标签数据...")
    tags, general_index, character_index = _load_wd_tag_list(csv_path)

    if not quiet:
        print("正在分析图片标签（推理中，请稍候）...")
        sys.stdout.flush()
    label_name = session.get_outputs()[0].name
    probs = session.run([label_name], {input_tensor.name: image_array})[0]
    if not quiet:
        print("[OK] 推理完成")

    result = list(zip(tags, probs[0]))
    rating = result[:general_index] if general_index else []
    general = [item for item in result[general_index:character_index] if item[1] > threshold]
    character = [item for item in result[character_index:] if item[1] > character_threshold]
    all_tags = character + general
    tag_string = ", ".join(item[0] for item in all_tags)

    if not quiet:
        all_character = sorted(result[character_index:], key=lambda x: x[1], reverse=True)
        print(f"\n[INFO] [调试] 角色标签 TOP {debug_top_n}（原始置信度，不受阈值限制）:")
        for tag, conf in all_character[:debug_top_n]:
            mark = "[OK]" if conf > character_threshold else "[ERR] 被过滤"
            print(f"  {mark} {tag} ({conf:.2%})")

        all_general = sorted(result[general_index:character_index], key=lambda x: x[1], reverse=True)
        print(f"\n[INFO] [调试] 一般/copyright标签 TOP {debug_top_n}（原始置信度）:")
        for tag, conf in all_general[:debug_top_n]:
            mark = "[OK]" if conf > threshold else "[ERR] 被过滤"
            print(f"  {mark} {tag} ({conf:.2%})")

        if rating:
            top_rating = sorted(rating, key=lambda x: x[1], reverse=True)[:3]
            print("\n[INFO] [调试] Rating 标签:")
            for tag, conf in top_rating:
                print(f"  • {tag} ({conf:.2%})")

        print("\n===== WD 1.4 Tagger 分析结果 =====")
        print(f"模型: {model_name}")
        print(f"阈值: general={threshold}, character={character_threshold}")
        print("-" * 50)
        if character:
            print(f"\n 角色标签 ({len(character)}个):")
            for tag, confidence in character:
                print(f"  • {tag} ({confidence:.2%})")
        if general:
            print(f"\n 一般标签 ({len(general)}个):")
            for tag, confidence in general:
                print(f"  • {tag} ({confidence:.2%})")
        print("\n" + "=" * 40)
        print("完整标签字符串（可直接用于Stable Diffusion）:")
        print(tag_string)
        print("=" * 40)

    return {
        "character": character,
        "general": general,
        "all": all_tags,
        "tag_string": tag_string,
    }


def tag_image(image_path, model_name="wd-v1-4-moat-tagger-v2", threshold=0.25,
              character_threshold=0.50, debug_top_n=20):
    """
    使用WD 1.4 Tagger分析图片
    参数:
        image_path: 图片路径
        model_name: 模型名称（不含扩展名）
        threshold: 一般标签置信度阈值(0-1), copyright标签也在此区间, 0.25可避免过滤掉copyright
        character_threshold: 角色标签置信度阈值(0-1), 角色标签通常在50%-80%, 建议0.50
        debug_top_n: 调试信息中显示的TOP N数量
    返回: dict(character, general, all, tag_string) 或 None
    """
    return _run_wd_tagger(
        image_path,
        model_name=model_name,
        threshold=threshold,
        character_threshold=character_threshold,
        quiet=False,
        debug_top_n=debug_top_n,
    )


def tag_image_quiet(
    image_path: str,
    model_name: str = "wd-v1-4-moat-tagger-v2",
    threshold: float = 0.25,
    character_threshold: float = 0.50,
) -> str | None:
    """静默模式分析图片标签（批量生成专用，减少输出）。
    返回 tag_string 或 None。
    """
    result = _run_wd_tagger(
        image_path,
        model_name=model_name,
        threshold=threshold,
        character_threshold=character_threshold,
        quiet=True,
    )
    return result["tag_string"] if result else None


def tagger_main() -> str | None:
    """WD Tagger 完整交互流程。返回 tag_string 或 None。"""
    print("\n" + "=" * 50)
    print("WD 1.4 Tagger - 使用ComfyUI本地模型")
    print("=" * 50)

    if not check_onnx_runtime():
        return None

    print("\n正在扫描ComfyUI模型目录...")
    print(f"目录: {COMFYUI_MODEL_DIR}\n")
    models = get_installed_models()
    if not models:
        print("\n请先在ComfyUI中下载WD14-Tagger模型")
        return None

    choice = input("\n是否继续分析图片？(y/n): ").strip().lower()
    if choice != 'y':
        print("\n已取消操作")
        return None

    # 选择模型
    if len(models) > 1:
        print("\n可用模型:")
        for i, model in enumerate(models, 1):
            print(f"  {i}. {model}")
        model_choice = input(f"\n选择模型 (1-{len(models)}, 默认2): ").strip()
        if model_choice.isdigit() and 1 <= int(model_choice) <= len(models):
            selected_model = models[int(model_choice) - 1]
        else:
            selected_model = models[1] if len(models) > 1 else models[0]
    else:
        selected_model = models[0]
    print(f"\n使用模型: {selected_model}")

    # 输入图片路径
    image_path = input("请输入图片路径 (默认test.png): ").strip()
    image_path = image_path.replace('"', '').replace("'", '')
    if not image_path:
        image_path = "test.png"

    # 阈值设置
    print(f"\n 阈值设置")
    print(f"   一般标签阈值：控制普通标签的过滤严格度（默认 0.25）")
    print(f"   角色标签阈值：控制角色/版权标签的过滤严格度（默认 0.50）")
    print(f"   提示：降低阈值会获得更多标签，提高阈值只保留高置信度标签")
    
    tag_threshold = 0.25
    char_threshold = 0.50
    
    custom_threshold = input(f"> 请输入一般标签阈值 (0.0-1.0, 默认 {tag_threshold}): ").strip()
    if custom_threshold:
        try:
            tag_threshold = float(custom_threshold)
            if not (0.0 <= tag_threshold <= 1.0):
                print(f"[WARN] 阈值超出范围，使用默认值 {0.25}")
                tag_threshold = 0.25
            else:
                print(f"[OK] 一般标签阈值设置为: {tag_threshold}")
        except ValueError:
            print(f"[WARN] 输入无效，使用默认值 {0.25}")
    
    custom_char = input(f"> 请输入角色标签阈值 (0.0-1.0, 默认 {char_threshold}): ").strip()
    if custom_char:
        try:
            char_threshold = float(custom_char)
            if not (0.0 <= char_threshold <= 1.0):
                print(f"[WARN] 阈值超出范围，使用默认值 {0.50}")
                char_threshold = 0.50
            else:
                print(f"[OK] 角色标签阈值设置为: {char_threshold}")
        except ValueError:
            print(f"[WARN] 输入无效，使用默认值 {0.50}")
    
    print()

    result = tag_image(image_path, model_name=selected_model, 
                      threshold=tag_threshold, character_threshold=char_threshold)
    return result["tag_string"] if result else None


# ============================================================
#              批量生成功能（离线工具必备）
# ============================================================
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff"}


def scan_image_files(folder: str) -> list[str]:
    """扫描文件夹中的所有图片文件，返回排序后的路径列表。"""
    if not os.path.isdir(folder):
        print(f"[ERR] 错误: 文件夹不存在: {folder}")
        return []
    images = []
    for fname in sorted(os.listdir(folder)):
        ext = os.path.splitext(fname)[1].lower()
        if ext in IMAGE_EXTENSIONS:
            images.append(os.path.join(folder, fname))
    return images


def batch_generate_from_folder() -> None:
    """批量生成主流程：输入文件夹 → 分析标签 → 生成新图 → 自动保存"""
    _print_section(" 批量生成模式（文件夹 → 分析标签 → 生成新图）")

    # ---- 1. 输入文件夹 ----
    input_folder = input("> 请输入图片文件夹路径: ").strip().replace('"', '').replace("'", '')
    if not input_folder:
        print("[ERR] 错误: 未输入文件夹路径")
        return
    if not os.path.isdir(input_folder):
        print(f"[ERR] 错误: 文件夹不存在: {input_folder}")
        return

    image_files = scan_image_files(input_folder)
    if not image_files:
        print("[ERR] 错误: 文件夹中没有找到图片文件")
        print(f"   支持的格式: {', '.join(sorted(IMAGE_EXTENSIONS))}")
        return
    print(f"[OK] 找到 {len(image_files)} 张图片")

    # ---- 2. 输出文件夹 ----
    default_output = os.path.join(input_folder, "batch_output")
    output_folder = input(f"> 请输入输出文件夹路径 (默认 {default_output}): ").strip().replace('"', '').replace("'", '')
    if not output_folder:
        output_folder = default_output
    os.makedirs(output_folder, exist_ok=True)
    print(f"[OK] 输出目录: {output_folder}")

    # ---- 3. WD Tagger 设置 ----
    if not check_onnx_runtime():
        return
    models = get_installed_models()
    if not models:
        print("[ERR] 错误: 未找到 WD Tagger 模型")
        return

    if len(models) > 1:
        print("\n可用 WD Tagger 模型:")
        for i, m in enumerate(models, 1):
            print(f"  {i}. {m}")
        mc = input(f"> 选择模型 (1-{len(models)}, 默认2): ").strip()
        tagger_model = models[int(mc) - 1] if mc.isdigit() and 1 <= int(mc) <= len(models) else (models[1] if len(models) > 1 else models[0])
    else:
        tagger_model = models[0]
    print(f"[OK] WD Tagger 模型: {tagger_model}")

    tag_threshold = 0.25
    char_threshold = 0.50
    custom_threshold = input(f"> 一般标签阈值 (默认 {tag_threshold}): ").strip()
    if custom_threshold:
        try:
            tag_threshold = float(custom_threshold)
        except ValueError:
            pass
    custom_char = input(f"> 角色标签阈值 (默认 {char_threshold}): ").strip()
    if custom_char:
        try:
            char_threshold = float(custom_char)
        except ValueError:
            pass

    # ---- 4. SD 生成设置（只需选一次） ----
    model_path = select_model()
    selected_loras = select_lora()
    selected_controlnets = select_controlnets()
    # 批量模式下不使用 ControlNet 控制图（每张图标签不同）
    if selected_controlnets:
        print("[WARN] 批量模式下 ControlNet 将使用统一控制图")
        control_image_path = select_control_image()
    else:
        control_image_path = None
    # 每张源图生成几张
    while True:
        user_input = input(f"> 每张源图生成几张新图 (默认 {BATCH_COUNT}): ").strip()
        if not user_input:
            batch_per_image = BATCH_COUNT
            break
        try:
            batch_per_image = int(user_input)
            if batch_per_image >= 1:
                print(f"[OK] 每张源图将生成 {batch_per_image} 张新图\n")
                break
        except ValueError:
            pass
        print("[ERR] 错误: 请输入大于等于 1 的整数")
    scheduler_type = select_scheduler()
    strength = prompt_img2img_strength() if selected_controlnets else 1.0
    upscale_size = prompt_upscale_size(WIDTH, HEIGHT)
    enable_adetailer = prompt_adetailer_config()

    # ---- 5. 确认信息 ----
    _print_section(" 批量生成确认")
    print(f"  输入文件夹: {input_folder}")
    print(f"  输出文件夹: {output_folder}")
    print(f"  图片数量: {len(image_files)}")
    print(f"  每张源图生成: {batch_per_image} 张")
    print(f"  总生成数: {len(image_files) * batch_per_image}")
    print(f"  放大尺寸: {upscale_size if upscale_size > 0 else '不放大'}")
    print(f"  WD Tagger: {tagger_model}")
    print(f"  SD 模型: {os.path.basename(model_path)}")
    if selected_loras:
        for l in selected_loras:
            print(f"  LoRA: {os.path.basename(l['path'])} x{l['weight']}")
    confirm = input("\n> 确认开始批量生成? (y/n, 默认y): ").strip().lower()
    if confirm == 'n':
        print("已取消")
        return

    # ---- 6. 加载 SD Pipeline（只加载一次） ----
    if not validate_paths(model_path, selected_loras, selected_controlnets, control_image_path):
        return

    device = get_device()
    pipe = load_pipeline(model_path, device, selected_controlnets)
    setup_scheduler(pipe, scheduler_type)
    optimize_pipeline(pipe, device)

    print("... 正在加载 Embedding...")
    load_embedding(pipe, EMB_PATH, device)
    load_loras(pipe, selected_loras)

    control_images = None
    controlnet_scales = None
    if selected_controlnets and control_image_path:
        control_images = prepare_control_images(control_image_path, selected_controlnets, WIDTH, HEIGHT)
        controlnet_scales = get_controlnet_scales(selected_controlnets)

    base_seed = resolve_seed(SEED)
    use_random_seed = SEED == -1

    # ---- 7. 批量处理 ----
    total_success = 0
    total_fail = 0
    image_index = 0

    _print_section(" 开始批量生成")
    for img_idx, src_path in enumerate(image_files):
        image_index += 1
        src_name = os.path.splitext(os.path.basename(src_path))[0]
        print(f"\n{'─' * 60}")
        print(f" [{img_idx + 1}/{len(image_files)}] {os.path.basename(src_path)}")
        print(f"{'─' * 60}")

        # 7a. WD Tagger 分析标签
        print(f"  [INFO] 正在分析标签...")
        tag_string = tag_image_quiet(src_path, model_name=tagger_model,
                                     threshold=tag_threshold, character_threshold=char_threshold)
        if not tag_string:
            print(f"  [WARN] 标签分析失败，跳过此图")
            total_fail += batch_per_image
            continue
        print(f"  [NOTE] 标签: {tag_string[:100]}{'...' if len(tag_string) > 100 else ''}")

        # 7b. 生成图片
        for b_idx in range(batch_per_image):
            seed = next_batch_seed(base_seed, image_index * 1000 + b_idx, use_random_seed)
            print(f"   生成第 {b_idx + 1}/{batch_per_image} 张 (种子: {seed})...")

            try:
                result_img = generate_image(
                    pipe,
                    device=device,
                    seed=seed,
                    width=WIDTH,
                    height=HEIGHT,
                    upscale_size=upscale_size,
                    control_images=control_images,
                    controlnet_scales=controlnet_scales,
                    strength=strength,
                    prompt=tag_string,
                )

                # ADetailer 修复
                result_img = apply_adetailer(pipe, result_img, device, seed, enable_adetailer)

                # 7c. 保存
                out_name = f"{src_name}_gen_{b_idx + 1}.png"
                out_path = os.path.join(output_folder, out_name)
                result_img.save(out_path)
                file_size_mb = os.path.getsize(out_path) / (1024 * 1024)
                print(f"  [OK] 已保存: {out_name} ({file_size_mb:.2f} MB)")

                # 保存生成参数
                save_generation_info(
                    out_path,
                    prompt=tag_string,
                    negative_prompt=NEGATIVE_PROMPT,
                    model_path=model_path,
                    loras=selected_loras,
                    controlnet_scales=controlnet_scales,
                    seed=seed,
                    scheduler_type=scheduler_type,
                )

                total_success += 1
            except Exception as e:
                print(f"  [ERR] 生成失败: {e}")
                total_fail += 1

            if device == "cuda":
                torch.cuda.empty_cache()

    # ---- 8. 汇总 ----
    _print_section(" 批量生成完成")
    print(f"  [OK] 成功: {total_success} 张")
    print(f"  [ERR] 失败: {total_fail} 张")
    print(f"   输出目录: {output_folder}")


# ============================================================
#         云端文生图（百炼 DashScope · 免费额度模型）
# ============================================================

# 云端文生图配置（API Key：环境变量 DASHSCOPE_API_KEY / LLM_API_KEY，或项目根 .env）
CLOUD_IMG_MODEL = _CONFIG_CLOUD_IMG_MODEL  # 当前使用的模型（可在启动时交互选择）


def _mask_api_key(key: str) -> str:
    if not key:
        return "（未设置）"
    if len(key) <= 8:
        return "****"
    return f"...{key[-8:]}"


def _cloud_request_headers() -> dict[str, str]:
    """构建 DashScope 请求头；Key 为空时抛出 ValueError。"""
    key = _resolve_cloud_api_key()
    if not key:
        raise ValueError("missing_api_key")
    return {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {key}",
        "X-DashScope-Api-Key": key,
    }


def _print_api_key_help() -> None:
    root = os.path.dirname(os.path.abspath(__file__))
    print("\n[ERR] DashScope API Key 无效或未提供")
    print("   请到 https://dashscope.console.aliyun.com/ 创建 API Key，然后任选一种方式配置：")
    print(f"   1) 在项目根目录创建 {root}\\.env ：")
    print("      DASHSCOPE_API_KEY=sk-你的密钥")
    print("   2) PowerShell 当前会话：")
    print('      $env:DASHSCOPE_API_KEY = "sk-你的密钥"')
    print("   3) 重新运行脚本，在提示处粘贴 Key（仅本次有效）")


def _resolve_cloud_api_key() -> str:
    """获取 DashScope API Key；缺失时提示并支持本次交互输入。"""
    global CLOUD_IMG_API_KEY
    key = (
        CLOUD_IMG_API_KEY
        or os.environ.get("DASHSCOPE_API_KEY", "")
        or os.environ.get("LLM_API_KEY", "")
    ).strip()
    if key:
        CLOUD_IMG_API_KEY = key
        return key

    print("\n[ERR] 未配置 DashScope API Key，云端文生图无法调用")
    _print_api_key_help()
    print("   4) 下方直接输入（仅本次运行有效）")
    entered = input("> API Key（回车取消）: ").strip()
    if not entered:
        return ""
    CLOUD_IMG_API_KEY = entered
    os.environ["DASHSCOPE_API_KEY"] = entered
    return entered

# 百炼免费额度 · 图片生成模型：(显示名, 模型ID, 类型, 说明)
# 类型 t2i=文生图  sketch2i=线稿/涂鸦生图
CLOUD_IMG_MODEL_LIST = [
    ("wanx-v1",                  "wanx-v1",                  "t2i",      "万相 V1 文生图 免费额度"),
    ("wanx-sketch-to-image-lite","wanx-sketch-to-image-lite","sketch2i", "线稿/涂鸦生图 免费额度"),
]

# wanx-v1 官方允许的分辨率（固定枚举，不可自定义）
CLOUD_IMG_SIZE_WANX_V1 = [
    ("1:1  1024×1024",     "1024*1024"),
    ("9:16  720×1280",     "720*1280"),
    ("16:9 1280×720",     "1280*720"),
    ("2:3   768×1152",    "768*1152"),
]
# 线稿生图仅支持 768×768
CLOUD_IMG_SIZE_SKETCH = [
    ("1:1  768×768", "768*768"),
]


def _cloud_default_size(model: str) -> str:
    kind = _cloud_model_kind(model)
    if kind == "sketch2i":
        return "768*768"
    return "1024*1024"


def _cloud_model_kind(model: str) -> str:
    """返回模型类型：t2i / sketch2i。"""
    for _, mid, kind, _ in CLOUD_IMG_MODEL_LIST:
        if mid == model:
            return kind
    if "sketch" in model:
        return "sketch2i"
    return "t2i"


def cloud_select_size(model: str = "") -> str:
    """交互式选择云端文生图分辨率。"""
    kind = _cloud_model_kind(model)
    options = CLOUD_IMG_SIZE_SKETCH if kind == "sketch2i" else CLOUD_IMG_SIZE_WANX_V1
    _print_section(" 输出分辨率选择")
    for i, (label, _) in enumerate(options):
        print(f"   [{i}] {label}")
    print("=" * 60)
    while True:
        raw = input(f"> 请选择分辨率 (0-{len(options)-1}, 默认0): ").strip()
        if not raw:
            print(f"[OK] 使用默认分辨率: {options[0][0]}")
            return options[0][1]
        try:
            idx = int(raw)
            if 0 <= idx < len(options):
                label, size_str = options[idx]
                print(f"[OK] 已选择分辨率: {label}")
                return size_str
        except ValueError:
            pass
        print(f"[ERR] 请输入 0 到 {len(options)-1} 之间的数字")


def cloud_download_image(url: str, output_path: str) -> bool:
    """下载云端返回的图片 URL 并保存到本地。"""
    try:
        import urllib.request
        print(f"   ... 正在下载图片...")
        urllib.request.urlretrieve(url, output_path)
        file_size_mb = os.path.getsize(output_path) / (1024 * 1024)
        print(f"   [OK] 已保存: {output_path} ({file_size_mb:.2f} MB)")
        return True
    except Exception as e:
        print(f"   [ERR] 下载失败: {e}")
        return False


# 百炼 DashScope API 端点
CLOUD_IMG_T2I_URL = "https://dashscope.aliyuncs.com/api/v1/services/aigc/text2image/image-synthesis"
CLOUD_IMG_SKETCH_URL = "https://dashscope.aliyuncs.com/api/v1/services/aigc/image2image/image-synthesis"
CLOUD_IMG_TASK_URL = "https://dashscope.aliyuncs.com/api/v1/tasks/{task_id}"


def _resolve_image_url(path_or_url: str) -> str:
    """本地图片路径 → base64 data URL；http(s) 链接原样返回。"""
    import base64

    raw = path_or_url.strip().strip('"').strip("'")
    if raw.startswith(("http://", "https://")):
        return raw
    if not os.path.isfile(raw):
        raise FileNotFoundError(f"图片不存在: {raw}")
    ext = os.path.splitext(raw)[1].lower()
    mime_map = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}
    mime = mime_map.get(ext, "image/png")
    with open(raw, "rb") as fh:
        b64 = base64.b64encode(fh.read()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _cloud_build_body(
    model: str,
    prompt: str,
    negative_prompt: str,
    size: str,
    n: int,
    seed: int,
    sketch_image_url: str = "",
) -> tuple[str, dict]:
    """按模型类型构建请求体，返回 (submit_url, body)。"""
    kind = _cloud_model_kind(model)
    if kind == "sketch2i":
        if not sketch_image_url:
            raise ValueError("sketch2i 需要线稿/涂鸦图片")
        body = {
            "model": model,
            "input": {
                "prompt": prompt,
                "sketch_image_url": sketch_image_url,
            },
            "parameters": {
                "size": size,
                "n": n,
                "sketch_weight": 10,
            },
        }
        return CLOUD_IMG_SKETCH_URL, body

    # wanx-v1 文生图
    body = {
        "model": model,
        "input": {"prompt": prompt},
        "parameters": {
            "style": "<auto>",
            "size": size,
            "n": n,
        },
    }
    if negative_prompt:
        body["input"]["negative_prompt"] = negative_prompt
    if seed != -1:
        body["parameters"]["seed"] = seed
    return CLOUD_IMG_T2I_URL, body


# 百炼绿网红词替换表（WD Tagger 常见标签 → 安全替代词）
_SENSITIVE_REPLACEMENTS = {
    # 身体部位类
    "breasts":       "chest",
    "breast":        "chest",
    "cleavage":      "collar",
    "collarbone":    "shoulder",
    "upper body":    "portrait",
    "midriff":       "waist",
    "navel":         "waist",
    "thighs":        "legs",
    "thigh":         "leg",
    # 表情/动作类
    "parted lips":   "closed mouth",
    "open mouth":    "slightly open mouth",
    "blush":         "rosy cheeks",
    ":o":            "surprised expression",
    "pout":          "serious expression",
    # 服装类
    "see through":   "translucent fabric",
    "wet":           "damp",
    "lingerie":      "elegant dress",
    "underwear":     "casual wear",
    "bikini":        "swimwear outfit",
    "swimsuit":      "sport outfit",
    # 其他
    "nude":          "minimal clothing",
    "naked":         "minimal clothing",
    "topless":       "shirtless",
}


def _sanitize_prompt(prompt: str) -> tuple[str, list[str]]:
    """
    净化提示词，替换可能触发百炼绿网审核的敏感词。
    返回 (净化后的提示词, 被替换的词列表)。
    """
    replaced = []
    result = prompt
    # 按长度降序替换，避免短词先匹配导致长词匹配失败
    for bad, good in sorted(_SENSITIVE_REPLACEMENTS.items(), key=lambda x: -len(x[0])):
        pattern = re.compile(re.escape(bad), re.IGNORECASE)
        if pattern.search(result):
            replaced.append(bad)
            result = pattern.sub(good, result)
    return result, replaced


def cloud_generate(
    prompt: str,
    negative_prompt: str = "",
    size: str = "",
    n: int = 1,
    seed: int = -1,
    prompt_extend: bool = True,
    sketch_image_url: str = "",
) -> list[str]:
    """
    调用百炼图片生成 API（异步提交 + 轮询），返回图片 URL 列表。
    支持 wanx-v1 文生图、wanx-sketch-to-image-lite 线稿生图。
    """
    import json
    import time
    import urllib.request

    if not size:
        size = _cloud_default_size(CLOUD_IMG_MODEL)

    if not _resolve_cloud_api_key():
        print("   [ERR] 无 API Key，已取消")
        return []

    try:
        req_headers = _cloud_request_headers()
    except ValueError:
        _print_api_key_help()
        print("   [ERR] 无 API Key，已取消")
        return []

    # ── 0. 净化提示词（避免百炼绿网拦截）────────────────────
    prompt, replaced_words = _sanitize_prompt(prompt)
    if replaced_words:
        print(f"    已自动净化提示词，替换了 {len(replaced_words)} 个敏感词: {', '.join(replaced_words)}")

    # ── 1. 提交任务 ──────────────────────────────────────
    kind = _cloud_model_kind(CLOUD_IMG_MODEL)
    try:
        submit_url, body = _cloud_build_body(
            CLOUD_IMG_MODEL, prompt, negative_prompt, size, n, seed, sketch_image_url
        )
    except ValueError as e:
        print(f"   [ERR] {e}")
        return []

    kind_label = "线稿生图" if kind == "sketch2i" else "文生图"
    print(f"    {kind_label} | 模型: {CLOUD_IMG_MODEL} | 尺寸: {size} | 数量: {n}")
    print(f"    正在提交任务...")

    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        submit_url,
        data=data,
        headers={**req_headers, "X-DashScope-Async": "enable"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            submit_result = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="replace")
        print(f"   [ERR] API 错误 {e.code}: {err_body}")
        if e.code == 401:
            _print_api_key_help()
        return []
    except Exception as e:
        print(f"   [ERR] 请求失败: {e}")
        return []

    if "code" in submit_result:
        print(f"   [ERR] 提交失败: {submit_result.get('code')} - {submit_result.get('message')}")
        return []

    task_id = submit_result.get("output", {}).get("task_id", "")
    if not task_id:
        print(f"   [ERR] 未获取到 task_id，返回: {submit_result}")
        return []
    print(f"    任务已提交，task_id: {task_id[:16]}...")

    # ── 2. 轮询等待结果 ──────────────────────────────────
    poll_url = CLOUD_IMG_TASK_URL.format(task_id=task_id)
    max_wait = 300  # 最多等 5 分钟
    elapsed = 0
    poll_interval = 2  # 每 2 秒轮询一次

    spinner = ['⠋', '⠙', '⠹', '⠸', '⠼', '⠴', '⠦', '⠧', '⠇', '⠏']
    spin_i = 0
    last_status = ""
    while elapsed < max_wait:
        time.sleep(poll_interval)
        elapsed += poll_interval
        mins, secs = divmod(elapsed, 60)
        spin_char = spinner[spin_i % len(spinner)]
        spin_i += 1
        status_hint = f" [{last_status}]" if last_status else ""
        print(f"   {spin_char} 等待中... {mins}:{secs:02d}{status_hint}    ", end="\r", flush=True)

        try:
            poll_req = urllib.request.Request(
                poll_url,
                headers={
                    "Authorization": req_headers["Authorization"],
                    "X-DashScope-Api-Key": req_headers["X-DashScope-Api-Key"],
                },
                method="GET",
            )
            with urllib.request.urlopen(poll_req, timeout=15) as resp:
                status_result = json.loads(resp.read().decode("utf-8"))
        except Exception:
            continue  # 网络抖动，继续轮询

        task_status = status_result.get("output", {}).get("task_status", "")
        # 显示队列/运行状态
        task_metrics = status_result.get("output", {}).get("task_metrics", {})
        if task_status == "PENDING":
            last_status = "排队中"
        elif task_status == "RUNNING":
            last_status = "生成中"

        if task_status == "SUCCEEDED":
            print(f"   [OK] 生成完成！耗时约 {elapsed}s")
            urls = []
            for result in status_result.get("output", {}).get("results", []):
                url = result.get("url") or result.get("b64_image", "")
                if url and url.startswith("http"):
                    urls.append(url)
            # 兼容 choices 格式（wan2.6 异步返回可能不同）
            if not urls:
                for choice in status_result.get("output", {}).get("choices", []):
                    for item in choice.get("message", {}).get("content", []):
                        if item.get("type") == "image":
                            urls.append(item["image"])
            return urls

        elif task_status == "FAILED":
            err_msg = status_result.get("output", {}).get("message", "未知错误")
            err_code = status_result.get("output", {}).get("code", "")
            print(f"\n   [ERR] 任务失败: {err_code} - {err_msg}")
            return []

        elif task_status in ("PENDING", "RUNNING"):
            continue  # 还在跑，继续等
        else:
            print(f"\n   [WARN] 未知状态: {task_status}，继续等待...")

    print(f"\n   [ERR] 超时（已等待 {max_wait}s），任务可能仍在运行")
    print(f"   Tip: 可稍后用 task_id 手动查询: {task_id}")
    return []


def _get_embedding_names() -> list[str]:
    """
    从 EMB_PATH 文件夹读取所有 embedding 文件名（不含扩展名），
    用于拼接负面提示词（如 EasyNegative、badhandv4 等）。
    """
    if not os.path.isdir(EMB_PATH):
        return []
    names = []
    for f in sorted(os.listdir(EMB_PATH)):
        if f.endswith((".safetensors", ".pt")):
            names.append(os.path.splitext(f)[0])
    return names


def cloud_aigc_generate(prompt: str | None = None) -> None:
    """云端文生图完整交互流程（百炼万相）。"""
    global CLOUD_IMG_MODEL

    # ── 选择文生图模型 ────────────────────────────────────
    _print_section("[CLOUD] 百炼云端生图 — 选择模型（免费额度）")
    for i, (name, mid, _kind, desc) in enumerate(CLOUD_IMG_MODEL_LIST):
        mark = " ⭐ 当前" if mid == CLOUD_IMG_MODEL else ""
        print(f"   [{i}] {name}{mark}")
        print(f"       {desc}")
    print("=" * 60)
    print(f"   直接回车保持当前模型 [{CLOUD_IMG_MODEL}]")
    while True:
        raw_m = input(f"> 请选择模型 (0-{len(CLOUD_IMG_MODEL_LIST)-1}): ").strip()
        if not raw_m:
            print(f"[OK] 使用模型: {CLOUD_IMG_MODEL}")
            break
        try:
            midx = int(raw_m)
            if 0 <= midx < len(CLOUD_IMG_MODEL_LIST):
                CLOUD_IMG_MODEL = CLOUD_IMG_MODEL_LIST[midx][1]
                print(f"[OK] 已选择模型: {CLOUD_IMG_MODEL}")
                break
        except ValueError:
            pass
        print(f"[ERR] 请输入 0 到 {len(CLOUD_IMG_MODEL_LIST)-1} 之间的数字")

    _print_section("[CLOUD] 百炼云端生图 · " + CLOUD_IMG_MODEL)
    print(f"   [CFG] 模型: {CLOUD_IMG_MODEL}")
    if not _resolve_cloud_api_key():
        print("   [ERR] 未配置 API Key，已退出")
        return
    print(f"    Key : {_mask_api_key(CLOUD_IMG_API_KEY)}")
    print("=" * 60)

    model_kind = _cloud_model_kind(CLOUD_IMG_MODEL)
    sketch_image_url = ""
    if model_kind == "sketch2i":
        print("\n  线稿/涂鸦生图需要输入参考图（本地路径或 http 链接）")
        while True:
            raw_sk = input("> 线稿图片路径或 URL: ").strip().replace('"', '').replace("'", "")
            if not raw_sk:
                print("   [ERR] 未提供线稿，已退出")
                return
            try:
                sketch_image_url = _resolve_image_url(raw_sk)
                print("   [OK] 线稿已就绪")
                break
            except FileNotFoundError as e:
                print(f"   [ERR] {e}")

    # ── 提示词 ──────────────────────────────────────────
    use_prompt = prompt or None
    if use_prompt:
        print(f"   [NOTE] 使用传入提示词: {use_prompt[:80]}{'...' if len(use_prompt) > 80 else ''}")
    else:
        print("\n  提示词来源:")
        print("  [1] 手动输入")
        print("  [2] 使用 WD 1.4 Tagger 分析图片自动生成")
        print("  [3] 使用默认提示词")
        src_choice = input("> 选择来源 (1-3, 默认1): ").strip()

        if src_choice == "2":
            # ── WD Tagger 分析 ──
            if not check_onnx_runtime():
                print("[WARN] ONNX Runtime 不可用，改用手动输入")
                src_choice = "1"
            else:
                models = get_installed_models()
                if not models:
                    print("[WARN] 未找到 WD Tagger 模型，改用手动输入")
                    src_choice = "1"
                else:
                    # 选模型
                    if len(models) > 1:
                        print("\n  可用 WD Tagger 模型:")
                        for i, m in enumerate(models):
                            print(f"    [{i}] {m}")
                        mc = input(f"> 选择模型 (0-{len(models)-1}, 默认0): ").strip()
                        try:
                            tagger_model = models[int(mc)] if mc else models[0]
                        except (ValueError, IndexError):
                            tagger_model = models[0]
                    else:
                        tagger_model = models[0]
                    print(f"   使用模型: {tagger_model}")

                    # 输入图片路径
                    img_path = input("> 请输入图片路径（拖入即可）: ").strip().replace('"', '').replace("'", "")
                    if not img_path or not os.path.exists(img_path):
                        print(f"[WARN] 图片不存在: {img_path}，改用手动输入")
                        src_choice = "1"
                    else:
                        print("   [INFO] 正在分析图片标签...")
                        tag_str = tag_image_quiet(img_path, model_name=tagger_model)
                        if tag_str:
                            print(f"   [OK] 分析完成: {tag_str[:100]}{'...' if len(tag_str) > 100 else ''}")
                            use_prompt = tag_str
                        else:
                            print("   [WARN] 标签分析失败，改用手动输入")
                            src_choice = "1"

        if src_choice == "3":
            use_prompt = PROMPT
            print(f"   [OK] 使用默认提示词: {use_prompt[:80]}{'...' if len(use_prompt) > 80 else ''}")

        if src_choice not in ("2", "3"):
            # 手动输入（src_choice == "1" 或降级）
            default_prompt = PROMPT
            print(f"   Tip: 默认提示词: {default_prompt[:80]}{'...' if len(default_prompt) > 80 else ''}")
            raw = input("> 请输入提示词（直接回车使用默认）: ").strip()
            use_prompt = raw if raw else default_prompt

    if not use_prompt:
        use_prompt = PROMPT

    # ── 负面提示词（线稿生图不支持）──────────────────────
    use_negative = ""
    if model_kind == "t2i":
        emb_names = _get_embedding_names()
        print("\n  负面提示词来源:")
        print("  [1] 手动输入")
        if emb_names:
            print(f"  [2] 使用本地 Embedding 名称（{len(emb_names)} 个: {', '.join(emb_names[:5])}{'...' if len(emb_names) > 5 else ''}）")
        print("  [3] 使用默认负面提示词")
        neg_choice = input("> 选择来源 (1-3, 默认3): ").strip()

        if neg_choice == "2" and emb_names:
            print("\n  可用 Embedding（全部加入则直接回车）:")
            for i, name in enumerate(emb_names):
                print(f"    [{i}] {name}")
            sel_raw = input(f"> 输入编号（用逗号分隔，直接回车全选）: ").strip()
            if not sel_raw:
                selected_embs = emb_names
            else:
                try:
                    idxs = [int(x.strip()) for x in sel_raw.replace(",", " ").split() if x.strip()]
                    selected_embs = [emb_names[i] for i in idxs if 0 <= i < len(emb_names)]
                except ValueError:
                    selected_embs = emb_names
            extra = ", ".join(selected_embs)
            use_negative = NEGATIVE_PROMPT + (", " + extra if extra else "")
            print(f"   [OK] 负面提示词: {use_negative[:120]}{'...' if len(use_negative) > 120 else ''}")
        elif neg_choice == "1":
            raw_neg = input(f"> 请输入负面提示词（直接回车使用默认）: ").strip()
            use_negative = raw_neg if raw_neg else NEGATIVE_PROMPT
        else:
            use_negative = NEGATIVE_PROMPT
            print(f"   [OK] 使用默认负面提示词: {use_negative[:80]}{'...' if len(use_negative) > 80 else ''}")
    else:
        print("\n  ℹ  线稿生图模型不支持负面提示词，已跳过")

    # 分辨率
    size = cloud_select_size(CLOUD_IMG_MODEL)

    # 生成数量
    while True:
        raw_n = input(f"> 生成数量 (1-4, 默认1): ").strip()
        if not raw_n:
            n = 1
            break
        try:
            n = int(raw_n)
            if 1 <= n <= 4:
                break
        except ValueError:
            pass
        print("[ERR] 请输入 1-4 之间的整数")
    print(f"[OK] 将生成 {n} 张图片")

    prompt_extend = False
    seed = -1
    if model_kind == "t2i":
        raw_seed = input("> 随机种子 (整数，-1=随机, 默认-1): ").strip()
        try:
            seed = int(raw_seed) if raw_seed else -1
        except ValueError:
            seed = -1

    # 输出目录（复用 SD 的输出目录）
    output_dir = os.path.dirname(OUTPUT_NAME)
    os.makedirs(output_dir, exist_ok=True)

    print(f"\n 正在调用百炼 API，请稍候...")
    urls = cloud_generate(
        prompt=use_prompt,
        negative_prompt=use_negative,
        size=size,
        n=n,
        seed=seed,
        prompt_extend=prompt_extend,
        sketch_image_url=sketch_image_url,
    )

    if not urls:
        print("[ERR] 未获取到图片，生成失败")
        return

    print(f"\n[OK] 获取到 {len(urls)} 张图片 URL，开始下载...")
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    success = 0
    for i, url in enumerate(urls, start=1):
        out_name = os.path.join(output_dir, f"cloud_out_{ts}_{i}.png")
        if cloud_download_image(url, out_name):
            # 保存生成参数
            info_path = os.path.splitext(out_name)[0] + ".txt"
            with open(info_path, "w", encoding="utf-8") as f:
                f.write(f"提示词: {use_prompt}\n")
                f.write(f"负面词: {use_negative}\n")
                f.write(f"模型: {CLOUD_IMG_MODEL}\n")
                f.write(f"分辨率: {size}\n")
                f.write(f"种子: {seed}\n")
                f.write(f"提示词优化: {prompt_extend}\n")
            success += 1

    print(f"\n 完成！成功保存 {success}/{len(urls)} 张，输出目录: {output_dir}")


# ============================================================
#                      统一主菜单
# ============================================================
def _print_main_menu() -> None:
    print("\n" + "=" * 60)
    print("  AIGC 综合工具")
    print("=" * 60)
    print("  [1] Stable Diffusion 图片生成（本地）")
    print("  [2] WD 1.4 Tagger 图片标签分析")
    print("  [3] 先分析标签，再用标签生成图片（本地）")
    print("  [4] 批量生成（文件夹 → 分析标签 → 生成新图）")
    print(f"  [5] 百炼云端生图（免费额度 · {CLOUD_IMG_MODEL}）")
    print("  [0] 退出")
    print("=" * 60)


def main() -> None:
    """统一入口 - 选择功能模式"""
    _print_main_menu()

    while True:
        choice = input("\n> 请选择功能 (0-5): ").strip()
        if choice == "1":
            aigc_generate()
        elif choice == "2":
            tagger_main()
        elif choice == "3":
            print("\n===== 第一步：分析图片标签 =====")
            tag_string = tagger_main()
            if tag_string:
                print("\n===== 第二步：使用标签生成图片 =====")
                use_tags = input(f"\n是否使用分析的标签作为提示词？(y/n, 默认y): ").strip().lower()
                if use_tags != 'n':
                    aigc_generate(prompt=tag_string)
                else:
                    aigc_generate()
            else:
                print("\n[WARN] 标签分析未返回结果，使用默认提示词生成")
                aigc_generate()
        elif choice == "4":
            batch_generate_from_folder()
        elif choice == "5":
            cloud_aigc_generate()
        elif choice == "0":
            print("\n 再见！")
            break
        else:
            print("[ERR] 错误: 请输入 0-5 之间的数字")
            continue

        # 每次功能执行完毕后重新显示菜单
        _print_main_menu()


if __name__ == "__main__":
    main()
