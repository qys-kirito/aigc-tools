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

# 仅查看帮助时不加载 torch/diffusers（当前环境可能未装 GPU 依赖）
if __name__ == "__main__" and any(arg in ("-h", "--help") for arg in _sys.argv[1:]):
    from aigc.cli_args import build_arg_parser

    build_arg_parser().print_help()
    raise SystemExit(0)

# 须在首次导入 torch / tensorflow / huggingface_hub 之前设置
_os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
_os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")  # 压制 TF INFO/WARNING（含 oneDNN 提示）
_os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
_os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")  # Windows 无 symlink 权限时的提示

# 在导入 diffusers（会触发 xformers）时屏蔽 stderr
with _TritonWarningSuppressor():
    import warnings
    warnings.filterwarnings("ignore", message=".*Triton.*")
    warnings.filterwarnings("ignore", message=".*triton.*")
    warnings.filterwarnings(
        "ignore",
        message=".*cache-system uses symlinks.*",
        category=UserWarning,
        module=r"huggingface_hub(\..*)?",
    )

    import csv
    import functools
    import gc
    import os
    import re
    import sys
    import traceback
    from datetime import datetime
    from typing import Any
    
    import numpy as np
    import torch
    from diffusers import (
        AutoencoderKL,
        ControlNetModel,
        DDPMScheduler,
        DPMSolverMultistepScheduler,
        EulerAncestralDiscreteScheduler,
        EulerDiscreteScheduler,
        LMSDiscreteScheduler,
        PNDMScheduler,
        StableDiffusionControlNetPipeline,
        StableDiffusionImg2ImgPipeline,
        StableDiffusionPipeline,
        StableDiffusionXLImg2ImgPipeline,
        StableDiffusionXLPipeline,
        UniPCMultistepScheduler,
    )
    from PIL import Image, ImageDraw, ImageFilter
    from safetensors.torch import load_file


def _patch_hf_hub_windows_symlink_race() -> None:
    """修复 Windows 无 symlink 权限时，HF 并发下载竞态导致 WinError 1314 崩溃。

    huggingface_hub 会按目录缓存「是否支持 symlink」，默认先写成 True 再探测；
    并发线程若在探测完成前读到 True，会调用 os.symlink 并抛 OSError(1314)，
    而该错误未被当作 PermissionError 回退到复制。
    """
    try:
        from huggingface_hub import constants as _hf_constants
        from huggingface_hub import file_download as _hf_fd
    except Exception:
        return

    if getattr(_hf_fd, "_aigc_win_symlink_patched", False):
        return

    # 在 hub 根目录做一次探测；若本机不支持，后续任意子目录直接返回 False，避免竞态
    hub_roots = []
    if _os.environ.get("HF_HUB_CACHE"):
        hub_roots.append(_os.environ["HF_HUB_CACHE"])
    if _os.environ.get("HF_HOME"):
        hub_roots.append(_os.path.join(_os.environ["HF_HOME"], "hub"))
    hub_roots.append(_hf_constants.HF_HUB_CACHE)

    symlink_ok = True
    for root in hub_roots:
        try:
            if not _hf_fd.are_symlinks_supported(root):
                symlink_ok = False
                break
        except Exception:
            symlink_ok = False
            break

    if not symlink_ok:
        # 本机已确认不支持：任意 cache 子目录直接 False，避免并发探测竞态
        _hf_fd.are_symlinks_supported = lambda cache_dir=None: False

    _orig_create_symlink = _hf_fd._create_symlink

    def _create_symlink_safe(src: str, dst: str, new_blob: bool = False) -> None:
        try:
            return _orig_create_symlink(src, dst, new_blob=new_blob)
        except OSError as e:
            # WinError 1314：客户端没有所需的特权（创建符号链接）
            if getattr(e, "winerror", None) != 1314:
                raise
            import shutil

            abs_src = _os.path.abspath(_os.path.expanduser(src))
            abs_dst = _os.path.abspath(_os.path.expanduser(dst))
            _os.makedirs(_os.path.dirname(abs_dst), exist_ok=True)
            try:
                if _os.path.lexists(abs_dst):
                    _os.remove(abs_dst)
            except OSError:
                pass
            if new_blob:
                shutil.move(abs_src, abs_dst)
            else:
                shutil.copyfile(abs_src, abs_dst)

    _hf_fd._create_symlink = _create_symlink_safe
    _hf_fd._aigc_win_symlink_patched = True


_patch_hf_hub_windows_symlink_race()

from config import CLOUD_IMG_API_KEY as _CONFIG_CLOUD_IMG_KEY, CLOUD_IMG_MODEL as _CONFIG_CLOUD_IMG_MODEL
from aigc.persistence import (
    append_manifest,
    atomic_save_image,
    atomic_write_json,
    atomic_write_text,
    read_manifest,
    successful_batch_keys,
)
from aigc.settings import GenerationConfig, load_local_paths
from aigc.geometry import (
    box_iou as _box_iou,
    clamp_box as _clamp_box,
    nms_boxes as _nms_boxes,
    round_dim as _round_dim,
)
from aigc.prompting import (
    SENSITIVE_REPLACEMENTS as _SENSITIVE_REPLACEMENTS,
    resolve_clip_skip as _resolve_clip_skip,
    sanitize_prompt as _sanitize_prompt,
    to_diffusers_clip_skip,
)
from aigc.seeds import build_output_paths, next_batch_seed, resolve_seed

# 运行时可更新（交互输入 Key 时）
CLOUD_IMG_API_KEY = _CONFIG_CLOUD_IMG_KEY

# ======================
# SD 路径配置
# ======================
_LOCAL_PATHS = load_local_paths()
SD_MODEL_LIST = _LOCAL_PATHS.checkpoints
LORA_LIST = _LOCAL_PATHS.loras

# ControlNet 配置: path=模型路径, config=diffusers配置仓库, preprocess=预处理方式, scale=可选单独强度
CN_BASE = _LOCAL_PATHS.controlnet_dir
CONTROLNET_LIST = [
    {"name": "Canny 线稿",    "path": f"{CN_BASE}\\control_v11p_sd15_canny_fp16.safetensors",         "config": "lllyasviel/sd-controlnet-canny",       "preprocess": "canny",         "scale": 0.7},
    {"name": "OpenPose 姿态",  "path": f"{CN_BASE}\\control_v11p_sd15_openpose_fp16.safetensors",      "config": "lllyasviel/sd-controlnet-openpose",    "preprocess": "openpose",      "scale": 0.75},
    {"name": "Depth 深度",     "path": f"{CN_BASE}\\control_v11f1p_sd15_depth_fp16.safetensors",       "config": "lllyasviel/sd-controlnet-depth",       "preprocess": "depth",         "scale": 0.2},
    {"name": "NormalBae 法线","path": f"{CN_BASE}\\control_v11p_sd15_normalbae_fp16.safetensors",      "config": "lllyasviel/sd-controlnet-normalbae",   "preprocess": "normalbae",     "scale": 0.6},
    {"name": "Lineart 线稿",   "path": f"{CN_BASE}\\control_v11p_sd15_lineart_fp16.safetensors",       "config": "lllyasviel/control_v11p_sd15_lineart",     "preprocess": "lineart",       "scale": 0.3},
    {"name": "Lineart Anime",  "path": f"{CN_BASE}\\control_v11p_sd15s2_lineart_anime_fp16.safetensors","config": "lllyasviel/control_v11p_sd15s2_lineart_anime","preprocess": "lineart_anime", "scale": 0.55},
    {"name": "Scribble 涂鸦",  "path": f"{CN_BASE}\\control_v11p_sd15_scribble_fp16.safetensors",      "config": "lllyasviel/control_v11p_sd15_scribble",    "preprocess": "scribble",      "scale": 0.6},
    {"name": "SoftEdge 柔边",  "path": f"{CN_BASE}\\control_v11p_sd15_softedge_fp16.safetensors",      "config": "lllyasviel/control_v11p_sd15_softedge",    "preprocess": "softedge",      "scale": 0.6},
    {"name": "MLSD 线段",      "path": f"{CN_BASE}\\control_v11p_sd15_mlsd_fp16.safetensors",          "config": "lllyasviel/control_v11p_sd15_mlsd",        "preprocess": "mlsd",          "scale": 0.5},
    {"name": "Seg 语义分割",   "path": f"{CN_BASE}\\control_v11p_sd15_seg_fp16.safetensors",           "config": "lllyasviel/control_v11p_sd15_seg",         "preprocess": "seg",           "scale": 0.6},
    {"name": "Tile 分块",      "path": f"{CN_BASE}\\control_v11f1e_sd15_tile_fp16.safetensors",        "config": "lllyasviel/control_v11f1e_sd15_tile",  "preprocess": "tile",          "scale": 0.4},
    {"name": "Inpaint 重绘",   "path": f"{CN_BASE}\\control_v11p_sd15_inpaint_fp16.safetensors",       "config": "lllyasviel/control_v11p_sd15_inpaint", "preprocess": "none",          "scale": 1.0},
    {"name": "Shuffle 重组",   "path": f"{CN_BASE}\\control_v11e_sd15_shuffle_fp16.safetensors",       "config": "lllyasviel/control_v11e_sd15_shuffle", "preprocess": "none",          "scale": 0.6},
    {"name": "IP2P 指令编辑",  "path": f"{CN_BASE}\\control_v11e_sd15_ip2p_fp16.safetensors",          "config": "lllyasviel/control_v11e_sd15_ip2p",    "preprocess": "none",          "scale": 0.6},
]

# 生成带时间戳的输出文件名,防止被覆盖
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
OUTPUT_NAME = os.path.join(_LOCAL_PATHS.output_dir, f"img_{timestamp}.png")
EMB_PATH = _LOCAL_PATHS.embeddings_dir
VAE_DIR = _LOCAL_PATHS.vae_dir
# 默认推荐动漫 VAE（修 oukaStar 等发灰/偏色）；交互可选关闭或换其他
DEFAULT_VAE_NAME = "animevae.pt"
BASE_CONFIG_REPO = "runwayml/stable-diffusion-v1-5"
BASE_CONFIG_REPO_SDXL = "stabilityai/stable-diffusion-xl-base-1.0"

# ======================
# 采样器配置
# ======================
DEFAULT_SCHEDULER_TYPE = "DPMSolverMultistep"  # 默认采样器类型
NUM_INFERENCE_STEPS = 20
GUIDANCE_SCALE = 7
SEED = -1
WIDTH = 768
HEIGHT = 768
# SDXL 默认分辨率（选中 XL 底模时自动套用；6GB 可改小到 768）
WIDTH_SDXL = 768
HEIGHT_SDXL = 768
# CLIP Skip：与 WebUI / Kohya 同约定。1=最后一层；2=倒数第二层（NovelAI / animefull 训练值）
# 0 = 按模型名自动（animefull / novelai → 2，其余 → 1）
CLIP_SKIP = 0
UPSCALE_SIZE = 0       # 放大目标尺寸（0 = 不放大，直接输出原始尺寸；填 1536 才启用放大）
BATCH_COUNT = 1
CONTROLNET_SCALE = 1.0
IMG2IMG_STRENGTH = 0.55  # 图生图重绘强度 (0.0-1.0), 1.0=完全重绘, 0.0=保持原图

# ======================
# 显存优化配置
# ======================
ENABLE_VAE_TILING = True   # VAE分块解码，降低显存（推荐开启；已自动禁用冗余的 vae_slicing）
ENABLE_SEQUENTIAL_CPU_OFFLOAD = False  # 顺序CPU卸载（SD1.5），极大降低显存但速度较慢
# SDXL offload："model"（推荐）| "none" | "sequential"（禁止默认开启：狂刷内存，易导致蓝屏）
# sequential 仅在 SDXL_ALLOW_SEQUENTIAL=True 时生效；6GB 本机请改用 SD1.5
SDXL_OFFLOAD_MODE = "model"
ENABLE_SDXL_CPU_OFFLOAD = True  # False 时等价于 SDXL_OFFLOAD_MODE="none"
SDXL_ALLOW_SEQUENTIAL = False   # 勿轻易打开；曾与 MEMORY_MANAGEMENT 蓝屏相关
SDXL_MIN_VRAM_GB = 8.0          # 低于此值选 XL 时会警告并要求确认
ENABLE_TORCH_COMPILE = False  # torch.compile UNet 加速（首次编译约 1-2 分钟，之后每步快 20-40%）
                               # [WARN] Windows 不支持 triton，必须保持 False，否则直接报错崩溃

# ======================
# ADetailer 配置(面部/手部修复)
# ======================
# 模式: "off" | "hand" | "face" | "both"（交互选择；默认偏手部）
DEFAULT_ADETAILER_MODE = "off"  # 公平 A/B 与避手构图时默认关；要修手再选 1
ADETAILER_FACE_PROMPT = "detailed face, beautiful eyes"
# 手部专用提示：不要拼主 Prompt（portrait / looking at viewer 会诱导在手部裁切里画出脸）
ADETAILER_HAND_PROMPT = (
    "anime style, 1girl, beautiful detailed hands, five fingers, "
    "delicate fingers, natural hand pose, well-drawn hands, sharp focus"
)
ADETAILER_NEGATIVE_PROMPT = (
    "face, head, eyes, portrait, blurry, deformed, distorted, disfigured, "
    "bad hands, extra fingers, fewer fingers, fused fingers, mutated hands, "
    "poorly drawn hands, missing fingers, too many fingers, "
    "extra limbs, cloned hand, ghosting, double hands, melted fingers"
)
ADETAILER_FACE_DENOISING = 0.20
ADETAILER_HAND_DENOISING = 0.35   # 糊成团需要更高；靠专用 prompt + 羽化控鬼影
ADETAILER_STEPS = 20
ADETAILER_CFG = 7
ADETAILER_FACE_PADDING = 24
ADETAILER_HAND_PADDING_RATIO = 0.20
ADETAILER_FEATHER = 28
ADETAILER_CROP_SCALE = 2.0
ADETAILER_MAX_HANDS = 2           # 交叉姿势易误检第 3 框
ADETAILER_HAND_NMS_IOU = 0.35
FACE_DETECTION_CONFIDENCE = 0.4
HAND_DETECTION_CONFIDENCE = 0.55  # 过滤低置信误检

# MediaPipe Tasks 模型（首次缺失时会自动下载；动漫手部优先用 YOLO）
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MEDIAPIPE_MODEL_DIR = os.path.join(_SCRIPT_DIR, "models", "mediapipe")
MEDIAPIPE_HAND_MODEL = os.path.join(MEDIAPIPE_MODEL_DIR, "hand_landmarker.task")
MEDIAPIPE_FACE_MODEL = os.path.join(MEDIAPIPE_MODEL_DIR, "blaze_face_short_range.tflite")
MEDIAPIPE_HAND_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
MEDIAPIPE_FACE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_detector/"
    "blaze_face_short_range/float16/1/blaze_face_short_range.tflite"
)
# ADetailer 官方常用手部 YOLO（对动漫手远好于 MediaPipe）
ADETAILER_HAND_YOLO = os.path.join(_SCRIPT_DIR, "models", "adetailer", "hand_yolov8n.pt")
ADETAILER_HAND_YOLO_URL = "https://hf-mirror.com/Bingsu/adetailer/resolve/main/hand_yolov8n.pt"

PROMPT = (
'kamisato ayaka, 1girl, solo, long hair, looking at viewer, blush, bangs, blue eyes, hair ornament, long sleeves, blue hair, hair ribbon, upper body, ponytail, sidelocks, blunt bangs, mole under eye, masterpiece, best quality'
)
NEGATIVE_PROMPT = (
' EasyNegative,badhandv4, blurry, ugly, deformed,EasyNegativeV2,lowres, bad anatomy, worst quality'
)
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
COMFYUI_MODEL_DIR = _LOCAL_PATHS.wd_tagger_dir


# ============================================================
#                     通用辅助函数
# ============================================================
def _print_section(title: str) -> None:
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


# ------------------------------------------------------------
# 交互导航：多步流程支持 b=上一步 / q=取消回主菜单
# ------------------------------------------------------------
class NavAction(Exception):
    """用户导航：back=上一步，cancel=取消当前流程。"""

    def __init__(self, action: str):
        if action not in ("back", "cancel"):
            raise ValueError(f"unknown nav action: {action}")
        self.action = action
        super().__init__(action)


class LoRALoadError(RuntimeError):
    """LoRA 权重加载失败；由流程层决定是否中止或继续。"""


_NAV_HINT = "b=上一步  q=取消回主菜单"


def _read_line(prompt: str, *, allow_nav: bool = True) -> str:
    """统一读取输入；allow_nav 时识别 b/q。"""
    raw = input(prompt).strip()
    if not allow_nav:
        return raw
    low = raw.lower()
    if low in ("q", "quit", "exit", "取消"):
        raise NavAction("cancel")
    if low in ("b", "back", "..", "上一步"):
        raise NavAction("back")
    return raw


def run_wizard(
    steps: list[tuple[str, Any]],
    *,
    title: str = "",
) -> dict[str, Any] | None:
    """按步骤收集配置；任一步可 b 回退、q 取消。

    steps: [(步骤名, fn)]，fn(state) -> 写入 state[步骤名] 的值。
    返回完整 state；取消则返回 None。
    """
    if title:
        _print_section(title)
        print(f"Tip: 任意步骤可输入  {_NAV_HINT}")
    state: dict[str, Any] = {}
    i = 0
    total = len(steps)
    while 0 <= i < total:
        name, fn = steps[i]
        print(f"\n--- 步骤 {i + 1}/{total}: {name}  [{_NAV_HINT}] ---")
        try:
            state[name] = fn(state)
            i += 1
        except NavAction as nav:
            if nav.action == "cancel":
                print("[OK] 已取消，返回主菜单")
                return None
            # back
            if i <= 0:
                print("[WARN] 已在第一步；再按 q 可取消回主菜单")
            else:
                prev = steps[i - 1][0]
                # 清掉当前步及之后的缓存，避免旧值干扰
                for j in range(i, total):
                    state.pop(steps[j][0], None)
                i -= 1
                state.pop(steps[i][0], None)
                print(f"... 回到上一步「{prev}」")
    return state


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
    """通用交互式索引选择（支持 b/q 导航）。"""
    _print_section(title)
    for i, item in enumerate(items):
        label = label_fn(item) if label_fn else os.path.basename(str(item))
        print(f"   [{i}] {label}")
    print("=" * 60)
    if hint:
        print(hint)
    print(f"Tip: {_NAV_HINT}")

    max_index = len(items) - 1
    while True:
        try:
            if multi:
                prompt_text = f"> 请输入编号 (0-{max_index}): "
            elif allow_empty:
                prompt_text = f"> 请输入编号 (0-{max_index}), 或直接按回车{empty_label}: "
            else:
                prompt_text = f"> 请输入编号 (0-{max_index}), 或直接按回车选择默认[0]: "

            user_input = _read_line(prompt_text)
            if not user_input:
                return [] if (multi or allow_empty) else [0]

            indices = [int(x.strip()) for x in user_input.replace(",", " ").split() if x.strip()]
            if all(0 <= idx <= max_index for idx in indices):
                return list(dict.fromkeys(indices))
            print(f"[ERR] 错误: 请输入 0 到 {max_index} 之间的数字")
        except ValueError:
            print("[ERR] 错误: 请输入有效的数字" + ("，多个编号用逗号或空格分隔" if multi else ""))
        except NavAction:
            raise


# ============================================================
#              Stable Diffusion 功能函数
# ============================================================
def select_model() -> str:
    indices = _prompt_index(SD_MODEL_LIST, " 可用模型列表:")
    selected_index = indices[0]
    selected_model = SD_MODEL_LIST[selected_index]
    tag = " [SDXL]" if is_sdxl_model(selected_model) else " [SD1.5]"
    print(
        f"\n[OK] 已选择模型 [{selected_index + 1}/{len(SD_MODEL_LIST)}]: "
        f"{os.path.basename(selected_model)}{tag}"
    )
    print("=" * 60 + "\n")
    return selected_model


def _gpu_vram_gb() -> float | None:
    """当前 CUDA 设备总显存（GiB）；不可用时返回 None。"""
    try:
        if not torch.cuda.is_available():
            return None
        props = torch.cuda.get_device_properties(0)
        return float(props.total_memory) / (1024 ** 3)
    except Exception:
        return None


def confirm_sdxl_usage(model_path: str) -> bool:
    """低显存选 SDXL 时警告；用户可取消。返回 False 表示中止本次生成。"""
    if not is_sdxl_model(model_path):
        return True
    vram = _gpu_vram_gb()
    vram_txt = f"{vram:.1f}GB" if vram is not None else "未知"
    print("=" * 60)
    print("[WARN] 已选择 SDXL 底模")
    print(f"  当前 GPU 显存: {vram_txt}（建议 ≥ {SDXL_MIN_VRAM_GB:.0f}GB）")
    print("  本机若为 6GB：容易 CUDA OOM；勿开 sequential offload（曾关联蓝屏）。")
    print("  推荐改选 SD1.5（anything-v5 / counterfeit / oukaStar 等）。")
    print("=" * 60)
    if vram is not None and vram < float(SDXL_MIN_VRAM_GB):
        ans = _read_line("> 显存不足仍要继续加载 SDXL？(y/N，默认 N): ").strip().lower()
        if ans not in ("y", "yes", "是"):
            print("[OK] 已取消，请改选 SD1.5 底模\n")
            return False
        print("[WARN] 继续加载 SDXL（仅 model offload，不用 sequential）\n")
    return True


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
            choice = _read_line("> 请确认 (y/r/n, 默认 y；b=上一步): ").strip().lower()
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
        user_input = _read_line(
            f"  > {os.path.basename(lora_path)} 权重 (0.0-2.0, 默认 {default}): "
        )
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
    """选择控制图：仅接受图片绝对路径。"""
    _print_section("Image 控制图:")
    print("请粘贴控制图的绝对路径（支持拖拽/带引号）")
    print(f"Tip: {_NAV_HINT}")
    print("=" * 60)

    while True:
        user_input = _read_line("> 请输入图片绝对路径: ").strip('"').strip("'")
        if not user_input:
            print("[ERR] 错误: 路径不能为空")
            continue
        if not os.path.isabs(user_input):
            print("[ERR] 错误: 请输入绝对路径（例如 D:\\images\\ref.png）")
            continue
        if not os.path.isfile(user_input):
            print("[ERR] 错误: 文件不存在，请检查路径")
            continue

        print(f"\n[OK] 已选择控制图: {user_input}")
        print("=" * 60 + "\n")
        return user_input


def prompt_batch_count() -> int:
    while True:
        user_input = _read_line(f"> 请输入批量生成数量 (默认 {BATCH_COUNT}): ")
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
        user_input = _read_line(f"> 请输入图生图重绘强度 (0.0-1.0, 默认 {IMG2IMG_STRENGTH}): ")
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
    print(f"Tip: {_NAV_HINT}")

    max_index = len(scheduler_names) - 1
    while True:
        try:
            user_input = _read_line(
                f"> 请输入编号 (0-{max_index}), 或直接按回车选择默认[{DEFAULT_SCHEDULER_TYPE}]: "
            )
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
        except NavAction:
            raise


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


# NovelAI / animefull 等旧 ckpt：CLIP 键缺 text_model.，且含一整份 model_ema（约 +3.4GB）。
# 直接 from_single_file 会失败或双倍吃内存；首次转为 .diffusers.safetensors 后只需加载一次。
_CLIP_KEY_STANDARD = "cond_stage_model.transformer.text_model.embeddings.position_embedding.weight"
_CLIP_KEY_NOVELAI = "cond_stage_model.transformer.embeddings.position_embedding.weight"
_CLIP_PREFIX_OLD = "cond_stage_model.transformer."
_CLIP_PREFIX_NEW = "cond_stage_model.transformer.text_model."
_DIFFUSERS_CACHE_SUFFIX = ".diffusers.safetensors"
_LDM_SCHEDULER_PREFIXES = (
    "betas",
    "alphas_cumprod",
    "alphas_cumprod_prev",
    "sqrt_alphas_cumprod",
    "sqrt_one_minus_alphas_cumprod",
    "log_one_minus_alphas_cumprod",
    "sqrt_recip_alphas_cumprod",
    "sqrt_recipm1_alphas_cumprod",
    "posterior_variance",
    "posterior_log_variance_clipped",
    "posterior_mean_coef1",
    "posterior_mean_coef2",
)


def _load_ldm_state_dict(model_path: str) -> dict:
    from diffusers.loaders.single_file_utils import load_state_dict

    checkpoint = load_state_dict(model_path)
    while isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        checkpoint = checkpoint["state_dict"]
    return checkpoint


def _diffusers_cache_path(model_path: str) -> str:
    root, _ = os.path.splitext(model_path)
    return root + _DIFFUSERS_CACHE_SUFFIX


def _checkpoint_keys_preview(model_path: str) -> set[str] | None:
    lower = model_path.lower()
    if lower.endswith(".safetensors"):
        from safetensors import safe_open

        with safe_open(model_path, framework="pt", device="cpu") as f:
            return set(f.keys())
    if lower.endswith((".ckpt", ".pt", ".bin")):
        # ckpt 无法轻量列键；由调用方决定是否整包加载
        return None
    return set()


def _is_novelai_clip_layout(keys) -> bool:
    return _CLIP_KEY_NOVELAI in keys and _CLIP_KEY_STANDARD not in keys


def _prune_checkpoint_inplace(checkpoint: dict) -> dict:
    """原地删 EMA/调度器键并修正 CLIP 前缀，避免再复制一份 4GB+ 张量。"""
    import gc

    drop_keys = [
        key
        for key in checkpoint
        if ("model_ema" in key)
        or key.startswith(_LDM_SCHEDULER_PREFIXES)
        or (not torch.is_tensor(checkpoint[key]))
    ]
    for key in drop_keys:
        del checkpoint[key]
    gc.collect()

    clip_keys = [
        key
        for key in list(checkpoint.keys())
        if key.startswith(_CLIP_PREFIX_OLD) and not key.startswith(_CLIP_PREFIX_NEW)
    ]
    for key in clip_keys:
        new_key = _CLIP_PREFIX_NEW + key[len(_CLIP_PREFIX_OLD) :]
        checkpoint[new_key] = checkpoint.pop(key)
    return checkpoint


def _prepare_single_file_model_path(model_path: str) -> str:
    """
    NovelAI 风格 ckpt：首次写成旁路 .diffusers.safetensors（约砍掉 3.4GB EMA），
    之后直接单次加载，避免「抽 CLIP + from_single_file」双倍占内存。
    """
    cached = _diffusers_cache_path(model_path)
    if os.path.isfile(cached) and os.path.getsize(cached) > 1_000_000_000:
        size_gb = os.path.getsize(cached) / (1024**3)
        print(f"[OK] 使用精简缓存 {os.path.basename(cached)}（{size_gb:.2f} GB，单次加载）")
        return cached

    keys = _checkpoint_keys_preview(model_path)
    needs_convert = False
    checkpoint = None
    if keys is not None:
        needs_convert = _is_novelai_clip_layout(keys)
    elif model_path.lower().endswith((".ckpt", ".pt", ".bin")):
        print("... 检查 checkpoint 键名（仅首次）...")
        checkpoint = _load_ldm_state_dict(model_path)
        needs_convert = _is_novelai_clip_layout(checkpoint)

    if not needs_convert:
        if checkpoint is not None:
            del checkpoint
            import gc

            gc.collect()
        return model_path

    import gc
    from safetensors.torch import save_file

    print("[INFO] 首次转换 NovelAI/animefull ckpt → 精简 safetensors")
    print("       （去掉 model_ema ≈3.4GB，修正 CLIP 的 text_model. 前缀；只需一次）")
    if checkpoint is None:
        checkpoint = _load_ldm_state_dict(model_path)
    pruned = _prune_checkpoint_inplace(checkpoint)
    checkpoint = None

    tmp_path = cached + ".tmp"
    if os.path.isfile(tmp_path):
        try:
            os.remove(tmp_path)
        except OSError:
            pass
    try:
        save_file(pruned, tmp_path)
        os.replace(tmp_path, cached)
    except Exception:
        if os.path.isfile(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise
    finally:
        del pruned
        gc.collect()

    size_gb = os.path.getsize(cached) / (1024**3)
    print(f"[OK] 已写入 {cached}（{size_gb:.2f} GB）")
    return cached


def _build_text_encoder_from_novelai_state(checkpoint: dict, dtype: torch.dtype) -> Any:
    """兜底：未转换时仍可从缺 text_model. 的权重组装 CLIPTextModel。"""
    from transformers import CLIPTextConfig, CLIPTextModel

    print("[INFO] 检测到 NovelAI 风格 CLIP 键（缺 text_model.），从 checkpoint 手动加载 text_encoder...")
    state = {}
    for key, value in checkpoint.items():
        if key.startswith(_CLIP_PREFIX_NEW):
            new_key = "text_model." + key[len(_CLIP_PREFIX_NEW) :]
        elif key.startswith(_CLIP_PREFIX_OLD):
            new_key = "text_model." + key[len(_CLIP_PREFIX_OLD) :]
        else:
            continue
        if new_key.endswith("position_ids"):
            continue
        state[new_key] = value

    config = CLIPTextConfig.from_pretrained(
        BASE_CONFIG_REPO,
        subfolder="text_encoder",
        local_files_only=True,
    )
    text_encoder = CLIPTextModel(config)
    missing, unexpected = text_encoder.load_state_dict(state, strict=False)
    if missing:
        raise RuntimeError(f"NovelAI CLIP 权重不完整，缺失键数: {len(missing)}，例: {missing[:5]}")
    if unexpected:
        print(f"[WARN] NovelAI CLIP 有未使用键: {len(unexpected)}")
    text_encoder.to(dtype)
    text_encoder.eval()
    print("[OK] text_encoder 已从 checkpoint 加载")
    return text_encoder


def _resolve_text_encoder_for_single_file(model_path: str, dtype: torch.dtype) -> Any | None:
    """已转成标准键时返回 None；未转换的 NovelAI 文件才预加载 text_encoder。"""
    lower = model_path.lower()
    if lower.endswith(".safetensors"):
        from safetensors import safe_open

        with safe_open(model_path, framework="pt", device="cpu") as f:
            keys = set(f.keys())
        if _CLIP_KEY_STANDARD in keys or _CLIP_KEY_NOVELAI not in keys:
            return None
        return _build_text_encoder_from_novelai_state(_load_ldm_state_dict(model_path), dtype)

    if lower.endswith((".ckpt", ".pt", ".bin")):
        checkpoint = _load_ldm_state_dict(model_path)
        if _CLIP_KEY_STANDARD in checkpoint or _CLIP_KEY_NOVELAI not in checkpoint:
            del checkpoint
            import gc

            gc.collect()
            return None
        text_encoder = _build_text_encoder_from_novelai_state(checkpoint, dtype)
        del checkpoint
        import gc

        gc.collect()
        return text_encoder

    return None


def is_sdxl_model(model_path: str) -> bool:
    """按文件名 / safetensors 键判断是否为 SDXL 单文件底模。"""
    name = os.path.basename(model_path).lower()
    name_hints = (
        "sdxl",
        "sd_xl",
        "kohakuxl",
        "kohaku_xl",
        "illustrious",
        "pony",
        "animagine",
        "noobai",
        "juggernautxl",
        "xl_base",
        "xl-base",
    )
    if any(h in name for h in name_hints):
        return True
    if "xl" in name and not any(x in name for x in ("sd15", "sd1.5", "v1-5", "v15")):
        if re.search(r"(^|[^a-z0-9])xl([^a-z0-9]|$)", name) or "xl_" in name or "_xl" in name:
            return True
    if not model_path.lower().endswith(".safetensors"):
        return False
    try:
        from safetensors import safe_open

        with safe_open(model_path, framework="pt", device="cpu") as f:
            for key in f.keys():
                if key.startswith("conditioner.embedders"):
                    return True
    except Exception:
        pass
    return False


def is_sdxl_pipeline(pipe: Any) -> bool:
    return pipe.__class__.__name__.startswith("StableDiffusionXL")


def _resolve_sdxl_offload_mode() -> str:
    """返回 sequential / model / none。默认不用 sequential（防内存狂刷/蓝屏）。"""
    if not ENABLE_SDXL_CPU_OFFLOAD:
        return "none"
    mode = str(SDXL_OFFLOAD_MODE or "model").strip().lower()
    if mode in ("sequential", "seq", "layer"):
        if not SDXL_ALLOW_SEQUENTIAL:
            print(
                "[WARN] 已忽略 SDXL_OFFLOAD_MODE=sequential"
                "（SDXL_ALLOW_SEQUENTIAL=False，避免内存暴涨/蓝屏）→ 改用 model"
            )
            return "model"
        return "sequential"
    if mode in ("model", "cpu_offload", "offload"):
        return "model"
    return "none"


def _move_pipe_to_device(pipe: Any, device: str, *, is_sdxl: bool = False) -> Any:
    """SD1.5 默认整模进 GPU；SDXL 默认 model offload（不用 sequential）。"""
    if device != "cuda":
        return pipe.to(device)
    if not is_sdxl:
        return pipe.to(device)

    mode = _resolve_sdxl_offload_mode()
    if mode == "sequential":
        try:
            pipe.enable_sequential_cpu_offload()
            print(
                "[OK] SDXL: enable_sequential_cpu_offload"
                "（显式允许；极慢且吃系统内存，有蓝屏风险）"
            )
            return pipe
        except Exception as e:
            print(f"[WARN] sequential_cpu_offload 失败，尝试 model_cpu_offload: {e}")
            mode = "model"
    if mode == "model":
        try:
            pipe.enable_model_cpu_offload()
            print("[OK] SDXL: enable_model_cpu_offload（约需 8GB+；6GB 可能 OOM）")
            return pipe
        except Exception as e:
            print(f"[WARN] model_cpu_offload 失败，改为整模进 GPU: {e}")
    return pipe.to(device)


def load_pipeline(model_path: str, device: str, controlnets: list[dict] | None = None) -> Any:
    print("... 正在加载模型...")
    sdxl = is_sdxl_model(model_path)
    if sdxl:
        print("[OK] 检测到 SDXL 底模，使用 StableDiffusionXLPipeline")
        if controlnets:
            print("[WARN] 已选 ControlNet 为 SD1.5 权重，无法与 SDXL 联用，本次将忽略 ControlNet")
            controlnets = None
    else:
        model_path = _prepare_single_file_model_path(model_path)

    dtype = torch.float16 if device == "cuda" else torch.float32
    use_safetensors = model_path.lower().endswith(".safetensors")
    common_kwargs = {
        "torch_dtype": dtype,
        "use_safetensors": use_safetensors,
        "config": BASE_CONFIG_REPO_SDXL if sdxl else BASE_CONFIG_REPO,
        "local_files_only": False,
    }
    if not sdxl:
        common_kwargs["safety_checker"] = None
        text_encoder = _resolve_text_encoder_for_single_file(model_path, dtype)
        if text_encoder is not None:
            common_kwargs["text_encoder"] = text_encoder

    if controlnets:
        print(f"... 正在加载 {len(controlnets)} 个 ControlNet...")
        cn_models = []
        for i, controlnet in enumerate(controlnets, start=1):
            cn_model = ControlNetModel.from_single_file(
                controlnet["path"],
                torch_dtype=dtype,
                config=controlnet["config"],
                local_files_only=False,
            )
            cn_models.append(cn_model)
            print(f"[OK] ControlNet [{i}/{len(controlnets)}] 已加载: {controlnet['name']}")

        controlnet_arg = cn_models[0] if len(cn_models) == 1 else cn_models
        pipe = StableDiffusionControlNetPipeline.from_single_file(
            model_path,
            controlnet=controlnet_arg,
            **common_kwargs,
        )
        return _move_pipe_to_device(pipe, device, is_sdxl=False)

    if sdxl:
        pipe = StableDiffusionXLPipeline.from_single_file(model_path, **common_kwargs)
        return _move_pipe_to_device(pipe, device, is_sdxl=True)

    pipe = StableDiffusionPipeline.from_single_file(model_path, **common_kwargs)
    return _move_pipe_to_device(pipe, device, is_sdxl=False)


def list_vae_files() -> list[str]:
    """扫描 VAE_DIR 下可用的 .pt / .safetensors。"""
    if not os.path.isdir(VAE_DIR):
        return []
    files = []
    for name in sorted(os.listdir(VAE_DIR)):
        lower = name.lower()
        if lower.startswith("put_"):
            continue
        if lower.endswith((".pt", ".safetensors", ".ckpt", ".bin")):
            files.append(os.path.join(VAE_DIR, name))
    return files


def select_vae() -> str | None:
    """交互选择外置 VAE；回车默认 animevae（若存在），0 = 不替换。"""
    vae_files = list_vae_files()
    _print_section("VAE 选择（修动漫底模偏色/发灰）")
    print("   [0] 不替换（使用 checkpoint 内嵌 VAE）")
    if not vae_files:
        print(f"[WARN] 未在 {VAE_DIR} 找到 VAE 文件")
        print("=" * 60 + "\n")
        return None

    default_idx = None
    for i, path in enumerate(vae_files, start=1):
        mark = ""
        if os.path.basename(path).lower() == DEFAULT_VAE_NAME.lower():
            mark = "  ← 推荐（动漫）"
            default_idx = i
        print(f"   [{i}] {os.path.basename(path)}{mark}")
    print("=" * 60)
    if default_idx is None:
        default_idx = 1
    print(f"Tip: 直接回车选择默认 [{default_idx}]；输入 0 表示不替换；{_NAV_HINT}")

    while True:
        raw = _read_line(f"> 请选择 VAE (0-{len(vae_files)}, 默认 {default_idx}): ")
        if not raw:
            selected = vae_files[default_idx - 1]
            print(f"[OK] 使用 VAE: {os.path.basename(selected)}\n")
            return selected
        if raw == "0":
            print("[OK] 不替换 VAE\n")
            return None
        try:
            idx = int(raw)
            if 1 <= idx <= len(vae_files):
                selected = vae_files[idx - 1]
                print(f"[OK] 使用 VAE: {os.path.basename(selected)}\n")
                return selected
        except ValueError:
            pass
        print(f"[ERR] 请输入 0-{len(vae_files)} 之间的数字")


def _stub_pytorch_lightning() -> None:
    """旧版 animevae.pt 等 checkpoint 依赖 pytorch_lightning 才能 unpickle；用空壳代替，避免强装依赖。"""
    import types

    class _Dummy:
        def __init__(self, *args, **kwargs):
            pass

        def __setstate__(self, state):
            pass

    needed = [
        "pytorch_lightning",
        "pytorch_lightning.callbacks",
        "pytorch_lightning.callbacks.model_checkpoint",
        "pytorch_lightning.callbacks.base",
        "pytorch_lightning.core",
        "pytorch_lightning.core.module",
        "pytorch_lightning.utilities",
        "pytorch_lightning.utilities.parsing",
    ]
    for mod_name in needed:
        parts = mod_name.split(".")
        for i in range(1, len(parts) + 1):
            name = ".".join(parts[:i])
            if name not in sys.modules:
                sys.modules[name] = types.ModuleType(name)

    pl = sys.modules["pytorch_lightning"]
    for attr in ("Callback", "LightningModule", "LightningDataModule", "Trainer"):
        setattr(pl, attr, _Dummy)
    sys.modules["pytorch_lightning.callbacks"].ModelCheckpoint = _Dummy
    sys.modules["pytorch_lightning.callbacks"].Callback = _Dummy
    sys.modules["pytorch_lightning.callbacks.model_checkpoint"].ModelCheckpoint = _Dummy


def _extract_vae_state_dict(obj: Any) -> dict:
    """从 torch.load 结果里取出 VAE state_dict。"""
    if not isinstance(obj, dict):
        raise ValueError(f"不支持的 VAE checkpoint 类型: {type(obj)}")

    sd = obj.get("state_dict", obj)
    if not isinstance(sd, dict):
        raise ValueError("VAE checkpoint 中未找到 state_dict")

    # 完整 SD ckpt 里 VAE 带 first_stage_model. 前缀
    if any(k.startswith("first_stage_model.") for k in sd):
        sd = {
            k.replace("first_stage_model.", "", 1): v
            for k, v in sd.items()
            if k.startswith("first_stage_model.")
        }
    return sd


def load_vae_model(vae_path: str, dtype: torch.dtype) -> Any:
    """
    加载外置 VAE。
    - .safetensors：优先 from_single_file
    - .pt/.ckpt（如 animevae.pt）：Lightning pickle + LDM→diffusers 键名转换
    """
    lower = vae_path.lower()

    if lower.endswith(".safetensors"):
        try:
            return AutoencoderKL.from_single_file(vae_path, torch_dtype=dtype)
        except Exception as e:
            print(f"[WARN] from_single_file 失败，尝试手动转换: {e}")

    # animevae.pt 等：不能直接 from_single_file
    _stub_pytorch_lightning()
    raw = torch.load(vae_path, map_location="cpu", weights_only=False)
    sd = _extract_vae_state_dict(raw)

    from diffusers.loaders.single_file_utils import convert_ldm_vae_checkpoint

    vae = AutoencoderKL.from_config(
        AutoencoderKL.load_config(BASE_CONFIG_REPO, subfolder="vae")
    )
    converted = convert_ldm_vae_checkpoint(sd, dict(vae.config))
    missing, unexpected = vae.load_state_dict(converted, strict=False)
    if missing:
        print(f"[WARN] VAE 缺失权重键: {len(missing)}")
    if unexpected:
        print(f"[WARN] VAE 多余权重键: {len(unexpected)}")
    return vae.to(dtype=dtype)


def apply_vae(pipe: Any, vae_path: str | None, device: str) -> str | None:
    """用外置 VAE 替换 pipeline 内嵌 VAE。成功返回路径，失败返回 None。"""
    if not vae_path:
        return None
    if not os.path.isfile(vae_path):
        print(f"[WARN] VAE 文件不存在，跳过: {vae_path}")
        return None
    if is_sdxl_pipeline(pipe):
        print("[WARN] 当前为 SDXL 管线，跳过 SD1.5 外置 VAE（请用 checkpoint 内嵌 VAE）")
        return None

    print(f"... 正在加载外置 VAE: {os.path.basename(vae_path)}")
    dtype = torch.float16 if device == "cuda" else torch.float32
    try:
        vae = load_vae_model(vae_path, dtype)
        pipe.vae = vae.to(device=device, dtype=dtype)
        # 动漫 VAE 在 fp16 下偶发不稳，允许 upcast 解码更稳
        try:
            pipe.vae.config.force_upcast = True
        except Exception:
            pass
        if ENABLE_VAE_TILING:
            try:
                pipe.vae.enable_tiling()
            except Exception:
                pass
        print(f"[OK] VAE 已替换: {os.path.basename(vae_path)}")
        return vae_path
    except Exception as e:
        print(f"[ERR] VAE 加载失败，继续使用内嵌 VAE: {e}")
        traceback.print_exc()
        return None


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

    # VAE 优化
    # - Tiling：分块解码，适合高分辨率
    # - Slicing：SDXL 低显存时与 Tiling 同开更稳
    if ENABLE_VAE_TILING:
        pipe.vae.enable_tiling()
        print("[OK] VAE Tiling 已启用（分块解码，适合高分辨率）")
        if is_sdxl_pipeline(pipe):
            pipe.vae.enable_slicing()
            print("[OK] SDXL: 额外启用 VAE Slicing（省显存）")
    else:
        pipe.vae.enable_slicing()
        print("ℹ VAE Tiling 已禁用，启用 VAE Slicing")

    # SDXL：即使有 xformers，也再开 max attention slicing，峰值显存更低
    if is_sdxl_pipeline(pipe) and device == "cuda":
        try:
            pipe.enable_attention_slicing("max")
            print("[OK] SDXL: Attention Slicing=max（优先省显存）")
        except Exception as e:
            print(f"[WARN] Attention Slicing 失败: {e}")

    # Sequential CPU Offload（SD1.5；SDXL 已在 _move_pipe_to_device 处理）
    if ENABLE_SEQUENTIAL_CPU_OFFLOAD and device == "cuda":
        if is_sdxl_pipeline(pipe) and _resolve_sdxl_offload_mode() != "none":
            print("[INFO] SDXL 已在加载时启用 offload，跳过此处 sequential 设置")
        else:
            try:
                pipe.enable_sequential_cpu_offload()
                print("[OK] Sequential CPU Offload 已启用（极大降低显存，速度较慢）")
            except Exception as e:
                print(f"[WARN] Sequential CPU Offload 失败: {str(e)[:50]}")

    # torch.compile UNet（可选，首次慢但后续每步快 20-40%）
    # Windows 无 triton，即使误开 ENABLE_TORCH_COMPILE 也强制跳过
    if ENABLE_TORCH_COMPILE and device == "cuda":
        if sys.platform.startswith("win"):
            print("[WARN] Windows 不支持 torch.compile/triton，已跳过")
        else:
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

            # 先筛选，再一次扩容词表；避免每个 token 都复制整张 embedding 权重。
            pending: list[tuple[str, torch.Tensor]] = []
            vocab = pipe.tokenizer.get_vocab()
            for token_name, tensor in emb.items():
                if not isinstance(tensor, torch.Tensor):
                    print(f"  >> 跳过非Tensor数据: {token_name} (类型: {type(tensor).__name__})")
                    skipped_count += 1
                    continue
                if token_name in vocab:
                    print(f"  >> 跳过：'{token_name}' 已存在于词表中")
                    skipped_count += 1
                    continue
                pending.append((token_name, tensor))

            file_loaded = 0
            if pending:
                added = pipe.tokenizer.add_tokens([name for name, _ in pending])
                if added:
                    pipe.text_encoder.resize_token_embeddings(len(pipe.tokenizer))
                with torch.no_grad():
                    weights = pipe.text_encoder.get_input_embeddings().weight.data
                    for token_name, tensor in pending:
                        token_id = pipe.tokenizer.convert_tokens_to_ids(token_name)
                        if token_id < 0:
                            skipped_count += 1
                            continue
                        if tensor.dim() == 1:
                            tensor = tensor.unsqueeze(0)
                        weights[token_id] = tensor[0].to(device=device, dtype=weights.dtype)
                        loaded_count += 1
                        file_loaded += 1
                        print(
                            f"  [OK] 加载成功: '{token_name}' "
                            f"(token_id: {token_id}, shape: {tensor.shape})"
                        )
            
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

    正确顺序：load → set_adapters(权重) → fuse → unload。
    若 fuse 后不 unload，推理时会再套一层 adapter，权重近似翻倍，
    常见症状：发灰、发白、低对比、颜色崩坏。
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
            raise LoRALoadError(f"LoRA 加载失败: {lora_path}") from e

    # 设置各 adapter 的权重并融合进底模，然后卸掉 adapter，避免双重生效
    pipe.set_adapters(adapter_names, adapter_weights=adapter_scales)
    try:
        pipe.fuse_lora(adapter_names=adapter_names)
    except TypeError:
        # 旧版 diffusers 无 adapter_names 参数
        pipe.fuse_lora()
    try:
        pipe.unload_lora_weights()
    except Exception as e:
        print(f"[WARN] unload_lora_weights 失败（可能仍存在双重加权风险）: {e}")
        try:
            pipe.disable_lora()
        except Exception:
            pass
    print(f"[OK] 已融合 {len(adapter_names)} 个 LoRA 并卸载 adapter，权重: {dict(zip(adapter_names, adapter_scales))}")


_PIPELINE_CACHE: dict[tuple, tuple[Any, str, str | None, int]] = {}


def _pipeline_cache_key(
    model_path: str,
    controlnets: list[dict] | None,
    vae_path: str | None,
    loras: list[dict] | None,
    scheduler_type: str,
) -> tuple:
    return (
        os.path.normcase(os.path.abspath(model_path)),
        os.path.normcase(os.path.abspath(vae_path)) if vae_path else None,
        tuple(
            (
                os.path.normcase(os.path.abspath(str(item.get("path", "")))),
                str(item.get("config", "")),
                float(item.get("scale", CONTROLNET_SCALE)),
            )
            for item in (controlnets or [])
        ),
        tuple(
            (
                os.path.normcase(os.path.abspath(str(item.get("path", "")))),
                float(item.get("weight", 1.0)),
            )
            for item in (loras or [])
        ),
        scheduler_type,
    )


def build_pipeline(
    model_path: str,
    *,
    controlnets: list[dict] | None = None,
    vae_path: str | None = None,
    loras: list[dict] | None = None,
    scheduler_type: str = DEFAULT_SCHEDULER_TYPE,
) -> tuple[Any, str, str | None, int]:
    """统一加载并配置 SD pipeline，供单次与文件夹批量流程复用。"""

    cache_key = _pipeline_cache_key(
        model_path, controlnets, vae_path, loras, scheduler_type
    )
    cached = _PIPELINE_CACHE.get(cache_key)
    if cached is not None:
        print("[OK] 复用当前进程中已加载的相同模型配置")
        return cached

    device = get_device()
    pipe = load_pipeline(model_path, device, controlnets)
    resolved_vae = apply_vae(pipe, vae_path, device)
    setup_scheduler(pipe, scheduler_type)
    optimize_pipeline(pipe, device)
    clip_skip = resolve_clip_skip(model_path)
    if clip_skip > 1:
        print(f"[OK] CLIP Skip = {clip_skip}（animefull/NovelAI 系建议 2）")

    print("... 正在加载 Embedding...")
    if is_sdxl_pipeline(pipe):
        print("[INFO] SDXL 跳过 SD1.5 Embedding（不兼容）")
    else:
        load_embedding(pipe, EMB_PATH, device)
    load_loras(pipe, loras or [])
    bundle = (pipe, device, resolved_vae, clip_skip)
    # 只保留一个配置，避免多个大模型同时占用显存；LoRA 已融合，key 必须包含权重。
    _PIPELINE_CACHE.clear()
    _PIPELINE_CACHE[cache_key] = bundle
    return bundle


def _ensure_controlnet_aux_package() -> str:
    """注册空的 controlnet_aux 包，避免执行会因 mediapipe.solutions 崩溃的 __init__.py。"""
    import importlib.util
    import types
    from pathlib import Path

    spec = importlib.util.find_spec("controlnet_aux")
    if spec is None or not spec.submodule_search_locations:
        raise ImportError("未安装 controlnet_aux，请执行: pip install controlnet_aux")

    pkg_dir = str(Path(spec.submodule_search_locations[0]))
    existing = sys.modules.get("controlnet_aux")
    # 完整导入失败时可能留下残缺模块，清掉后改用懒加载壳
    if existing is not None and not getattr(existing, "__path__", None):
        for key in list(sys.modules):
            if key == "controlnet_aux" or key.startswith("controlnet_aux."):
                del sys.modules[key]
        existing = None

    if existing is None:
        pkg = types.ModuleType("controlnet_aux")
        pkg.__file__ = str(Path(pkg_dir) / "__init__.py")
        pkg.__path__ = [pkg_dir]  # type: ignore[attr-defined]
        pkg.__package__ = "controlnet_aux"
        pkg.__version__ = "lazy"
        sys.modules["controlnet_aux"] = pkg
    return pkg_dir


def _import_controlnet_aux_submodule(submodule: str):
    """按需导入 controlnet_aux 子模块（不触发 mediapipe_face）。"""
    import importlib

    _ensure_controlnet_aux_package()
    return importlib.import_module(f"controlnet_aux.{submodule}")


def _canny_opencv(image: Image.Image, low: int = 100, high: int = 200) -> Image.Image:
    """不依赖 controlnet_aux / mediapipe 的 Canny。"""
    import cv2

    arr = np.asarray(image.convert("RGB"))
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, low, high)
    rgb = cv2.cvtColor(edges, cv2.COLOR_GRAY2RGB)
    return Image.fromarray(rgb)


def preprocess_control_image(image: Image.Image, preprocess_type: str) -> Image.Image:
    """根据 ControlNet 类型预处理控制图。"""
    if preprocess_type == "none":
        return image.convert("RGB")

    # Canny 优先用 OpenCV，彻底避开 mediapipe 问题
    if preprocess_type == "canny":
        try:
            return _canny_opencv(image)
        except Exception as e:
            print(f"[WARN] OpenCV Canny 失败: {e}")

    try:
        def _load(name: str):
            return _import_controlnet_aux_submodule(name)

        def _run_openpose() -> Image.Image:
            # 优先用 ComfyUI 已下载的 Annotators（不是 models/controlnet 里的 safetensors）
            op_mod = _load("open_pose")
            OpenposeDetector = op_mod.OpenposeDetector
            Body = op_mod.Body
            Hand = op_mod.Hand
            Face = op_mod.Face

            annotator_dirs = [
                r"F:\software\ComfyUI-aki\ComfyUI-aki-v3\ComfyUI\custom_nodes\comfyui_controlnet_aux\ckpts\lllyasviel\Annotators",
            ]
            hf_home = os.environ.get("HF_HOME") or os.path.join(os.path.expanduser("~"), ".cache", "huggingface")
            snap_root = os.path.join(hf_home, "hub", "models--lllyasviel--Annotators", "snapshots")
            if os.path.isdir(snap_root):
                annotator_dirs.append(snap_root)

            expanded: list[str] = []
            for d in annotator_dirs:
                if os.path.isfile(os.path.join(d, "body_pose_model.pth")):
                    expanded.append(d)
                elif os.path.isdir(d):
                    for root, _dirs, files in os.walk(d):
                        if "body_pose_model.pth" in files:
                            expanded.append(root)
                            break

            for d in expanded:
                body_path = os.path.join(d, "body_pose_model.pth")
                hand_path = os.path.join(d, "hand_pose_model.pth")
                face_path = os.path.join(d, "facenet.pth")
                if not os.path.isfile(body_path):
                    continue
                print(f"  [NOTE] OpenPose 使用本地 Annotators: {d}")
                body_est = Body(body_path)
                hand_est = Hand(hand_path) if os.path.isfile(hand_path) else None
                face_est = Face(face_path) if os.path.isfile(face_path) else None
                detector = OpenposeDetector(body_est, hand_est, face_est)
                return detector(
                    image,
                    include_body=True,
                    include_hand=hand_est is not None,
                    include_face=face_est is not None,
                )

            print("  [NOTE] 未找到本地 Annotators，回退 HF from_pretrained…")
            detector = OpenposeDetector.from_pretrained("lllyasviel/Annotators")
            return detector(
                image,
                include_body=True,
                include_hand=True,
                include_face=False,
            )

        DETECTOR_MAP = {
            "canny": lambda: _canny_opencv(image),
            "depth": lambda: _load("midas").MidasDetector.from_pretrained("lllyasviel/Annotators")(image),
            "openpose": _run_openpose,
            "normalbae": lambda: _load("normalbae").NormalBaeDetector.from_pretrained("lllyasviel/Annotators")(image),
            "lineart": lambda: _load("lineart").LineartDetector.from_pretrained("lllyasviel/Annotators")(image),
            "lineart_anime": lambda: _load("lineart_anime").LineartAnimeDetector.from_pretrained("lllyasviel/Annotators")(image),
            "scribble": lambda: _load("hed").HEDdetector.from_pretrained("lllyasviel/Annotators")(image, scribble=True),
            "softedge": lambda: _load("pidi").PidiNetDetector.from_pretrained("lllyasviel/Annotators")(image),
            "mlsd": lambda: _load("mlsd").MLSDdetector.from_pretrained("lllyasviel/Annotators")(image),
            "seg": lambda: _load("segment_anything").SamDetector.from_pretrained(
                "ybelkada/segment-anything", subfolder="checkpoints"
            )(image),
            "tile": lambda: _load("zoe").ZoeDetector.from_pretrained("lllyasviel/Annotators")(image),
        }

        detector_fn = DETECTOR_MAP.get(preprocess_type)
        if detector_fn is None:
            print(f"[WARN] 未知的预处理类型: {preprocess_type}，使用原图")
            return image.convert("RGB")
        result = detector_fn()
        if isinstance(result, Image.Image):
            return result.convert("RGB")
        return Image.fromarray(np.asarray(result)).convert("RGB")
    except ImportError as e:
        print(f"[WARN] controlnet_aux 子模块不可用: {e}")
        print("   安装命令: pip install controlnet_aux")
        if preprocess_type == "canny":
            try:
                return _canny_opencv(image)
            except Exception:
                pass
    except Exception as e:
        print(f"[WARN] 控制图预处理失败 ({preprocess_type}): {e}")
        if preprocess_type == "canny":
            try:
                print("  [NOTE] 回退到 OpenCV Canny")
                return _canny_opencv(image)
            except Exception:
                pass
        print("   将直接使用原图作为控制图")

    return image.convert("RGB")


def _control_image_looks_empty(image: Image.Image) -> bool:
    """OpenPose 等失败时常得到近黑图。"""
    arr = np.asarray(image.convert("RGB"), dtype=np.float32)
    return float(arr.mean()) < 8.0 and float(arr.std()) < 8.0


def prepare_control_images(
    control_image_path: str,
    controlnets: list[dict],
    width: int,
    height: int,
    *,
    preview_dir: str | None = None,
) -> list[Image.Image]:
    """预处理控制图。预览文件在 save_batch_results 里按成图文件名对应保存。"""
    del preview_dir  # 兼容旧调用；正式预览与成图同名保存
    print(f"... 正在预处理控制图: {os.path.basename(control_image_path)}")
    with Image.open(control_image_path) as opened:
        source_image = opened.convert("RGB").copy()
    control_images = []

    # Prompt 与全身姿态冲突时提醒（常见：portrait/bust 压过 OpenPose）
    prompt_l = (PROMPT or "").lower()
    if any(cn.get("preprocess") == "openpose" for cn in controlnets):
        conflict_tags = [t for t in ("portrait", "bust shot", "close-up", "closeup", "headshot") if t in prompt_l]
        if conflict_tags:
            print(
                f"[WARN] 当前 Prompt 含 {conflict_tags}，容易压过 OpenPose 全身姿态，"
                f"建议改成 upper body / full body / standing 等"
            )

    for i, controlnet in enumerate(controlnets, start=1):
        control_image = preprocess_control_image(source_image, controlnet["preprocess"])
        control_image = control_image.resize((width, height), Image.Resampling.LANCZOS)
        if _control_image_looks_empty(control_image):
            print(
                f"[WARN] ControlNet [{i}] ({controlnet['name']}) 预处理结果几乎全黑，"
                f"姿态可能未检出 → 成图会几乎不受控制。请换更清晰全身图或改用 Lineart/Canny"
            )
        control_images.append(control_image)
        print(
            f"[OK] ControlNet [{i}/{len(controlnets)}] 控制图就绪 "
            f"({controlnet['name']}, {controlnet['preprocess']}, scale={controlnet.get('scale', CONTROLNET_SCALE)}) "
            f"-> {width}x{height}"
        )

    return control_images


def prompt_seed() -> int:
    """交互式询问种子值。"""
    print(f"\n 种子设置")
    print(f"   种子用于控制生成的随机性，相同种子+相同参数=相同结果")
    print(f"   范围: 0 ~ 4294967295 (2^32-1)")
    print(f"Tip: {_NAV_HINT}")
    while True:
        user_input = _read_line(f"> 请输入种子 (-1 = 随机, 默认 {SEED}): ")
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


# 种子 / 输出路径 / CLIP Skip 逻辑迁移到 aigc 包（顶部已 re-export 兼容旧名字）


def resolve_clip_skip(model_path: str | None = None) -> int:
    """返回 WebUI/Kohya 风格的 clip_skip；CLIP_SKIP 全局值优先。"""
    return _resolve_clip_skip(model_path, override=CLIP_SKIP)


def _encode_text_with_clip_skip(text_encoder: Any, input_ids: torch.Tensor, clip_skip: int) -> torch.Tensor:
    """按 WebUI/Kohya clip_skip 取 CLIP 隐层，并对非最终层做 final LayerNorm。"""
    df_skip = to_diffusers_clip_skip(clip_skip)
    if df_skip is None:
        return text_encoder(input_ids)[0]
    outputs = text_encoder(input_ids, output_hidden_states=True)
    embeds = outputs.hidden_states[-(df_skip + 1)]
    embeds = text_encoder.text_model.final_layer_norm(embeds)
    return embeds


def _encode_long_prompt(
    pipe: Any,
    prompt: str,
    negative_prompt: str,
    device: str,
    clip_skip: int = 1,
):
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
                return _encode_text_with_clip_skip(text_encoder, input_ids, clip_skip)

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
                emb = _encode_text_with_clip_skip(text_encoder, input_ids, clip_skip)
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
    clip_skip: int = 1,
) -> Image.Image:
    sdxl = is_sdxl_pipeline(pipe)
    # offload 时 generator 放 CPU 更稳
    gen_device = (
        "cpu"
        if (sdxl and device == "cuda" and _resolve_sdxl_offload_mode() != "none")
        else device
    )
    generator = torch.Generator(device=gen_device).manual_seed(seed)
    actual_prompt = prompt or PROMPT
    df_clip_skip = to_diffusers_clip_skip(clip_skip)

    # 检测 prompt 是否超过 77 token；SDXL 双编码器走原生路径，不做 SD1.5 分块编码
    token_count = len(pipe.tokenizer.encode(actual_prompt, add_special_tokens=False))
    neg_count = len(pipe.tokenizer.encode(NEGATIVE_PROMPT, add_special_tokens=False))
    use_long_prompt = (not sdxl) and (token_count > 75 or neg_count > 75)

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
            pipe, actual_prompt, NEGATIVE_PROMPT, device, clip_skip=clip_skip
        )
        pipe_kwargs["prompt_embeds"] = prompt_embeds
        pipe_kwargs["negative_prompt_embeds"] = negative_prompt_embeds
        print(f"   [NOTE] 长提示词模式（{token_count} tokens，已分块编码，无截断）")
    else:
        pipe_kwargs["prompt"] = actual_prompt
        pipe_kwargs["negative_prompt"] = NEGATIVE_PROMPT
        if df_clip_skip is not None:
            pipe_kwargs["clip_skip"] = df_clip_skip
        if sdxl and (token_count > 75 or neg_count > 75):
            print(f"   [NOTE] SDXL 使用原生编码（prompt≈{token_count} tokens，过长部分可能截断）")

    if control_images and not sdxl:
        if len(control_images) == 1:
            pipe_kwargs["image"] = control_images[0]
            pipe_kwargs["controlnet_conditioning_scale"] = controlnet_scales[0]
        else:
            pipe_kwargs["image"] = control_images
            pipe_kwargs["controlnet_conditioning_scale"] = controlnet_scales

    # 此函数加载的是 txt2img / ControlNet txt2img pipeline，没有 init image。
    # StableDiffusionControlNetPipeline 不接受 strength；旧逻辑在选择 ControlNet 后
    # 默认传 0.55，会直接触发 unexpected keyword argument。
    if strength < 1.0:
        print("   [WARN] 当前为文生图管线，已忽略仅适用于 img2img 的 strength")

    print(f"... 正在生成图片 ({width}x{height}){' [SDXL]' if sdxl else ''}...")
    if clip_skip > 1:
        print(f"   CLIP Skip: {clip_skip}")
    if sdxl and device == "cuda":
        mode = _resolve_sdxl_offload_mode()
        if mode == "sequential":
            print("   [INFO] SDXL sequential offload：每步较慢属正常，请耐心等待")
        gc.collect()
        torch.cuda.empty_cache()

    try:
        with torch.inference_mode():
            image = pipe(**pipe_kwargs).images[0]
    except torch.OutOfMemoryError:
        if device == "cuda":
            gc.collect()
            torch.cuda.empty_cache()
        raise RuntimeError(
            "CUDA OOM：当前显存跑不了 SDXL。"
            "请改用 SD1.5 底模；勿开启 sequential offload（易导致系统内存暴涨/蓝屏）。"
        ) from None

    # 清理显存
    if device == "cuda":
        gc.collect()
        torch.cuda.empty_cache()

    # 放大处理（upscale_size <= 0 或等于生成尺寸时跳过，节省时间）
    if upscale_size and upscale_size > 0 and max(width, height) != upscale_size:
        scale = upscale_size / float(max(width, height))
        target_width = max(1, int(round(width * scale)))
        target_height = max(1, int(round(height * scale)))
        print(f"... 正在等比放大图片至 {target_width}x{target_height}...")
        image = image.convert("RGB")
        image = image.resize((target_width, target_height), Image.Resampling.LANCZOS)
        print(f"[OK] 图片已从 {width}x{height} 放大至 {target_width}x{target_height}")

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
    clip_skip: int = 1,
) -> list[tuple[Image.Image, int]]:
    use_random_seed = base_seed == -1
    results: list[tuple[Image.Image, int]] = []

    print("开始批量生成图片...")
    print(f"   采样器: {scheduler_type}")
    print(f"   步数: {NUM_INFERENCE_STEPS} | 引导系数: {GUIDANCE_SCALE} | CLIP Skip: {clip_skip}")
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
            clip_skip=clip_skip,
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
    controlnets: list[dict] | None = None,
    control_image_path: str | None = None,
    control_preview_paths: list[str] | None = None,
    vae_path: str | None = None,
    clip_skip: int = 1,
    width: int = WIDTH,
    height: int = HEIGHT,
    upscale_size: int = 0,
    output_width: int | None = None,
    output_height: int | None = None,
    source_image: str | None = None,
) -> None:
    """保存兼容文本参数和机器可读 JSON sidecar。"""
    info_path = os.path.splitext(output_path)[0] + ".txt"
    json_path = os.path.splitext(output_path)[0] + ".json"
    final_width = output_width or (upscale_size if upscale_size > 0 else width)
    final_height = output_height or (upscale_size if upscale_size > 0 else height)

    lines = []
    lines.append(f"提示词: {prompt}")
    lines.append(f"负面词: {negative_prompt}")
    lines.append(f"模型: {os.path.basename(model_path)}")
    lines.append(f"VAE: {os.path.basename(vae_path) if vae_path else '内嵌'}")

    if loras:
        lora_strs = [f"{os.path.basename(l['path'])} (权重={l['weight']})" for l in loras]
        lines.append(f"LoRA: {', '.join(lora_strs)}")
    else:
        lines.append("LoRA: 无")

    if controlnets:
        cn_parts = []
        for i, cn in enumerate(controlnets):
            scale = cn.get("scale", CONTROLNET_SCALE)
            if controlnet_scales and i < len(controlnet_scales):
                scale = controlnet_scales[i]
            cn_parts.append(
                f"{cn.get('name', 'ControlNet')}(preprocess={cn.get('preprocess', '?')}, scale={scale})"
            )
        lines.append(f"ControlNet: {'; '.join(cn_parts)}")
        if control_image_path:
            lines.append(f"控制图: {control_image_path}")
        if control_preview_paths:
            lines.append(f"控制预览: {'; '.join(control_preview_paths)}")
        if controlnet_scales:
            lines.append(f"ControlNet 强度: {controlnet_scales}")
    elif controlnet_scales:
        lines.append("ControlNet: （未记录名称，仅有强度）")
        lines.append(f"ControlNet 强度: {controlnet_scales}")
    else:
        lines.append("ControlNet: 无")

    lines.append(f"种子: {seed}")
    lines.append(f"采样器: {scheduler_type}")
    lines.append(f"步数: {NUM_INFERENCE_STEPS}")
    lines.append(f"CFG: {GUIDANCE_SCALE}")
    lines.append(f"CLIP Skip: {clip_skip}")
    lines.append(f"生成分辨率: {width}x{height}")
    lines.append(f"输出分辨率: {final_width}x{final_height}")
    lines.append(f"放大目标: {upscale_size if upscale_size > 0 else '无'}")
    if source_image:
        lines.append(f"源图片: {source_image}")

    atomic_write_text(info_path, "\n".join(lines) + "\n")
    atomic_write_json(
        json_path,
        {
            "schema_version": 1,
            "output_path": os.path.abspath(output_path),
            "source_image": os.path.abspath(source_image) if source_image else None,
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "model_path": model_path,
            "vae_path": vae_path,
            "loras": loras,
            "controlnets": controlnets or [],
            "controlnet_scales": controlnet_scales or [],
            "control_image_path": control_image_path,
            "control_preview_paths": control_preview_paths or [],
            "seed": seed,
            "scheduler": scheduler_type,
            "num_inference_steps": NUM_INFERENCE_STEPS,
            "guidance_scale": GUIDANCE_SCALE,
            "clip_skip": clip_skip,
            "generation_size": {"width": width, "height": height},
            "upscale_size": upscale_size,
            "output_size": {"width": final_width, "height": final_height},
        },
    )

    print(f"[OK] 参数已保存: {info_path}")


def _save_control_previews_for_output(
    output_path: str,
    control_images: list[Image.Image] | None,
    controlnets: list[dict] | None,
) -> list[str]:
    """把控制预览存成与成图对应的文件名，例如 img_xxx_1_control_openpose.png。"""
    if not control_images or not controlnets:
        return []
    stem, _ext = os.path.splitext(output_path)
    saved: list[str] = []
    for i, (cimg, cn) in enumerate(zip(control_images, controlnets), start=1):
        preprocess = cn.get("preprocess", f"cn{i}")
        safe = re.sub(r"[^\w\-]+", "_", str(preprocess)).strip("_") or f"cn{i}"
        preview_path = f"{stem}_control_{safe}.png"
        try:
            atomic_save_image(cimg, preview_path)
            saved.append(preview_path)
            print(f"[OK] 控制预览已对应保存: {preview_path}")
        except Exception as e:
            print(f"[WARN] 控制预览保存失败: {e}")
    return saved


def save_batch_results(
    results: list[tuple[Image.Image, int]],
    *,
    prompt: str = "",
    negative_prompt: str = "",
    model_path: str = "",
    loras: list[dict] | None = None,
    controlnet_scales: list[float] | None = None,
    scheduler_type: str = DEFAULT_SCHEDULER_TYPE,
    controlnets: list[dict] | None = None,
    control_image_path: str | None = None,
    control_images: list[Image.Image] | None = None,
    vae_path: str | None = None,
    clip_skip: int = 1,
    width: int = WIDTH,
    height: int = HEIGHT,
    upscale_size: int = 0,
) -> None:
    print("\n 正在保存批量结果...")
    output_paths = build_output_paths(OUTPUT_NAME, len(results))
    for batch_index, ((image, _seed), output_path) in enumerate(zip(results, output_paths)):
        atomic_save_image(image, output_path)
        file_size_mb = os.path.getsize(output_path) / (1024 * 1024)
        print(f"[OK] [{batch_index + 1}/{len(results)}] {output_path} ({file_size_mb:.2f} MB)")

        preview_paths = _save_control_previews_for_output(output_path, control_images, controlnets)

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
            controlnets=controlnets,
            control_image_path=control_image_path,
            control_preview_paths=preview_paths,
            vae_path=vae_path,
            clip_skip=clip_skip,
            width=width,
            height=height,
            upscale_size=upscale_size,
            output_width=image.size[0],
            output_height=image.size[1],
        )


def _ensure_mediapipe_model(model_path: str, url: str) -> str | None:
    """确保 MediaPipe 模型文件存在，缺失则下载。"""
    if os.path.isfile(model_path) and os.path.getsize(model_path) > 0:
        return model_path
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    print(f"  ... 下载 MediaPipe 模型: {os.path.basename(model_path)}")
    try:
        import urllib.request

        # 避免坏掉的系统代理阻断 Google storage
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(url, timeout=120) as resp, open(model_path, "wb") as f:
            f.write(resp.read())
        print(f"  [OK] 已保存: {model_path}")
        return model_path
    except Exception as e:
        print(f"  [ERR] MediaPipe 模型下载失败: {e}")
        return None


def detect_faces(
    image: Image.Image, confidence_threshold: float = FACE_DETECTION_CONFIDENCE
) -> list[tuple[int, int, int, int]]:
    """MediaPipe FaceDetector：返回 [(x1, y1, x2, y2), ...]。"""
    model_path = _ensure_mediapipe_model(MEDIAPIPE_FACE_MODEL, MEDIAPIPE_FACE_MODEL_URL)
    if not model_path:
        return []
    try:
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        options = vision.FaceDetectorOptions(
            base_options=mp_python.BaseOptions(model_asset_path=model_path),
            min_detection_confidence=confidence_threshold,
        )
        detector = vision.FaceDetector.create_from_options(options)
        try:
            img_rgb = np.ascontiguousarray(np.array(image.convert("RGB")))
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
            result = detector.detect(mp_image)
        finally:
            detector.close()

        boxes = []
        w, h = image.size
        for detection in result.detections or []:
            bbox = detection.bounding_box
            box = _clamp_box(
                int(bbox.origin_x),
                int(bbox.origin_y),
                int(bbox.origin_x + bbox.width),
                int(bbox.origin_y + bbox.height),
                w,
                h,
            )
            if box != (0, 0, 0, 0):
                boxes.append(box)
        return boxes
    except ImportError:
        print("[WARN] 未安装 mediapipe，跳过面部检测（pip install mediapipe）")
        return []
    except Exception as e:
        print(f"[WARN] 面部检测失败: {e}")
        return []


def detect_hands(
    image: Image.Image, confidence_threshold: float = HAND_DETECTION_CONFIDENCE
) -> list[tuple[int, int, int, int]]:
    """检测手部框：优先 YOLO（动漫友好），失败再回退 MediaPipe。"""
    boxes = _detect_hands_yolo(image, confidence_threshold)
    if boxes:
        return boxes
    print("  [NOTE] YOLO 未检出手指，尝试 MediaPipe Hands…")
    return _detect_hands_mediapipe(image, confidence_threshold)


def _detect_hands_yolo(
    image: Image.Image, confidence_threshold: float
) -> list[tuple[int, int, int, int]]:
    model_path = _ensure_mediapipe_model(ADETAILER_HAND_YOLO, ADETAILER_HAND_YOLO_URL)
    if not model_path:
        return []
    try:
        from ultralytics import YOLO

        model = YOLO(model_path)
        arr = np.ascontiguousarray(np.array(image.convert("RGB")))
        results = model.predict(
            arr,
            conf=confidence_threshold,
            verbose=False,
            device="cpu",
        )
        scored: list[tuple[tuple[int, int, int, int], float]] = []
        w, h = image.size
        for r in results:
            if r.boxes is None:
                continue
            confs = r.boxes.conf.cpu().tolist()
            for box, conf in zip(r.boxes.xyxy.cpu().tolist(), confs):
                x1, y1, x2, y2 = map(int, box)
                pad = int(max(x2 - x1, y2 - y1) * ADETAILER_HAND_PADDING_RATIO)
                pad = max(pad, 12)
                clamped = _clamp_box(x1 - pad, y1 - pad, x2 + pad, y2 + pad, w, h)
                if clamped != (0, 0, 0, 0):
                    scored.append((clamped, float(conf)))
                    print(f"  [det] hand conf={conf:.2f} box={clamped}")

        kept = _nms_boxes(scored, ADETAILER_HAND_NMS_IOU, ADETAILER_MAX_HANDS)
        if scored and not kept:
            return []
        if len(scored) > len(kept):
            print(f"  [NOTE] 手部检测 {len(scored)} → NMS 保留 {len(kept)}")
        return kept
    except ImportError:
        print("[WARN] 未安装 ultralytics，手部 YOLO 不可用（pip install ultralytics）")
        return []
    except Exception as e:
        print(f"[WARN] YOLO 手部检测失败: {e}")
        return []


def _detect_hands_mediapipe(
    image: Image.Image, confidence_threshold: float
) -> list[tuple[int, int, int, int]]:
    """MediaPipe HandLandmarker：写实手可用，动漫崩坏手经常检不出。"""
    model_path = _ensure_mediapipe_model(MEDIAPIPE_HAND_MODEL, MEDIAPIPE_HAND_MODEL_URL)
    if not model_path:
        return []
    try:
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        options = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=model_path),
            num_hands=4,
            min_hand_detection_confidence=confidence_threshold,
            min_hand_presence_confidence=confidence_threshold,
            min_tracking_confidence=confidence_threshold,
        )
        landmarker = vision.HandLandmarker.create_from_options(options)
        try:
            img_rgb = np.ascontiguousarray(np.array(image.convert("RGB")))
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
            result = landmarker.detect(mp_image)
        finally:
            landmarker.close()

        boxes = []
        w, h = image.size
        for hand_landmarks in result.hand_landmarks or []:
            xs = [lm.x * w for lm in hand_landmarks]
            ys = [lm.y * h for lm in hand_landmarks]
            x1, x2 = int(min(xs)), int(max(xs))
            y1, y2 = int(min(ys)), int(max(ys))
            pad = int(max(x2 - x1, y2 - y1) * ADETAILER_HAND_PADDING_RATIO)
            pad = max(pad, 16)
            box = _clamp_box(x1 - pad, y1 - pad, x2 + pad, y2 + pad, w, h)
            if box != (0, 0, 0, 0):
                boxes.append(box)
        return boxes
    except ImportError:
        print("[WARN] 未安装 mediapipe，跳过手部检测（pip install mediapipe）")
        return []
    except Exception as e:
        print(f"[WARN] 手部检测失败: {e}")
        return []

def _make_img2img_pipe(pipe: Any) -> Any:
    """从现有 txt2img / ControlNet pipeline 构造 img2img（共享权重，不占双倍显存）。"""
    if is_sdxl_pipeline(pipe):
        return StableDiffusionXLImg2ImgPipeline.from_pipe(pipe)
    return StableDiffusionImg2ImgPipeline.from_pipe(pipe)


def _paste_with_feather(
    base: Image.Image,
    patch: Image.Image,
    box: tuple[int, int, int, int],
    feather: int = ADETAILER_FEATHER,
) -> None:
    """将重绘区域羽化贴回，减轻硬边。"""
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    if patch.size != (w, h):
        patch = patch.resize((w, h), Image.Resampling.LANCZOS)

    if feather <= 0:
        base.paste(patch, (x1, y1))
        return

    mask = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(mask)
    inset = min(feather, w // 3, h // 3)
    draw.rectangle((inset, inset, w - inset - 1, h - inset - 1), fill=255)
    mask = mask.filter(ImageFilter.GaussianBlur(radius=max(1, feather // 2)))
    base.paste(patch, (x1, y1), mask)


def _adetailer_fix_boxes(
    img2img_pipe: Any,
    image: Image.Image,
    boxes: list[tuple[int, int, int, int]],
    *,
    device: str,
    seed: int,
    prompt: str,
    strength: float,
    label: str,
    clip_skip: int = 1,
) -> Image.Image:
    """对若干检测框做 crop →（可选放大）img2img → 羽化贴回。"""
    if not boxes:
        print(f"  [WARN] 未检测到{label}，跳过")
        return image

    print(f"  [OK] 检测到 {len(boxes)} 个{label}区域 | strength={strength} steps={ADETAILER_STEPS}")
    result = image.copy()
    scale = max(1.0, float(ADETAILER_CROP_SCALE))
    df_clip_skip = to_diffusers_clip_skip(clip_skip)
    extra_kwargs = {"clip_skip": df_clip_skip} if df_clip_skip is not None else {}

    for i, (x1, y1, x2, y2) in enumerate(boxes):
        print(f"  ... 修复第 {i + 1}/{len(boxes)} 个{label} ({x2 - x1}x{y2 - y1})...")
        crop = image.crop((x1, y1, x2, y2)).convert("RGB")
        cw, ch = crop.size
        # 放大裁切区再修，再缩回（比直接修小图更稳）
        tw = _round_dim(int(cw * scale))
        th = _round_dim(int(ch * scale))
        # 过小的框强制拉到至少 128，避免 VAE 糊成一团
        tw = max(tw, 128)
        th = max(th, 128)
        work = crop.resize((tw, th), Image.Resampling.LANCZOS)

        generator = torch.Generator(device=device).manual_seed(seed + i * 17)
        try:
            fixed = img2img_pipe(
                prompt=prompt,
                negative_prompt=ADETAILER_NEGATIVE_PROMPT,
                image=work,
                strength=strength,
                num_inference_steps=ADETAILER_STEPS,
                guidance_scale=ADETAILER_CFG,
                generator=generator,
                **extra_kwargs,
            ).images[0]
            # 缩回原框尺寸再贴
            fixed = fixed.resize((x2 - x1, y2 - y1), Image.Resampling.LANCZOS)
            _paste_with_feather(result, fixed, (x1, y1, x2, y2), ADETAILER_FEATHER)
            print(f"  [OK] 第 {i + 1} 个{label}修复完成")
        except Exception as e:
            print(f"[ERR] 第 {i + 1} 个{label}修复失败: {e}")
            continue

    return result


def apply_adetailer(
    pipe: Any,
    image: Image.Image,
    device: str,
    seed: int,
    adetailer_mode: str | bool = "off",
    base_prompt: str | None = None,
    clip_skip: int = 1,
) -> Image.Image:
    """ADetailer：手部 / 面部区域 img2img 重绘。

    adetailer_mode: \"off\" | \"hand\" | \"face\" | \"both\"
    兼容旧布尔值：True→both，False→off
    base_prompt: 主图提示词；局部重绘会拼上手/脸专用标签，保持画风一致
    """
    if isinstance(adetailer_mode, bool):
        adetailer_mode = "both" if adetailer_mode else "off"
    mode = (adetailer_mode or "off").lower().strip()
    if mode in ("", "0", "off", "none", "n", "no", "false"):
        return image
    if mode not in ("hand", "face", "both"):
        print(f"[WARN] 未知 ADetailer 模式: {adetailer_mode}，跳过")
        return image

    main_prompt = (base_prompt or PROMPT or "").strip()
    print(f"\n[INFO] 正在启动 ADetailer 修复（模式: {mode}，denoising手={ADETAILER_HAND_DENOISING}）...")
    try:
        img2img_pipe = _make_img2img_pipe(pipe)
    except Exception as e:
        print(f"[ERR] 无法创建 img2img pipeline: {e}")
        return image

    result = image
    if mode in ("face", "both"):
        face_boxes = detect_faces(image, FACE_DETECTION_CONFIDENCE)
        padded = []
        for x1, y1, x2, y2 in face_boxes:
            box = _clamp_box(
                x1 - ADETAILER_FACE_PADDING,
                y1 - ADETAILER_FACE_PADDING,
                x2 + ADETAILER_FACE_PADDING,
                y2 + ADETAILER_FACE_PADDING,
                image.width,
                image.height,
            )
            if box != (0, 0, 0, 0):
                padded.append(box)
        face_prompt = f"{main_prompt}, {ADETAILER_FACE_PROMPT}" if main_prompt else ADETAILER_FACE_PROMPT
        result = _adetailer_fix_boxes(
            img2img_pipe,
            result,
            padded,
            device=device,
            seed=seed,
            prompt=face_prompt,
            strength=ADETAILER_FACE_DENOISING,
            label="人脸",
            clip_skip=clip_skip,
        )

    if mode in ("hand", "both"):
        # 在原始图上检测手；手部重绘用专用 prompt，不拼主 Prompt（避免裁切里长出脸）
        hand_boxes = detect_hands(image, HAND_DETECTION_CONFIDENCE)
        result = _adetailer_fix_boxes(
            img2img_pipe,
            result,
            hand_boxes,
            device=device,
            seed=seed + 100,
            prompt=ADETAILER_HAND_PROMPT,
            strength=ADETAILER_HAND_DENOISING,
            label="手部",
            clip_skip=clip_skip,
        )

    if device == "cuda":
        torch.cuda.empty_cache()
    print("[OK] ADetailer 修复完成\n")
    return result

def prompt_upscale_size(gen_width: int, gen_height: int) -> int:
    """交互式询问是否放大及目标尺寸。
    返回放大目标尺寸（正整数），0 表示不放大。
    """
    print(f"\nTip: 当前生成尺寸: {gen_width}x{gen_height}")
    print("   放大可提升细节，但需要额外时间（LANCZOS 插值，CPU 处理）")
    print("   常用放大尺寸: 1024 / 1536 / 2048")
    print(f"Tip: {_NAV_HINT}")
    while True:
        user_input = _read_line("> 请输入放大目标尺寸（0 或直接回车 = 不放大）: ")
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


def prompt_adetailer_config() -> str:
    """交互式选择 ADetailer 模式，返回 off / hand / face / both。"""
    mode_map = {
        "0": "off",
        "1": "hand",
        "2": "face",
        "3": "both",
        "n": "off",
        "no": "off",
        "off": "off",
        "hand": "hand",
        "h": "hand",
        "face": "face",
        "f": "face",
        "both": "both",
        "y": "hand",
        "yes": "hand",
    }
    default = DEFAULT_ADETAILER_MODE if DEFAULT_ADETAILER_MODE in ("off", "hand", "face", "both") else "hand"
    print("\nADetailer 修复选项（检测区域后局部 img2img 重绘）:")
    print("   [0] 关闭")
    print("   [1] 仅手部（推荐，修手崩）")
    print("   [2] 仅面部")
    print("   [3] 手部 + 面部")
    print(f"Tip: {_NAV_HINT}（both 请输入 3，单独 b 表示回上一步）")
    while True:
        user_input = _read_line(f"> 请选择 (0-3, 默认 {default}): ").lower()
        if not user_input:
            print(f"[OK] ADetailer 模式: {default}\n")
            return default
        mode = mode_map.get(user_input)
        if mode:
            print(f"[OK] ADetailer 模式: {mode}\n")
            return mode
        print("[ERR] 错误: 请输入 0/1/2/3（或 off/hand/face/both）")


def prompt_manual_prompt(default: str | None = None) -> str:
    """交互式填写正面提示词；回车使用默认。"""
    base = (default if default is not None else PROMPT).strip()
    _print_section("提示词 (Prompt)")
    preview = base if len(base) <= 200 else base[:200] + "..."
    print(f"默认:\n  {preview}")
    print("=" * 60)
    print(f"Tip: 直接回车用默认；粘贴/输入新提示词后回车确认；{_NAV_HINT}")
    raw = _read_line("> 请输入提示词: ").strip('"').strip("'")
    if not raw:
        print(f"[OK] 使用默认提示词\n")
        return base
    print(f"[OK] 已使用自定义提示词（{len(raw)} 字符）\n")
    return raw


def prompt_manual_negative(default: str | None = None) -> str:
    """交互式填写负面提示词；回车使用默认。"""
    base = (default if default is not None else NEGATIVE_PROMPT).strip()
    _print_section("负面提示词 (Negative)")
    preview = base if len(base) <= 200 else base[:200] + "..."
    print(f"默认:\n  {preview}")
    print("=" * 60)
    print(f"Tip: 直接回车用默认；输入新内容覆盖；{_NAV_HINT}")
    raw = _read_line("> 请输入负面提示词: ").strip('"').strip("'")
    if not raw:
        print(f"[OK] 使用默认负面提示词\n")
        return base
    print(f"[OK] 已使用自定义负面提示词（{len(raw)} 字符）\n")
    return raw


# ============================================================
#            Stable Diffusion 图片生成主流程
# ============================================================
def aigc_generate(prompt: str | None = None) -> None:
    """Stable Diffusion 图片生成完整流程。可传入 prompt 覆盖默认提示词。

    交互支持：任一步输入 b 回上一步，q 取消回主菜单。
    """
    global PROMPT, NEGATIVE_PROMPT

    external_prompt = prompt

    def _step_prompt(state: dict) -> str:
        if external_prompt:
            print(f"\n[NOTE] 外部传入提示词: {external_prompt[:100]}{'...' if len(external_prompt) > 100 else ''}")
            edit = _read_line("> 是否修改此提示词? (y/n, 默认 n): ").lower()
            if edit in ("y", "yes", "是"):
                return prompt_manual_prompt(default=external_prompt)
            print("[OK] 使用外部提示词\n")
            return external_prompt
        return prompt_manual_prompt()

    def _step_negative(state: dict) -> str:
        return prompt_manual_negative()

    def _step_model(state: dict) -> str:
        while True:
            model_path = select_model()
            if confirm_sdxl_usage(model_path):
                return model_path
            print("[WARN] 请重新选择底模，或输入 b 回上一步 / q 取消")

    def _step_lora(state: dict) -> list:
        return select_lora()

    def _step_controlnet(state: dict) -> list:
        model_path = state["底模"]
        if is_sdxl_model(model_path):
            print("[OK] SDXL：跳过 SD1.5 ControlNet\n")
            return []
        return select_controlnets()

    def _step_control_image(state: dict) -> str | None:
        cnets = state.get("ControlNet") or []
        if not cnets:
            return None
        return select_control_image()

    def _step_vae(state: dict) -> str | None:
        if is_sdxl_model(state["底模"]):
            print("[OK] SDXL：跳过 animevae\n")
            return None
        return select_vae()

    def _step_batch(state: dict) -> int:
        return prompt_batch_count()

    def _step_seed(state: dict) -> int:
        return prompt_seed()

    def _step_scheduler(state: dict) -> str:
        return select_scheduler()

    def _step_upscale(state: dict) -> int:
        model_path = state["底模"]
        sdxl = is_sdxl_model(model_path)
        gw, gh = (WIDTH_SDXL, HEIGHT_SDXL) if sdxl else (WIDTH, HEIGHT)
        return prompt_upscale_size(gw, gh)

    def _step_adetailer(state: dict) -> str:
        return prompt_adetailer_config()

    def _step_confirm(state: dict) -> bool:
        model_path = state["底模"]
        sdxl = is_sdxl_model(model_path)
        cnets = state.get("ControlNet") or []
        print("\n" + "=" * 60)
        print(" 生成前确认")
        print("=" * 60)
        print(f"  底模: {os.path.basename(model_path)}{' [SDXL]' if sdxl else ' [SD1.5]'}")
        print(f"  LoRA: {len(state.get('LoRA') or [])} 个")
        print(f"  ControlNet: {len(cnets)} 个")
        print(
            f"  批量: {state.get('批量数量')}  种子: {state.get('种子')}  "
            f"采样器: {state.get('采样器')}"
        )
        print(
            f"  放大: {state.get('放大') or '否'}  ADetailer: {state.get('ADetailer')}"
        )
        print("=" * 60)
        while True:
            confirm = _read_line("> 开始生成？(Y/n，b=回上一步改参): ").lower()
            if confirm in ("", "y", "yes", "是"):
                return True
            if confirm in ("n", "no", "否"):
                raise NavAction("cancel")
            print("[ERR] 请输入 Y 开始，n 取消，或 b 回上一步")

    cfg = run_wizard(
        [
            ("提示词", _step_prompt),
            ("负面提示词", _step_negative),
            ("底模", _step_model),
            ("LoRA", _step_lora),
            ("ControlNet", _step_controlnet),
            ("控制图", _step_control_image),
            ("VAE", _step_vae),
            ("批量数量", _step_batch),
            ("种子", _step_seed),
            ("采样器", _step_scheduler),
            ("放大", _step_upscale),
            ("ADetailer", _step_adetailer),
            ("确认生成", _step_confirm),
        ],
        title="本地 SD 生成（可回退）",
    )
    if cfg is None:
        return

    PROMPT = cfg["提示词"]
    NEGATIVE_PROMPT = cfg["负面提示词"]
    model_path = cfg["底模"]
    sdxl = is_sdxl_model(model_path)
    gen_width, gen_height = (WIDTH_SDXL, HEIGHT_SDXL) if sdxl else (WIDTH, HEIGHT)
    if sdxl:
        print(
            f"[OK] SDXL 模式：分辨率 {gen_width}x{gen_height}；"
            f"将跳过 SD1.5 ControlNet / animevae\n"
        )
    selected_loras = cfg["LoRA"]
    selected_controlnets = cfg["ControlNet"] or []
    control_image_path = cfg.get("控制图")
    vae_path = cfg["VAE"]
    batch_count = cfg["批量数量"]
    seed_value = cfg["种子"]
    scheduler_type = cfg["采样器"]
    strength = 1.0
    upscale_size = cfg["放大"]
    adetailer_mode = cfg["ADetailer"]

    if not validate_paths(model_path, selected_loras, selected_controlnets, control_image_path):
        return

    pipe, device, vae_path, clip_skip = build_pipeline(
        model_path,
        controlnets=selected_controlnets,
        vae_path=vae_path,
        loras=selected_loras,
        scheduler_type=scheduler_type,
    )

    control_images = None
    controlnet_scales = None
    if selected_controlnets and control_image_path:
        preview_dir = os.path.dirname(OUTPUT_NAME) or "."
        control_images = prepare_control_images(
            control_image_path,
            selected_controlnets,
            gen_width,
            gen_height,
            preview_dir=preview_dir,
        )
        controlnet_scales = get_controlnet_scales(selected_controlnets)

    base_seed = resolve_seed(seed_value)

    output_paths = build_output_paths(OUTPUT_NAME, batch_count)
    success_count = 0
    fail_count = 0
    use_random_seed = seed_value == -1
    print("开始流式生成：每张完成后立即保存")
    for batch_index, output_path in enumerate(output_paths):
        seed = next_batch_seed(base_seed, batch_index, use_random_seed)
        print(f"\n--- 第 {batch_index + 1}/{batch_count} 张 | 种子: {seed} ---")
        try:
            image = generate_image(
                pipe,
                device=device,
                seed=seed,
                width=gen_width,
                height=gen_height,
                upscale_size=upscale_size,
                control_images=control_images,
                controlnet_scales=controlnet_scales,
                strength=strength,
                clip_skip=clip_skip,
            )
            if adetailer_mode != "off":
                print(f"... ADetailer 处理第 {batch_index + 1}/{batch_count} 张")
                image = apply_adetailer(
                    pipe,
                    image,
                    device,
                    seed,
                    adetailer_mode,
                    base_prompt=PROMPT,
                    clip_skip=clip_skip,
                )

            atomic_save_image(image, output_path)
            preview_paths = _save_control_previews_for_output(
                output_path, control_images, selected_controlnets
            )
            save_generation_info(
                output_path,
                prompt=PROMPT,
                negative_prompt=NEGATIVE_PROMPT,
                model_path=model_path,
                loras=selected_loras,
                controlnet_scales=controlnet_scales,
                seed=seed,
                scheduler_type=scheduler_type,
                controlnets=selected_controlnets,
                control_image_path=control_image_path,
                control_preview_paths=preview_paths,
                vae_path=vae_path,
                clip_skip=clip_skip,
                width=gen_width,
                height=gen_height,
                upscale_size=upscale_size,
                output_width=image.size[0],
                output_height=image.size[1],
            )
            print(f"[OK] 已保存: {output_path}")
            success_count += 1
        except Exception as e:
            print(f"[ERR] 第 {batch_index + 1} 张生成失败: {e}")
            traceback.print_exc()
            fail_count += 1
        finally:
            if device == "cuda":
                torch.cuda.empty_cache()

    print(f"\n全部完成：成功 {success_count} 张，失败 {fail_count} 张")


def aigc_generate_from_config(cfg: GenerationConfig) -> None:
    """非交互：按 GenerationConfig 生图（供 CLI / 脚本复用）。"""
    global PROMPT, NEGATIVE_PROMPT

    PROMPT = cfg.prompt
    NEGATIVE_PROMPT = cfg.negative_prompt or NEGATIVE_PROMPT
    model_path = cfg.model_path
    if not confirm_sdxl_usage(model_path):
        raise RuntimeError("已取消 SDXL 加载")
    sdxl = is_sdxl_model(model_path)
    gen_width = cfg.width or ((WIDTH_SDXL, HEIGHT_SDXL)[0] if sdxl else WIDTH)
    gen_height = cfg.height or ((WIDTH_SDXL, HEIGHT_SDXL)[1] if sdxl else HEIGHT)
    if sdxl:
        gen_width, gen_height = cfg.width or WIDTH_SDXL, cfg.height or HEIGHT_SDXL
    selected_loras = list(cfg.loras or [])
    selected_controlnets = [] if sdxl else list(cfg.controlnets or [])
    control_image_path = None if sdxl else cfg.control_image_path
    vae_path = None if sdxl else cfg.vae_path
    batch_count = max(1, int(cfg.batch_count or 1))
    seed_value = int(cfg.seed)
    scheduler_type = cfg.scheduler or DEFAULT_SCHEDULER_TYPE
    upscale_size = int(cfg.upscale_size or 0)
    adetailer_mode = cfg.adetailer_mode or "off"

    if not validate_paths(model_path, selected_loras, selected_controlnets, control_image_path):
        raise FileNotFoundError("模型/LoRA/ControlNet/控制图路径校验失败")

    pipe, device, vae_path, clip_skip = build_pipeline(
        model_path,
        controlnets=selected_controlnets,
        vae_path=vae_path,
        loras=selected_loras,
        scheduler_type=scheduler_type,
    )
    if cfg.clip_skip and cfg.clip_skip > 0:
        clip_skip = int(cfg.clip_skip)

    control_images = None
    controlnet_scales = None
    if selected_controlnets and control_image_path:
        control_images = prepare_control_images(
            control_image_path,
            selected_controlnets,
            gen_width,
            gen_height,
            preview_dir=os.path.dirname(OUTPUT_NAME) or ".",
        )
        controlnet_scales = get_controlnet_scales(selected_controlnets)

    base_seed = resolve_seed(seed_value)
    use_random_seed = seed_value == -1
    output_paths = build_output_paths(OUTPUT_NAME, batch_count)
    success_count = 0
    fail_count = 0
    for batch_index, output_path in enumerate(output_paths):
        seed = next_batch_seed(base_seed, batch_index, use_random_seed)
        print(f"\n--- 第 {batch_index + 1}/{batch_count} 张 | 种子: {seed} ---")
        try:
            image = generate_image(
                pipe,
                device=device,
                seed=seed,
                width=gen_width,
                height=gen_height,
                upscale_size=upscale_size,
                control_images=control_images,
                controlnet_scales=controlnet_scales,
                strength=1.0,
                clip_skip=clip_skip,
            )
            if adetailer_mode != "off":
                image = apply_adetailer(
                    pipe,
                    image,
                    device,
                    seed,
                    adetailer_mode,
                    base_prompt=PROMPT,
                    clip_skip=clip_skip,
                )
            atomic_save_image(image, output_path)
            preview_paths = _save_control_previews_for_output(
                output_path, control_images, selected_controlnets
            )
            save_generation_info(
                output_path,
                prompt=PROMPT,
                negative_prompt=NEGATIVE_PROMPT,
                model_path=model_path,
                loras=selected_loras,
                controlnet_scales=controlnet_scales,
                seed=seed,
                scheduler_type=scheduler_type,
                controlnets=selected_controlnets,
                control_image_path=control_image_path,
                control_preview_paths=preview_paths,
                vae_path=vae_path,
                clip_skip=clip_skip,
                width=gen_width,
                height=gen_height,
                upscale_size=upscale_size,
                output_width=image.size[0],
                output_height=image.size[1],
            )
            print(f"[OK] 已保存: {output_path}")
            success_count += 1
        except Exception as e:
            print(f"[ERR] 第 {batch_index + 1} 张生成失败: {e}")
            traceback.print_exc()
            fail_count += 1
        finally:
            if device == "cuda":
                torch.cuda.empty_cache()
    print(f"\n全部完成：成功 {success_count} 张，失败 {fail_count} 张")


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


_WD_SESSION_CACHE: dict[str, Any] = {}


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

    cached = _WD_SESSION_CACHE.get(os.path.abspath(model_path))
    if cached is not None:
        if not quiet:
            print(f"[OK] 复用已加载的 ONNX 模型: {model_name}")
        return cached, csv_path, model_path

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
    _WD_SESSION_CACHE[os.path.abspath(model_path)] = session

    if not quiet:
        if "CUDAExecutionProvider" in session.get_providers():
            print("[OK] 模型加载成功（GPU加速）")
        else:
            print("[OK] 模型加载成功（CPU推理，WD Tagger模型小，CPU也很快）")
        print("  [OK] ONNX 模型加载完成")

    return session, csv_path, model_path


@functools.lru_cache(maxsize=8)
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
    with Image.open(image_path) as opened:
        image = opened.convert("RGB").copy()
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
    if not result:
        return None

    try:
        save_wd_tags_txt(
            image_path,
            result,
            model_name=selected_model,
            threshold=tag_threshold,
            character_threshold=char_threshold,
        )
    except NavAction:
        print("[OK] 跳过保存 txt")

    return result["tag_string"]


def _resolve_output_path(user_path: str, *, default_file: str, auto_name: str) -> str:
    """解析保存路径：支持完整文件路径，或仅文件夹（自动用 auto_name）。

    - 空输入 → default_file
    - 已存在的目录 / 以分隔符结尾 / 无扩展名且不是已有文件 → 当作文件夹，拼上 auto_name
    - 其他 → 当作完整文件路径
    """
    raw = (user_path or "").strip().strip('"').strip("'")
    if not raw:
        return default_file

    norm = os.path.abspath(os.path.expanduser(raw))
    looks_dir = (
        os.path.isdir(norm)
        or raw.endswith(("/", "\\"))
        or (not os.path.splitext(os.path.basename(norm))[1] and not os.path.isfile(norm))
    )
    if looks_dir:
        os.makedirs(norm, exist_ok=True)
        return os.path.join(norm, auto_name)
    parent = os.path.dirname(norm)
    if parent:
        os.makedirs(parent, exist_ok=True)
    return norm


def save_wd_tags_txt(
    image_path: str,
    result: dict,
    *,
    model_name: str,
    threshold: float,
    character_threshold: float,
) -> str | None:
    """将打标结果保存为与图片同目录的 .txt（默认同名）。返回保存路径或 None。"""
    tag_string = (result or {}).get("tag_string") or ""
    if not tag_string:
        print("[WARN] 无标签可保存")
        return None

    default_txt = os.path.splitext(image_path)[0] + ".txt"
    auto_name = os.path.basename(default_txt)
    print(f"\nTip: 默认保存：{default_txt}")
    print("Tip: 可填完整文件路径，或只填文件夹绝对路径（自动用同名 .txt）")
    print(f"Tip: {_NAV_HINT}")
    ans = _read_line("> 是否保存标签到 txt？(Y/n): ").lower()
    if ans in ("n", "no", "否"):
        print("[OK] 未保存 txt")
        return None

    raw = _read_line(f"> 保存路径/文件夹 (默认 {default_txt}): ")
    out_path = _resolve_output_path(raw, default_file=default_txt, auto_name=auto_name)

    if os.path.isfile(out_path):
        overwrite = _read_line("> 文件已存在，是否覆盖？(y/N): ").lower()
        if overwrite not in ("y", "yes", "是"):
            print("[OK] 已取消覆盖，未保存")
            return None

    lines = [
        f"source: {os.path.abspath(image_path)}",
        f"model: {model_name}",
        f"threshold_general: {threshold}",
        f"threshold_character: {character_threshold}",
        "",
        "# character tags",
    ]
    for tag, conf in result.get("character") or []:
        lines.append(f"{tag}, {conf:.4f}")
    lines.append("")
    lines.append("# general tags")
    for tag, conf in result.get("general") or []:
        lines.append(f"{tag}, {conf:.4f}")
    lines.append("")
    lines.append("# prompt (tag_string)")
    lines.append(tag_string)
    lines.append("")

    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"[OK] 标签已保存: {out_path}")
    return out_path


def ensure_caption_trigger(tag_string: str, trigger: str) -> str:
    """保证触发词在 caption 开头（Kohya keep_tokens 友好）。"""
    tags = [t.strip() for t in (tag_string or "").split(",") if t.strip()]
    trig = (trigger or "").strip()
    if not trig:
        return ", ".join(tags)
    trig_l = trig.lower()
    aliases = {trig_l, f"{trig_l} (genshin impact)"}
    rest = [t for t in tags if t.lower() not in aliases]
    return ", ".join([trig] + rest)


def batch_tag_folder_to_txt(
    folder: str,
    *,
    model_name: str,
    threshold: float = 0.35,
    character_threshold: float = 0.50,
    trigger: str = "",
    overwrite: bool = False,
) -> dict:
    """批量打标并写入与图片同名的 .txt（纯 caption，供 Kohya）。

    返回 {"ok": int, "skip": int, "fail": int, "total": int}。
    """
    image_files = scan_image_files(folder)
    stats = {"ok": 0, "skip": 0, "fail": 0, "total": len(image_files)}
    if not image_files:
        print("[ERR] 文件夹中没有找到图片文件")
        return stats

    print(f"[OK] 待打标: {len(image_files)} 张 | 模型={model_name}")
    print(
        f"     threshold={threshold}, character_threshold={character_threshold}"
        + (f", trigger={trigger!r}" if trigger.strip() else "")
    )

    for i, image_path in enumerate(image_files, 1):
        txt_path = os.path.splitext(image_path)[0] + ".txt"
        name = os.path.basename(image_path)
        if os.path.isfile(txt_path) and not overwrite:
            print(f"[{i}/{len(image_files)}] SKIP {name} (已有 txt)")
            stats["skip"] += 1
            continue

        print(f"[{i}/{len(image_files)}] {name} ...", flush=True)
        tag_str = tag_image_quiet(
            image_path,
            model_name=model_name,
            threshold=threshold,
            character_threshold=character_threshold,
        )
        if not tag_str:
            print("  [FAIL]")
            stats["fail"] += 1
            continue

        caption = ensure_caption_trigger(tag_str, trigger)
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(caption + "\n")
        print(f"  [OK] {os.path.basename(txt_path)} ({len(caption.split(','))} tags)")
        stats["ok"] += 1

    print(
        f"\n[OK] 批量打标完成: ok={stats['ok']} skip={stats['skip']} "
        f"fail={stats['fail']} / total={stats['total']}"
    )
    return stats


def batch_tag_folder_main(
    folder: str | None = None,
    *,
    model_name: str | None = None,
    threshold: float | None = None,
    character_threshold: float | None = None,
    trigger: str | None = None,
    overwrite: bool | None = None,
) -> dict | None:
    """批量打标交互/半交互入口。参数齐全时可跳过对应问答。"""
    _print_section(" 批量打标（文件夹 → 同名 .txt）")

    if not check_onnx_runtime():
        return None
    models = get_installed_models()
    if not models:
        print("[ERR] 未找到 WD Tagger 模型")
        return None

    if not folder:
        folder = input("> 请输入图片文件夹路径: ").strip().replace('"', "").replace("'", "")
    folder = (folder or "").strip().strip('"').strip("'")
    if not folder or not os.path.isdir(folder):
        print(f"[ERR] 文件夹不存在: {folder}")
        return None

    if model_name and model_name in models:
        selected = model_name
    else:
        preferred = "wd-v1-4-moat-tagger-v2"
        default_model = preferred if preferred in models else models[0]
        if len(models) > 1 and model_name is None:
            print("\n可用 WD Tagger 模型:")
            for i, m in enumerate(models, 1):
                mark = " (推荐)" if m == preferred else ""
                print(f"  {i}. {m}{mark}")
            default_idx = models.index(default_model) + 1
            mc = input(f"> 选择模型 (1-{len(models)}, 默认{default_idx}): ").strip()
            if mc.isdigit() and 1 <= int(mc) <= len(models):
                selected = models[int(mc) - 1]
            else:
                selected = default_model
        else:
            selected = default_model if not model_name else models[0]
            if model_name and model_name not in models:
                print(f"[WARN] 指定模型不可用 ({model_name})，改用 {selected}")

    tag_thr = 0.35 if threshold is None else float(threshold)
    char_thr = 0.50 if character_threshold is None else float(character_threshold)
    if threshold is None:
        raw = input(f"> 一般标签阈值 (默认 {tag_thr}): ").strip()
        if raw:
            try:
                tag_thr = float(raw)
            except ValueError:
                print("[WARN] 无效阈值，使用默认")
    if character_threshold is None:
        raw = input(f"> 角色标签阈值 (默认 {char_thr}): ").strip()
        if raw:
            try:
                char_thr = float(raw)
            except ValueError:
                print("[WARN] 无效阈值，使用默认")

    if trigger is None:
        trigger = input("> 触发词写入 caption 开头（可空，如 sandrone）: ").strip()
    trigger = (trigger or "").strip()

    if overwrite is None:
        ow = input("> 覆盖已存在的同名 .txt？(y/N): ").strip().lower()
        overwrite = ow in ("y", "yes", "是")
    else:
        overwrite = bool(overwrite)

    n = len(scan_image_files(folder))
    print(f"\n将处理: {folder}")
    print(f"  图片约 {n} 张 | 模型 {selected} | thr={tag_thr}/{char_thr}")
    print(f"  触发词: {trigger or '(无)'} | 覆盖: {overwrite}")
    confirm = input("\n> 确认开始？(Y/n): ").strip().lower()
    if confirm in ("n", "no", "否"):
        print("[OK] 已取消")
        return None

    return batch_tag_folder_to_txt(
        folder,
        model_name=selected,
        threshold=tag_thr,
        character_threshold=char_thr,
        trigger=trigger,
        overwrite=overwrite,
    )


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
    if not confirm_sdxl_usage(model_path):
        return
    sdxl = is_sdxl_model(model_path)
    gen_width, gen_height = (WIDTH_SDXL, HEIGHT_SDXL) if sdxl else (WIDTH, HEIGHT)
    if sdxl:
        print(
            f"[OK] SDXL 模式：分辨率 {gen_width}x{gen_height}；"
            f"将跳过 SD1.5 ControlNet / animevae\n"
        )
    selected_loras = select_lora()
    selected_controlnets = [] if sdxl else select_controlnets()
    # 批量模式下不使用 ControlNet 控制图（每张图标签不同）
    if selected_controlnets:
        print("[WARN] 批量模式下 ControlNet 将使用统一控制图")
        control_image_path = select_control_image()
    else:
        control_image_path = None
    vae_path = None if sdxl else select_vae()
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
    seed_value = prompt_seed()
    strength = 1.0
    upscale_size = prompt_upscale_size(gen_width, gen_height)
    adetailer_mode = prompt_adetailer_config()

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
    print(f"  种子: {seed_value}")
    print(f"  VAE: {os.path.basename(vae_path) if vae_path else '内嵌'}")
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

    pipe, device, vae_path, clip_skip = build_pipeline(
        model_path,
        controlnets=selected_controlnets,
        vae_path=vae_path,
        loras=selected_loras,
        scheduler_type=scheduler_type,
    )

    control_images = None
    controlnet_scales = None
    if selected_controlnets and control_image_path:
        control_images = prepare_control_images(
            control_image_path,
            selected_controlnets,
            gen_width,
            gen_height,
            preview_dir=output_folder,
        )
        controlnet_scales = get_controlnet_scales(selected_controlnets)

    base_seed = resolve_seed(seed_value)
    use_random_seed = seed_value == -1

    # ---- 7. 批量处理（每张原子保存 + manifest 断点续跑）----
    manifest_path = os.path.join(output_folder, "manifest.jsonl")
    completed = successful_batch_keys(read_manifest(manifest_path))
    total_success = 0
    total_fail = 0
    total_skipped = 0
    stem_counts: dict[str, int] = {}
    for candidate in image_files:
        stem = os.path.splitext(os.path.basename(candidate))[0].lower()
        stem_counts[stem] = stem_counts.get(stem, 0) + 1

    _print_section(" 开始批量生成")
    if completed:
        print(f"[OK] 已读取断点记录，将跳过 {len(completed)} 个成功任务")

    for img_idx, src_path in enumerate(image_files):
        source_key = os.path.normcase(os.path.abspath(src_path))
        src_name, src_ext = os.path.splitext(os.path.basename(src_path))
        if stem_counts[src_name.lower()] > 1:
            src_name = f"{src_name}_{src_ext.lstrip('.').lower()}"

        pending: list[tuple[int, str]] = []
        for b_idx in range(batch_per_image):
            out_path = os.path.join(output_folder, f"{src_name}_gen_{b_idx + 1}.png")
            if (source_key, b_idx) in completed or os.path.isfile(out_path):
                print(f"  [SKIP] 已完成或目标已存在: {os.path.basename(out_path)}")
                total_skipped += 1
                continue
            pending.append((b_idx, out_path))
        if not pending:
            continue

        print(f"\n{'─' * 60}")
        print(f" [{img_idx + 1}/{len(image_files)}] {os.path.basename(src_path)}")
        print(f"{'─' * 60}")

        try:
            print("  [INFO] 正在分析标签...")
            tag_string = tag_image_quiet(
                src_path,
                model_name=tagger_model,
                threshold=tag_threshold,
                character_threshold=char_threshold,
            )
            if not tag_string:
                raise RuntimeError("WD Tagger 未返回标签")
            print(f"  [NOTE] 标签: {tag_string[:100]}{'...' if len(tag_string) > 100 else ''}")
        except Exception as e:
            print(f"  [WARN] 标签分析失败，跳过此图: {e}")
            for b_idx, out_path in pending:
                append_manifest(
                    manifest_path,
                    {
                        "timestamp": datetime.now().isoformat(timespec="seconds"),
                        "source_path": os.path.abspath(src_path),
                        "batch_index": b_idx,
                        "status": "failed",
                        "stage": "tagger",
                        "output_path": os.path.abspath(out_path),
                        "error": f"{type(e).__name__}: {e}",
                    },
                )
                total_fail += 1
            continue

        for b_idx, out_path in pending:
            seed = next_batch_seed(base_seed, (img_idx + 1) * 1000 + b_idx, use_random_seed)
            print(f"   生成第 {b_idx + 1}/{batch_per_image} 张 (种子: {seed})...")
            try:
                result_img = generate_image(
                    pipe,
                    device=device,
                    seed=seed,
                    width=gen_width,
                    height=gen_height,
                    upscale_size=upscale_size,
                    control_images=control_images,
                    controlnet_scales=controlnet_scales,
                    strength=strength,
                    prompt=tag_string,
                    clip_skip=clip_skip,
                )
                result_img = apply_adetailer(
                    pipe,
                    result_img,
                    device,
                    seed,
                    adetailer_mode,
                    base_prompt=tag_string,
                    clip_skip=clip_skip,
                )

                atomic_save_image(result_img, out_path)
                file_size_mb = os.path.getsize(out_path) / (1024 * 1024)
                print(f"  [OK] 已保存: {os.path.basename(out_path)} ({file_size_mb:.2f} MB)")
                preview_paths = _save_control_previews_for_output(
                    out_path, control_images, selected_controlnets
                )
                save_generation_info(
                    out_path,
                    prompt=tag_string,
                    negative_prompt=NEGATIVE_PROMPT,
                    model_path=model_path,
                    loras=selected_loras,
                    controlnet_scales=controlnet_scales,
                    seed=seed,
                    scheduler_type=scheduler_type,
                    controlnets=selected_controlnets,
                    control_image_path=control_image_path,
                    control_preview_paths=preview_paths,
                    vae_path=vae_path,
                    clip_skip=clip_skip,
                    width=gen_width,
                    height=gen_height,
                    upscale_size=upscale_size,
                    output_width=result_img.size[0],
                    output_height=result_img.size[1],
                    source_image=src_path,
                )
                append_manifest(
                    manifest_path,
                    {
                        "timestamp": datetime.now().isoformat(timespec="seconds"),
                        "source_path": os.path.abspath(src_path),
                        "batch_index": b_idx,
                        "status": "success",
                        "seed": seed,
                        "output_path": os.path.abspath(out_path),
                    },
                )
                total_success += 1
            except Exception as e:
                print(f"  [ERR] 生成失败: {e}")
                append_manifest(
                    manifest_path,
                    {
                        "timestamp": datetime.now().isoformat(timespec="seconds"),
                        "source_path": os.path.abspath(src_path),
                        "batch_index": b_idx,
                        "status": "failed",
                        "stage": "generate",
                        "seed": seed,
                        "output_path": os.path.abspath(out_path),
                        "error": f"{type(e).__name__}: {e}",
                    },
                )
                total_fail += 1
            finally:
                if device == "cuda":
                    torch.cuda.empty_cache()

    # ---- 8. 汇总 ----
    _print_section(" 批量生成完成")
    print(f"  [OK] 本次成功: {total_success} 张")
    print(f"  [SKIP] 已跳过: {total_skipped} 张")
    print(f"  [ERR] 失败: {total_fail} 张")
    print(f"  断点记录: {manifest_path}")
    print(f"  输出目录: {output_folder}")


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
    print("   Tip: 输入编号后按回车；直接回车 = 默认 [0]")
    while True:
        raw = input(f"> 请选择分辨率 (0-{len(options)-1}, 默认0): ").strip()
        if not raw:
            print(f"[OK] 使用默认分辨率: {options[0][0]}", flush=True)
            return options[0][1]
        try:
            idx = int(raw)
            if 0 <= idx < len(options):
                label, size_str = options[idx]
                print(f"[OK] 已选择分辨率: {label}", flush=True)
                return size_str
        except ValueError:
            pass
        print(f"[ERR] 请输入 0 到 {len(options)-1} 之间的数字")


def cloud_download_image(url: str, output_path: str) -> bool:
    """下载云端返回的图片 URL 并保存到本地。"""
    temp_path = output_path + ".tmp"
    try:
        import urllib.request
        print(f"   ... 正在下载图片...")
        with urllib.request.urlopen(url, timeout=60) as response, open(temp_path, "wb") as fh:
            content_type = response.headers.get_content_type()
            if not content_type.startswith("image/"):
                raise ValueError(f"响应不是图片: {content_type}")
            while chunk := response.read(1024 * 1024):
                fh.write(chunk)
        os.replace(temp_path, output_path)
        file_size_mb = os.path.getsize(output_path) / (1024 * 1024)
        print(f"   [OK] 已保存: {output_path} ({file_size_mb:.2f} MB)")
        return True
    except Exception as e:
        try:
            if os.path.exists(temp_path):
                os.remove(temp_path)
        except OSError:
            pass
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
    prompt_extend: bool = False,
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
    body["parameters"]["prompt_extend"] = bool(prompt_extend)
    return CLOUD_IMG_T2I_URL, body


# 绿网敏感词替换逻辑迁移到 aigc.prompting（顶部已 re-export 兼容旧名字）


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
            CLOUD_IMG_MODEL,
            prompt,
            negative_prompt,
            size,
            n,
            seed,
            sketch_image_url,
            prompt_extend,
        )
    except ValueError as e:
        print(f"   [ERR] {e}")
        return []

    kind_label = "线稿生图" if kind == "sketch2i" else "文生图"
    print(f"    {kind_label} | 模型: {CLOUD_IMG_MODEL} | 尺寸: {size} | 数量: {n}", flush=True)
    print(f"    正在提交任务到百炼（最长约 30 秒）...", flush=True)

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
    print(f"    任务已提交，task_id: {task_id[:16]}...", flush=True)
    print(f"    开始轮询结果（最多 {300}s）...", flush=True)

    # ── 2. 轮询等待结果 ──────────────────────────────────
    poll_url = CLOUD_IMG_TASK_URL.format(task_id=task_id)
    max_wait = 300  # 最多等 5 分钟
    elapsed = 0
    poll_interval = 2  # 每 2 秒轮询一次

    spinner = ['|', '/', '-', '\\']
    spin_i = 0
    last_status = ""
    # 先打一行进度，避免 sleep 期间看起来像卡死
    print(f"   {spinner[0]} 等待中... 0:00", end="\r", flush=True)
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

    # 生成数量 / 种子（分辨率之后还有两步，避免误以为已卡住）
    _print_section(" 生成参数（可直接回车用默认）")
    while True:
        raw_n = input("> 生成数量 (1-4, 默认1): ").strip()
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
    print(f"[OK] 将生成 {n} 张图片", flush=True)

    prompt_extend = False
    seed = -1
    if model_kind == "t2i":
        raw_seed = input("> 随机种子 (整数，-1=随机, 默认-1): ").strip()
        try:
            seed = int(raw_seed) if raw_seed else -1
        except ValueError:
            seed = -1
        print(f"[OK] 种子: {seed}", flush=True)

    # 输出目录（复用 SD 的输出目录）
    output_dir = os.path.dirname(OUTPUT_NAME)
    print(f"   输出目录: {output_dir}", flush=True)
    os.makedirs(output_dir, exist_ok=True)

    print(f"\n[INFO] 正在调用百炼 API，请稍候（提交约数秒，生成通常 10–60 秒）...", flush=True)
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
#                      快捷工具（小事一条龙）
# ============================================================
def tool_resize_image() -> None:
    """独立缩放/放大已有图片，不加载 SD 模型。"""
    _print_section("快捷工具 · 图片缩放")
    print(f"Tip: {_NAV_HINT}")
    try:
        while True:
            path = _read_line("> 图片路径（拖入即可）: ").strip('"').strip("'")
            if not path:
                print("[ERR] 路径不能为空")
                continue
            if not os.path.isfile(path):
                print("[ERR] 文件不存在")
                continue
            break

        with Image.open(path) as opened:
            img = opened.convert("RGB").copy()
        w, h = img.size
        print(f"[OK] 当前尺寸: {w}x{h}")
        print("模式:")
        print("  [1] 指定最长边（保持比例，如 1024）")
        print("  [2] 指定宽高（如 1024x768，可能变形）")
        print("  [3] 按倍数缩放（如 2）")
        mode = _read_line("> 选择模式 (1-3, 默认1): ") or "1"

        if mode == "2":
            raw = _read_line("> 目标宽高 (WIDTHxHEIGHT): ").lower().replace("×", "x")
            if "x" not in raw:
                print("[ERR] 格式应为 1024x768")
                return
            tw_s, th_s = raw.split("x", 1)
            tw, th = int(tw_s.strip()), int(th_s.strip())
            if tw < 16 or th < 16:
                print("[ERR] 尺寸过小")
                return
            out = img.resize((tw, th), Image.Resampling.LANCZOS)
        elif mode == "3":
            scale = float(_read_line("> 倍数 (默认 2): ") or "2")
            if scale <= 0:
                print("[ERR] 倍数须 > 0")
                return
            tw, th = max(1, int(w * scale)), max(1, int(h * scale))
            out = img.resize((tw, th), Image.Resampling.LANCZOS)
        else:
            long_edge = int(_read_line("> 最长边像素 (默认 1024): ") or "1024")
            if long_edge < 16:
                print("[ERR] 尺寸过小")
                return
            scale = long_edge / float(max(w, h))
            tw, th = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
            out = img.resize((tw, th), Image.Resampling.LANCZOS)

        print(f"[OK] 缩放结果: {out.size[0]}x{out.size[1]}")
        overwrite = _read_line("> 是否覆盖原图？(y/N，默认生成新文件): ").lower()
        if overwrite in ("y", "yes", "是"):
            out_path = path
            print(f"[WARN] 将覆盖原图: {out_path}")
            confirm = _read_line("> 确认覆盖？(y/N): ").lower()
            if confirm not in ("y", "yes", "是"):
                print("[OK] 已取消覆盖")
                return
        else:
            base, ext = os.path.splitext(path)
            auto_name = f"{os.path.basename(base)}_resized{ext or '.png'}"
            default_out = os.path.join(os.path.dirname(path) or ".", auto_name)
            print("Tip: 可填完整文件路径，或只填文件夹绝对路径（自动生成 *_resized 文件名）")
            raw = _read_line(f"> 保存路径/文件夹 (默认 {default_out}): ")
            out_path = _resolve_output_path(raw, default_file=default_out, auto_name=auto_name)
            if os.path.abspath(out_path) == os.path.abspath(path):
                confirm = _read_line("> 输出路径与原图相同，确认覆盖？(y/N): ").lower()
                if confirm not in ("y", "yes", "是"):
                    print("[OK] 已取消")
                    return
            elif os.path.isfile(out_path):
                confirm = _read_line(f"> 目标已存在，是否覆盖？(y/N)\n  {out_path}\n> ").lower()
                if confirm not in ("y", "yes", "是"):
                    print("[OK] 已取消")
                    return

        out_dir = os.path.dirname(out_path)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        out.save(out_path)
        print(f"[OK] 已保存 {out.size[0]}x{out.size[1]} -> {out_path}")
    except NavAction as nav:
        if nav.action == "cancel":
            print("[OK] 已取消")
        else:
            print("[OK] 已返回")
    except Exception as e:
        print(f"[ERR] 缩放失败: {e}")


def tool_image_info() -> None:
    """查看图片基本信息。"""
    _print_section("快捷工具 · 图片信息")
    print(f"Tip: {_NAV_HINT}")
    try:
        path = _read_line("> 图片路径: ").strip('"').strip("'")
        if not path or not os.path.isfile(path):
            print("[ERR] 文件不存在")
            return
        with Image.open(path) as img:
            print(f"  路径: {path}")
            print(f"  尺寸: {img.size[0]}x{img.size[1]}")
            print(f"  模式: {img.mode}")
            print(f"  格式: {img.format}")
        print(f"  大小: {os.path.getsize(path) / 1024:.1f} KB")
    except NavAction:
        print("[OK] 已取消")
    except Exception as e:
        print(f"[ERR] {e}")


def quick_tools_menu() -> None:
    """小事入口：不进完整 SD 流程。"""
    while True:
        _print_section("快捷工具")
        print("  [1] 图片缩放 / 放大（LANCZOS，不加载模型）")
        print("  [2] 查看图片信息")
        print("  [3] WD 标签分析（同主菜单 2）")
        print("  [0] 返回主菜单")
        print("=" * 60)
        try:
            choice = _read_line("> 请选择 (0-3): ", allow_nav=False).strip()
        except Exception:
            choice = ""
        if choice == "1":
            tool_resize_image()
        elif choice == "2":
            tool_image_info()
        elif choice == "3":
            tagger_main()
        elif choice == "0":
            return
        else:
            print("[ERR] 请输入 0-3")


# ============================================================
#                      统一主菜单
# ============================================================
def _print_main_menu() -> None:
    print("\n" + "=" * 60)
    print("  AIGC 综合工具")
    print("=" * 60)
    print("  [1] Stable Diffusion 图片生成（本地，步骤可回退）")
    print("  [2] WD 1.4 Tagger 图片标签分析")
    print("  [3] 先分析标签，再用标签生成图片（本地）")
    print("  [4] 批量生成（文件夹 → 分析标签 → 生成新图）")
    print(f"  [5] 百炼云端生图（免费额度 · {CLOUD_IMG_MODEL}）")
    print("  [6] 快捷工具（缩放图片 / 看信息 / 打标）")
    print("  [7] 批量打标（文件夹 → 同名 .txt，Kohya）")
    print("  [0] 退出")
    print("=" * 60)
    print(f"  导航: 多步流程中  {_NAV_HINT}")


def main(argv: list[str] | None = None) -> None:
    """统一入口：无参数进入菜单；子命令走非交互/半交互流程。"""
    from aigc.cli_args import build_arg_parser
    from aigc.local_runner import apply_cli_overrides, run_local_from_config

    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if not args.command or args.menu:
        _interactive_main_menu()
        return

    if args.command == "local-generate":
        cfg = GenerationConfig.from_json(args.config)
        cfg = apply_cli_overrides(cfg, args)
        run_local_from_config(cfg, runner=aigc_generate_from_config)
        return
    if args.command == "batch-folder":
        batch_generate_from_folder()
        return
    if args.command == "tag":
        if args.image:
            if not check_onnx_runtime():
                return
            models = get_installed_models()
            if not models:
                print("[ERR] 未找到 WD Tagger 模型")
                return
            result = tag_image(args.image, model_name=models[0])
            if result:
                print(result.get("tag_string", ""))
            return
        tagger_main()
        return
    if args.command == "batch-tag":
        models = get_installed_models() if check_onnx_runtime() else []
        if not models:
            print("[ERR] 未找到 WD Tagger 模型或 ONNX Runtime 不可用")
            return
        preferred = "wd-v1-4-moat-tagger-v2"
        model = args.model or (preferred if preferred in models else models[0])
        if args.model and args.model not in models:
            print(f"[ERR] 模型不存在: {args.model}")
            print(f"     可用: {', '.join(models)}")
            return
        batch_tag_folder_to_txt(
            args.folder,
            model_name=model,
            threshold=args.threshold,
            character_threshold=args.character_threshold,
            trigger=args.trigger or "",
            overwrite=bool(args.overwrite),
        )
        return
    if args.command == "cloud-generate":
        cloud_aigc_generate(prompt=args.prompt)
        return
    parser.error(f"未知命令: {args.command}")


def _interactive_main_menu() -> None:
    """交互主菜单循环。"""
    _print_main_menu()

    while True:
        choice = input("\n> 请选择功能 (0-7): ").strip()
        if choice == "1":
            aigc_generate()
        elif choice == "2":
            tagger_main()
        elif choice == "3":
            print("\n===== 第一步：分析图片标签 =====")
            tag_string = tagger_main()
            if tag_string:
                print("\n===== 第二步：使用标签生成图片 =====")
                use_tags = input("\n是否使用分析的标签作为提示词？(y/n, 默认y): ").strip().lower()
                if use_tags != "n":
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
        elif choice == "6":
            quick_tools_menu()
        elif choice == "7":
            batch_tag_folder_main()
        elif choice == "0":
            print("\n 再见！")
            break
        else:
            print("[ERR] 错误: 请输入 0-7 之间的数字")
            continue

        _print_main_menu()


if __name__ == "__main__":
    main()
