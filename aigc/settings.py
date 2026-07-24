"""本机路径与生成参数配置。

改这里常见用途：
  - LocalPaths 默认字段 / checkpoints / loras
      → 换电脑或换 ComfyUI 目录时的「默认列表」
  - load_local_paths() 的优先级逻辑
      → 调整「默认值 vs aigc.local.json vs 环境变量」谁说了算
  - GenerationConfig 字段
      → 非交互 JSON 预设能带哪些参数（prompt/seed/lora 等）

不改这里也能用：在项目根建 aigc.local.json，或设 AIGC_OUTPUT_DIR 等环境变量。
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


_PROJECT_DIR = Path(__file__).resolve().parent.parent
# 仅作「未配置时」的默认值；正式环境请用 aigc.local.json 覆盖
_DEFAULT_COMFY_ROOT = Path(r"F:\software\ComfyUI-aki\ComfyUI-aki-v3\ComfyUI")


@dataclass(slots=True)
class LocalPaths:
    """机器相关路径；可由环境变量或本地 JSON 覆盖。"""

    comfyui_root: str = str(_DEFAULT_COMFY_ROOT)
    output_dir: str = str(_DEFAULT_COMFY_ROOT / "output")
    embeddings_dir: str = str(_DEFAULT_COMFY_ROOT / "models" / "embeddings")
    vae_dir: str = str(_DEFAULT_COMFY_ROOT / "models" / "vae")
    controlnet_dir: str = str(_DEFAULT_COMFY_ROOT / "models" / "controlnet")
    wd_tagger_dir: str = str(
        _DEFAULT_COMFY_ROOT / "custom_nodes" / "ComfyUI-WD14-Tagger" / "models"
    )
    # 交互菜单里「选底模 / 选 LoRA」的候选列表
    checkpoints: list[str] = field(default_factory=lambda: [
        str(_DEFAULT_COMFY_ROOT / "models" / "checkpoints" / "anything-v5.safetensors"),
        str(_DEFAULT_COMFY_ROOT / "models" / "checkpoints" / "flat2DAnimerge_v3.0.safetensors"),
        str(_DEFAULT_COMFY_ROOT / "models" / "checkpoints" / "oukaStar_v1.0.safetensors"),
        str(
            _DEFAULT_COMFY_ROOT
            / "models"
            / "checkpoints"
            / "animefull-latest.diffusers.safetensors"
        ),
        str(_DEFAULT_COMFY_ROOT / "models" / "checkpoints" / "counterfeitV30_v30.safetensors"),
        str(_DEFAULT_COMFY_ROOT / "models" / "checkpoints" / "kohakuXL_alpha7.safetensors"),
        str(_DEFAULT_COMFY_ROOT / "models" / "checkpoints" / "sd_xl_base_1.0.safetensors"),
    ])
    loras: list[str] = field(default_factory=lambda: [
        # 桑多涅：总 24 epoch，优先 epoch16（000016），比最终档更不易过拟合
        str(_DEFAULT_COMFY_ROOT / "models" / "loras" / "sandrone_v1-000016.safetensors"),
        str(_DEFAULT_COMFY_ROOT / "models" / "loras" / "kamisato ayaka.safetensors"),
        str(_DEFAULT_COMFY_ROOT / "models" / "loras" / "(v2)nilou-000004.safetensors"),
        str(_DEFAULT_COMFY_ROOT / "models" / "loras" / "hutaonew-v3-v100-000026.safetensors"),
        str(_DEFAULT_COMFY_ROOT / "models" / "loras" / "ganyu-v100.safetensors"),
    ])


@dataclass(slots=True)
class GenerationConfig:
    """一次本地生图的全部参数；可写成 JSON 给 CLI local-generate 用。"""

    prompt: str = ""
    negative_prompt: str = ""
    model_path: str = ""
    loras: list[dict[str, Any]] = field(default_factory=list)
    controlnets: list[dict[str, Any]] = field(default_factory=list)
    control_image_path: str | None = None
    vae_path: str | None = None
    batch_count: int = 1
    seed: int = -1  # -1 = 随机
    scheduler: str = "DPMSolverMultistep"
    width: int = 768
    height: int = 768
    upscale_size: int = 0  # 0 = 不放大；>0 = 按最长边等比放大
    adetailer_mode: str = "off"  # off | face | hand | both
    clip_skip: int = 1

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "GenerationConfig":
        # 忽略未知字段，方便以后 JSON 加键而不炸旧代码
        known = cls.__dataclass_fields__
        return cls(**{key: value for key, value in data.items() if key in known})

    @classmethod
    def from_json(cls, path: str | os.PathLike[str]) -> "GenerationConfig":
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        if not isinstance(data, dict):
            raise ValueError("生成预设必须是 JSON 对象")
        return cls.from_dict(data)


def _read_json_object(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8") as fh:
        value = json.load(fh)
    if not isinstance(value, dict):
        raise ValueError(f"AIGC 本地配置必须是 JSON 对象: {path}")
    return value


def load_local_paths(config_path: str | os.PathLike[str] | None = None) -> LocalPaths:
    """加载机器路径。优先级：函数参数 > 环境变量 > aigc.local.json > 代码默认值。

    改 env_map：给新目录增加「环境变量覆盖」能力。
    """

    selected = Path(
        config_path
        or os.environ.get("AIGC_CONFIG", "")
        or (_PROJECT_DIR / "aigc.local.json")
    )
    values = asdict(LocalPaths())
    values.update({
        key: value
        for key, value in _read_json_object(selected).get("paths", {}).items()
        if key in values
    })

    env_map = {
        "AIGC_COMFYUI_ROOT": "comfyui_root",
        "AIGC_OUTPUT_DIR": "output_dir",
        "AIGC_EMBEDDINGS_DIR": "embeddings_dir",
        "AIGC_VAE_DIR": "vae_dir",
        "AIGC_CONTROLNET_DIR": "controlnet_dir",
        "AIGC_WD_TAGGER_DIR": "wd_tagger_dir",
    }
    for env_name, field_name in env_map.items():
        if os.environ.get(env_name):
            values[field_name] = os.environ[env_name]
    return LocalPaths(**values)
