"""
AIGC 配置
==========
仅加载 .env 并提供云端文生图所需的环境变量。
支持的环境变量：
  DASHSCOPE_API_KEY / LLM_API_KEY  百炼 DashScope 密钥（云端文生图）
  CLOUD_IMG_MODEL                  云端生图模型（默认 wanx-v1）
"""
import os

_CONFIG_DIR = os.path.dirname(os.path.abspath(__file__))


def _load_local_env() -> None:
    """加载项目根目录 .env（不覆盖已存在的环境变量）。"""
    for path in (os.path.join(_CONFIG_DIR, ".env"), os.path.join(os.getcwd(), ".env")):
        if not os.path.isfile(path):
            continue
        try:
            with open(path, encoding="utf-8") as fh:
                for raw in fh:
                    line = raw.strip()
                    if not line or line.startswith("#") or "=" not in line:
                        continue
                    key, _, val = line.partition("=")
                    key = key.strip()
                    val = val.strip().strip('"').strip("'")
                    if key and key not in os.environ:
                        os.environ[key] = val
        except OSError:
            pass
        break


_load_local_env()

# AIGC 云端文生图（百炼 DashScope）
CLOUD_IMG_API_KEY = os.environ.get("DASHSCOPE_API_KEY", os.environ.get("LLM_API_KEY", ""))
CLOUD_IMG_MODEL = os.environ.get("CLOUD_IMG_MODEL", "wanx-v1")
