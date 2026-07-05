"""
崩铁AI - 共享运行时工具
供 bt.py / generate_script.py 等脚本复用。
"""
from __future__ import annotations

import os
from typing import Any, Callable, Iterator

from config import MAX_PROMPT_CHARS, OLLAMA_NUM_GPU

_CUDA_OOM_KEYWORDS = (
    "cuda",
    "out of memory",
    "oom",
    "unable to allocate",
    "cuda_malloc",
    "cuda_host",
    "gpu",
    "vram",
    "memory allocation",
)


def configure_compute_env() -> None:
    """在 numpy/chromadb 导入前限制 BLAS 线程，降低内存峰值。"""
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ.setdefault(key, "1")


def configure_chroma_telemetry() -> None:
    """关闭 ChromaDB 遥测，避免 1.5.x capture() 参数 bug 刷屏。"""
    os.environ["ANONYMIZED_TELEMETRY"] = "False"
    os.environ["CHROMA_TELEMETRY"] = "False"


def is_cuda_oom(error: Exception | str) -> bool:
    err = str(getattr(error, "error", error)).lower()
    return any(kw in err for kw in _CUDA_OOM_KEYWORDS)


def is_connect_error(error: Exception | str) -> bool:
    err = str(getattr(error, "error", error)).lower()
    return any(kw in err for kw in ("connect", "10061", "refused", "unreachable"))


def extract_assistant_content(response: dict | None) -> str:
    if not isinstance(response, dict):
        return ""
    message = response.get("message")
    if isinstance(message, dict):
        return message.get("content", "") or ""
    if message is not None:
        return getattr(message, "content", "") or ""
    return ""


def truncate_text(text: str, max_chars: int, label: str = "内容") -> str:
    if len(text) <= max_chars:
        return text
    print(f"  ⚠️ {label}过长 ({len(text)}字)，截断至 {max_chars} 字")
    return text[:max_chars] + f"\n\n⚠️ [{label}已截断]"


def build_llm_options(
    *,
    temperature: float | None = None,
    top_p: float | None = None,
    num_gpu: int | None = None,
) -> dict[str, Any]:
    opts: dict[str, Any] = {}
    if temperature is not None:
        opts["temperature"] = temperature
    if top_p is not None:
        opts["top_p"] = top_p
    gpu_layers = OLLAMA_NUM_GPU if num_gpu is None else num_gpu
    if gpu_layers >= 0:
        opts["num_gpu"] = gpu_layers
    return opts


def chat_once(
    llm_client,
    *,
    model: str,
    messages: list[dict],
    temperature: float = 0.7,
    allow_cpu_fallback: bool = True,
) -> str:
    """非流式调用；本地 GPU OOM 时可选降级 CPU 重试。"""
    options = build_llm_options(temperature=temperature)
    try:
        response = llm_client.chat(
            model=model,
            messages=messages,
            stream=False,
            options=options,
        )
        return extract_assistant_content(response)
    except Exception as exc:
        if (
            allow_cpu_fallback
            and llm_client.get_current_backend() == "local"
            and is_cuda_oom(exc)
        ):
            print("  ⚠️ GPU OOM，切换 CPU 重试...")
            response = llm_client.chat(
                model=model,
                messages=messages,
                stream=False,
                options=build_llm_options(temperature=temperature, num_gpu=0),
            )
            return extract_assistant_content(response)
        raise


def stream_chat(
    llm_client,
    *,
    model: str,
    messages: list[dict],
    options: dict[str, Any],
    on_chunk: Callable[[str, str], None],
) -> tuple[str, bool]:
    """
    流式聊天，GPU OOM 时自动 CPU 重试一次。
    on_chunk(partial_text, chunk_text) 用于 UI 更新。
    返回 (完整回复, 是否中断)。
    """
    for attempt in range(2):
        full_response = ""
        chat_opts = dict(options)
        if attempt == 1:
            chat_opts["num_gpu"] = 0
        try:
            for chunk in llm_client.chat(
                model=model,
                messages=messages,
                stream=True,
                options=chat_opts,
            ):
                content = ""
                if isinstance(chunk, dict):
                    content = chunk.get("message", {}).get("content", "")
                if not content:
                    continue
                full_response += content
                on_chunk(full_response, content)
            return full_response, False
        except Exception as exc:
            if attempt == 0 and llm_client.get_current_backend() == "local" and is_cuda_oom(exc):
                print(f"  ⚠️ GPU 聊天 OOM，自动切换 CPU 模式重试...")
                continue
            if full_response:
                return full_response, True
            raise
    return "", True


def load_text_dir(world_dir: str, suffix: str = ".txt") -> tuple[str | None, str]:
    """加载目录下所有文本文件，合并为带标题的字符串。"""
    if not os.path.isdir(world_dir):
        return None, f"目录不存在：{world_dir}"

    try:
        files = sorted(f for f in os.listdir(world_dir) if f.endswith(suffix))
    except OSError as exc:
        return None, f"读取目录失败：{exc}"

    if not files:
        return None, "目录为空"

    parts: list[str] = []
    for filename in files:
        path = os.path.join(world_dir, filename)
        try:
            with open(path, "r", encoding="utf-8") as fh:
                content = fh.read().strip()
            if content:
                title = os.path.splitext(filename)[0]
                parts.append(f"【{title}】\n{content}")
        except OSError:
            continue

    if not parts:
        return None, "文件全部为空或无法读取"
    return "\n\n".join(parts), ""


def load_persona_file(persona_dir: str, char_name: str) -> tuple[str | None, str]:
    """按多种命名规则加载角色人设。"""
    candidates = [
        os.path.join(persona_dir, f"{char_name}_人设.txt"),
        os.path.join(persona_dir, f"{char_name}.txt"),
    ]
    for path in candidates:
        if not os.path.isfile(path):
            continue
        try:
            with open(path, "r", encoding="utf-8") as fh:
                content = fh.read().strip()
            if content:
                return content, path
        except UnicodeDecodeError:
            return None, f"编码错误（需 UTF-8）：{path}"
        except OSError as exc:
            return None, str(exc)
    return None, ""


def list_persona_characters(persona_dir: str) -> list[str]:
    if not os.path.isdir(persona_dir):
        return []
    chars: list[str] = []
    for filename in os.listdir(persona_dir):
        if filename.endswith("_人设.txt"):
            chars.append(filename.replace("_人设.txt", ""))
        elif filename.endswith(".txt") and not filename.startswith("#"):
            name = filename[:-4]
            if name != "模板" and name not in chars:
                chars.append(name)
    return sorted(chars)


def clamp_prompt(prompt: str, max_chars: int | None = None) -> str:
    limit = max_chars if max_chars is not None else MAX_PROMPT_CHARS
    return truncate_text(prompt, limit, "Prompt")
