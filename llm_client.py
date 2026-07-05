# ==========================================
# llm_client.py - 统一 LLM 客户端
# 支持 Ollama 本地 / OpenAI 兼容 API（如百炼 DashScope）
#
# 用法（bt.py / generate_script.py / chunk_data.py 等）：
#   import llm_client
#   response = llm_client.chat(model="qwen2.5:3b", messages=[...], stream=False)
#
# 环境变量：
#   LLM_BACKEND      auto | local | api（默认 auto：Ollama 优先，不可用则 API）
#   LLM_API_KEY      API Key（如 DASHSCOPE_API_KEY）
#   LLM_API_BASE_URL OpenAI 兼容端点（默认百炼 compatible-mode）
#   LLM_API_MODEL    API 模式默认模型（默认 qwen-max）
# ==========================================
import os
import time
from typing import Any, Iterator

try:
    import config  # noqa: F401 — 加载项目 .env
except ImportError:
    pass

LLM_BACKEND = os.environ.get("LLM_BACKEND", "auto")

API_KEY = os.environ.get("LLM_API_KEY", os.environ.get("DASHSCOPE_API_KEY", ""))
API_BASE_URL = os.environ.get(
    "LLM_API_BASE_URL",
    "https://dashscope.aliyuncs.com/compatible-mode/v1",
)
API_DEFAULT_MODEL = os.environ.get("LLM_API_MODEL", "qwen-max")

OLLAMA_PROBE_TIMEOUT = float(os.environ.get("OLLAMA_PROBE_TIMEOUT", "3"))
_ollama_available: bool | None = None
_ollama_last_probe: float = 0.0
_OLLAMA_PROBE_INTERVAL = 60.0


def _probe_ollama() -> bool:
    """探测 Ollama 是否可用（结果缓存 60 秒）"""
    global _ollama_available, _ollama_last_probe
    now = time.time()
    if _ollama_available is not None and (now - _ollama_last_probe) < _OLLAMA_PROBE_INTERVAL:
        return _ollama_available
    try:
        from ollama_client import ollama
        ollama.list()
        _ollama_available = True
    except Exception:
        _ollama_available = False
    _ollama_last_probe = now
    return _ollama_available


def _get_backend() -> str:
    """解析实际使用的后端（local 或 api）"""
    if LLM_BACKEND == "local":
        return "local"
    if LLM_BACKEND == "api":
        return "api"
    return "local" if _probe_ollama() else "api"


def get_current_backend() -> str:
    """返回当前实际后端"""
    return _get_backend()


def reset_ollama_probe() -> None:
    """清除 Ollama 探测缓存（连接恢复后调用）"""
    global _ollama_available, _ollama_last_probe
    _ollama_available = None
    _ollama_last_probe = 0.0


def chat(
    messages: list[dict],
    model: str | None = None,
    stream: bool = False,
    options: dict | None = None,
    **kwargs: Any,
):
    """统一 chat 接口，返回含 message 字段的 dict（或流式迭代器）"""
    backend = _get_backend()
    if backend == "local":
        return _chat_ollama(messages, model=model, stream=stream, options=options, **kwargs)
    return _chat_api(messages, model=model, stream=stream, options=options, **kwargs)


def list_models(filter_embedding: bool = True) -> list[str]:
    """列出当前后端可用模型"""
    backend = _get_backend()
    if backend == "local":
        return _list_ollama(filter_embedding)
    return _list_api()


def _chat_ollama(messages, model=None, stream=False, options=None, **kwargs):
    from ollama_client import ollama as _ollama

    call_kwargs = {"messages": messages, "stream": stream}
    if model:
        call_kwargs["model"] = model
    else:
        available = _list_ollama(filter_embedding=True)
        call_kwargs["model"] = available[0] if available else "qwen2.5:3b"
    if options:
        call_kwargs["options"] = options

    if stream:
        def _gen() -> Iterator[dict]:
            for chunk in _ollama.chat(**call_kwargs):
                msg = chunk.get("message") if isinstance(chunk, dict) else getattr(chunk, "message", None)
                content = ""
                if msg:
                    content = msg.get("content", "") if isinstance(msg, dict) else getattr(msg, "content", "")
                done = chunk.get("done", False) if isinstance(chunk, dict) else getattr(chunk, "done", False)
                yield {"message": {"role": "assistant", "content": content}, "done": done, "backend": "local"}
        return _gen()

    resp = _ollama.chat(**call_kwargs)
    msg = resp.get("message") if isinstance(resp, dict) else getattr(resp, "message", None)
    content = ""
    if msg:
        content = msg.get("content", "") if isinstance(msg, dict) else getattr(msg, "content", "")
    return {"message": {"role": "assistant", "content": content}, "backend": "local"}


def _list_ollama(filter_embedding: bool = True) -> list[str]:
    try:
        from ollama_client import ollama as _ollama
        models = _ollama.list()
        names = [m.model for m in models.models]
        if filter_embedding:
            embed_kw = {"nomic-embed", "mxbai-embed", "all-minilm", "embed"}
            names = [n for n in names if not any(e in n for e in embed_kw)]
        return names if names else ["qwen2.5:3b"]
    except Exception:
        return ["qwen2.5:3b"]


API_MODEL_LIST = [
    "qwen-plus",
    "qwen-turbo",
    "qwen3.7-plus",
    "qwen-max",
    "gpt-4o",
    "gpt-4o-mini",
    "gpt-3.5-turbo",
]

_API_PARAM_WHITELIST = {"temperature", "top_p", "max_tokens", "presence_penalty", "frequency_penalty", "stop"}


def _chat_api(messages, model=None, stream=False, options=None, **kwargs):
    from openai import OpenAI

    client = OpenAI(api_key=API_KEY, base_url=API_BASE_URL)
    api_kwargs = {k: v for k, v in (options or {}).items() if k in _API_PARAM_WHITELIST}
    selected_model = model or API_DEFAULT_MODEL

    if stream:
        def _gen() -> Iterator[dict]:
            resp = client.chat.completions.create(
                model=selected_model,
                messages=messages,
                stream=True,
                **api_kwargs,
            )
            for chunk in resp:
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                content = getattr(delta, "content", "") or ""
                done = chunk.choices[0].finish_reason is not None
                yield {"message": {"role": "assistant", "content": content}, "done": done, "backend": "api"}
        return _gen()

    resp = client.chat.completions.create(
        model=selected_model,
        messages=messages,
        stream=False,
        **api_kwargs,
    )
    content = resp.choices[0].message.content or ""
    return {"message": {"role": "assistant", "content": content}, "backend": "api"}


def _list_api() -> list[str]:
    return list(API_MODEL_LIST)


def set_api_model(model_name: str) -> None:
    """切换 API 模式默认模型"""
    global API_DEFAULT_MODEL
    API_DEFAULT_MODEL = model_name


def set_backend(backend: str) -> None:
    """切换后端（auto / local / api）"""
    global LLM_BACKEND
    if backend not in ("auto", "local", "api"):
        raise ValueError(f"backend 必须是 auto/local/api，收到 {backend}")
    LLM_BACKEND = backend
    reset_ollama_probe()


def select_model_interactive() -> str:
    """交互式选择后端与模型"""
    print("\n" + "=" * 50)
    print("  LLM 后端 & 模型选择")
    print("=" * 50)
    print(f"  当前配置: {LLM_BACKEND}  (实际: {get_current_backend()})")
    print("  [1] auto  - 优先 Ollama，不可用时降级 API")
    print("  [2] local - 强制本地 Ollama")
    print("  [3] api   - 强制云端 API")
    print("  直接回车保持当前后端")
    print("=" * 50)

    backend_map = {"1": "auto", "2": "local", "3": "api"}
    choice = input("请选择 (1-3): ").strip()
    if choice in backend_map:
        set_backend(backend_map[choice])
        print(f"已切换后端: {LLM_BACKEND}")

    backend = get_current_backend()
    models = list_models(filter_embedding=True)
    if not models:
        print("无可用模型，使用 API 默认")
        return API_DEFAULT_MODEL

    print(f"\n  当前后端: {'本地 Ollama' if backend == 'local' else 'API'}")
    print("  可用模型:")
    current = API_DEFAULT_MODEL if backend == "api" else models[0]
    for i, name in enumerate(models):
        mark = " ← 当前" if name == current else ""
        print(f"  [{i}] {name}{mark}")
    print("  直接回车使用当前模型")
    print("=" * 50)

    while True:
        raw = input(f"请选择模型 (0-{len(models) - 1}): ").strip()
        if not raw:
            print(f"使用模型: {current}")
            return current
        try:
            idx = int(raw)
        except ValueError:
            print("请输入数字")
            continue
        if 0 <= idx < len(models):
            selected = models[idx]
            if backend == "api":
                set_api_model(selected)
            print(f"已选择: {selected}")
            return selected
        print(f"请输入 0 到 {len(models) - 1} 之间的数字")
