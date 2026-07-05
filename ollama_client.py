"""
崩铁AI - Ollama 本地客户端

ollama-python 默认会信任系统代理/环境变量；在部分 Windows 环境中，
本地 127.0.0.1 请求也可能被代理拦截并返回 502。这里统一创建
trust_env=False 的客户端，确保所有本地 Ollama 调用直连 11434。
"""
import os

import ollama as _ollama


OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")

# 暴露一个兼容 ollama 模块常用方法的客户端对象：
# ollama.list() / ollama.embed() / ollama.chat()
ollama = _ollama.Client(host=OLLAMA_HOST, trust_env=False)
