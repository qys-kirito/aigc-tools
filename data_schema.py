"""
崩铁AI - 爬虫输出 ↔ RAG 切片 数据契约
定义文本格式常量与入库前质量校验。
"""
from typing import Dict, List, Tuple

# 人设文件必备区块（知识库 Markdown 用 ## 基础信息）
PERSONA_REQUIRED_SECTIONS = ("基础信息",)
# 兼容旧 txt 格式
PERSONA_REQUIRED_SECTIONS_TXT = ("【基本信息】",)

# 切片质量阈值
CHUNK_TEXT_MIN_LEN = 20
CHUNK_TEXT_MAX_LEN = 2000
REQUIRED_METADATA_KEYS = ("chunk_type",)


def validate_persona_file(text: str) -> Tuple[bool, List[str]]:
    """校验人设文件是否包含必要结构（支持 Markdown 与旧 txt）"""
    issues = []
    if not text or len(text.strip()) < 50:
        issues.append("文件过短或为空")
    found = False
    for sec in PERSONA_REQUIRED_SECTIONS:
        if sec in text or f"## {sec}" in text:
            found = True
            break
    if not found:
        for sec in PERSONA_REQUIRED_SECTIONS_TXT:
            if sec in text:
                found = True
                break
    if not found:
        issues.append("缺少基础信息区块")
    return len(issues) == 0, issues


def validate_chunk(chunk: Dict, min_len: int = CHUNK_TEXT_MIN_LEN,
                   max_len: int = CHUNK_TEXT_MAX_LEN) -> Tuple[bool, str]:
    """入库前切片质量检查"""
    text = chunk.get("text", "")
    meta = chunk.get("metadata", {})

    if not text or not text.strip():
        return False, "文本为空"
    if len(text) < min_len:
        return False, f"文本过短({len(text)}<{min_len})"
    if len(text) > max_len:
        return False, f"文本过长({len(text)}>{max_len})"
    for key in REQUIRED_METADATA_KEYS:
        if key not in meta:
            return False, f"缺少 metadata.{key}"
    return True, ""


def filter_valid_chunks(chunks: List[Dict]) -> Tuple[List[Dict], List[Dict]]:
    """分离通过/未通过校验的切片"""
    valid, invalid = [], []
    for c in chunks:
        ok, reason = validate_chunk(c)
        if ok:
            valid.append(c)
        else:
            invalid.append({**c, "_reject_reason": reason})
    return valid, invalid
