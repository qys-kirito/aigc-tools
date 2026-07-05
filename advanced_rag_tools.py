"""
崩铁AI - 高级 RAG 工具集
=========================
功能模块：
  1. 基于 Embedding 的语义切片（智能判断语义边界）
  2. LLM 驱动的业务规则分块（自定义 Prompt）
  3. 分块后校验与完整性检查
  4. 相邻块重叠增强召回
  5. 通用搜索工具（SerpAPI / 自定义搜索接口）
  6. 网页文本清洗与广告过滤
  7. 多网页内容合并摘要 + LLM 过滤
  8. 搜索结果权威性评分与排序

数据源：崩铁知识库（F:/崩铁知识库），由 chunk_data.py 切片入库。

使用方式：
  from advanced_rag_tools import SemanticChunker, WebSearchEngine, TextCleaner

依赖：
  pip install serpapi beautifulsoup4 lxml
"""

import os
import re
import json
import time
import hashlib
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field

# 可选依赖
try:
    from serpapi import GoogleSearch
    HAS_SERPAPI = True
except ImportError:
    HAS_SERPAPI = False

try:
    from llm_client import chat as llm_chat, get_current_backend
    HAS_LLM_CLIENT = True
except ImportError:
    HAS_LLM_CLIENT = False

try:
    from ollama_client import ollama
    HAS_OLLAMA = True
except ImportError:
    HAS_OLLAMA = False

try:
    from bs4 import BeautifulSoup
    HAS_BS4 = True
except ImportError:
    HAS_BS4 = False


# ==========================
# 配置（见 config.py）
# ==========================
from config import (
    SERPAPI_KEY, SEARCH_ENGINE_URL, ADVANCED_RAG_LLM_MODEL,
    EMBEDDING_MODEL, SEMANTIC_SIMILARITY_THRESHOLD, SEMANTIC_OVERLAP_SIZE,
)

SERPAPI_KEY = SERPAPI_KEY
SEARCH_ENGINE_URL = SEARCH_ENGINE_URL
LLM_MODEL = ADVANCED_RAG_LLM_MODEL


# ==========================
# 数据结构
# ==========================
@dataclass
class Chunk:
    """切片数据类"""
    text: str
    metadata: Dict = field(default_factory=dict)
    chunk_id: str = ""
    embedding: Optional[List[float]] = None
    
    def __post_init__(self):
        if not self.chunk_id:
            self.chunk_id = hashlib.md5(self.text[:100].encode()).hexdigest()[:12]


@dataclass
class SearchResult:
    """搜索结果数据类"""
    title: str
    url: str
    snippet: str
    source: str  # 来源域名
    content: str = ""  # 完整内容（爬取后填充）
    score: float = 0.0  # 权威性评分
    metadata: Dict = field(default_factory=dict)


# ==========================
# 1. 基于 Embedding 的语义切片器
# ==========================
class SemanticChunker:
    """
    基于 Embedding 相似度 + 语义边界检测的智能切片器。

    核心策略：
      1. 先用正则/标点找出候选分割点（句号、换行、段落）
      2. 计算相邻句子的 Embedding 相似度
      3. 相似度突降处 = 语义边界 = 优先分割点
      4. 相邻块重叠（默认 50 字）增强召回
    """
    
    def __init__(self, 
                 model: str = None,
                 overlap_size: int = None,
                 similarity_threshold: float = None):
        """
        Args:
            model: Embedding 模型名（默认见 config.EMBEDDING_MODEL）
            overlap_size: 相邻块重叠字数
            similarity_threshold: 相似度阈值（低于此值视为语义边界）
        """
        self.model = model or EMBEDDING_MODEL
        self.overlap_size = overlap_size if overlap_size is not None else SEMANTIC_OVERLAP_SIZE
        self.similarity_threshold = (
            similarity_threshold if similarity_threshold is not None
            else SEMANTIC_SIMILARITY_THRESHOLD
        )
    
    def chunk_by_semantic(self, 
                          text: str,
                          min_chars: int = 200,
                          max_chars: int = 800) -> List[Dict]:
        """
        执行语义切片�?        
        Returns:
            [{"text": str, "metadata": dict}, ...]
        """
        if not text or len(text.strip()) < min_chars:
            return []
        
        # 1. 按自然段�?句子分割
        sentences = self._split_into_sentences(text)
        if len(sentences) <= 1:
            return [{"text": text[:max_chars], "metadata": {}}]
        
        # 2. 计算句子间的 Embedding 相似�?        similarities = self._compute_sentence_similarities(sentences)
        
        # 3. 找出语义边界（相似度突降处）
        boundaries = self._find_semantic_boundaries(similarities, sentences)
        
        # 4. 按边界组装切片（遵守字数约束 + 重叠�?
        chunks = self._assemble_chunks(sentences, boundaries, min_chars, max_chars)
        
        # 5. 后处理：校验长度、去除重复��添�?metadata
        chunks = self._postprocess_chunks(chunks)
        
        return chunks
    
    def _split_into_sentences(self, text: str) -> List[str]:
        """按句子/换行/段落分割文本，保留完整语义节点"""
        # 优先按双换行（段落）分割
        paragraphs = re.split(r'\n\s*\n', text)
        
        sentences = []
        for para in paragraphs:
            para = para.strip()
            if not para:
                continue
            # 段落内按句号分割
            sents = re.split(r'(?<=[。！？])\s*', para)
            sents = [s.strip() for s in sents if s.strip()]
            sentences.extend(sents)
        
        return sentences
    
    def _compute_sentence_similarities(self, sentences: List[str]) -> List[float]:
        """Compute embedding similarity between adjacent sentences."""
        if not HAS_OLLAMA:
            # 降级：无 Ollama 时用箢�单启发式
            return self._heuristic_similarity(sentences)
        
        try:
            # 批量生成 Embedding
            embeddings = ollama.embed(
                model=self.model,
                input=sentences,
                options={"num_gpu": 99}
            )["embeddings"]
            
            # 计算余弦相似度
            similarities = []
            for i in range(len(embeddings) - 1):
                sim = self._cosine_similarity(embeddings[i], embeddings[i+1])
                similarities.append(sim)
            
            return similarities
        except Exception as e:
            print(f"  ⚠️ Embedding 相似度计算失败，降级为启发式: {e}")
            return self._heuristic_similarity(sentences)
    
    def _heuristic_similarity(self, sentences: List[str]) -> List[float]:
        """
        启发式相似度估算（无 Embedding 时的降级方案）��?        基于：关键词重叠�?+ 句子长度差异
        """
        similarities = []
        for i in range(len(sentences) - 1):
            s1_words = set(sentences[i])
            s2_words = set(sentences[i+1])
            
            if not s1_words or not s2_words:
                similarities.append(0.5)
                continue
            
            # Jaccard 相似�?            intersection = s1_words & s2_words
            union = s1_words | s2_words
            jaccard = len(intersection) / len(union) if union else 0
            
            # 长度惩罚
            len_ratio = min(len(sentences[i]), len(sentences[i+1])) / \
                        max(len(sentences[i]), len(sentences[i+1]))
            
            sim = 0.7 * jaccard + 0.3 * len_ratio
            similarities.append(sim)
        
        return similarities
    
    @staticmethod
    def _cosine_similarity(vec1: List[float], vec2: List[float]) -> float:
        """placeholder"""
        import math
        dot = sum(a * b for a, b in zip(vec1, vec2))
        norm1 = math.sqrt(sum(a * a for a in vec1))
        norm2 = math.sqrt(sum(b * b for b in vec2))
        if norm1 == 0 or norm2 == 0:
            return 0.0
        return dot / (norm1 * norm2)
    
    def _find_semantic_boundaries(self, 
                                  similarities: List[float],
                                  sentences: List[str]) -> List[int]:
        """
        找出语义边界索引。
        相似度低于阈值或局部突降时视为边界。
        """
        boundaries = []
        
        for i, sim in enumerate(similarities):
            is_boundary = False
            
            # 规则1：绝对相似度
            if sim < self.similarity_threshold:
                is_boundary = True
            
            # 规则2：相似度突降（局部均值对比）
            if i >= 2 and i < len(similarities) - 2:
                local_avg = sum(similarities[max(0,i-2):i+3]) / 5
                if sim < local_avg - 0.2:
                    is_boundary = True
            
            if is_boundary:
                boundaries.append(i + 1)  # 边界在句�?i �?i+1 之间
        
        return boundaries
    
    def _assemble_chunks(self, 
                         sentences: List[str],
                         boundaries: List[int],
                         min_chars: int,
                         max_chars: int) -> List[str]:
        """按语义边界组装切片，遵守字数约束"""
        chunks = []
        current_chunk = []
        current_len = 0
        
        # �?0 和末尾也添加边界
        all_boundaries = [0] + boundaries + [len(sentences)]
        
        for i in range(len(all_boundaries) - 1):
            start = all_boundaries[i]
            end = all_boundaries[i + 1]
            segment = "".join(sentences[start:end])
            if start > 0 and current_chunk:
                segment = "。" + segment

            seg_len = len(segment)

            if seg_len > max_chars:
                if current_chunk:
                    chunks.append("".join(current_chunk))
                sub_chunks = self._split_long_segment(segment, max_chars)
                chunks.extend(sub_chunks[:-1])
                current_chunk = [sub_chunks[-1]] if sub_chunks else []
                current_len = len(current_chunk[0]) if current_chunk else 0
            elif current_len + seg_len > max_chars:
                if current_len >= min_chars:
                    chunks.append("".join(current_chunk))
                current_chunk = [segment]
                current_len = seg_len
            else:
                current_chunk.append(segment)
                current_len += seg_len

        if current_chunk:
            chunk_text = "".join(current_chunk)
            if len(chunk_text) >= min_chars:
                chunks.append(chunk_text)
            elif chunks:
                chunks[-1] += "。" + chunk_text

        return chunks
    
    def _split_long_segment(self, segment: str, max_chars: int) -> List[str]:
        """超长段落内部按句号再切分"""
        sentences = re.split(r'(?<=[。！？])', segment)
        sentences = [s for s in sentences if s.strip()]
        
        chunks = []
        current = ""
        for sent in sentences:
            if len(current) + len(sent) <= max_chars:
                current += sent
            else:
                if current:
                    chunks.append(current)
                current = sent
        
        if current:
            chunks.append(current)
        
        return chunks if chunks else [segment]
    
    def _add_overlap(self, chunks: List[str]) -> List[str]:
        """为相邻块添加重叠文本"""
        if not chunks or self.overlap_size <= 0:
            return chunks
        
        overlapped = [chunks[0]]
        for i in range(1, len(chunks)):
            # 从前丢�块末尾提�?overlap_size �?            prev_tail = chunks[i-1][-self.overlap_size:]
            # 拼接到当前块弢��?            new_chunk = prev_tail + chunks[i]
            overlapped.append(new_chunk)
        
        return overlapped
    
    def _postprocess_chunks(self, chunks: List[str]) -> List[Dict]:
        """后处理：去重、校验长度��添�?metadata"""
        # 添加重叠
        chunks = self._add_overlap(chunks)
        
        # 去重（前 50 字相同视为重复）
        seen = set()
        unique_chunks = []
        for chunk in chunks:
            key = chunk[:50]
            if key not in seen:
                seen.add(key)
                unique_chunks.append(chunk)
        
        # 组装返回格式
        result = []
        for i, text in enumerate(unique_chunks):
            result.append({
                "text": text,
                "metadata": {
                    "chunk_type": "semantic",
                    "sequence": str(i),
                    "length": len(text),
                }
            })
        
        return result
    
    def validate_chunks(self, chunks: List[Dict], 
                        min_chars: int = 200,
                        max_chars: int = 800) -> Dict:
        """
        校验切片的完整����?        
        Returns:
            {
                "valid_count": int,
                "invalid_chunks": [{"index": int, "text": str, "reason": str}],
                "avg_length": float,
                "total_chars": int
            }
        """
        validation = {
            "valid_count": 0,
            "invalid_chunks": [],
            "avg_length": 0.0,
            "total_chars": 0,
        }
        
        for i, chunk in enumerate(chunks):
            text = chunk.get("text", "")
            length = len(text)
            validation["total_chars"] += length
            
            issues = []
            if length < min_chars:
                issues.append(f"长度过短({length}<{min_chars})")
            if length > max_chars:
                issues.append(f"长度过长({length}>{max_chars})")
            if not text.strip():
                issues.append("空切片")
            if "。" not in text and length > 100:
                issues.append("无句号（可能被截断）")
            
            if issues:
                validation["invalid_chunks"].append({
                    "index": i,
                    "text": text[:100],
                    "reason": "; ".join(issues),
                })
            else:
                validation["valid_count"] += 1
        
        validation["avg_length"] = (
            validation["total_chars"] / len(chunks) if chunks else 0
        )
        
        return validation


# ==========================
# 2. LLM 驱动的业务规则分块器
# ==========================
class LLMChunker:
    """
    使用 LLM 按照自定义业务规则进行分块。
    适用复杂文档结构、需要语义理解后智能分段的场景。
    """
    
    DEFAULT_PROMPT = """你是一个文档分块专家，请根据以下规则将文档切分为多个块。
【分块规则】
{rules}

【原文档】
{document}

请严格按以下 JSON 格式输出，不要添加其他内容：
{{
  "chunks": [
    {{
      "text": "块的完整文本",
      "reason": "为什么这样分块",
      "metadata": {{"key": "value"}}
    }}
  ]
}}

要求：
1. 每个块保持语义完整。
2. 块长度在 {min_chars}~{max_chars} 字之间。
3. 不要修改原文内容。
4. 覆盖原文所有内容，不要遗漏。
"""
    
    def __init__(self, model: str = LLM_MODEL):
        self.model = model
    
    def chunk_with_rules(self,
                         document: str,
                         rules_prompt: str,
                         min_chars: int = 200,
                         max_chars: int = 800) -> List[Dict]:
        """
        使用 LLM 按规则分块��?        
        Args:
            document: 原文�?            rules_prompt: 分块规则描述
            min_chars: 朢�小字�?            max_chars: 朢�大字�?        
        Returns:
            [{"text": str, "metadata": dict}, ...]
        """
        if not HAS_LLM_CLIENT and not HAS_OLLAMA:
            raise RuntimeError("未安�?ollama 库且�?llm_client，无法使�?LLM 分块")
        
        prompt = self.DEFAULT_PROMPT.format(
            rules=rules_prompt,
            document=document[:5000],  # 限制长度防止 OOM
            min_chars=min_chars,
            max_chars=max_chars,
        )
        
        print("")
        
        # 显示当前后端
        if HAS_LLM_CLIENT:
            backend = get_current_backend()
            print(f"  🔧 当前 LLM 后端: {backend}")
        
        try:
            if HAS_LLM_CLIENT:
                # 使用统一 LLM 客户端
                response = llm_chat(
                    messages=[{"role": "user", "content": prompt}],
                    model=self.model,
                    stream=False,
                    options={"num_gpu": 99} if get_current_backend() == "local" else None,
                )
                result_text = response["message"]["content"].strip()
            else:
                # 降级到直接调�?ollama
                from ollama_client import ollama
                response = ollama.chat(
                    model=self.model,
                    messages=[{"role": "user", "content": prompt}],
                    stream=False,
                    options={"num_gpu": 99},
                )
                result_text = response["message"]["content"].strip()
            
            # 解析 JSON
            chunks = self._parse_llm_output(result_text)
            
            # 校验
            if chunks:
                print(f"  �?LLM 分块完成: {len(chunks)} 个块")
            else:
                print(f"  ⚠️ LLM 返回格式错误，降级为规则分块")
                return self._fallback_chunk(document, min_chars, max_chars)
            
            return chunks
        
        except Exception as e:
            print(f"  �?LLM 分块失败: {e}")
            print(f"     降级为规则分�?..")
            return self._fallback_chunk(document, min_chars, max_chars)
    
    def _parse_llm_output(self, text: str) -> List[Dict]:
        """解析 LLM 返回�?JSON"""
        try:
            # 尝试直接解析
            data = json.loads(text)
            if "chunks" in data:
                return data["chunks"]
        except json.JSONDecodeError:
            pass
        
        # 尝试�?Markdown 代码块中提取
        match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', text, re.DOTALL)
        if match:
            try:
                data = json.loads(match.group(1))
                if "chunks" in data:
                    return data["chunks"]
            except json.JSONDecodeError:
                pass
        
        # 尝试找到第一�?{ 和最后一�?}
        start = text.find('{')
        end = text.rfind('}')
        if start >= 0 and end > start:
            try:
                data = json.loads(text[start:end+1])
                if "chunks" in data:
                    return data["chunks"]
            except json.JSONDecodeError:
                pass
        
        return []
    
    def _fallback_chunk(self, 
                        document: str, 
                        min_chars: int, 
                        max_chars: int) -> List[Dict]:
        """降级方案：按段落/标题分块"""
        # 按双换行分段�?        paragraphs = re.split(r'\n\s*\n', document)
        
        chunks = []
        current = ""
        for para in paragraphs:
            para = para.strip()
            if not para:
                continue
            
            if len(current) + len(para) <= max_chars:
                current += "\n\n" + para if current else para
            else:
                if len(current) >= min_chars:
                    chunks.append({
                        "text": current,
                        "metadata": {"chunk_type": "llm_fallback"}
                    })
                current = para
        
        if current and len(current) >= min_chars:
            chunks.append({
                "text": current,
                "metadata": {"chunk_type": "llm_fallback"}
            })
        
        return chunks


# ==========================
# 3. 网页文本清洗
# ==========================�?
# ==========================
class TextCleaner:
    """
    网页文本清洗工具�?    
    功能�?      1. 剔除广告、导航��无关内�?      2. 保留正文、标题��段�?      3. 清理 HTML 标签、脚本��样�?      4. 规范化空白字�?    """
    
    # 广告/导航 CSS 类名关键�?
    AD_KEYWORDS = [
        "ad", "ads", "advert", "广告", "banner", "popup",
        "nav", "navigation", "menu", "header", "footer",
        "sidebar", "widget", "comment", "share", "like",
        "social", "follow", "subscribe", "cookie",
    ]
    
    # 保留�?HTML 标签
    KEEP_TAGS = ['p', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'li', 'td', 'th', 'blockquote']
    
    @classmethod
    def clean_web_text(cls, html_or_text: str, is_html: bool = True) -> str:
        """
        清洗网页文本�?        
        Args:
            html_or_text: HTML 内容或纯文本
            is_html: 是否�?HTML 格式
        
        Returns:
            清洗后的纯文�?        """
        if not html_or_text:
            return ""
        
        # 棢�测是否为 Quill Delta 格式（米游社 structured_content�?
        if cls._is_quill_delta(html_or_text):
            return cls._clean_quill_delta(html_or_text)
        
        if is_html and HAS_BS4:
            return cls._clean_html(html_or_text)
        else:
            return cls._clean_plain_text(html_or_text)
    
    @classmethod
    def _is_quill_delta(cls, text: str) -> bool:
        """棢�测是否为 Quill Delta JSON 格式"""
        try:
            # Quill Delta 格式: [{"insert":"..."}, ...]
            if text.startswith('[{"insert"') or text.startswith('[ {"insert"'):
                return True
            # 或��尝试解�?JSON
            data = json.loads(text)
            if isinstance(data, list) and len(data) > 0:
                if isinstance(data[0], dict) and "insert" in data[0]:
                    return True
            return False
        except:
            return False
    
    @classmethod
    def _clean_quill_delta(cls, delta_json: str) -> str:
        """
        解析 Quill Delta 格式为纯文本�?        
        Quill Delta 格式示例�?        [
            {"insert": "\n"},
            {"insert": {"divider": "line_3"}},
            {"insert": "这里是正文内�?},
            {"insert": {"image": "url"}, "attributes": {...}}
        ]
        """
        try:
            ops = json.loads(delta_json)
            if not isinstance(ops, list):
                return delta_json
            
            text_parts = []
            for op in ops:
                if not isinstance(op, dict):
                    continue
                
                insert = op.get("insert")
                if not insert:
                    continue
                
                # 1. 纯文�?
                if isinstance(insert, str):
                    # 过滤纯换行（保留有意义的空行�?
                    if insert.strip():
                        text_parts.append(insert.strip())
                
                # 2. 嵌入式对象（图片、分割线等）
                elif isinstance(insert, dict):
                    # 跳过图片、分割线等非文本内容
                    if "image" in insert:
                        # 可以选择保留图片 URL，这里跳过。
                        pass
                    elif "divider" in insert:
                        # 分割线添加空行。
                        text_parts.append("\n")
                    # 其他嵌入类型可以根据霢�要添�?            
            # 合并文本
            result = "\n".join(text_parts)
            result = cls._normalize_whitespace(result)
            
            return result if result else delta_json
        
        except Exception as e:
            print(f"  ⚠️ Quill Delta 解析失败: {e}")
            return delta_json
    
    @classmethod
    def _clean_html(cls, html: str) -> str:
        """清洗 HTML"""
        soup = BeautifulSoup(html, 'lxml')
        
        # 1. 删除脚本、样式��注�?
        for tag in soup(['script', 'style', 'comment', 'noscript', 'iframe']):
            tag.decompose()
        
        # 2. 删除广告/导航元素
        for element in soup.find_all(True):
            if cls._is_ad_element(element):
                element.decompose()
        
        # 3. 提取正文
        body = soup.find('body') or soup
        
        # 优先提取 article/main/content 区域
        for selector in ['article', 'main', '#content', '.content', '.post', '.article']:
            target = body.select_one(selector)
            if target and len(target.get_text(strip=True)) > 100:
                body = target
                break
        
        # 4. 提取文本
        text_parts = []
        for tag in body.find_all(cls.KEEP_TAGS):
            text = tag.get_text(strip=True)
            if text and len(text) > 10:
                text_parts.append(text)
        
        # 5. 如果没有找到结构化标签，降级为全文提�?
        if not text_parts:
            text_parts = [body.get_text(separator='\n', strip=True)]
        
        # 6. 合并并规范化
        result = '\n\n'.join(text_parts)
        result = cls._normalize_whitespace(result)
        
        return result
    
    @classmethod
    def _is_ad_element(cls, element) -> bool:
        """判断元素是否为广�?导航"""
        # 棢��?class/id 属��?
        for attr in ['class', 'id']:
            value = element.get(attr, '')
            if isinstance(value, list):
                value = ' '.join(value)
            value = value.lower()
            
            for keyword in cls.AD_KEYWORDS:
                if keyword in value:
                    return True
        
        return False
    
    @classmethod
    def _clean_plain_text(cls, text: str) -> str:
        """placeholder"""
        # 删除 URL
        text = re.sub(r'https?://\S+', '', text)
        
        # 删除多余空白
        text = cls._normalize_whitespace(text)
        
        return text
    
    @classmethod
    def _normalize_whitespace(cls, text: str) -> str:
        """placeholder"""
        # 多个空格/制表�?�?单个空格
        text = re.sub(r'[ \t]+', ' ', text)
        
        # 多个换行 �?双换�?        text = re.sub(r'\n\s*\n+', '\n\n', text)
        
        return text.strip()


# ==========================
# 4. 通用搜索工具
# ==========================
class WebSearchEngine:
    """
    通用搜索工具。
    支持 SerpAPI、自定义搜索接口、结果权威性评分和多网页内容合并摘要。
    """
    
    # 权威性域名评分映射
    AUTHORITY_DOMAINS = {
        "mihoyo.com": 95,
        "bbs.mihoyo.com": 95,
        "wiki.biligame.com": 90,
        "wikipedia.org": 90,
        "zhihu.com": 85,
        "bilibili.com": 85,
        "nga.cn": 80,
        "tieba.baidu.com": 75,
        "reddit.com": 80,
        "github.com": 85,
    }
    
    def __init__(self, 
                 api_key: str = SERPAPI_KEY,
                 engine: str = "google",
                 custom_url: str = SEARCH_ENGINE_URL):
        """
        Args:
            api_key: SerpAPI 密钥
            engine: 搜索引擎 (google/bing)
            custom_url: 自定义搜索接�?URL
        """
        self.api_key = api_key
        self.engine = engine
        self.custom_url = custom_url
    
    def search(self, 
               query: str,
               num_results: int = 10,
               language: str = "zh-cn") -> List[SearchResult]:
        """
        执行搜索�?        
        Returns:
            List[SearchResult] 按权威��评分排�?        """
        results = []
        
        # 优先�?: SerpAPI
        if self.api_key and HAS_SERPAPI:
            results = self._search_with_serpapi(query, num_results, language)
        
        # 优先�?: 自定义接�?        elif self.custom_url:
            results = self._search_with_custom_api(query, num_results)
        
        # 优先�?: 米游�?BBS API（降级）
        else:
            results = self._search_mihoyo_bbs(query, num_results)
        
        # 评分并排�?
        for result in results:
            result.score = self._calculate_authority_score(result)
        
        results.sort(key=lambda r: r.score, reverse=True)
        
        return results
    
    def _search_with_serpapi(self, 
                             query: str,
                             num_results: int,
                             language: str) -> List[SearchResult]:
        """使用 SerpAPI 搜索"""
        try:
            params = {
                "q": query,
                "hl": language,
                "gl": "cn",
                "num": num_results,
                "api_key": self.api_key,
            }
            
            search = GoogleSearch(params)
            results_dict = search.get_dict()
            
            results = []
            for item in results_dict.get("organic_results", []):
                results.append(SearchResult(
                    title=item.get("title", ""),
                    url=item.get("link", ""),
                    snippet=item.get("snippet", ""),
                    source=self._extract_domain(item.get("link", "")),
                ))
            
            return results
        except Exception as e:
            print(f"  ⚠️ SerpAPI 搜索失败: {e}")
            return []
    
    def _search_with_custom_api(self, 
                                query: str,
                                num_results: int) -> List[SearchResult]:
        """placeholder"""
        try:
            import requests
            
            response = requests.get(
                self.custom_url,
                params={"q": query, "num": num_results},
                timeout=10
            )
            response.raise_for_status()
            
            data = response.json()
            results = []
            
            for item in data.get("results", []):
                results.append(SearchResult(
                    title=item.get("title", ""),
                    url=item.get("url", ""),
                    snippet=item.get("snippet", ""),
                    source=self._extract_domain(item.get("url", "")),
                ))
            
            return results
        except Exception as e:
            print(f"  ⚠️ 自定义搜索接口失�? {e}")
            return []
    
    def _search_mihoyo_bbs(self, 
                           query: str,
                           num_results: int) -> List[SearchResult]:
        """
        降级方案：使用米游社 BBS API 搜索�?        仅��用于崩铁相关内容��?        """
        try:
            from crawler import MihoyoWikiCrawler
            
            crawler = MihoyoWikiCrawler()
            posts = crawler.try_search_posts(query, page_size=num_results)
            
            results = []
            for post in posts:
                results.append(SearchResult(
                    title=post.get("subject", ""),
                    url=f"https://bbs.mihoyo.com/sr/article/{post['post_id']}",
                    snippet="",
                    source="bbs.mihoyo.com",
                    metadata={"post_id": post.get("post_id")},
                ))
            
            crawler.close()
            return results
        except Exception as e:
            print(f"  ⚠️ 米游社搜索失�? {e}")
            return []
    
    def _extract_domain(self, url: str) -> str:
        """�?URL 提取域名"""
        match = re.search(r'https?://([^/]+)', url)
        return match.group(1) if match else ""
    
    def _calculate_authority_score(self, result: SearchResult) -> float:
        """placeholder"""
        score = 50.0  # 基础�?        
        # 1. 域名权威�?
        for domain, authority in self.AUTHORITY_DOMAINS.items():
            if domain in result.source:
                score = authority
                break
        
        # 2. URL 长度（过短可能不完整�?
        if len(result.url) < 20:
            score -= 10
        
        # 3. 摘要长度（信息丰富度�?
        if len(result.snippet) > 100:
            score += 5
        
        # 4. 标题完整�?
        if len(result.title) > 10:
            score += 5
        
        return min(score, 100.0)
    
    def fetch_and_clean(self, result: SearchResult) -> str:
        """
        抓取网页内容并清洗��?        对于米游社链接，使用 BBS API 获取内容（避免动态渲染问题）�?        对于普��网页，使用 requests + BeautifulSoup 清洗�?        
        Returns:
            清洗后的纯文�?        """
        try:
            # 1. 米游�?BBS 链接 �?使用 API
            if "bbs.mihoyo.com" in result.url or "bbs-api.miyoushe.com" in result.url:
                return self._fetch_mihoyo_post(result)
            
            # 2. 普��网�?�?使用 requests 抓取
            import requests
            
            headers = {
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                              "AppleWebKit/537.36 (KHTML, like Gecko) "
                              "Chrome/125.0.0.0 Safari/537.36"
            }
            
            response = requests.get(result.url, headers=headers, timeout=15)
            response.raise_for_status()
            
            # 清洗 HTML
            cleaned = TextCleaner.clean_web_text(response.text, is_html=True)
            result.content = cleaned
            
            return cleaned
        except Exception as e:
            print(f"  ⚠️ 抓取失败 {result.url}: {e}")
            return result.snippet or ""
    
    def _fetch_mihoyo_post(self, result: SearchResult) -> str:
        """
        使用米游�?BBS API 获取帖子内容�?        
        Args:
            result: 搜索结果（URL 应包�?post_id�?        
        Returns:
            清洗后的帖子纯文�?        """
        try:
            from crawler import MihoyoWikiCrawler
            
            # �?URL 提取 post_id
            # 格式: https://bbs.mihoyo.com/sr/article/59374066
            match = re.search(r'/article/(\d+)', result.url)
            if not match:
                # 尝试�?metadata 获取
                post_id = result.metadata.get("post_id")
                if not post_id:
                    print(f"  ⚠️ 无法�?URL 提取 post_id: {result.url}")
                    return result.snippet or ""
            else:
                post_id = match.group(1)
            
            # 调用 API 获取完整帖子
            crawler = MihoyoWikiCrawler()
            post_data = crawler.get_post_full(post_id)
            crawler.close()
            
            if not post_data:
                print(f"  ⚠️ API 返回空数�? post_id={post_id}")
                return result.snippet or ""
            
            # 提取内容（优先使�?structured_content，其�?content�?            html_content = post_data.get("structured_content") or post_data.get("content", "")
            
            if not html_content:
                print(f"  ⚠️ 帖子无内�? post_id={post_id}")
                return result.snippet or ""
            
            # 清洗 HTML 为纯文本
            cleaned = TextCleaner.clean_web_text(html_content, is_html=True)
            
            # 更新 SearchResult
            result.content = cleaned
            result.metadata.update({
                "post_id": post_id,
                "title": post_data.get("subject", result.title),
                "fetched_via": "mihoyo_api",
            })
            
            print(f"  �?成功抓取: {post_data.get('subject', '')[:50]}... ({len(cleaned)}�?")
            return cleaned
        
        except Exception as e:
            print(f"  ⚠️ 米游�?API 抓取失败 post_id={result.metadata.get('post_id', 'unknown')}: {e}")
            return result.snippet or ""
    
    def merge_and_summarize(self, 
                            results: List[SearchResult],
                            max_sources: int = 5,
                            use_llm: bool = True) -> str:
        """
        多网页内容合�?+ LLM 摘要过滤�?        
        Args:
            results: 搜索结果列表
            max_sources: 朢�多使用几个来�?            use_llm: 是否使用 LLM 过滤无效信息
        
        Returns:
            合并后的摘要文本
        """
        # 1. 选取 Top-N 权威性最高的来源
        top_results = results[:max_sources]
        
        # 2. 抓取并清洗内�?        contents = []
        for result in top_results:
            if not result.content:
                self.fetch_and_clean(result)
            
            if result.content and len(result.content) > 100:
                contents.append({
                    "title": result.title,
                    "source": result.source,
                    "content": result.content[:2000],  # 限制长度
                    "score": result.score,
                })
        
        if not contents:
            return "无有效内容"
        
        # 3. 不使�?LLM �?直接拼接
        if not use_llm or not HAS_OLLAMA:
            merged = "\n\n".join([
                f"【{c['title']}】（来源：{c['source']}，评分：{c['score']}）\n{c['content']}"
                for c in contents
            ])
            return merged
        
        # 4. 使用 LLM 过滤无效信息 + 摘要
        try:
            prompt = f"""你是丢�个信息整合专家��请根据以下多个来源的内容，提取关键信息并生成摘要��?
【来源内容��?{self._format_contents_for_llm(contents)}

【要求��?1. 去除广告、导航��重复内容等无效信息
2. 保留核心事实、数据��观�?3. 按主题分类整�?4. 标注信息来源
5. 输出箢�洁��结构化的摘�?
请输出摘要："""
            
            if HAS_LLM_CLIENT:
                # 使用统一 LLM 客户�?
                response = llm_chat(
                    messages=[{"role": "user", "content": prompt}],
                    stream=False,
                    options={"num_gpu": 99} if get_current_backend() == "local" else None,
                )
                summary = response["message"]["content"].strip()
            else:
                # 降级到直接调�?ollama
                from ollama_client import ollama
                response = ollama.chat(
                    model=LLM_MODEL,
                    messages=[{"role": "user", "content": prompt}],
                    stream=False,
                    options={"num_gpu": 99},
                )
                summary = response["message"]["content"].strip()
            
            return summary
        
        except Exception as e:
            print(f"  ⚠️ LLM 摘要失败: {e}")
            # 降级为直接拼�?
            return "\n\n".join([c["content"][:500] for c in contents])
    
    def _format_contents_for_llm(self, contents: List[Dict]) -> str:
        """格式化内容供 LLM 使用"""
        parts = []
        for i, c in enumerate(contents):
            parts.append(f"来源{i+1}：{c['title']}（{c['source']}）\n{c['content']}")
        return "\n\n---\n\n".join(parts)


# ==========================
# 5. 综合示例：端到端搜索 + 清洗 + 切片 + 入库
# ==========================
class AdvancedRAGPipeline:
    """
    高级 RAG 管道：搜�?�?清洗 �?LLM 过滤 �?语义切片 �?校验 �?入库
    
    使用示例�?        pipeline = AdvancedRAGPipeline()
        chunks = pipeline.process_query("崩铁角色攻略")
    """
    
    def __init__(self):
        self.search_engine = WebSearchEngine()
        self.chunker = SemanticChunker(overlap_size=50)
        self.validator = self.chunker  # 复用
    
    def process_query(self, 
                      query: str,
                      num_results: int = 10,
                      min_chunk_chars: int = 200,
                      max_chunk_chars: int = 800) -> List[Dict]:
        """
        端到端处理流程��?        
        Returns:
            校验后的切片列表
        """
        print(f"\n🔍 弢�始处理查�? {query}")
        
        # 1. 搜索
        print("  📥 步骤1: 搜索相关网页...")
        results = self.search_engine.search(query, num_results)
        print("")
        
        if not results:
            return []
        
        # 2. 抓取 + 清洗
        print("  🧹 步骤2: 抓取并清洗内�?..")
        for result in results[:5]:  # 只处�?Top-5
            self.search_engine.fetch_and_clean(result)
            print(f"     �?{result.title[:30]}... ({len(result.content)}�?")
        
        # 3. 合并摘要
        print("  📝 步骤3: 多源合并摘要...")
        merged = self.search_engine.merge_and_summarize(results[:5])
        print("")
        
        # 4. 语义切片
        print("  ✂️ 步骤4: 语义切片...")
        chunks = self.chunker.chunk_by_semantic(
            merged,
            min_chars=min_chunk_chars,
            max_chars=max_chunk_chars
        )
        print("")
        
        # 5. 校验
        print("  �?步骤5: 校验切片完整�?..")
        validation = self.validator.validate_chunks(chunks)
        print(f"     有效切片: {validation['valid_count']}/{len(chunks)}")
        print("")
        
        if validation["invalid_chunks"]:
            print(f"     ⚠️ 无效切片:")
            for inv in validation["invalid_chunks"][:3]:
                print(f"       [{inv['index']}] {inv['reason']}")
        
        # 6. 返回
        print("")
        return chunks


# ==========================
# 入口（测试用�?
# ==========================
if __name__ == "__main__":
    print("\n" + "="*60)
    print("  高级 RAG 工具�?- 测试")
    print("="*60)
    
    # 测试1: 语义切片
    print("\n📝 测试1: 语义切片")
    test_text = """
    角色A是星穹列车的乘客之一，��格弢�朗活泼��她擅长使用火属性进行攻击��?    在战斗中，她会使用终结技对敌人��成大量伤害。她的台词充满正能量�?    
    角色B是星核猎手的成员，��格冷静沉着。她使用量子属��，擅长控制敌人�?    她的终结抢�可以冻结敌人，为队友创��输出机会��她的台词较少但意味深长�?    
    角色C是仙舟罗浮的云骑将军，��格严肃认真。他使用虚数属��，是团队的核心输出�?    他的终结抢�威力巨大，但霢�要较长的充能时间。他对战友非常忠诚��?    """
    
    chunker = SemanticChunker(overlap_size=30)
    chunks = chunker.chunk_by_semantic(test_text, min_chars=50, max_chars=200)
    print(f"  生成 {len(chunks)} 个切�?")
    for i, chunk in enumerate(chunks):
        print(f"  [{i}] {len(chunk['text'])}�? {chunk['text'][:60]}...")
    
    # 测试2: 网页清洗
    print("\n📝 测试2: 网页文本清洗")
    sample_html = """
    <html>
    <body>
        <div class="nav">导航�?| 首页 | 关于</div>
        <div class="ad">广告：购买VIP享受更多功能</div>
        <article>
            <h1>崩铁角色攻略</h1>
            <p>角色A是星穹列车的乘客之一，��格弢�朗活泼��?/p>
            <p>她擅长使用火属��进行攻击，终结抢�威力巨大�?/p>
        </article>
        <div class="footer">版权信息 | 联系我们</div>
    </body>
    </html>
    """
    cleaned = TextCleaner.clean_web_text(sample_html)
    print(f"  清洗�?\n{cleaned}")
    
    print("\n" + "="*60)
    print("")
    print("="*60)

