"""
崩铁AI - 数据切分与入库脚本（数据源：崩铁知识库）
================================
功能：
  1. 角色数据切分：人设 + 养成攻略（Markdown）
  2. 剧情数据切分：剧情完整库对白与场景（台词已含于剧情，无独立台词库）
  3. 攻略数据：系统 / 副本 / 光锥 / 资源计算

文本 LLM（关系分析等）统一经 llm_client.py（Ollama 本地 / OpenAI 兼容 API）。

使用方式：python chunk_data.py
"""

import os
import re
import json
import hashlib
import warnings

# 🔴 faulthandler：原生段错误�?xC0000005）时打印 Python 调用栈到 stderr
# 这样 PyCharm �?Run 窗口也能看到崩溃位置，不再只�?逢�出代�?0xC0000005"
import faulthandler
faulthandler.enable()

# ⚠️ 防止 OpenBLAS 内存分配失败（必须在 chromadb/numpy 导入前设置）
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

from config import (
    BASE_DATA_DIR, KB_ROOT, TEXT_DIR, PERSONA_DIR, STORY_DIR, WORLD_DIR,
    CHUNK_STATE_FILE, RELATION_OUTPUT_FILE,
    CHAR_CHUNK_MIN, CHAR_CHUNK_MAX, STORY_CHUNK_MIN, STORY_CHUNK_MAX,
    CHUNK_LOGIC_VERSION, MAX_PROMPT_CHARS, OLLAMA_NUM_GPU,
    PERSONA_SUMMARY_MAX, PERSONA_DETAIL_MAX, DEFAULT_LLM_MODEL,
)
from bt_runtime import chat_once
import llm_client
from kb_catalog import (
    discover_character_files, iter_story_files, iter_system_files,
    iter_dungeon_files, iter_lightcone_files, iter_resource_files,
    read_text, kb_stats,
    KB_CATEGORY_SYSTEM, KB_CATEGORY_DUNGEON, KB_CATEGORY_LIGHTCONE, KB_CATEGORY_RESOURCE,
)
from kb_chunkers import (
    KBCharacterChunker, KBStoryChunker, KBGuideChunker, WorldviewChunker,
)
from bt_log import get_logger
from data_schema import filter_valid_chunks, validate_persona_file

logger = get_logger("chunk")

# 兼容旧变量名
_OLLAMA_NUM_GPU = OLLAMA_NUM_GPU

from rag_engine import get_vector_store

# ==========================
# 增量切片状��管�?# ==========================
def _file_content_hash(filepath):
    """计算文件内容 MD5（用于可靠的增量棢�测）"""
    h = hashlib.md5()
    with open(filepath, "rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def _load_chunk_state():
    """
    加载上次切片处理的状态记录��?    如果棢�测到切片逻辑版本号不匹配，自动清空旧状��（相当于强制全量重处理）��?    """
    if os.path.exists(CHUNK_STATE_FILE):
        try:
            with open(CHUNK_STATE_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            # 版本号校验：不匹配则丢弃旧状�?            if data.get("__version__") != CHUNK_LOGIC_VERSION:
                print("  ⚠️ 检测到切片逻辑版本变更，将强制重新处理所有文件")
                return {"__version__": CHUNK_LOGIC_VERSION}
            return data
        except Exception:
            pass
    return {"__version__": CHUNK_LOGIC_VERSION}


def _save_chunk_state(state):
    """保存切片状态记录"""
    state["__version__"] = CHUNK_LOGIC_VERSION
    os.makedirs(os.path.dirname(CHUNK_STATE_FILE), exist_ok=True)
    with open(CHUNK_STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)


def _file_changed(filepath, state):
    """
    判断文件是否有变化（基于内容 MD5 哈希�?    返回 True 表示文件是新的或已被修改，需要重新切�?    """
    if not os.path.exists(filepath):
        return False
    key = os.path.normpath(filepath)
    try:
        content_hash = _file_content_hash(filepath)
    except OSError:
        return True
    if key not in state:
        return True
    record = state[key]
    # 新格式：content hash；旧格式仅有 mtime/size 时强制重算一次
    if "hash" not in record:
        return True
    return record.get("hash") != content_hash


def _mark_file_processed(filepath, state, chunks_count):
    """标记文件已处理完成"""
    key = os.path.normpath(filepath)
    state[key] = {
        "hash": _file_content_hash(filepath),
        "mtime": os.path.getmtime(filepath),
        "size": os.path.getsize(filepath),
        "chunks": chunks_count,
    }


# 台词情绪分类关键词（米游社 + BWiki 常见标签）
EMOTION_CATEGORIES = {
    "日常": [
        "问候", "闲谈", "分享", "见闻", "爱好", "初次见面", "道别", "待机",
        "早上好", "中午好", "晚上好", "晚安", "生日", "节日", "天气",
        "关于自己", "语音", "闲聊", "日常",
    ],
    "战斗": [
        "战斗开始", "回合开始", "终结技", "秘技", "战斗胜利", "无法战斗",
        "重回战斗", "击杀", "攻击", "受击", "施放", "战技", "普攻",
        "强化普攻", "追加攻击", "开战", "胜利", "倒下", "复活", "战斗",
    ],
    "情感": [
        "关于自己", "好感", "信赖", "思念", "生日", "突破", "升级",
        "角色详情", "角色故事", "往事", "回忆", "内心", "情感",
    ],
    "人际": [
        "关于", "队伍编成", "同行", "搭档", "同伴", "队友", "关系",
        "对", "和", "与", "提及",
    ],
    "探索": [
        "开启宝箱", "解谜", "开启战利品", "迷宫", "探索", "地图",
        "传送", "跳跃", "攀爬", "调查", "交互", "宝箱", "机关",
    ],
}


def classify_emotion_tag(tag: str) -> str:
    """将台词标签映射到情绪大类；未匹配返回「其他」"""
    tag_lower = tag.lower()
    for cat, keywords in EMOTION_CATEGORIES.items():
        for kw in keywords:
            if kw in tag or kw.lower() in tag_lower:
                return cat
    return "其他"


# ==========================
# 角色数据切分�?# ==========================
class CharacterChunker:
    """角色数据智能切分（数据源：崩铁知识库 Markdown）"""

    def __init__(self, character_name, filepaths=None):
        self.name = character_name
        if filepaths is None:
            all_chars = discover_character_files()
            filepaths = all_chars.get(character_name, [])
        self.filepaths = filepaths
        self._kb = KBCharacterChunker(character_name, filepaths)

    def chunk_all(self):
        """执行全部切分"""
        return self._kb.chunk_all()

    def _read_file(self, filepath):
        """读取文件内容"""
        try:
            if os.path.exists(filepath):
                with open(filepath, "r", encoding="utf-8") as f:
                    return f.read().strip()
        except Exception as e:
            print(f"  ⚠️ 读取失败 {filepath}: {e}")
        return None

    # --------------------------------------------------
    # 基础人设切片
    # --------------------------------------------------
    def _chunk_persona(self, text):
        """从人设文件中提取基础人设切片"""
        chunks = []

        # 提取基本信息
        basic_info = self._extract_section(text, "【基本信息】")
        if basic_info:
            # 基础人设切片（简�?性格，固定调用）
            persona_summary = self._build_persona_summary(text, basic_info)
            if persona_summary:
                chunks.append({
                    "text": persona_summary,
                    "metadata": {
                        "character": self.name,
                        "chunk_type": "char_persona",
                        "emotion": "neutral",
                        "scene": "通用",
                    }
                })

        # 提取角色故事作为情绪/背景切片
        stories = self._extract_stories(text)
        for i, story in enumerate(stories):
            if len(story["content"]) > CHAR_CHUNK_MAX:
                # 需要切分
                sub_chunks = self._split_long_text(
                    story["content"], CHAR_CHUNK_MIN, CHAR_CHUNK_MAX
                )
                for j, sub in enumerate(sub_chunks):
                    chunks.append({
                        "text": sub,
                        "metadata": {
                            "character": self.name,
                            "chunk_type": "char_emotion",
                            "emotion": "叙事",
                            "scene": story["title"],
                        }
                    })
            elif len(story["content"]) >= CHAR_CHUNK_MIN:
                chunks.append({
                    "text": story["content"],
                    "metadata": {
                        "character": self.name,
                        "chunk_type": "char_emotion",
                        "emotion": "叙事",
                        "scene": story["title"],
                    }
                })

        # 提取代表性台词
        rep_lines = self._extract_section(text, "【代表性台词】")
        if rep_lines and len(rep_lines) >= CHAR_CHUNK_MIN:
            chunks.append({
                "text": rep_lines[:CHAR_CHUNK_MAX],
                "metadata": {
                    "character": self.name,
                    "chunk_type": "char_dialogue",
                    "emotion": "综合",
                    "scene": "代表性台词",
                }
            })

        return chunks

    def _build_persona_summary(self, full_text, basic_info):
        """构建基础人设摘要（核心信息，对话时必带）"""
        parts = []

        parts.append(f"角色：{self.name}")
        parts.append(basic_info.strip())

        detail_match = re.search(r'◆\s*角色详情\s*\n\s*(.+?)(?=\n\s*◆|\Z)', full_text, re.S)
        if detail_match:
            detail = detail_match.group(1).strip()
            if len(detail) > PERSONA_DETAIL_MAX:
                detail = detail[:PERSONA_DETAIL_MAX]
            parts.append(f"角色箢�介：{detail}")

        result = "\n".join(parts)
        if len(result) > PERSONA_SUMMARY_MAX:
            result = result[:PERSONA_SUMMARY_MAX]
        return result if len(result) >= CHAR_CHUNK_MIN else None

    # --------------------------------------------------
    # 台词切片（按情绪/场景分组�?    # --------------------------------------------------
    def _chunk_voice_lines(self, text):
        """将台词按情绪/场景分组切片"""
        chunks = []

        # 解析台词：格式为 "--- 标签 ---\n台词内容"
        lines = text.split("\n")
        current_tag = ""
        current_content = []
        all_lines_parsed = []

        for line in lines:
            tag_match = re.match(r'^---\s*(.+?)\s*---$', line.strip())
            if tag_match:
                if current_tag and current_content:
                    all_lines_parsed.append({
                        "tag": current_tag,
                        "content": "\n".join(current_content).strip()
                    })
                current_tag = tag_match.group(1)
                current_content = []
            elif line.strip() and not line.startswith("#") and not line.startswith("="):
                current_content.append(line.strip())

        # 朢�后一�?        if current_tag and current_content:
            all_lines_parsed.append({
                "tag": current_tag,
                "content": "\n".join(current_content).strip()
            })

        # 按情绪分类分�?        emotion_groups = {cat: [] for cat in EMOTION_CATEGORIES}
        emotion_groups["其他"] = []

        for item in all_lines_parsed:
            emotion = classify_emotion_tag(item["tag"])
            emotion_groups.setdefault(emotion, []).append(item)

        # 每组生成切片
        for emotion, items in emotion_groups.items():
            if not items:
                continue

            # 合并同组台词
            group_text = ""
            for item in items:
                line = f"[{item['tag']}] {item['content']}"
                if len(group_text) + len(line) + 1 <= CHAR_CHUNK_MAX:
                    group_text += line + "\n"
                else:
                    # 当前组已满，存储并开新组
                    if len(group_text) >= CHAR_CHUNK_MIN:
                        chunks.append({
                            "text": group_text.strip(),
                            "metadata": {
                                "character": self.name,
                                "chunk_type": "char_dialogue",
                                "emotion": emotion,
                                "scene": f"{emotion}类台词",
                            }
                        })
                    group_text = line + "\n"

            # 存储最后一组
            if len(group_text.strip()) >= CHAR_CHUNK_MIN:
                chunks.append({
                    "text": group_text.strip(),
                    "metadata": {
                        "character": self.name,
                        "chunk_type": "char_dialogue",
                        "emotion": emotion,
                        "scene": f"{emotion}类台词",
                    }
                })

        # 人际关系专用切片
        relation_items = emotion_groups.get("人际", [])
        if relation_items:
            for item in relation_items:
                # 提取互动对象
                target_match = re.match(r'关于(.+)', item["tag"])
                target = target_match.group(1) if target_match else ""

                if not target:
                    team_match = re.match(r'队伍编成[•·]?(.+)', item["tag"])
                    target = team_match.group(1) if team_match else item["tag"]

                # 单独作为人际关系切片
                rel_text = f"[对{target}] {item['content']}"
                if len(rel_text) >= 20:  # 人际关系可以短一些
                    chunks.append({
                        "text": rel_text,
                        "metadata": {
                            "character": self.name,
                            "chunk_type": "char_relation",
                            "emotion": "neutral",
                            "target_person": target,
                            "scene": f"与{target}的关系",
                        }
                    })

        return chunks

    # --------------------------------------------------
    # 工具方法
    # --------------------------------------------------
    def _extract_section(self, text, header):
        """提取【xxx】标记的段落内容"""
        pattern = re.escape(header) + r'\s*\n(.+?)(?=\n【|\Z)'
        match = re.search(pattern, text, re.S)
        return match.group(1).strip() if match else None

    def _extract_stories(self, text):
        """提取所有角色故事"""
        stories = []
        # 匹配 �?角色故事•N�?..�?        pattern = r'◆\s*(角色故事[^◆]*?)(?=◆|\Z)'
        for match in re.finditer(pattern, text, re.S):
            content = match.group(1).strip()
            # 提取标题�?            title_match = re.match(r'(.+?)(?:\n|$)', content)
            title = title_match.group(1).strip() if title_match else "角色故事"
            # 去掉标题�?            body = content[len(title):].strip()
            if body:
                stories.append({"title": title, "content": body})
        return stories

    def _split_long_text(self, text, min_len, max_len):
        """按句子或段落将长文本切分为多个片段"""
        # 按段落分
        paragraphs = re.split(r'\n\s*\n|\n', text)

        chunks = []
        current = ""
        for para in paragraphs:
            para = para.strip()
            if not para:
                continue
            if len(current) + len(para) + 1 <= max_len:
                current += para + "\n"
            else:
                if len(current) >= min_len:
                    chunks.append(current.strip())
                current = para + "\n"

        if len(current.strip()) >= min_len:
            chunks.append(current.strip())
        elif current.strip() and chunks:
            # 太短的尾巴合并到最后一个切片
            chunks[-1] += "\n" + current.strip()

        return chunks


# ==========================
# 世界观数据专用切片器
# ==========================
# 世界观分类关键词（用于自动推断 world_type）
WORLD_TYPE_KEYWORDS = {
    "势力": ["阵营", "组织", "猎手", "军团", "联邦", "公司", "俱乐部", "忆庭",
             "教团", "游侠", "仙舟", "罗浮", "曜青", "朱明", "方壶", "玉阙",
             "骑士团", "商盟", "派系", "团体", "部族", "家族", "学会"],
    "地理": ["空间站", "列车", "星球", "城市", "区域", "港口", "大陆", "街道",
             "广场", "大剧院", "地图", "场景", "地点", "航线", "轨道"],
    "规则": ["星神", "命途", "虚数", "量子", "星核", "裂界", "法则", "机制",
             "禁忌", "体系", "规则", "定律", "属性", "战斗", "元素"],
    "历史": ["历史", "过往", "事件", "战争", "纪元", "编年", "古代", "传说",
             "神话", "帝弓", "饮月", "五骁", "灾难", "起源"],
}

# 一级标题匹配模式
_HEADING_PATTERN = re.compile(
    r'^\s*(?:'
    r'【[^】]+】'
    r'|■\s*\S+'
    r'|◆\s*\S+'
    r'|\d+\.\s*\S+'
    r'|#+\s+\S+'
    r')\s*$'
)

# 一级标题提取（从行中提取标题文本，用作切片标记）
_HEADING_EXTRACT = re.compile(
    r'^\s*(?:'
    r'【([^】]+)】'
    r'|■\s*(\S+.*?)\s*$'
    r'|◆\s*(\S+.*?)\s*$'
    r'|(\d+\.\s*\S+.*?)\s*$'
    r'|#+\s+(\S+.*?)\s*$'
    r')'
)


class WorldviewChunker:
    """
    世界观数据智能切片器�?
    核心原则（优先级从高到低）：
      1. 语义优先：保证一个完整概�?势力/地域/规则为一个切�?      2. 字数约束：单�?200~800 汉字
      3. 格式辅助：利用文档标题��分段做分割标记
      4. 冗余合并：零散短句合并到邻近主切�?      5. 分类隔离：不同大类世界观拆分到不同切�?    """

    def chunk_worldview_file(self, filepath, source_name=None):
        """
        切分单个世界观文件��?        返回切片列表 [{text, metadata}, ...]
        """
        text = self._read_file(filepath)
        if not text:
            return []

        if source_name is None:
            source_name = os.path.basename(filepath).replace(".txt", "")

        # 从文件头提取 world_type（爬虫写入的 # 分类：xxx�?        world_type = self._extract_world_type(text)

        # 去掉元数据头�?        text = self._strip_header(text)

        if not text.strip():
            return []

        chunks = []

        # ---- 规则1：按丢�级大标题分割 ----
        sections = self._split_by_heading(text)

        if len(sections) == 1 and not sections[0].get("heading"):
            # 没有标题，纯正文 �?规则2
            chunks = self._chunk_plain_text(sections[0]["content"], source_name, world_type)
        else:
            # 有标题，按标题段处理
            for sec in sections:
                heading = sec.get("heading", "")
                content = sec.get("content", "").strip()
                if not content:
                    continue

                # 合并标题+内容
                if heading:
                    full_text = f"【{heading}】\n{content}"
                else:
                    full_text = content

                sec_type = self._infer_world_type(heading + " " + content, world_type)

                if len(full_text) <= STORY_CHUNK_MAX:
                    # 字数合规
                    if len(full_text) < STORY_CHUNK_MIN and heading:
                        # 有标题的�?�?语义完整，即�?200字也独立保留
                        # （规�?优先：一个完整概�?势力/地域为一个切片）
                        idx = len(chunks)
                        chunks.append(self._make_chunk(full_text, source_name, sec_type, idx, heading))
                    elif len(full_text) < STORY_CHUNK_MIN:
                        # 无标题的短段合并到上一个切片，避免碎片。
                        if chunks:
                            chunks[-1]["text"] += "\n\n" + full_text
                            if sec_type and sec_type != "地理":
                                chunks[-1]["metadata"]["world_type"] = sec_type
                        else:
                            chunks.append(self._make_chunk(full_text, source_name, sec_type, 0))
                    else:
                        idx = len(chunks)
                        chunks.append(self._make_chunk(full_text, source_name, sec_type, idx, heading))
                else:
                    # 超过上限时内部按自然段落再拆分。
                    sub_chunks = self._split_section(full_text, heading)
                    for j, sub in enumerate(sub_chunks):
                        idx = len(chunks)
                        sub_heading = f"{heading}_{j+1}" if heading else ""
                        chunks.append(self._make_chunk(sub, source_name, sec_type, idx, sub_heading))

        # ---- 规则4：后处理 ----
        chunks = self._postprocess_chunks(chunks, source_name, world_type)

        return chunks

    def _make_chunk(self, text, source_name, world_type, sequence, title=""):
        """创建丢�个世界观切片"""
        return {
            "text": text.strip(),
            "metadata": {
                "chunk_type": "story_world",
                "source_file": source_name,
                "sequence": str(sequence),
                "title": title,
                "world_type": world_type or "地理",
            }
        }

    def _read_file(self, filepath):
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                return f.read().strip()
        except Exception as e:
            print(f"  ⚠️ 读取失败 {filepath}: {e}")
            return None

    def _strip_header(self, text):
        """去掉爬虫生成的元数据头部（# 开头的注释行和分隔线）"""
        lines = text.split("\n")
        start = 0
        for i, line in enumerate(lines):
            stripped = line.strip()
            if stripped and not stripped.startswith("#") and not stripped.startswith("="):
                start = i
                break
        return "\n".join(lines[start:])

    def _extract_world_type(self, text):
        """从文件头部提取 # 分类：xxx"""
        for line in text.split("\n"):
            line = line.strip()
            if line.startswith("#") and "分类" in line:
                match = re.search(r'分类[：:]\s*(\S+)', line)
                if match:
                    return match.group(1)
        return None

    def _infer_world_type(self, text, default=None):
        """
        根据文本内容推断世界观分类（势力/地理/规则/历史）。
        使用关键词匹配，优先匹配到的类型胜出。
        """
        scores = {}
        for wtype, keywords in WORLD_TYPE_KEYWORDS.items():
            score = sum(1 for kw in keywords if kw in text)
            if score > 0:
                scores[wtype] = score

        if scores:
            return max(scores, key=scores.get)
        return default or "地理"

    # --------------------------------------------------
    # 规则1：按一级大标题分割
    # --------------------------------------------------
    def _split_by_heading(self, text):
        """
        按一级标题将文档分割为多个段。
        每个段 = {heading: str, content: str}
        标题前的无标题文本也作为一个段（heading=""）。
        """
        lines = text.split("\n")
        sections = []
        current_heading = ""
        current_lines = []

        for line in lines:
            if _HEADING_PATTERN.match(line):
                # 遇到新标题时保存当前段。
                if current_lines:
                    sections.append({
                        "heading": current_heading,
                        "content": "\n".join(current_lines).strip(),
                    })
                # 提取标题文本
                current_heading = self._extract_heading_text(line)
                current_lines = []
            else:
                current_lines.append(line)

        # 朢�后一�?        if current_lines:
            sections.append({
                "heading": current_heading,
                "content": "\n".join(current_lines).strip(),
            })

        return sections

    def _extract_heading_text(self, line):
        """从标题行中提取纯文本"""
        m = _HEADING_EXTRACT.match(line)
        if m:
            for group in m.groups():
                if group:
                    return group.strip()
        return line.strip()

    # --------------------------------------------------
    # 超长段落的内部拆分
    # --------------------------------------------------
    def _split_section(self, text, heading=""):
        """
        将超过上限的段落内部再拆分。
        策略：按二级段落/空行/自然分段分割，保持语义完整。
        """
        # 先按空行分段
        paragraphs = re.split(r'\n\s*\n', text)

        chunks = []
        current = ""

        for para in paragraphs:
            para = para.strip()
            if not para:
                continue

            if len(current) + len(para) + 2 <= STORY_CHUNK_MAX:
                current += "\n\n" + para if current else para
            else:
                # 当前段已满，先保存。
                if current:
                    chunks.append(current.strip())
                current = para

                # 单段超长时按句号截断。
                if len(current) > STORY_CHUNK_MAX:
                    sub = self._split_long_paragraph(current)
                    if len(sub) > 1:
                        chunks.extend(sub[:-1])
                        current = sub[-1]
                    # 如果只拆�?段（单句超长），原样保留

        if current.strip():
            chunks.append(current.strip())

        return chunks if chunks else [text]

    def _split_long_paragraph(self, text):
        """按完整语义节点（句号/换行）拆分超长单段"""
        # 按句号或换行分割
        sentences = re.split(r'(?<=[。！？])\s*\n|(?<=[。！？])\s+(?=[^\d])', text)

        chunks = []
        current = ""
        for sent in sentences:
            sent = sent.strip()
            if not sent:
                continue
            if len(current) + len(sent) + 1 <= STORY_CHUNK_MAX:
                current += sent if not current else " " + sent
            else:
                if current:
                    chunks.append(current.strip())
                current = sent

        if current.strip():
            chunks.append(current.strip())

        return chunks if chunks else [text]

    # --------------------------------------------------
    # 规则2：无标题纯正文切片
    # --------------------------------------------------
    def _chunk_plain_text(self, text, source_name, world_type):
        """
        纯正文（无标题标记）的切片策略：
        1. 按自然空行段落分割
        2. 连续3行以内短句备注合并到上一个段落
        3. 禁止在单句话中间截断
        4. 接近上限时在句号/换行处截断
        """
        # 按空行分段
        paragraphs = re.split(r'\n\s*\n', text)

        # 合并短段落（规则2：连�?行以内短句合并到上一段落�?        merged = []
        buffer = ""

        for para in paragraphs:
            para = para.strip()
            if not para:
                continue

            # 短内容（<50字）视为补充说明/备注
            if len(para) < 50 and buffer:
                buffer += "\n" + para
            else:
                if buffer:
                    merged.append(buffer)
                buffer = para

        if buffer:
            merged.append(buffer)

        # 按字数约束组装切片
        chunks = []
        current = ""
        seq = 0

        for para in merged:
            if len(current) + len(para) + 2 <= STORY_CHUNK_MAX:
                current += "\n\n" + para if current else para
            else:
                if current and len(current) >= STORY_CHUNK_MIN:
                    sec_type = self._infer_world_type(current, world_type)
                    chunks.append(self._make_chunk(current, source_name, sec_type, seq))
                    seq += 1
                else:
                    # 当前段太短，和下一段合并。
                    para = current + "\n\n" + para if current else para
                current = para

                # 单段超长时按句号截断。
                if len(current) > STORY_CHUNK_MAX:
                    sub = self._split_long_paragraph(current)
                    for s in sub[:-1]:
                        if len(s) >= STORY_CHUNK_MIN:
                            sec_type = self._infer_world_type(s, world_type)
                            chunks.append(self._make_chunk(s, source_name, sec_type, seq))
                            seq += 1
                    current = sub[-1] if sub else ""

        # 最后一段
        if current.strip():
            if len(current) >= STORY_CHUNK_MIN:
                sec_type = self._infer_world_type(current, world_type)
                chunks.append(self._make_chunk(current, source_name, sec_type, seq))
            elif chunks:
                # 太短的尾巴合并到最后一个切片。
                chunks[-1]["text"] += "\n\n" + current.strip()

        return chunks

    # --------------------------------------------------
    # 规则4：后处理（去重��短词条合并、导语处理）
    # --------------------------------------------------
    def _postprocess_chunks(self, chunks, source_name, world_type):
        """
        切片后处理：
        1. 短词�?术语列表合并（多条短解释合并�?00字以上）
        2. 重复内容去重
        3. 导入性前訢�单独成片

        注意：有标题的切片语义完整，不参与合�?        """
        if not chunks:
            return chunks

        processed = []

        # 1. 合并过短的切片（<200字）到邻近切片。
        #    但有标题的切片不合并（语义独立）。
        i = 0
        while i < len(chunks):
            chunk = chunks[i]
            text = chunk["text"]
            has_title = bool(chunk["metadata"].get("title"))

            if len(text) < STORY_CHUNK_MIN and not has_title:
                # 无标题的短切片尝试与下一个切片合并。
                if i + 1 < len(chunks):
                    next_chunk = chunks[i + 1]
                    merged_text = text + "\n\n" + next_chunk["text"]
                    if len(merged_text) <= STORY_CHUNK_MAX:
                        # 合并到下一个切片。
                        next_chunk["text"] = merged_text
                        if next_chunk["metadata"].get("world_type") and world_type:
                            next_chunk["metadata"]["world_type"] = world_type
                        if not next_chunk["metadata"].get("title") and chunk["metadata"].get("title"):
                            next_chunk["metadata"]["title"] = chunk["metadata"]["title"]
                        # 跳过当前切片，下次处理合并后的切片。
                        i += 1
                        continue

                # 无法合并 �?保留
                processed.append(chunk)
            else:
                processed.append(chunk)
            i += 1

        # 2. 去重（完全相同的文本只保留一份）
        seen_texts = set()
        deduped = []
        for chunk in processed:
            # 用前100字作为去重key
            key = chunk["text"][:100]
            if key not in seen_texts:
                seen_texts.add(key)
                deduped.append(chunk)

        # 3. 重新编号 sequence
        for i, chunk in enumerate(deduped):
            chunk["metadata"]["sequence"] = str(i)

        return deduped


# ==========================
# 剧情数据切分器
# ==========================
class StoryChunker:
    """剧情数据智能切片（数据源：崩铁知识库 剧情完整库）"""

    def __init__(self):
        self._kb = KBStoryChunker()

    def chunk_story_file(self, filepath, source_name=None):
        return self._kb.chunk_story_file(filepath, source_name=source_name)

    def chunk_world_setting_file(self, filepath, source_name=None):
        """已废弃：请使用 WorldviewChunker.chunk_worldview_file()"""
        warnings.warn(
            "StoryChunker.chunk_world_setting_file() 已废弃，请使用 WorldviewChunker",
            DeprecationWarning,
            stacklevel=2,
        )
        if source_name is None:
            source_name = os.path.basename(filepath).replace(".txt", "")
        return WorldviewChunker().chunk_worldview_file(filepath, source_name=source_name)

    def _read_file(self, filepath):
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                return f.read().strip()
        except Exception as e:
            print(f"  ⚠️ 读取失败 {filepath}: {e}")
            return None

    def _strip_header(self, text):
        """去掉爬虫生成的元数据头部"""
        # 去掉 # 开头的注释行和 === 分隔线
        lines = text.split("\n")
        start = 0
        for i, line in enumerate(lines):
            stripped = line.strip()
            if stripped and not stripped.startswith("#") and not stripped.startswith("="):
                start = i
                break
        return "\n".join(lines[start:])

    def _split_by_scene(self, text):
        """按场景切分：换场/换地点/大段空行"""
        # 策略：先按双换行切分，然后合并太短的段落。
        raw_segments = re.split(r'\n\s*\n', text)

        # 合并短段
        segments = []
        current = ""
        for seg in raw_segments:
            seg = seg.strip()
            if not seg:
                continue
            if len(current) + len(seg) + 2 <= STORY_CHUNK_MAX:
                current += "\n\n" + seg if current else seg
            else:
                if current:
                    segments.append(current)
                current = seg

        if current:
            segments.append(current)

        return segments

    def _split_by_paragraph(self, text):
        """按段落切分（用于世界观设定）"""
        # 按标题分隔符切分
        parts = re.split(r'\n(?=【|■|◆|#|\d+\.)', text)
        if len(parts) <= 1:
            # 没有明显分隔符，按字数切分。
            return self._split_long_text(text)

        # 合并短段
        segments = []
        current = ""
        for part in parts:
            part = part.strip()
            if not part:
                continue
            if len(current) + len(part) + 1 <= STORY_CHUNK_MAX:
                current += "\n" + part if current else part
            else:
                if current:
                    segments.append(current)
                current = part
        if current:
            segments.append(current)

        return segments

    def _split_long_text(self, text):
        """将长文本按句号切分到合理长度"""
        sentences = re.split(r'(?<=[。！？\n])', text)
        chunks = []
        current = ""
        for sent in sentences:
            if len(current) + len(sent) <= STORY_CHUNK_MAX:
                current += sent
            else:
                if len(current) >= STORY_CHUNK_MIN:
                    chunks.append(current.strip())
                current = sent
        if len(current.strip()) >= STORY_CHUNK_MIN:
            chunks.append(current.strip())
        elif current.strip() and chunks:
            chunks[-1] += current.strip()
        return chunks


# ==========================
# 角色关系分析器（LLM 驱动�?# ==========================
RELATION_ANALYSIS_PROMPT = """你是游戏剧情分析专家。请根据以下两个角色的人设资料，以及可选的剧情互动片段，分析他们之间的关系。

【角色A：{char_a}】
{persona_a}

【角色B：{char_b}】
{persona_b}

{extra_context}

请严格按以下格式输出（不要添加其他内容）：
关系类型：（如：同伴/挚友/恋人/对手/师徒/上下级/陌生人等）
{char_a}对{char_b}的态度：（1-2句话，体现性格特点）
{char_b}对{char_a}的态度：（1-2句话，体现性格特点）
典型互动方式：（描述日常/战斗/剧情场景下的互动特征）
对话参考：结合剧情中的说话风格，各举1-2个示例（勿编造人设外设定）
"""


# 关系分析结果输出路径（见 config.RELATION_OUTPUT_FILE�?

class RelationAnalyzer:
    """
    用本�?LLM 分析角色之间的关系，生成结构化关系切片��?    关系切片类型�?char_relation_graph，按 relation_pair 支持双向棢�索（仅存丢�份）�?    """

    def __init__(self, model=None):
        self.model = model or DEFAULT_LLM_MODEL

    def analyze_all_pairs(self, vs=None):
        """
        分析所有角色两两之间的关系。
        只分析有台词互相提及或同时出现在剧情中的角色对。
        """
        if vs is None:
            vs = get_vector_store()

        # 1. 获取扢�有角色名
        characters = self._get_all_characters()
        if len(characters) < 2:
            print("  ⚠️ 角色数量不足2个，无法分析关系")
            return 0

        print(f"\n  🔗 发现 {len(characters)} 个角色，开始分析关系...")

        # 2. 确定有关联的角色对
        pairs = self._find_related_pairs(characters)
        print(f"  📊 找到 {len(pairs)} 对有关联的角色")

        if not pairs:
            print("  ⚠️ 未发现有明确关联的角色对，尝试分析所有组合...")
            # 退化：分析所有角色对（限制最多 15 对避免太慢）
            from itertools import combinations
            pairs = list(combinations(characters, 2))[:15]

        # 3. 逐对分析
        total_chunks = 0
        relation_data = []
        pending_chunks = []  # 缓存待入库的切片

        for char_a, char_b in pairs:
            print(f"\n  🔍 分析：{char_a} 与 {char_b}")

            persona_a = self._load_persona_brief(char_a)
            persona_b = self._load_persona_brief(char_b)

            if not persona_a or not persona_b:
                print(f"     ⏭️ 跳过（人设数据不足）")
                continue

            # 获取两人相关台词作为补充上下文
            extra = self._get_mutual_context(char_a, char_b, vs)

            # 调用 LLM 分析
            prompt = RELATION_ANALYSIS_PROMPT.format(
                char_a=char_a, char_b=char_b,
                persona_a=persona_a, persona_b=persona_b,
                extra_context=extra,
            )

            print(f"     📝 Prompt长度: {len(prompt)}")
            backend = llm_client.get_current_backend()
            backend_label = "本地 Ollama" if backend == "local" else f"API ({llm_client.API_DEFAULT_MODEL})"
            print(f"     🌐 LLM 后端：{backend_label}")

            try:
                analysis = chat_once(
                    llm_client,
                    model=self.model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.3,
                ).strip()
            except Exception as e:
                print(f"     ❌ LLM 分析失败: {e}")
                continue

            if len(analysis) < 30:
                print("     ⚠️ 分析结果太短，跳过")
                continue

            print(f"     ✅ 分析完成 ({len(analysis)}字)")

            pair_key = "|".join(sorted([char_a, char_b]))
            pending_chunks.append({
                "text": f"【{char_a}与{char_b}的关系】\n{analysis}",
                "metadata": {
                    "character": char_a,
                    "target_person": char_b,
                    "relation_pair": pair_key,
                    "chunk_type": "char_relation_graph",
                    "emotion": "neutral",
                    "scene": f"与{char_b}的关系",
                }
            })

            relation_data.append({
                "pair": [char_a, char_b],
                "analysis": analysis,
            })

        # 所有 LLM 分析完成后，等待显存释放，再统一入库
        if pending_chunks:
            print("\n  ✅ LLM 分析完成，等待 1 秒释放显存...")
            import time
            time.sleep(1)
            
            print(f"  📦 开始入库 {len(pending_chunks)} 个关系切片...")
            for chunk in pending_chunks:
                if vs.add_character_chunk(chunk["text"], chunk["metadata"]):
                    total_chunks += 1
            # 关系切片入库后备份
            if total_chunks > 0:
                vs.save_backup()

        # 5. 保存关系图谱到本地 JSON（方便查看和调试）
        if relation_data:
            try:
                os.makedirs(os.path.dirname(RELATION_OUTPUT_FILE), exist_ok=True)
                with open(RELATION_OUTPUT_FILE, "w", encoding="utf-8") as f:
                    json.dump(relation_data, f, ensure_ascii=False, indent=2)
                print(f"\n  💾 关系图谱已保存 {RELATION_OUTPUT_FILE}")
            except Exception as e:
                print(f"  ⚠️ 保存图谱文件失败: {e}")

        return total_chunks

    def _get_all_characters(self):
        """获取知识库中所有角色名"""
        return sorted(discover_character_files().keys())

    def _find_related_pairs(self, characters):
        """通过人设文本与剧情库共现找出有关联的角色对。"""
        pairs = set()
        char_texts = {}
        for char in characters:
            text = self._load_persona_brief(char)
            if text:
                char_texts[char] = text

        for char, persona_text in char_texts.items():
            for other in characters:
                if other != char and other in persona_text:
                    pairs.add(tuple(sorted([char, other])))

        return list(pairs)

    def _load_persona_brief(self, char_name, max_chars=None):
        """加载角色 Markdown 资料"""
        paths = discover_character_files().get(char_name, [])
        parts = []
        for fp in paths:
            t = read_text(fp)
            if t:
                parts.append(t)
        if not parts:
            return None
        text = "\n\n".join(parts)
        if max_chars and len(text) > max_chars:
            return text[:max_chars]
        return text

    def _get_mutual_context(self, char_a, char_b, vs=None):
        """从剧情库检索两人同场对白，作为关系分析补充。"""
        if vs is None:
            vs = get_vector_store()
        try:
            hits = vs.query_story(
                query_text=f"{char_a} {char_b}",
                chunk_type="story_scene",
                n_results=3,
            )
            snippets = []
            for r in hits:
                text = r.get("text", "")
                if char_a in text and char_b in text:
                    snippets.append(text[:600])
            if snippets:
                return "【剧情中的互动参考】\n" + "\n---\n".join(snippets[:2])
        except Exception:
            pass
        return "（未找到剧情互动片段，请根据人设推断关系）"


def process_relations(vs=None, model=None):
    """分析所有角色关系并生成关系切片入库"""
    if vs is None:
        vs = get_vector_store()

    analyzer = RelationAnalyzer(model=model)
    total = analyzer.analyze_all_pairs(vs)
    return total


# ==========================
# 批量处理入口
# ==========================
def process_all_characters(vs=None, force=False):
    """
    处理扢�有角色数据并入库（高吞吐模式：先切片全部角色，再丢�次��批�?embedding + 入库�?    force=True 时强制重新处理所有角色，否则只处理新�?修改过的文件
    """
    global _writing_in_progress

    if vs is None:
        vs = get_vector_store()

    char_map = discover_character_files()
    if not char_map:
        print(f"  ⚠️ 知识库中未找到角色 Markdown: {KB_ROOT}")
        return 0

    state = _load_chunk_state()
    total_chunks = 0
    skipped = 0
    files = list(char_map.keys())

    # ===== �?步：切片全部角色（纯 CPU，极快） =====
    all_chunks = []
    processed_files = []  # 记录霢�要标记状态的文件

    for char_name in files:
        paths = char_map[char_name]
        if not force:
            any_changed = any(_file_changed(p, state) for p in paths)
            if not any_changed:
                skipped += 1
                continue

        print(f"  🎭 切片角色：{char_name}", end="")

        cleared = vs.clear_character(char_name)
        if cleared:
            print(f"（清除旧切片 {cleared} 个）", end="")

        chunker = CharacterChunker(char_name, paths)
        chunks = chunker.chunk_all()
        all_chunks.extend(chunks)
        print(f" → {len(chunks)} 个切片")

        processed_files.append((paths, char_name))

    if not all_chunks:
        if skipped:
            print("")
        else:
            print("")
        _save_chunk_state(state)
        return 0

    valid_chunks, rejected = filter_valid_chunks(all_chunks)
    if rejected:
        logger.warning("角色切片校验未��过 %d 条（已跳过）", len(rejected))
        for r in rejected[:5]:
            logger.debug("  拒绝: %s", r.get("_reject_reason", ""))

    if not valid_chunks:
        _save_chunk_state(state)
        return 0

    # 批量 embedding + 入库（最大化 GPU 利用率）
    print(f"\n  📐 共 {len(valid_chunks)} 个角色切片，开始批量 embedding + 入库...")
    _writing_in_progress = True
    try:
        total_chunks = vs.add_character_chunks_batch(valid_chunks)
    finally:
        _writing_in_progress = False
    br = getattr(vs, "_last_batch_result", None) or {}
    if br.get("failed"):
        logger.warning("角色入库失败 %d 条，详见切片失败记录目录", br["failed"])
    print(f"  ✅ 角色入库完成: {total_chunks}/{len(valid_chunks)}")

    # 全部完成后统一备份
    if total_chunks > 0:
        vs.save_backup()

    # 标记所有已处理文件
    for paths, char_name in processed_files:
        for p in paths:
            _mark_file_processed(p, state, 0)

    # 保存状态
    _save_chunk_state(state)

    if skipped:
        print("")

    return total_chunks




def process_all_guides(vs=None, force=False):
    """处理攻略类知识库数据：系统/副本/光锥/资源计算"""
    global _writing_in_progress
    if vs is None:
        vs = get_vector_store()
    state = _load_chunk_state()
    guide_chunker = KBGuideChunker()
    total_chunks = 0
    skipped = 0
    all_guide_chunks = []

    tasks = [
        (iter_system_files(), KB_CATEGORY_SYSTEM, "story_world"),
        (iter_dungeon_files(), KB_CATEGORY_DUNGEON, "guide_dungeon"),
        (iter_lightcone_files(), KB_CATEGORY_LIGHTCONE, "guide_lightcone"),
        (iter_resource_files(), KB_CATEGORY_RESOURCE, "guide_resource"),
    ]
    for file_iter, kb_cat, chunk_type in tasks:
        for filepath in file_iter:
            if not force and not _file_changed(filepath, state):
                skipped += 1
                continue
            chunks = guide_chunker.chunk_file(filepath, kb_cat, chunk_type)
            all_guide_chunks.extend(chunks)
            if chunks:
                print(f"     📋 {os.path.basename(filepath)}: {len(chunks)} 个切片")
            _mark_file_processed(filepath, state, len(chunks))

    if all_guide_chunks:
        valid, rejected = filter_valid_chunks(all_guide_chunks)
        if rejected:
            logger.warning("攻略切片校验未通过 %d 条", len(rejected))
        all_guide_chunks = valid
    if all_guide_chunks:
        print(f"\n  📐 共 {len(all_guide_chunks)} 个攻略切片，开始批量入库...")
        _writing_in_progress = True
        try:
            ok = vs.add_story_chunks_batch(all_guide_chunks)
        finally:
            _writing_in_progress = False
        total_chunks += ok
        if ok > 0:
            vs.save_backup()
    _save_chunk_state(state)
    if skipped:
        print(f"\n  ⏭️ 跳过未变化攻略文件: {skipped} 个")
    return total_chunks


def process_all_stories(vs=None, force=False):
    """
    处理扢�有剧情文件并入库
    force=True 时强制重新处理所有文件，否则只处理新�?修改过的文件
    """
    global _writing_in_progress

    if vs is None:
        vs = get_vector_store()

    state = _load_chunk_state()
    chunker = StoryChunker()
    total_chunks = 0
    skipped = 0

    # 处理剧情文案
    if os.path.exists(STORY_DIR):
        files = [f for f in os.listdir(STORY_DIR) if f.endswith(".txt")]
        print("")

        # 先收集所有切片，再批量入�?        all_story_chunks = []
        for file in files:
            filepath = os.path.join(STORY_DIR, file)
            if not force and not _file_changed(filepath, state):
                skipped += 1
                continue
            chunks = chunker.chunk_story_file(filepath)
            all_story_chunks.extend(chunks)
            if chunks:
                print(f"     📋 {file}: {len(chunks)} 个切片待入库")
            _mark_file_processed(filepath, state, len(chunks))

        if all_story_chunks:
            valid_story, rejected = filter_valid_chunks(all_story_chunks)
            if rejected:
                logger.warning("?????????")
            all_story_chunks = valid_story
        if all_story_chunks:
            print(f"\n  📐 共 {len(all_story_chunks)} 个剧情切片，开始批量入库...")
            _writing_in_progress = True
            try:
                file_success = vs.add_story_chunks_batch(all_story_chunks)
            finally:
                _writing_in_progress = False
            total_chunks += file_success
            br = getattr(vs, "_last_batch_result", None) or {}
            if br.get("failed"):
                logger.warning("?????????")
            print(f"  ✅ 剧情批量入库: {file_success}/{len(all_story_chunks)}")
            # 剧情入库成功后立即备份
            if file_success > 0:
                vs.save_backup()

    # 攻略类（系统/副本/光锥/资源计算）
    total_chunks += process_all_guides(vs, force=force)

    # 保存状��?    _save_chunk_state(state)

    if skipped:
        print("")

    return total_chunks


# ==========================
# 入口
# ==========================

# 安全关闭标志：防止 Ctrl+C 在 ChromaDB 写入过程中中断导致索引损坏
_writing_in_progress = False

import signal


def _graceful_shutdown(signum, frame):
    """捕获 Ctrl+C，如果正在写入则等待完成再退出"""
    global _writing_in_progress
    if _writing_in_progress:
        print("")
        _writing_in_progress = False  # 第二次允许退出
    else:
        print("")
        # 🔴 逢�出前优雅关闭 ChromaDB（flush HNSW + 释放连接 + 释放锁）
        try:
            vs = get_vector_store()
            vs.close()
            del vs
            import gc; gc.collect()  # 强制 GC 回收 PersistentClient，关�?SQLite 句柄
        except Exception:
            pass
        raise SystemExit(0)


signal.signal(signal.SIGINT, _graceful_shutdown)


if __name__ == "__main__":
    from bt_log import setup_logging
    setup_logging()

    print("\n" + "=" * 60)
    print("  ✂️ 崩铁AI - 数据切分 & 向量入库工具")
    print("  知识库：{}".format(KB_ROOT))
    print("  RAG数据：{}".format(BASE_DATA_DIR))
    print("=" * 60)

    # 6G 显存提示：如果 Embedding OOM，设环境变量强制 CPU 模式
    #    PowerShell: $env:BT_OLLAMA_NUM_GPU = "0"
    #    然后重新运行此脚本
    if _OLLAMA_NUM_GPU < 0:
        print("\n  💡 提示：6G显存如果OOM，运行前设置 $env:BT_OLLAMA_NUM_GPU = \"0\"")

    vs = get_vector_store()

    # ℹ️ ChromaDB 1.5.x：get_vector_store() 内部 _safe_get_or_create_collection 已自动处�?    # backfill 错误和索引重建（�?JSON 备份恢复），无需再调�?validate_hnsw_index()�?    # 再次调用 validate_hnsw_index() 会触�?query() �?backfill 错误，影响正常启动��?
    # 🔥 预热 Embedding 模型（强制加载到 GPU，避免首次调用卡顿）
    vs.warmup_embedding_model()

    while True:
        print("")
        print("")
        print("")
        print("  3. 全部处理（角�?剧情，增量跳过）")
        print("  4. 处理单个角色")
        print("")
        print("  6. 强制重新处理全部（忽略增量状态）")
        print("  7. 分析角色关系图谱（LLM自动分析角色间关系）")
        print("")
        print("")
        print("  10. LLM 驱动分块（自定义 Prompt 按业务规则分块）")
        print("  11. 通用搜索 + 网页清洗 + 智能入库（SerpAPI/米游社）")
        print("")
        print()

        mode = input("").strip()

        if mode == "0":
            print("")
            # 🔴 逢�出前优雅关闭 ChromaDB（flush HNSW + 释放连接 + 释放锁）
            try:
                vs.close()
                del vs
                import gc; gc.collect()  # 强制 GC 回收 PersistentClient，关�?SQLite 句柄
            except Exception:
                pass
            break

        if mode == "1":
            total = process_all_characters(vs)
            print("")

        elif mode == "2":
            total = process_all_stories(vs)
            print("")

        elif mode == "3":
            print("\n  �?弢�始全量处�?..")
            t1 = process_all_characters(vs)
            # 🔴 两次大批量写入之间强�?flush�?            # 角色切片完成�?HNSW 后台 compaction 可能还在进行
            # 立即弢�始剧�?世界观写入会�?compaction 积压，���出时来不�?flush
            # count() 会等�?compaction 完成（它霢�要读朢�新状态）
            if t1 > 0:
                print(f"\n  �?等待 HNSW 索引 compaction 完成后再写入剧情...")
                import time as _t
                _t.sleep(2)  # 给 compaction 2 秒
                try:
                    vs.char_collection.count()
                    vs.story_collection.count()
                except Exception:
                    pass
            t2 = process_all_stories(vs)
            print(f"\n  �?全部完成！角色切�? {t1}, 剧情切片: {t2}")

        elif mode == "4":
            char_name = input("").strip()
            if char_name:
                print(f"\n  🎭 处理角色：{char_name}")
                cleared = vs.clear_character(char_name)
                if cleared:
                    print("")

                chunker = CharacterChunker(char_name)
                chunks = chunker.chunk_all()
                print("")

                # 批量入库
                success = vs.add_character_chunks_batch(chunks)
                print(f"     入库成功: {success}/{len(chunks)}")

                # 💾 单角色入库后也备份（防止后续崩溃丢数据）
                if success > 0:
                    vs.save_backup()

                # 记录增量状��，下次"全量处理"时跳过该角色
                state = _load_chunk_state()
                paths = discover_character_files().get(char_name, [])
                for p in paths:
                    _mark_file_processed(p, state, success)
                _save_chunk_state(state)

                # 显示切片预览
                print("")
                for i, c in enumerate(chunks[:5]):
                    meta = c["metadata"]
                    print(f"     [{i+1}] 类型={meta['chunk_type']} "
                          f"情绪={meta.get('emotion','-')} "
                          f"长度={len(c['text'])}")
                    print(f"         {c['text'][:60]}...")

        elif mode == "5":
            stats = vs.get_stats()
            print(f"\n  📊 数据库状态：")
            print(f"     角色切片数：{stats['character_chunks']}")
            print(f"     剧情切片数：{stats['story_chunks']}")
            # 显示世界观切片细分统计（使用安全方法，自动处�?HNSW 损坏和引用过期）
            world_results = vs._safe_collection_get(
                "story_chunks",
                where={"chunk_type": "story_world"},
                include=["metadatas"]
            )
            if world_results and world_results["ids"]:
                type_counts = {}
                for meta in world_results["metadatas"]:
                    wt = meta.get("world_type", "???")
                    type_counts[wt] = type_counts.get(wt, 0) + 1
                print(f"     其中世界观切片：")
                for wt, cnt in sorted(type_counts.items()):
                    print("")
            elif world_results is not None:
                print("")
            else:
                print("")

        elif mode == "6":
            print("\n  🔄 强制重新处理扢�有数据（忽略增量状��）...")
            t1 = process_all_characters(vs, force=True)
            t2 = process_all_stories(vs, force=True)
            print(f"\n  �?强制重处理完成！角色切片: {t1}, 剧情切片: {t2}")

        elif mode == "7":
            print("\n  🔗 角色关系分析")
            print(f"  当前 LLM 后端：{llm_client.get_current_backend()}（可通过环境变量 LLM_BACKEND=api 切换云端）")
            print("  注意：此过程需要调用 LLM，可能需要几分钟。\n")
            model_input = input(f"  请输入用于分析的模型名（直接回车默认 {DEFAULT_LLM_MODEL}）：").strip()
            model_name = model_input if model_input else DEFAULT_LLM_MODEL
            total = process_relations(vs, model=model_name)
            print("")

        elif mode == "8":
            print("")
            print("  使用语义优先切片器，自动分类为：势力/地理/规则/历史")
            if not os.path.exists(WORLD_DIR):
                print(f"  �?世界观目录不存在: {WORLD_DIR}")
                print("")
            else:
                files = [f for f in os.listdir(WORLD_DIR) if f.endswith(".txt")]
                if not files:
                    print(f"  �?世界观目录为�? {WORLD_DIR}")
                    print("")
                else:
                    state = _load_chunk_state()
                    world_chunker = WorldviewChunker()
                    all_world_chunks = []

                    for file in files:
                        filepath = os.path.join(WORLD_DIR, file)
                        if not _file_changed(filepath, state):
                            continue
                        chunks = world_chunker.chunk_worldview_file(filepath)
                        all_world_chunks.extend(chunks)
                        if chunks:
                            type_counts = {}
                            for c in chunks:
                                wt = c["metadata"].get("world_type", "未知")
                                type_counts[wt] = type_counts.get(wt, 0) + 1
                            type_str = ", ".join(f"{k}={v}" for k, v in type_counts.items())
                            print(f"     📋 {file}: {len(chunks)} 个切�?({type_str})")
                        _mark_file_processed(filepath, state, len(chunks))

                    if all_world_chunks:
                        print(f"\n  📐 �?{len(all_world_chunks)} 个世界观切片，开始批量入�?..")
                        _writing_in_progress = True
                        try:
                            file_success = vs.add_story_chunks_batch(all_world_chunks)
                        finally:
                            _writing_in_progress = False
                        print(f"  �?世界观入�? {file_success}/{len(all_world_chunks)}")
                        if file_success > 0:
                            vs.save_backup()
                    else:
                        print("")

                    _save_chunk_state(state)

        elif mode == "9":
            print("")
            print("")
            print("  适用：任意长文本文件，自动识别语义转折点")
            
            filepath = input("  请输入文件路径（回车跳过）：").strip()
            if not filepath or not os.path.exists(filepath):
                print("")
                continue
            
            try:
                with open(filepath, "r", encoding="utf-8") as f:
                    text = f.read().strip()
                
                if not text:
                    print("  ⚠️ 文件为空")
                    continue
                
                print("")
                
                # 语义切片
                from advanced_rag_tools import SemanticChunker
                chunker = SemanticChunker(overlap_size=50, similarity_threshold=0.75)
                chunks = chunker.chunk_by_semantic(text, min_chars=200, max_chars=800)
                
                print("")
                
                # 校验
                validation = chunker.validate_chunks(chunks)
                print(f"  �?有效切片: {validation['valid_count']}/{len(chunks)}")
                print("")
                
                if validation["invalid_chunks"]:
                    print(f"  ⚠️ 无效切片:")
                    for inv in validation["invalid_chunks"][:3]:
                        print(f"    [{inv['index']}] {inv['reason']}")
                
                # 预览
                print("")
                for i, chunk in enumerate(chunks[:3]):
                    print(f"    [{i+1}] {len(chunk['text'])}�? {chunk['text'][:80]}...")
                
                # 入库
                if chunks:
                    choice = input("\n  是否入库�?y/n): ").strip().lower()
                    if choice == "y":
                        _writing_in_progress = True
                        try:
                            success = vs.add_story_chunks_batch(chunks)
                        finally:
                            _writing_in_progress = False
                        print(f"  �?入库成功: {success}/{len(chunks)}")
                        if success > 0:
                            vs.save_backup()
            
            except Exception as e:
                print(f"  �?处理失败: {e}")

        elif mode == "10":
            print("\n  🧠 LLM 驱动分块（自定义 Prompt 按业务规则分块）")
            print("  功能：使�?LLM 理解文档结构，按业务规则智能分块")
            print("")
            
            filepath = input("  请输入文件路径（回车跳过）：").strip()
            if not filepath or not os.path.exists(filepath):
                print("")
                continue
            
            try:
                with open(filepath, "r", encoding="utf-8") as f:
                    text = f.read().strip()
                
                if not text:
                    print("  ⚠️ 文件为空")
                    continue
                
                print("")
                
                # 自定义分块规则
                print("\n  📝 请输入分块规则（回车使用默认规则）：")
                print("")
                rules = input("").strip()
                if not rules:
                    rules = """按主题和语义完整性分块。
不要在同一个块中混合多个无关主题。保持上下文连贯性。"""
                
                # LLM 分块
                from advanced_rag_tools import LLMChunker
                llm_chunker = LLMChunker(model="qwen2.5:7b")
                chunks = llm_chunker.chunk_with_rules(
                    text,
                    rules_prompt=rules,
                    min_chars=200,
                    max_chars=800
                )
                
                print(f"  ✂️ LLM 生成 {len(chunks)} 个块")
                
                # 预览
                print("")
                for i, chunk in enumerate(chunks[:3]):
                    text_preview = chunk.get('text', '')[:80]
                    reason = chunk.get('reason', '')[:50]
                    print("")
                    print(f"        内容: {text_preview}...")
                    if reason:
                        print(f"        原因: {reason}")
                
                # 入库
                if chunks:
                    choice = input("\n  是否入库�?y/n): ").strip().lower()
                    if choice == "y":
                        _writing_in_progress = True
                        try:
                            success = vs.add_story_chunks_batch(chunks)
                        finally:
                            _writing_in_progress = False
                        print(f"  �?入库成功: {success}/{len(chunks)}")
                        if success > 0:
                            vs.save_backup()
            
            except Exception as e:
                print(f"  �?处理失败: {e}")

        elif mode == "11":
            print("\n  🔍 通用搜索 + 网页清洗 + 智能入库")
            print("  功能：多源搜�?�?网页清洗 �?LLM过滤 �?语义切片 �?入库")
            print("  适用：从互联网获取最新信息并入库")
            
            query = input("  请输入搜索查询（回车跳过）：").strip()
            if not query:
                print("")
                continue
            
            try:
                # 端到端处�?                from advanced_rag_tools import AdvancedRAGPipeline
                pipeline = AdvancedRAGPipeline()
                chunks = pipeline.process_query(
                    query,
                    num_results=10,
                    min_chunk_chars=200,
                    max_chunk_chars=800
                )
                
                # 入库
                if chunks:
                    choice = input("\n  是否入库�?y/n): ").strip().lower()
                    if choice == "y":
                        _writing_in_progress = True
                        try:
                            success = vs.add_story_chunks_batch(chunks)
                        finally:
                            _writing_in_progress = False
                        print(f"  �?入库成功: {success}/{len(chunks)}")
                        if success > 0:
                            vs.save_backup()
            
            except Exception as e:
                print(f"  �?处理失败: {e}")
                import traceback
                traceback.print_exc()

        else:
            print("\n  ⚠️ 无效选项，请重新输入")

