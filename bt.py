import json
import os
import time

"""
崩铁AI - 角色对话 Streamlit 应用
LLM 调用统一经 llm_client.py（Ollama 本地 / OpenAI 兼容 API）。
"""

from bt_runtime import (
    build_llm_options,
    chat_once,
    configure_chroma_telemetry,
    configure_compute_env,
    is_connect_error,
    is_cuda_oom,
    load_text_dir,
    stream_chat,
    truncate_text,
)
from config import (
    AVATAR_DIR,
    CHAT_HISTORY_DIR,
    DEFAULT_LLM_MODEL,
    KB_CHAR_SUPPLEMENT_DIR,
    KB_STORY_DIR,
    KB_SYSTEM_DIR,
    MAX_PROMPT_CHARS,
)

configure_compute_env()
configure_chroma_telemetry()

import streamlit as st
import llm_client  # 统一 LLM 客户端（支持 Ollama 本地 + OpenAI 兼容 API）

try:
    from rag_engine import RAGRetriever, VectorStore, get_vector_store as _rag_get_vector_store
    RAG_AVAILABLE = True
except ImportError:
    RAG_AVAILABLE = False

# ==========================
# 配置常量（可通过环境变量覆盖，适配不同部署环境）
# ==========================
PERSONA_DIR = os.environ.get("BT_PERSONA_DIR", KB_CHAR_SUPPLEMENT_DIR)
STORY_DIR = KB_STORY_DIR
WORLD_SETTING_DIR = os.environ.get("BT_WORLD_DIR", KB_SYSTEM_DIR)
DEFAULT_MODEL = DEFAULT_LLM_MODEL
MAX_HISTORY_ROUNDS = 10  # 最多保留最近10轮对话
INPUT_DEBOUNCE_SEC = 1.0  # 输入防抖间隔（秒）
SUMMARY_INTERVAL = 5  # 每5轮对话自动生成一次上下文摘要
HISTORY_SAVE_DIR = CHAT_HISTORY_DIR

# --------------------------
# 角色核心标签配置
# --------------------------
CHARACTER_TAGS = {
    "三月七": ["傲娇", "记仇", "喜欢拍照", "怕麻烦", "说话简短直接", "偶尔毒舌"],
    "丹恒": ["沉默寡言", "冷静理性", "说话简洁", "不喜欢废话", "偶尔吐槽"],
    "姬子": ["优雅从容", "大姐姐气质", "说话温柔但有威严", "喜欢喝咖啡"],
    "银狼": ["中二", "黑客范", "说话带游戏术语", "懒散", "喜欢挑战"],
    "布洛妮娅": ["沉稳", "责任感强", "说话正式", "关心他人但不善表达"],
}

# --------------------------
# 角色回复风格约束
# --------------------------
CHARACTER_STYLE_RULES = {
    "三月七": {
        "max_length": 80,
        "tone_words": ["哼", "才不是", "别误会", "真是的"],
        "style": "简短傲娇，带点小脾气，偶尔用「！」结尾",
        "temperature": 0.7,
    },
    "丹恒": {
        "max_length": 60,
        "tone_words": ["……", "嗯", "随你"],
        "style": "极简冷淡，不超过两句话，偶尔用省略号",
        "temperature": 0.3,
    },
    "姬子": {
        "max_length": 120,
        "tone_words": ["呢", "吧", "嗯~"],
        "style": "温柔优雅，从容不迫，适当用问句引导对话",
        "temperature": 0.5,
    },
    "银狼": {
        "max_length": 80,
        "tone_words": ["GG", "bug", "开挂", "下线"],
        "style": "中二游戏宅，说话带游戏/网络用语，语气懒散",
        "temperature": 0.7,
    },
}

DEFAULT_TEMPERATURE = 0.6


# ==========================
# 对话历史持久化（按角色隔离存储）
# ==========================
def _get_history_file_path(char_name):
    """获取某角色的对话历史文件路径"""
    os.makedirs(HISTORY_SAVE_DIR, exist_ok=True)
    safe_name = char_name.replace("/", "_").replace("\\", "_")
    return os.path.join(HISTORY_SAVE_DIR, f"{safe_name}_history.json")


def save_chat_history(char_name, messages, summary=""):
    """
    将对话历史持久化到本地 JSON 文件（按角色隔离）。
    同时保存上下文摘要。
    """
    try:
        file_path = _get_history_file_path(char_name)
        data = {
            "character": char_name,
            "summary": summary,
            "messages": messages,
        }
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    except Exception as e:
        # 使用 print 而非 st.toast，因为此函数可能在 Streamlit 渲染上下文之外被调用
        print(f"⚠️ 保存对话历史失败：{e}")


def load_chat_history(char_name):
    """
    从本地 JSON 文件加载对话历史（按角色隔离）。
    返回 (messages, summary) 元组。
    """
    try:
        file_path = _get_history_file_path(char_name)
        if os.path.exists(file_path):
            with open(file_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                # 兼容旧格式（纯列表）和新格式（字典）
                if isinstance(data, list):
                    return data, ""
                return data.get("messages", []), data.get("summary", "")
    except (json.JSONDecodeError, Exception):
        pass
    return [], ""


def delete_chat_history(char_name):
    """删除某角色的对话历史文件"""
    try:
        file_path = _get_history_file_path(char_name)
        if os.path.exists(file_path):
            os.remove(file_path)
    except Exception:
        pass


# ==========================
# 缓存加载本地数据（细化异常处理）
# ==========================

# ⚠️ 关键修复：用 @st.cache_resource 缓存 ChromaDB 客户端，
# 防止 Streamlit 每次 rerun 都创建新 PersistentClient 导致索引损坏
# 🔧 使用 rag_engine 的全局单例 get_vector_store()，避免绕过进程锁
@st.cache_resource(show_spinner="正在初始化向量数据库...")
def _get_cached_vector_store():
    """获取全局唯一的 VectorStore 实例（跨 Streamlit rerun 复用）"""
    vs = _rag_get_vector_store()
    # ℹ️ ChromaDB 1.5.x：__init__ 内已通过 _safe_get_or_create_collection 自动处理
    # backfill 错误和索引重建，这里无需再 validate_hnsw_index()。
    # 在 bt.py 调用 validate_hnsw_index() 会触发 query() → backfill → 报错
    # 被误判为"索引损坏"导致 rag_enabled=False 显示全文模式。

    # 🛡️ 补强 Streamlit 关闭保护：
    # Streamlit 关窗口/Ctrl+C 时会发 SIGTERM，atexit 不保证执行。
    # 注册信号处理器，确保进程被信号终止时也能 flush HNSW + 释放锁。
    import signal, sys

    def _signal_close(signum, frame):
        try:
            vs.close()
        except Exception:
            pass
        sys.exit(0)

    try:
        signal.signal(signal.SIGTERM, _signal_close)
        signal.signal(signal.SIGINT, _signal_close)
    except (OSError, ValueError):
        # 在子线程中注册信号会失败，忽略即可（主线程的 atexit 仍然有效）
        pass

    return vs


@st.cache_data(show_spinner="正在加载角色人设...")
def load_all_characters(persona_dir):
    """缓存加载角色人设（崩铁知识库 Markdown）。对白由 RAG 从剧情库检索。"""
    char_personas = {}
    load_errors = []

    if not os.path.exists(persona_dir):
        return {}, [f"路径不存在：{persona_dir}"]

    try:
        file_list = os.listdir(persona_dir)
    except PermissionError:
        return {}, [f"权限不足，无法访问目录：{persona_dir}"]
    except Exception as e:
        return {}, [f"读取目录失败：{e}"]

    for file in file_list:
        if not file.endswith("_人设.txt"):
            continue

        char_name = file.replace("_人设.txt", "")
        file_path = os.path.join(persona_dir, file)

        try:
            with open(file_path, "r", encoding="utf-8") as f:
                content = f.read()
        except UnicodeDecodeError:
            load_errors.append(f"⚠️ 「{char_name}」编码错误（请确保文件为UTF-8编码）")
            continue
        except PermissionError:
            load_errors.append(f"⚠️ 「{char_name}」权限不足，无法读取")
            continue
        except Exception as e:
            load_errors.append(f"⚠️ 「{char_name}」加载失败：{e}")
            continue

        # 空文件跳过，避免模型拿到空 prompt 导致 OOC
        if not content.strip():
            load_errors.append(f"⚠️ 「{char_name}」人设文件为空，已跳过")
            continue

        char_personas[char_name] = content

    return char_personas, load_errors


@st.cache_data(show_spinner="正在加载世界观设定...")
def load_world_setting(world_dir):
    """缓存加载世界观设定（加载整个目录下的所有txt文件）"""
    return load_text_dir(world_dir)


@st.cache_data(show_spinner="正在获取可用模型列表...", ttl=30)
def get_available_models():
    """获取可用模型列表（本地 Ollama 或 API 模型，自动感知当前后端）"""
    return llm_client.list_models(filter_embedding=True)


# ==========================
# 上下文摘要生成
# ==========================
def generate_context_summary(char_name, messages, model_name):
    """
    每5轮对话自动生成一次上下文摘要。
    减少长对话的 token 消耗，同时强化上下文关联。
    """
    if len(messages) < 2:
        return ""

    # 提取需要摘要的对话内容
    summary_content = ""
    for msg in messages:
        role_name = char_name if msg["role"] == "assistant" else "用户"
        summary_content += f"{role_name}：{msg['content']}\n"

    try:
        return chat_once(
            llm_client,
            model=model_name,
            messages=[{
                "role": "system",
                "content": "你是一个对话摘要助手。请用简洁的第三人称描述以下对话的核心内容，保留关键信息点、情感态度和重要细节。摘要不超过150字。"
            }, {
                "role": "user",
                "content": f"请摘要以下对话：\n{summary_content}"
            }],
            temperature=0.3,
        )
    except Exception:
        pass

    return ""


def should_generate_summary(messages):
    """判断是否应该生成摘要（每 SUMMARY_INTERVAL 轮触发一次）"""
    # 计算完整轮数
    rounds = sum(1 for m in messages if m["role"] == "user")
    return rounds > 0 and rounds % SUMMARY_INTERVAL == 0


# ==========================
# 结构化消息构建
# ==========================
def _truncate_system_content(content, label="系统提示词"):
    """截断过长的 system 内容，防止 KV cache OOM"""
    return truncate_text(content, MAX_PROMPT_CHARS, label)


def build_structured_messages(system_prompt, persona_reminder, char_name, trimmed_history, context_summary=""):
    """
    构建结构化消息列表，让模型明确知道"谁在说话"。
    消息结构：[系统提示词] -> [上下文摘要(如有)] -> [人设摘要] -> [结构化历史]
    """
    messages = [
        {"role": "system", "content": _truncate_system_content(system_prompt, "系统提示词")},
    ]

    # 插入上下文摘要（如果有）
    if context_summary:
        messages.append({
            "role": "system",
            "content": f"【之前对话的摘要】以下是之前对话的关键信息，请记住：\n{context_summary}"
        })

    # 插入人设提醒
    messages.append({
        "role": "system",
        "content": persona_reminder,
    })

    # 构建结构化历史消息（标注角色名）
    for msg in trimmed_history:
        if msg["role"] == "user":
            messages.append({
                "role": "user",
                "content": msg["content"],
            })
        elif msg["role"] == "assistant":
            # 给 assistant 消息标注角色名，强化"谁在说话"的上下文
            messages.append({
                "role": "assistant",
                "content": msg["content"],
                # Ollama 兼容 name 字段，帮助模型理解身份
            })

    return messages


# ==========================
# SessionState 安全初始化与管理
# ==========================
def init_session_state():
    """安全初始化所有 session_state 字段"""
    defaults = {
        "messages": [],
        "current_character": None,
        "last_send_time": 0,
        "is_generating": False,
        "context_summary": "",  # 当前角色的对话摘要
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def switch_character(new_char):
    """
    安全切换角色（按角色隔离存储，切回可恢复）：
    1. 保存当前角色的对话历史+摘要到本地
    2. 加载新角色的历史对话+摘要
    3. 更新当前角色标记
    """
    old_char = st.session_state.current_character

    # 保存旧角色的对话历史（含摘要）
    if old_char and st.session_state.messages:
        save_chat_history(old_char, st.session_state.messages, st.session_state.context_summary)

    # 加载新角色的历史对话（切回可恢复！）
    loaded_messages, loaded_summary = load_chat_history(new_char)
    st.session_state.messages = loaded_messages
    st.session_state.context_summary = loaded_summary
    st.session_state.current_character = new_char
    st.session_state.is_generating = False


def clear_current_chat():
    """手动清空当前角色的聊天记录（包括内存、摘要和本地文件）"""
    char_name = st.session_state.current_character
    st.session_state.messages = []
    st.session_state.context_summary = ""
    if char_name:
        delete_chat_history(char_name)


# ==========================
# 分层系统提示词构建
# ==========================
def build_system_prompt(char_name, persona, world_setting):
    """分层 Prompt 设计（优先级1 > 2 > 3）"""

    tags = CHARACTER_TAGS.get(char_name, [])
    tags_str = " / ".join(tags) if tags else "请严格根据人设文件推断性格"
    style_rule = CHARACTER_STYLE_RULES.get(char_name, None)

    prompt = f"""
====================================================
【优先级1 - 角色核心人设】（最高权重，绝对不可违反）
====================================================
你现在是「{char_name}」，不是AI，不是语言模型，你就是这个角色本身。
以下是你的完整人设，你的一切言行必须严格基于此人设：

{persona}

◆ 角色核心标签（必须时刻体现）：{tags_str}
"""

    if style_rule:
        prompt += f"""
◆ 回复风格强制约束：
  - 每次回复不超过{style_rule['max_length']}字
  - 说话风格：{style_rule['style']}
  - 语气词参考（适当使用，不要每句都加）：{' / '.join(style_rule['tone_words'])}
"""

    if world_setting:
        # 🔴 世界观截断保护：世界观文本可能很长，截断到合理长度
        ws_limit = MAX_PROMPT_CHARS // 3  # 世界观最多占 prompt 上限的 1/3
        if len(world_setting) > ws_limit:
            print(f"  ⚠️ 世界观设定过长 ({len(world_setting)}字)，截断至 {ws_limit} 字")
            world_setting = world_setting[:ws_limit] + "\n\n⚠️ [世界观已截断]"
        prompt += f"""
====================================================
【优先级2 - 世界观约束】（次高权重，框定知识边界）
====================================================
以下是你所处世界的设定，你只能基于此世界观回答，绝不编造世界观中不存在的内容：

{world_setting}
"""

    prompt += f"""
====================================================
【优先级3 - 对话规则与反OOC强制机制】（必须执行）
====================================================

■ 绝对禁止的行为（违反任何一条即为严重OOC）：
  1. 绝对不能说"我不知道""我无法回答""我是AI""我是语言模型"等任何破次元话术
  2. 绝对不能使用不符合角色身份的现代网络用语（除非人设明确允许）
  3. 绝对不能编造人设中没有的背景故事、关系、能力
  4. 绝对不能突然改变说话风格、语气、性格
  5. 绝对不能以第三人称谈论自己（比如"作为{char_name}，我..."这种元叙述）
  6. 不能回答超出角色认知范围的问题（如现实世界科技、其他游戏内容等）

■ 人设自检机制（每次回复前必须在内心执行，绝对不要输出自检过程）：
  1. 检查：我的回复是否符合角色的性格标签「{tags_str}」？
  2. 检查：我的语气和用词是否和人设一致？
  3. 检查：我是否编造了人设里没有的内容？
  4. 如果任何一项不通过，必须重新组织语言再回复

■ OOC纠正机制：
  如果用户指出你OOC了（脱离角色），你必须：
  1. 用符合角色性格的方式表示歉意（不是跳出角色道歉）
  2. 立刻按照正确的人设重新回复

■ 对话连贯性规则：
  1. 记住之前的对话内容，回答要前后一致
  2. 如果用户提到之前聊过的内容，要能自然接上
  3. 不能自相矛盾，不能遗忘之前说过的话

■ 遇到无法回答的问题时：
  不要说"我不知道"，而是用角色自身的方式回避或转移话题。
"""

    return prompt


def build_rag_system_prompt(char_name, rag_context, user_message):
    """
    RAG 模式下的精简 Prompt（总参考文本 ≤ 800字）
    使用检索到的切片代替完整人设，大幅减少 token 消耗
    """
    tags = CHARACTER_TAGS.get(char_name, [])
    tags_str = " / ".join(tags) if tags else "请根据参考资料推断性格"
    style_rule = CHARACTER_STYLE_RULES.get(char_name, None)

    prompt = f"""你现在是「{char_name}」，不是AI，你就是这个角色本身。
以下是与当前对话相关的角色参考资料（由RAG检索匹配）：

{_truncate_system_content(rag_context, "RAG检索上下文")}

◆ 角色核心标签：{tags_str}
"""
    if style_rule:
        prompt += f"""◆ 回复约束：每次不超过{style_rule['max_length']}字，风格={style_rule['style']}
  语气词参考：{' / '.join(style_rule['tone_words'])}
"""

    prompt += f"""
■ 强制规则：
  1. 严格基于上方参考资料扮演角色，不编造人设中没有的内容
  2. 不能说"我不知道""我是AI"等破次元话术
  3. 不能突然改变说话风格或性格
  4. 遇到无法回答的问题，用角色方式回避或转移话题
  5. 回复要前后一致，记住之前的对话
"""
    return prompt



def build_persona_reminder(char_name):
    """构建人设摘要提醒"""
    tags = CHARACTER_TAGS.get(char_name, [])
    style_rule = CHARACTER_STYLE_RULES.get(char_name, None)

    reminder = f"【人设提醒 - 请严格遵守】你是{char_name}。"
    if tags:
        reminder += f"核心性格：{' / '.join(tags)}。"
    if style_rule:
        reminder += f"回复要求：{style_rule['style']}，不超过{style_rule['max_length']}字。"
    reminder += "绝对不能OOC，不能说'我不知道'或暴露AI身份。"
    return reminder


def get_trimmed_history(messages, max_rounds=MAX_HISTORY_ROUNDS):
    """限制对话历史长度，只保留最近N轮"""
    if not messages:
        return []

    pairs = []
    i = 0
    while i < len(messages):
        if messages[i]["role"] == "user":
            pair = [messages[i]]
            if i + 1 < len(messages) and messages[i + 1]["role"] == "assistant":
                pair.append(messages[i + 1])
                i += 2
            else:
                i += 1
            pairs.append(pair)
        else:
            i += 1

    recent_pairs = pairs[-max_rounds:]
    trimmed = []
    for pair in recent_pairs:
        trimmed.extend(pair)
    return trimmed


def get_character_temperature(char_name):
    """获取角色专属 temperature"""
    style_rule = CHARACTER_STYLE_RULES.get(char_name, None)
    if style_rule and "temperature" in style_rule:
        return style_rule["temperature"]
    return DEFAULT_TEMPERATURE


def check_input_debounce():
    """输入防抖"""
    current_time = time.time()
    last_send_time = st.session_state.get("last_send_time", 0)
    if current_time - last_send_time < INPUT_DEBOUNCE_SEC:
        return False
    st.session_state.last_send_time = current_time
    return True


def get_avatar_path(char_name):
    """
    获取角色头像路径，支持 .png 和 .jpg 格式。
    查找顺序：角色名.png -> 角色名.jpg
    如果找不到则返回 None（Streamlit 会显示默认头像）。
    """
    for ext in (".png", ".jpg"):
        path = os.path.join(AVATAR_DIR, f"{char_name}{ext}")
        if os.path.exists(path):
            return path
    return None


# ==========================
# 页面初始化
# ==========================
st.set_page_config(page_title="崩坏：星穹铁道 - 角色对话", page_icon="🌟")
st.title("🌟 崩坏：星穹铁道 · 角色对话")

# 初始化 session_state
init_session_state()

# 缓存加载数据（细化错误处理）
char_personas, persona_errors = load_all_characters(PERSONA_DIR)
world_setting, world_error = load_world_setting(WORLD_SETTING_DIR)
all_characters = list(char_personas.keys())

# ==========================
# 侧边栏配置
# ==========================
with st.sidebar:
    st.header("⚙️ 模型配置")

    available_models = get_available_models()
    default_idx = 0
    if DEFAULT_MODEL in available_models:
        default_idx = available_models.index(DEFAULT_MODEL)
    selected_model = st.selectbox(
        "选择模型", available_models, index=default_idx,
        help="3B模型速度快适合RAG模式，7B模型质量高但较慢"
    )
    st.caption(f"当前：`{selected_model}`")

    st.markdown("---")
    st.subheader("🎛️ 参数微调")
    temp_offset = st.slider(
        "Temperature 偏移", -0.3, 0.3, 0.0, 0.05,
        help="在角色默认temperature基础上微调。负值=更贴合人设，正值=更放飞"
    )
    top_p = st.slider(
        "Top-P (核采样)", 0.1, 1.0, 0.9, 0.05,
        help="控制回复多样性，值越低回复越集中"
    )

    st.markdown("---")
    st.subheader("💬 对话管理")
    if st.button("🗑️ 清空当前聊天记录", help="清空当前角色的所有对话历史"):
        clear_current_chat()
        st.toast("✅ 聊天记录已清空！", icon="✅")
        st.rerun()

    st.markdown("---")
    st.subheader("🌐 LLM 后端")
    _backend = llm_client.get_current_backend()
    _backend_label = "🖥️ 本地 Ollama" if _backend == "local" else "☁️ API (" + llm_client.API_DEFAULT_MODEL + ")"
    st.caption(f"当前后端：**{_backend_label}**")
    _force = st.radio(
        "后端切换",
        options=["auto", "local", "api"],
        index=["auto", "local", "api"].index(llm_client.LLM_BACKEND),
        horizontal=True,
        help="auto=Ollama优先，不可用时自动降级API；local=强制本地；api=强制API",
        key="llm_backend_radio",
    )
    if _force != llm_client.LLM_BACKEND:
        llm_client.LLM_BACKEND = _force
        llm_client.reset_ollama_probe()
        get_available_models.clear()  # 清除模型列表缓存
        st.rerun()

    st.markdown("---")
    st.subheader("📂 数据管理")

    # RAG 模式开关
    if RAG_AVAILABLE:
        rag_enabled = st.toggle("🔍 启用 RAG 模式", value=True,
                                help="开启后使用向量检索精准匹配角色数据，大幅减少显存消耗")
        if rag_enabled:
            try:
                vs = _get_cached_vector_store()
                stats = vs.get_stats()
                if stats["character_chunks"] > 0:
                    story_info = f", {stats['story_chunks']}个剧情切片" if stats.get("story_chunks", 0) > 0 else ""
                    st.caption(f"✅ RAG就绪：{stats['character_chunks']}个角色切片{story_info}")
                else:
                    st.caption("⚠️ 向量库为空，请先运行 chunk_data.py 入库")
                    rag_enabled = False
            except Exception as e:
                error_str = str(e).lower()
                # backfill 错误是 ChromaDB 1.5.x 启动时的正常自愈过程，不是真正的索引损坏
                # _safe_get_or_create_collection 会自动处理，这里不应误判为失败
                if "backfill" in error_str or ("hnsw" in error_str and "index" in error_str and "backfill" not in error_str):
                    st.caption("⚠️ 向量索引损坏，正在自动修复（可能需要重新入库）")
                    st.caption(f"错误详情：`{type(e).__name__}: {e}`")
                    st.caption("💡 修复方法：运行 `python chunk_data.py` 重新切片入库")
                else:
                    st.caption(f"⚠️ RAG初始化失败，已回退到全文模式")
                    st.caption(f"错误详情：`{type(e).__name__}: {e}`")
                rag_enabled = False
    else:
        rag_enabled = False
        st.caption("ℹ️ RAG模块未安装(pip install chromadb)")

    st.caption(f"人设目录：`{PERSONA_DIR}`")
    st.caption(f"剧情库：`{STORY_DIR}`（对白检索来源）")
    st.caption(f"世界观目录：`{WORLD_SETTING_DIR}`")
    st.caption(f"角色头像：`{AVATAR_DIR}`")
    st.caption(f"历史存储：`{HISTORY_SAVE_DIR}`")

    # 显示加载错误信息
    if persona_errors:
        with st.expander("⚠️ 加载提示", expanded=False):
            for err in persona_errors:
                st.warning(err)
    if world_error:
        st.caption(f"⚠️ {world_error}")

    if st.button("🔄 重新加载数据", help="人设文件修改后点击此按钮重新加载"):
        load_all_characters.clear()
        load_world_setting.clear()
        st.rerun()

# ==========================
# 角色选择（完善的边界处理）
# ==========================
if not all_characters:
    st.error("❌ 未找到任何角色人设文件！")
    st.info(f"""
**请检查以下事项：**
1. 人设目录是否存在：`{PERSONA_DIR}`
2. 目录中是否有 `角色名_人设.txt` 格式的文件（且内容不为空）
3. 文件编码是否为 UTF-8
4. 如需更改路径，设置环境变量 `BT_PERSONA_DIR`

**目录结构示例：**
```
{PERSONA_DIR}
├── 三月七_人设.txt
├── 丹恒_人设.txt
└── 姬子_人设.txt
```
""")
    if persona_errors:
        st.warning("具体错误信息：")
        for err in persona_errors:
            st.write(f"  - {err}")
    st.stop()

selected_char = st.selectbox("选择你要聊天的NPC", all_characters)

# 角色切换处理（按角色隔离存储，切回可恢复）
if selected_char != st.session_state.current_character:
    switch_character(selected_char)
    st.rerun()

# ==========================
# 构建提示词 & 计算参数
# ==========================
persona = char_personas[selected_char]
# 非 RAG 模式下预构建完整 system_prompt
if not rag_enabled:
    system_prompt = build_system_prompt(selected_char, persona, world_setting)
char_temp = get_character_temperature(selected_char)
final_temp = max(0.0, min(1.0, char_temp + temp_offset))

# ==========================
# 渲染聊天窗口
# ==========================
for msg in st.session_state.messages:
    if msg["role"] == "user":
        with st.chat_message("user"):
            st.markdown(msg["content"])
    elif msg["role"] == "assistant":
        with st.chat_message("assistant", avatar=get_avatar_path(selected_char)):
            st.markdown(msg["content"])

# ==========================
# 处理用户输入和生成回复
# ==========================
if prompt := st.chat_input(f"和{selected_char}说点什么..."):

    # 防止正在生成时重复触发
    if st.session_state.is_generating:
        st.toast("⏳ 正在生成回复中，请稍候...", icon="⏳")
        st.stop()

    # 输入防抖检查
    if not check_input_debounce():
        st.toast("⏳ 发送太快了，请稍等一下...", icon="⏳")
        st.stop()

    st.session_state.is_generating = True

    # 1. 显示用户消息
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # 2. 调用大模型生成回复（带完整容错）
    with st.chat_message("assistant", avatar=get_avatar_path(selected_char)):
        message_placeholder = st.empty()
        full_response = ""
        stream_interrupted = False

        # 裁剪对话历史
        trimmed_history = get_trimmed_history(st.session_state.messages)
        persona_reminder = build_persona_reminder(selected_char)

        # RAG 模式：检索相关切片构建精简 prompt
        if rag_enabled:
            vs = _get_cached_vector_store()
            retriever = RAGRetriever(vs)
            rag_parts, rag_chars = retriever.retrieve_for_chat(
                character=selected_char,
                user_message=prompt,
                all_characters=all_characters,  # 传入角色列表用于关系检测
            )
            rag_context = RAGRetriever.format_context(rag_parts)
            current_system_prompt = build_rag_system_prompt(
                selected_char, rag_context, prompt
            )

            # 🐛 调试面板：显示 RAG 检索结果
            with st.expander("🔍 RAG 调试信息（检索到的切片）", expanded=False):
                st.caption(f"当前角色：{selected_char} | 用户输入：{prompt}")
                # 检测到的提及角色
                mentioned = retriever._detect_mentioned_characters(
                    prompt, selected_char, all_characters
                )
                if mentioned:
                    st.success(f"✅ 检测到提及角色：{mentioned}")
                else:
                    st.warning("⚠️ 未检测到提及其他角色（关系注入未触发）")
                st.caption(f"已知角色列表：{all_characters}")

                # 显示每个检索到的切片
                if rag_parts:
                    for i, (label, text) in enumerate(rag_parts):
                        st.markdown(f"**切片{i+1} {label}** ({len(text)}字)")
                        st.code(text[:300] + ("..." if len(text) > 300 else ""), language=None)
                else:
                    st.error("❌ 未检索到任何切片！")

                st.caption(f"总上下文字数：{rag_chars}")
        else:
            current_system_prompt = system_prompt

        # 构建结构化消息（标注角色、插入摘要）
        messages = build_structured_messages(
            system_prompt=current_system_prompt,
            persona_reminder=persona_reminder,
            char_name=selected_char,
            trimmed_history=trimmed_history,
            context_summary=st.session_state.context_summary,
        )

        ollama_options = build_llm_options(temperature=final_temp, top_p=top_p)

        try:
            def _on_chunk(partial, _chunk):
                message_placeholder.markdown(partial + "▌")

            full_response, stream_interrupted = stream_chat(
                llm_client,
                model=selected_model,
                messages=messages,
                options=ollama_options,
                on_chunk=_on_chunk,
            )
            message_placeholder.markdown(full_response)

        except Exception as e:
            err_str = str(getattr(e, 'error', str(e)))

            # 流式中断：保留已生成的部分内容
            if full_response:
                stream_interrupted = True
                message_placeholder.markdown(full_response + "\n\n⚠️ *（回复未完成，响应中断）*")
            else:
                message_placeholder.empty()
                if is_cuda_oom(e):
                    st.error(
                        f"❌ GPU 显存不足，CPU 模式也失败：{err_str}\n\n"
                        "💡 解决方法：\n"
                        "1. 关闭其他占显存的程序\n"
                        "2. 设置环境变量 `$env:BT_OLLAMA_NUM_GPU = \"0\"` 强制 CPU 模式\n"
                        "3. 换用更小的模型（如 qwen2.5:1.5b）\n"
                        "4. 侧边栏切换后端到 **API 模式** 使用云端模型"
                    )
                elif is_connect_error(e):
                    _backend_now = llm_client.get_current_backend()
                    if _backend_now == "local":
                        st.error(
                            "❌ 无法连接到 Ollama 服务！\n\n"
                            "请确保 Ollama 已启动，或在侧边栏切换后端到 **API 模式**。\n"
                            "1. 运行 `ollama serve` 启动本地服务\n"
                            "2. 或侧边栏 → LLM 后端 → 选择 **api**"
                        )
                        # Ollama 连接失败，重置探测缓存（下次自动降级）
                        llm_client.reset_ollama_probe()
                    else:
                        st.error(f"❌ API 连接失败：{err_str}\n\n请检查 API Key 和网络连接。")
                else:
                    st.error(f"❌ 发生未知错误：{type(e).__name__}: {err_str}\n\n请检查服务状态。")

    # 3. 存入历史（即使中断也保留已生成的部分）
    if full_response:
        # 中断的回复加标记，方便用户识别
        content_to_save = full_response
        if stream_interrupted:
            content_to_save += "（未完成）"
        st.session_state.messages.append({"role": "assistant", "content": content_to_save})

        # 判断是否需要生成上下文摘要（每5轮自动触发）
        if should_generate_summary(st.session_state.messages):
            with st.spinner("正在生成对话摘要..."):
                new_summary = generate_context_summary(
                    selected_char, st.session_state.messages, selected_model
                )
                if new_summary:
                    st.session_state.context_summary = new_summary
        # 持久化到本地
        save_chat_history(selected_char, st.session_state.messages, st.session_state.context_summary)

    # 解除生成锁定
    st.session_state.is_generating = False
