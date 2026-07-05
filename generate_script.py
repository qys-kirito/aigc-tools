"""
崩铁AI - 剧情/台词批量生成脚本
================================
功能：给定角色人设 + 场景/剧情背景 + 文案要求 → AI主动产出完整剧情、独白、对话、互动台词
输出：生成内容保存到 config.GENERATED_CONTENT_DIR（默认 {知识库}/_rag数据/生成内容/）

适用场景：
  - 生成 NPC 日常独白、口头禅
  - 生成一段剧情里的多角色对话
  - 生成支线剧情文案、角色小故事
  - 批量产出不同场景下的 NPC 台词

使用方式：
  直接运行此脚本，按提示输入即可（或修改底部的任务配置批量生成）
  python generate_script.py

LLM 调用统一经 llm_client.py（Ollama 本地 / OpenAI 兼容 API，环境变量 LLM_BACKEND 切换）。
"""

import os
import time
from datetime import datetime

from bt_runtime import (
    chat_once,
    clamp_prompt,
    configure_chroma_telemetry,
    configure_compute_env,
    is_connect_error,
    load_persona_file,
    load_text_dir,
    list_persona_characters,
)
from config import (
    DEFAULT_LLM_MODEL,
    GENERATED_CONTENT_DIR,
    PERSONA_DIR,
    SCRIPT_MAX_PROMPT_CHARS,
    WORLD_DIR,
)

configure_compute_env()
configure_chroma_telemetry()

try:
    import llm_client
except ImportError:
    print("❌ 请先确保 llm_client.py 与本脚本在同一目录")
    exit(1)

# RAG 引擎导入
try:
    from rag_engine import get_retriever, RAGRetriever, get_vector_store
    RAG_AVAILABLE = True
except ImportError:
    RAG_AVAILABLE = False

# ==========================
# 配置
# ==========================
WORLD_SETTING_DIR = os.environ.get("BT_WORLD_DIR", WORLD_DIR)
OUTPUT_DIR = os.environ.get("BT_OUTPUT_DIR", GENERATED_CONTENT_DIR)
MODEL_NAME = DEFAULT_LLM_MODEL
MAX_PROMPT_CHARS = SCRIPT_MAX_PROMPT_CHARS

# RAG 模式（自动检测向量库是否就绪）
USE_RAG = False  # 在 interactive_mode 中动态设置


# ==========================
# 生成类型枚举
# ==========================
class GenerateType:
    MONOLOGUE = "独白"          # NPC日常独白、口头禅
    DIALOGUE = "多角色对话"     # 多角色剧情对话
    STORY = "剧情文案"          # 支线剧情、角色小故事
    BATCH_LINES = "批量台词"   # 不同场景下的NPC台词


# ==========================
# 加载数据
# ==========================
def load_persona(char_name):
    """加载指定角色的人设（支持爬虫生成的文件格式）"""
    content, path_or_err = load_persona_file(PERSONA_DIR, char_name)
    if not content:
        print(f"  ⚠️ 角色「{char_name}」人设文件不存在")
        if path_or_err:
            print(f"     {path_or_err}")
        print(f"     请先运行 crawler.py 爬取角色数据，或手动放置文件到：")
        print(f"     {PERSONA_DIR}{char_name}_人设.txt")
        return None

    print(f"  ✅ 已加载人设：{path_or_err}")
    return content


def load_world_setting():
    """加载世界观设定（加载整个目录下所有txt文件）"""
    text, _ = load_text_dir(WORLD_SETTING_DIR)
    return text or ""


def list_available_characters():
    """列出所有可用角色（基于角色人设文件夹）"""
    return list_persona_characters(PERSONA_DIR)


# ==========================
# Prompt 构建器（核心）
# ==========================
def build_monologue_prompt(char_name, persona, world_setting, scene, requirements):
    """构建独白/口头禅生成 Prompt"""
    return f"""你是一个专业的游戏文案写手。现在需要你严格按照以下角色人设，为角色「{char_name}」生成独白/口头禅台词。

【角色人设】（必须严格遵守，不得偏离）
{char_name}的人设信息如下，生成内容只能基于这些信息，不可自行补充或编造：
{persona}

{"【世界观背景】" + chr(10) + world_setting + chr(10) if world_setting else ""}
【当前场景设定】
{scene}

【文案要求】
{requirements}

【输出规则】（必须全部遵守）
1. 【最重要】每条台词必须严格符合上方人设中{char_name}的性格、口头禅、说话方式，不得偏离
2. 【禁止】不能编造人设中没有的背景、关系、经历或设定
3. 台词要有鲜明的角色特色，让人一看就能判断是「{char_name}」说的，而非其他角色
4. 按要求格式输出，每条台词单独一行，不加序号前缀
5. 不要加任何解释、标注或说明，直接输出台词内容本身

【few-shot 示例】（仅作格式参考，内容须基于{char_name}人设重新创作）
例：（日常独白）「今天天气真不错，要是有人陪就更好了……才不是在说你呢！」
例：（情绪独白）「哼，谁要担心你了，只是……算了，反正你也不会懂的。」

请严格基于{char_name}的人设开始生成："""


def build_dialogue_prompt(characters_info, world_setting, scene, requirements):
    """构建多角色对话生成 Prompt"""
    chars_text = ""
    for name, persona in characters_info.items():
        chars_text += f"\n■ {name}：\n{persona}\n"

    return f"""你是一个专业的游戏剧情编剧。现在需要你严格按照以下每个角色的人设，生成一段自然的多角色对话。

【参与角色人设】（每个角色必须严格遵守各自人设，不得混淆）
{chars_text}

{"【世界观背景】" + chr(10) + world_setting + chr(10) if world_setting else ""}
【场景/剧情背景】
{scene}

【文案要求】
{requirements}

【输出规则】（必须全部遵守）
1. 【最重要】每个角色的台词必须100%符合其自身人设的性格、口气、习惯用语，绝不能把A角色的说话方式用到B角色身上
2. 【禁止】不能编造任何人设中没有提及的背景、关系或经历
3. 对话要自然流畅，有真实的互动感和情绪流动，不能像各自的独白简单拼凑
4. 输出格式严格为「角色名：台词内容」，每条一行，不加任何旁白或说明
5. 对话要体现角色之间真实的性格碰撞和互动张力
6. 每个角色的发言比例应相对均衡，不能某个角色几乎没有台词

【few-shot 格式示例】（仅作格式参考，内容须基于上方人设重新创作）
角色A：（符合A性格的话语）
角色B：（符合B性格的回应）
角色A：（推进对话的内容）

请严格基于上方各角色人设开始生成对话："""


def build_story_prompt(char_name, persona, world_setting, scene, requirements):
    """构建剧情文案/角色小故事 Prompt"""
    return f"""你是一个专业的游戏叙事设计师。现在需要你严格基于「{char_name}」的人设，撰写一段剧情文案/小故事。

【主角人设】（必须严格遵守，是创作的唯一依据）
以下是{char_name}的详细人设，所有内容只能基于此创作，不可自行补充设定：
{persona}

{"【世界观背景】" + chr(10) + world_setting + chr(10) if world_setting else ""}
【剧情背景/场景】
{scene}

【文案要求】
{requirements}

【输出规则】（必须全部遵守）
1. 【最重要】文案内容必须100%基于上方人设和世界观，绝不可编造任何设定外的内容
2. 叙事风格必须高度贴合{char_name}的角色气质——角色的个性要渗透到叙述的每一句话中
3. 如果包含对话，对话部分用「」标注，且对话内容必须符合{char_name}的说话方式
4. 故事结构要有起承转合，情感变化要自然真实，有代入感
5. 直接输出文案正文，不加任何标题、解释或说明

【few-shot 结构示例】（仅作结构参考，内容须基于{char_name}人设重新创作）
（起）背景铺垫，带出角色所处情境...
（承）事件展开，角色的反应符合其性格...
（转）情感转折或冲突，体现角色内心...
（合）收尾，留有余韵...

请严格基于{char_name}的人设开始撰写："""


def build_batch_lines_prompt(char_name, persona, world_setting, scenes, requirements):
    """构建批量台词生成 Prompt"""
    scenes_text = "\n".join([f"  {i+1}. {s}" for i, s in enumerate(scenes)])

    return f"""你是一个专业的游戏台词设计师。现在需要你严格按照「{char_name}」的人设，为其在不同场景下生成台词。

【角色人设】（必须严格遵守，是台词创作的唯一依据）
以下是{char_name}的详细人设，台词必须完全基于此，不可编造：
{persona}

{"【世界观背景】" + chr(10) + world_setting + chr(10) if world_setting else ""}
【需要生成台词的场景列表】
{scenes_text}

【文案要求】
{requirements}

【输出规则】（必须全部遵守）
1. 【最重要】每条台词必须100%符合{char_name}的性格、惯用语气和说话方式，读起来就像是这个角色本人说的
2. 【禁止】不能编造人设之外的内容，不能让角色说出与其人设矛盾的话
3. 输出格式严格为「【场景N：场景名称】」开头，台词内容紧跟其后，每条台词单独一行
4. 不同场景的台词必须有明显区分度，体现出不同情境下{char_name}不同的情绪状态
5. 不要加任何解释说明，只输出台词内容

【few-shot 格式示例】（仅作格式参考，内容须基于{char_name}人设重新创作）
【场景1：战斗胜利时】（符合角色性格的胜利台词）
（同场景第二条台词，风格略有变化）
【场景2：受伤时】（符合角色性格的受伤台词）

请严格基于{char_name}的人设开始生成："""


# ==========================
# RAG 模式 Prompt 构建（精简版，适配 6G 显存）
# ==========================
def build_rag_prompt(char_name, rag_context, scene, requirements, gen_type="独白"):
    """RAG 模式下使用检索切片构建精简 Prompt"""
    return f"""你是一个专业的游戏文案写手。现在需要你严格基于以下检索到的角色资料，为「{char_name}」生成{gen_type}。

【角色资料】（必须严格遵守，是创作的唯一依据）
以下是通过RAG检索到的「{char_name}」相关资料，生成内容只能基于这些信息，不可自行补充或编造：

{rag_context}

【当前场景设定】
{scene}

【文案要求】
{requirements}

【输出规则】（必须全部遵守）
1. 【最重要】严格基于上方角色资料创作，不编造任何资料中没有提及的内容
2. 台词/文案必须高度符合「{char_name}」的性格、语气、惯用表达方式
3. 【禁止】不能让角色说出与其人设相矛盾或不符合其风格的内容
4. 直接输出内容本身，不加任何解释、标注或说明

请严格基于上方角色资料开始生成："""


def load_persona_rag(char_name, scene_context=""):
    """RAG 模式加载角色数据（检索相关切片代替全文）"""
    if not RAG_AVAILABLE or not USE_RAG:
        return load_persona(char_name)

    try:
        retriever = get_retriever()
        # 用场景描述作为检索 query
        query = scene_context if scene_context else f"{char_name} 角色对话"
        parts, total_chars = retriever.retrieve_for_chat(
            character=char_name,
            user_message=query,
            max_chars=800,
        )
        if parts:
            context = RAGRetriever.format_context(parts)
            print(f"  🔍 RAG 检索到 {len(parts)} 个切片（{total_chars}字）")
            return context
        else:
            print(f"  ⚠️ RAG 未找到 {char_name} 的切片，回退全文模式")
            return load_persona(char_name)
    except Exception as e:
        print(f"  ⚠️ RAG 检索异常: {e}，回退全文模式")
        return load_persona(char_name)


def load_world_setting_rag(scene_context=""):
    """RAG 模式加载世界观（检索相关切片代替全文）"""
    if not RAG_AVAILABLE or not USE_RAG:
        return load_world_setting()

    try:
        retriever = get_retriever()
        parts, total_chars = retriever.retrieve_for_story(
            query_text=scene_context if scene_context else "世界观背景",
            mode="general",
            max_chars=400,  # 世界观只占一小部分
        )
        if parts:
            context = RAGRetriever.format_context(parts)
            print(f"  🔍 世界观 RAG 检索: {len(parts)} 个切片（{total_chars}字）")
            return context
    except Exception:
        pass
    # 回退：只加载总体世界观（比全部加载省很多）
    fallback_file = os.path.join(WORLD_SETTING_DIR, "总体世界观.txt")
    if os.path.exists(fallback_file):
        try:
            with open(fallback_file, "r", encoding="utf-8") as f:
                content = f.read().strip()
            return content[:500] if len(content) > 500 else content
        except Exception:
            pass
    return ""


# ==========================
# 调用模型生成
# ==========================
def generate_content(prompt, temperature=0.7):
    """调用 LLM 生成内容（支持本地 Ollama / 云端 API，含显存保护）"""
    prompt_len = len(prompt)
    if prompt_len > MAX_PROMPT_CHARS:
        print(f"  ⚠️ Prompt 过长 ({prompt_len}字)，截断至 {MAX_PROMPT_CHARS} 字")
        print(f"     💡 提示：请输入更具体的场景描述以启用精准RAG检索，避免全文加载")
    elif prompt_len > MAX_PROMPT_CHARS * 0.8:
        print(f"  ⚠️ Prompt 较长 ({prompt_len}字，上限{MAX_PROMPT_CHARS})，可能占用较多显存")

    prompt = clamp_prompt(prompt, MAX_PROMPT_CHARS)

    backend = llm_client.get_current_backend()
    print(f"  🌐 后端：{'本地 Ollama' if backend == 'local' else 'API (' + llm_client.API_DEFAULT_MODEL + ')'}")

    try:
        return chat_once(
            llm_client,
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": "你是一个专业的游戏文案/剧情写手。你有以下核心工作原则：1.【角色一致性最重要】每个角色的台词必须严格符合其自身人设，不得与人设出现任何偏差；2.【绝对禁止编造】不能创造人设中没有的任何设定、背景或关系；3.【纯净输出】只输出要求的内容本身，不加任何解释、标注或额外说明。"},
                {"role": "user", "content": prompt},
            ],
            temperature=temperature,
        )
    except Exception as e:
        if is_connect_error(e):
            if llm_client.get_current_backend() == "local":
                print("  ❌ 无法连接到 Ollama 服务！")
                print("     💡 解决方法：运行 ollama serve，或设置 LLM_BACKEND=api 切换云端")
                llm_client.reset_ollama_probe()
            else:
                print(f"  ❌ API 连接失败：{e}")
        else:
            print(f"  ❌ 生成失败：{type(e).__name__}: {e}")
        return None


# ==========================
# 保存输出
# ==========================
def save_output(content, filename, task_info=None):
    """将生成内容保存到输出目录"""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    file_path = os.path.join(OUTPUT_DIR, filename)

    with open(file_path, "w", encoding="utf-8") as f:
        if task_info:
            f.write(f"# 生成信息\n")
            f.write(f"# 时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"# 类型：{task_info.get('type', '未知')}\n")
            f.write(f"# 角色：{task_info.get('characters', '未知')}\n")
            f.write(f"# 场景：{task_info.get('scene', '未知')}\n")
            f.write(f"# 模型：{MODEL_NAME}\n")
            f.write(f"{'='*50}\n\n")
        f.write(content)

    print(f"  ✅ 已保存到：{file_path}")
    return file_path


# ==========================
# 生成任务执行器
# ==========================
def run_monologue_task(char_name, scene, requirements, count=1):
    """执行独白/口头禅生成任务"""
    print(f"\n{'='*50}")
    print(f"📝 生成独白 | 角色：{char_name} | {'RAG模式' if USE_RAG else '全文模式'}")
    print(f"{'='*50}")

    persona = load_persona_rag(char_name, scene)
    if not persona:
        return None

    world_setting = load_world_setting_rag(scene)

    if USE_RAG:
        prompt = build_rag_prompt(char_name, persona, scene, requirements, "独白/口头禅台词")
    else:
        prompt = build_monologue_prompt(char_name, persona, world_setting, scene, requirements)

    results = []
    for i in range(count):
        if count > 1:
            print(f"  正在生成第 {i+1}/{count} 批...")
        print(f"  📏 Prompt 长度: {len(prompt)}字 (上限{MAX_PROMPT_CHARS}字)")
        content = generate_content(prompt, temperature=0.8)
        if content:
            results.append(content)

    if results:
        full_content = "\n\n---\n\n".join(results)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{char_name}_独白_{timestamp}.txt"
        save_output(full_content, filename, {
            "type": "独白/口头禅",
            "characters": char_name,
            "scene": scene,
        })
        return full_content
    return None


def run_dialogue_task(char_names, scene, requirements):
    """执行多角色对话生成任务"""
    print(f"\n{'='*50}")
    print(f"💬 生成对话 | 角色：{', '.join(char_names)} | {'RAG模式' if USE_RAG else '全文模式'}")
    print(f"{'='*50}")

    characters_info = {}
    for name in char_names:
        persona = load_persona_rag(name, scene)
        if persona:
            characters_info[name] = persona

    if not characters_info:
        print("  ❌ 没有可用的角色人设")
        return None

    world_setting = load_world_setting_rag(scene)

    if USE_RAG:
        # RAG 模式下拼接多角色
        chars_text = ""
        for name, p in characters_info.items():
            chars_text += f"\n■ {name}：\n{p}\n"
        prompt = build_rag_prompt(
            ", ".join(char_names), chars_text, scene, requirements, "多角色对话"
        )
    else:
        prompt = build_dialogue_prompt(characters_info, world_setting, scene, requirements)

    print(f"  📏 Prompt 长度: {len(prompt)}字 (上限{MAX_PROMPT_CHARS}字)")
    content = generate_content(prompt, temperature=0.7)
    if content:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"对话_{'_'.join(char_names)}_{timestamp}.txt"
        save_output(content, filename, {
            "type": "多角色对话",
            "characters": ", ".join(char_names),
            "scene": scene,
        })
    return content


def run_story_task(char_name, scene, requirements):
    """执行剧情文案/小故事生成任务"""
    print(f"\n{'='*50}")
    print(f"📖 生成剧情 | 角色：{char_name} | {'RAG模式' if USE_RAG else '全文模式'}")
    print(f"{'='*50}")

    # 剧情生成使用混合模式：角色人设 + 剧情场景
    if USE_RAG and RAG_AVAILABLE:
        try:
            retriever = get_retriever()
            parts, total_chars = retriever.retrieve_mixed(
                character=char_name,
                query_text=scene,
                max_chars=1000,
            )
            persona = RAGRetriever.format_context(parts)
            print(f"  🔍 混合RAG检索: {len(parts)} 个切片（{total_chars}字）")
        except Exception:
            persona = load_persona(char_name)
    else:
        persona = load_persona(char_name)

    if not persona:
        return None

    world_setting = load_world_setting_rag(scene)

    if USE_RAG:
        prompt = build_rag_prompt(char_name, persona, scene, requirements, "剧情文案/小故事")
    else:
        prompt = build_story_prompt(char_name, persona, world_setting, scene, requirements)

    print(f"  📏 Prompt 长度: {len(prompt)}字 (上限{MAX_PROMPT_CHARS}字)")
    content = generate_content(prompt, temperature=0.75)
    if content:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{char_name}_剧情_{timestamp}.txt"
        save_output(content, filename, {
            "type": "剧情文案",
            "characters": char_name,
            "scene": scene,
        })
    return content


def run_batch_lines_task(char_name, scenes, requirements):
    """执行批量台词生成任务"""
    print(f"\n{'='*50}")
    print(f"🎭 批量台词 | 角色：{char_name} | 场景数：{len(scenes)} | {'RAG模式' if USE_RAG else '全文模式'}")
    print(f"{'='*50}")

    persona = load_persona_rag(char_name, " ".join(scenes))
    if not persona:
        return None

    world_setting = load_world_setting_rag(" ".join(scenes))

    if USE_RAG:
        scenes_text = "\n".join([f"  {i+1}. {s}" for i, s in enumerate(scenes)])
        combined_scene = f"需要生成台词的场景：\n{scenes_text}"
        prompt = build_rag_prompt(char_name, persona, combined_scene, requirements, "批量台词")
    else:
        prompt = build_batch_lines_prompt(char_name, persona, world_setting, scenes, requirements)

    print(f"  📏 Prompt 长度: {len(prompt)}字 (上限{MAX_PROMPT_CHARS}字)")
    content = generate_content(prompt, temperature=0.75)
    if content:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{char_name}_批量台词_{timestamp}.txt"
        save_output(content, filename, {
            "type": "批量台词",
            "characters": char_name,
            "scene": f"{len(scenes)}个场景",
        })
    return content


# ==========================
# 获取已安装模型列表
# ==========================
def get_available_models():
    """获取可用模型列表（本地 Ollama 或云端 API，自动感知当前后端）"""
    return llm_client.list_models(filter_embedding=True)


def select_model():
    """交互式选择模型（支持本地 Ollama / API 双后端）"""
    global MODEL_NAME

    # ── 后端切换 ──────────────────────────────────────────
    print(f"\n  🌐 LLM 后端选择：")
    print(f"     1. auto  — Ollama 优先，不可用时自动切换 API（当前默认）")
    print(f"     2. local — 强制本地 Ollama")
    print(f"     3. api   — 强制云端 API（百炼 qwen / OpenAI gpt 等）")
    backend_choice = input(f"  选择后端 (1-3，直接回车保持 '{llm_client.LLM_BACKEND}')：").strip()
    backend_map = {"1": "auto", "2": "local", "3": "api"}
    if backend_choice in backend_map:
        llm_client.LLM_BACKEND = backend_map[backend_choice]
        llm_client.reset_ollama_probe()
        print(f"  ✅ 后端已切换为：{llm_client.LLM_BACKEND}")

    current_backend = llm_client.get_current_backend()
    print(f"  ℹ️ 实际使用后端：{'本地 Ollama' if current_backend == 'local' else 'API'}")

    # ── 模型选择 ──────────────────────────────────────────
    available = get_available_models()
    if not available:
        print("  ⚠️ 未检测到可用模型，使用默认模型")
        return

    print(f"\n  📋 可用模型：")
    for i, m in enumerate(available):
        marker = " ← 当前" if m == MODEL_NAME else ""
        print(f"     {i+1}. {m}{marker}")

    choice = input(f"  选择模型 (1-{len(available)}，直接回车使用当前模型)：").strip()
    if choice.isdigit() and 1 <= int(choice) <= len(available):
        MODEL_NAME = available[int(choice) - 1]
        print(f"  ✅ 已切换到：{MODEL_NAME}")
    else:
        # API 模式下默认模型同步为 llm_client.API_DEFAULT_MODEL
        if current_backend == "api" and MODEL_NAME not in available:
            MODEL_NAME = llm_client.API_DEFAULT_MODEL
            print(f"  ✅ API 模式，自动使用：{MODEL_NAME}")
        else:
            print(f"  使用当前模型：{MODEL_NAME}")


# ==========================
# 交互式模式
# ==========================
def interactive_mode():
    """交互式生成模式"""
    global USE_RAG

    print("\n" + "="*60)
    print("  ✨ 崩铁AI - 剧情/台词批量生成工具")
    print("="*60)
    print(f"  当前模型：{MODEL_NAME}")
    print(f"  人设目录：{PERSONA_DIR}")
    print(f"  输出目录：{OUTPUT_DIR}")

    # 🔴 先初始化 RAG/向量库（获取进程锁 + 检测索引健康），再选模型
    # 如果 bt.py 正在运行，这里会提示等待/拒绝并发，避免"选完模型才报索引损坏"的困惑
    if RAG_AVAILABLE:
        print(f"\n  🔍 正在检查向量数据库状态...")
        try:
            vs = get_vector_store()
            # ℹ️ ChromaDB 1.5.x：__init__ 内 _safe_get_or_create_collection 已自动处理
            # backfill 错误和索引重建，这里不再需要 validate_hnsw_index()。
            # 调用 validate_hnsw_index() 会再次触发 query() → backfill 错误 → 被误判为失败
            stats = vs.get_stats()
            if stats["character_chunks"] > 0:
                print(f"  ✅ RAG就绪：{stats['character_chunks']}个角色切片, {stats['story_chunks']}个剧情切片")
                _rag_ready = True
            else:
                print("  ⚠️ 向量库为空，使用全文模式（运行 chunk_data.py 入库后可启用RAG）")
                _rag_ready = False
        except RuntimeError as e:
            # 进程锁获取失败（其他进程占用中）
            print(f"  ❌ {e}")
            print(f"  📄 将使用全文模式（不访问向量库）")
            _rag_ready = False
        except Exception as e:
            print(f"  ⚠️ RAG初始化失败: {e}")
            _rag_ready = False
    else:
        print("  ℹ️ RAG不可用（pip install chromadb），使用全文模式")
        _rag_ready = False

    # 模型选择（在 RAG 检查之后，此时用户已经了解向量库状态）
    select_model()

    # RAG 模式确认
    if _rag_ready:
        rag_choice = input("  是否启用RAG模式？(Y/n，推荐开启以节省显存)：").strip().lower()
        USE_RAG = rag_choice != "n"
    else:
        USE_RAG = False

    if USE_RAG:
        print("  ✅ 已启用 RAG 模式（精简prompt，节省显存）")
    else:
        print("  📄 使用全文模式（完整人设载入）")

    # 显示可用角色
    chars = list_available_characters()
    if chars:
        print(f"  可用角色：{', '.join(chars)}")
    else:
        print("  ⚠️ 未找到角色人设文件，请先在人设目录放入「角色名_人设.txt」文件")
        return

    print("="*60)

    # 主菜单循环
    while True:
        print("\n" + "-"*60)
        print("选择生成类型：")
        print("  1. 独白/口头禅   —— 单角色日常台词、口头禅、心理独白")
        print("  2. 多角色对话   —— 两个或多个角色之间的剧情对话")
        print("  3. 剧情文案     —— 角色小故事、支线剧情、回忆片段")
        print("  4. 批量台词     —— 批量生成多个场景下的角色台词")
        print("  0. 退出")
        print()
        print("  💡 提示：场景描述越具体，生成效果越好")
        print("          RAG模式下会自动检索相关资料，大幅节省显存")

        choice = input("\n请输入选项 (0-4)：").strip()

        if choice == "0":
            print("👋 再见！")
            # 🔴 退出前优雅关闭 ChromaDB（flush HNSW + 释放连接 + 释放锁）
            try:
                if RAG_AVAILABLE:
                    from rag_engine import _global_store
                    if _global_store is not None:
                        _global_store.close()
                        import gc; gc.collect()
            except Exception:
                pass
            return

        elif choice == "1":
            # ── 独白/口头禅 ──────────────────────────────────────
            # 适合：NPC日常自言自语、角色主题曲、战斗前台词、情绪独白等
            # 场景示例：「星穹列车客厅，三月七无聊地翻相册，突然想起什么」
            # 要求示例：「生成8条日常独白，每条20-40字，体现傲娇性格，结尾用感叹号」
            print("\n  ── 独白/口头禅 ──────────────────────────────")
            print("  适合：NPC日常自言自语、情绪独白、战斗前台词等")
            print("  提示：场景越具体（地点+情绪+触发事件），台词越有代入感")
            while True:
                char = input("  角色名（如：三月七）：").strip()
                if char:
                    break
                print("❌ 角色名不能为空，请重新输入")
            scene = input("  场景描述（如：星穹列车客厅，无聊地翻相册时）：").strip()
            req = input("  文案要求（如：生成8条日常独白，每条20-40字，体现傲娇性格）：").strip()
            count_input = input("  生成批次（默认1，多批次可增加多样性）：").strip()
            count = int(count_input) if count_input.isdigit() else 1
            run_monologue_task(char, scene, req, count)

        elif choice == "2":
            # ── 多角色对话 ────────────────────────────────────────
            # 适合：两人日常互动、争论、协作剧情、CP互动场景等
            # 角色示例：「三月七,丹恒」（逗号分隔）
            # 场景示例：「列车走廊，三月七拦住丹恒想让他陪自己拍照」
            # 要求示例：「生成15-20轮对话，轻松搞笑风格，体现性格反差」
            print("\n  ── 多角色对话 ──────────────────────────────")
            print("  适合：日常互动、争论场景、CP互动、协作剧情等")
            print("  提示：说明两人的关系背景和对话触发原因，效果更好")
            while True:
                chars_input = input("  参与角色（逗号分隔，如：三月七,丹恒）：").strip()
                char_names = [c.strip() for c in chars_input.split(",") if c.strip()]
                if char_names:
                    break
                print("❌ 至少需要一个角色名，请重新输入")
            scene = input("  场景/剧情背景（如：列车走廊，三月七想让丹恒帮忙拍照）：").strip()
            req = input("  文案要求（如：生成15-20轮对话，轻松搞笑，体现性格反差）：").strip()
            run_dialogue_task(char_names, scene, req)

        elif choice == "3":
            # ── 剧情文案 ──────────────────────────────────────────
            # 适合：角色回忆小故事、支线任务文案、番外短篇、内心独白叙事等
            # 场景示例：「三月七第一次登上星穹列车时，对这个陌生世界充满好奇」
            # 要求示例：「第一人称视角，500字左右，从迷茫到融入的情感变化」
            print("\n  ── 剧情文案 ────────────────────────────────")
            print("  适合：角色小故事、支线剧情、回忆片段、内心叙事等")
            print("  提示：说明故事起因和情感走向，生成文案更有层次感")
            while True:
                char = input("  主角名（如：三月七）：").strip()
                if char:
                    break
                print("❌ 角色名不能为空，请重新输入")
            scene = input("  剧情背景/场景（如：三月七第一次登上星穹列车，对外面世界感到好奇）：").strip()
            req = input("  文案要求（如：第一人称视角，约500字，体现从迷茫到融入的情感变化）：").strip()
            run_story_task(char, scene, req)

        elif choice == "4":
            # ── 批量台词 ──────────────────────────────────────────
            # 适合：为同一角色批量生成不同场景下的触发台词（如游戏内语音台词）
            # 场景列表示例：战斗胜利时 / 受伤时 / 看到美景时 / 被夸奖时
            # 要求示例：「每个场景3条台词，简短有力，符合角色性格，不超过20字」
            print("\n  ── 批量台词 ────────────────────────────────")
            print("  适合：为同一角色批量生成多场景触发台词（如游戏语音台词）")
            print("  提示：每个场景单独一行，描述具体触发情境效果更好")
            while True:
                char = input("  角色名（如：三月七）：").strip()
                if char:
                    break
                print("❌ 角色名不能为空，请重新输入")
            print("  输入场景列表（每行一个，输入空行结束）：")
            print("  示例场景：战斗胜利时 / 受伤时 / 看到美景时 / 等人迟到时")
            scenes = []
            while True:
                s = input(f"    场景{len(scenes)+1}：").strip()
                if not s:
                    break
                scenes.append(s)
            if not scenes:
                print("  ❌ 至少输入一个场景，请重新选择")
                continue
            req = input("  文案要求（如：每个场景3条台词，简短有力，不超过20字）：").strip()
            run_batch_lines_task(char, scenes, req)

        else:
            print("❌ 无效选项，请输入 0-4 之间的数字")


# ==========================
# 批量任务模式（直接配置任务列表运行）
# ==========================
# 如果你想批量生成，直接修改下面的任务列表然后运行脚本即可

BATCH_TASKS = [
    # 示例任务（取消注释即可使用）：

    # {
    #     "type": "monologue",
    #     "char_name": "三月七",
    #     "scene": "星穹列车客厅，三月七无聊地翻看相册",
    #     "requirements": "生成8条日常独白，每条20-50字，体现傲娇性格",
    #     "count": 1,
    # },

    # {
    #     "type": "dialogue",
    #     "char_names": ["三月七", "丹恒"],
    #     "scene": "列车走廊，三月七拦住丹恒想让他陪自己拍照",
    #     "requirements": "生成15-20轮对话，体现两人性格反差的日常互动，轻松搞笑风格",
    # },

    # {
    #     "type": "story",
    #     "char_name": "三月七",
    #     "scene": "三月七第一次登上星穹列车时的回忆",
    #     "requirements": "第一人称视角，500字左右，体现角色从迷茫到融入的情感变化",
    # },

    # {
    #     "type": "batch_lines",
    #     "char_name": "三月七",
    #     "scenes": ["战斗胜利时", "受伤时", "看到美景时", "被夸奖时", "等人迟到时"],
    #     "requirements": "每个场景3条台词，简短有力，体现傲娇性格",
    # },
]


def run_batch_tasks():
    """执行批量任务"""
    if not BATCH_TASKS:
        return False

    print(f"\n📋 发现 {len(BATCH_TASKS)} 个批量任务，开始执行...")

    for i, task in enumerate(BATCH_TASKS):
        print(f"\n[{i+1}/{len(BATCH_TASKS)}]", end="")
        task_type = task.get("type")

        if task_type == "monologue":
            run_monologue_task(
                task["char_name"],
                task["scene"],
                task["requirements"],
                task.get("count", 1),
            )
        elif task_type == "dialogue":
            run_dialogue_task(
                task["char_names"],
                task["scene"],
                task["requirements"],
            )
        elif task_type == "story":
            run_story_task(
                task["char_name"],
                task["scene"],
                task["requirements"],
            )
        elif task_type == "batch_lines":
            run_batch_lines_task(
                task["char_name"],
                task["scenes"],
                task["requirements"],
            )
        else:
            print(f"  ⚠️ 未知任务类型：{task_type}")

        # 任务间间隔，避免模型过载
        if i < len(BATCH_TASKS) - 1:
            time.sleep(1)

    print(f"\n{'='*50}")
    print(f"✅ 全部任务完成！输出目录：{OUTPUT_DIR}")
    print(f"{'='*50}")
    return True


# ==========================
# 入口
# ==========================
if __name__ == "__main__":
    # 优先执行批量任务，如果没有配置则进入交互模式
    if not run_batch_tasks():
        interactive_mode()
