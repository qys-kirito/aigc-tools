"""
崩铁AI - 统一配置
==================
所有数据路径与 RAG/切片参数集中在此，支持环境变量覆盖。

环境变量：
  BT_KB_DIR            知识库源数据根目录（默认 F:/崩铁知识库）
  BT_DATA_DIR          RAG 运行时数据目录（向量库/日志/状态，默认 {BT_KB_DIR}/_rag数据）
  BT_EMBEDDING_MODEL   Embedding 模型（推荐中文: bge-m3 / m3e-base）
  BT_EMBEDDING_BATCH_SIZE / BT_EMBEDDING_SLEEP / BT_OLLAMA_NUM_GPU / BT_EMBEDDING_NUM_GPU
  BT_MAX_PROMPT_CHARS  关系分析等 Prompt 字数上限
  BT_RERANK_RECALL_K / BT_RERANK_FINAL_K / BT_MMR_LAMBDA  检索重排序
  BT_PERSONA_SUMMARY_MAX  基础人设摘要字数上限
  BT_SEMANTIC_THRESHOLD   语义切片相似度阈值
  BT_LOG_LEVEL / BT_LOG_FILE  日志
  SERPAPI_KEY / SEARCH_ENGINE_URL / ADVANCED_RAG_LLM_MODEL
  DASHSCOPE_API_KEY / LLM_API_KEY  百炼 API（llm_client 与 AIGC 云端文生图）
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

# ==========================
# 崩铁知识库（唯一数据源）
# ==========================
KB_ROOT = os.environ.get("BT_KB_DIR", os.path.join("F:", "崩铁知识库"))
KB_ROOT = KB_ROOT.rstrip("/\\") + os.sep

# 四类目录（与 Dify 四库对齐）
KB_CHAR_DIR = os.path.join(KB_ROOT, "角色知识", "")
KB_STORY_DIR = os.path.join(KB_ROOT, "剧情", "")
KB_BUILD_DIR = os.path.join(KB_ROOT, "角色毕业面板", "")
KB_LIGHTCONE_DIR = os.path.join(KB_ROOT, "光锥", "")
KB_UPGRADE_DIR = os.path.join(KB_ROOT, "角色养成", "")
# 兼容旧变量名
KB_CHAR_SUPPLEMENT_DIR = KB_CHAR_DIR
KB_CHAR_PACKAGE_DIR = KB_CHAR_DIR
KB_SYSTEM_DIR = KB_CHAR_DIR
KB_DUNGEON_DIR = KB_CHAR_DIR
KB_RESOURCE_DIR = KB_CHAR_DIR  # 资源计算_*.md 已并入角色知识

# RAG 运行时产物（向量库、日志、切片状态）— 与源 Markdown 分离
BASE_DATA_DIR = os.environ.get("BT_DATA_DIR", os.path.join(KB_ROOT, "_rag数据"))
BASE_DATA_DIR = BASE_DATA_DIR.rstrip("/\\") + os.sep

# 兼容旧变量名（指向知识库分类目录，供仍引用这些常量的模块使用）
TEXT_DIR = KB_ROOT
IMAGE_DIR = os.path.join(BASE_DATA_DIR, "图片", "")
PERSONA_DIR = KB_CHAR_SUPPLEMENT_DIR
# 已弃用：台词统一在剧情完整库，仅供旧爬虫脚本引用
VOICE_DIR = os.path.join(BASE_DATA_DIR, "角色台词", "")
STORY_DIR = KB_STORY_DIR
RAW_DATA_DIR = os.path.join(BASE_DATA_DIR, "爬取数据", "")
AVATAR_DIR = os.path.join(IMAGE_DIR, "角色头像", "")
WORLD_DIR = KB_SYSTEM_DIR
GUIDE_DIR = KB_BUILD_DIR
GUIDE_CHAR_DIR = KB_BUILD_DIR
GUIDE_SYSTEM_DIR = KB_SYSTEM_DIR
GUIDE_DUNGEON_DIR = KB_DUNGEON_DIR
GUIDE_EXPLORE_DIR = KB_BUILD_DIR
GUIDE_MONSTER_DIR = KB_BUILD_DIR
GUIDE_RAW_DIR = os.path.join(RAW_DATA_DIR, "攻略", "")
GAME_SYSTEM_DIR = KB_SYSTEM_DIR
JUNK_DIR = os.path.join(BASE_DATA_DIR, "杂项_待清理", "")
MERGE_CACHE_DIR = os.path.join(RAW_DATA_DIR, "合并缓存", "")
MERGE_QUEST_DIR = os.path.join(MERGE_CACHE_DIR, "剧情", "")

GUIDE_CATEGORY_DIRS = {
    "角色攻略": GUIDE_CHAR_DIR,
    "系统攻略": GUIDE_SYSTEM_DIR,
    "副本配队": GUIDE_DUNGEON_DIR,
    "地图解密": GUIDE_EXPLORE_DIR,
    "怪物机制": GUIDE_MONSTER_DIR,
}

# 爬虫数据源标签
MIHOYO_SRC_LABEL = "bbs.mihoyo.com/sr/wiki/"
BWKI_SRC_LABEL = "wiki.biligame.com/sr/"

# ==========================
# RAG 向量库
# ==========================
CHROMA_DB_DIR = os.path.join(BASE_DATA_DIR, "向量数据库", "")
CHROMADB_BACKUP_FILE = os.path.join(BASE_DATA_DIR, "chromadb_backup.json")

# 中文语料推荐 bge-m3；无中文模型时可设 BT_EMBEDDING_MODEL=nomic-embed-text
EMBEDDING_MODEL = os.environ.get("BT_EMBEDDING_MODEL", "nomic-embed-text")
EMBEDDING_BATCH_SIZE = int(os.environ.get("BT_EMBEDDING_BATCH_SIZE", "25"))
EMBEDDING_BATCH_SLEEP = float(os.environ.get("BT_EMBEDDING_SLEEP", "0.5"))

MAX_CHAR_CONTEXT = int(os.environ.get("BT_MAX_CHAR_CONTEXT", "800"))
MAX_STORY_CONTEXT = int(os.environ.get("BT_MAX_STORY_CONTEXT", "1200"))
MAX_MIXED_CONTEXT = int(os.environ.get("BT_MAX_MIXED_CONTEXT", "1000"))

OLLAMA_NUM_GPU = int(os.environ.get("BT_OLLAMA_NUM_GPU", "-1"))
EMBEDDING_NUM_GPU = int(os.environ.get("BT_EMBEDDING_NUM_GPU", "99"))

# ==========================
# 数据切片
# ==========================
CHUNK_STATE_FILE = os.path.join(BASE_DATA_DIR, ".chunk_state.json")
RELATION_OUTPUT_FILE = os.path.join(BASE_DATA_DIR, "角色关系图谱.json")

CHAR_CHUNK_MIN = int(os.environ.get("BT_CHAR_CHUNK_MIN", "100"))
CHAR_CHUNK_MAX = int(os.environ.get("BT_CHAR_CHUNK_MAX", "500"))
STORY_CHUNK_MIN = int(os.environ.get("BT_STORY_CHUNK_MIN", "200"))
STORY_CHUNK_MAX = int(os.environ.get("BT_STORY_CHUNK_MAX", "800"))

# 切片逻辑版本（修改规则后 +1，触发全量重处理）
CHUNK_LOGIC_VERSION = 5

MAX_PROMPT_CHARS = int(os.environ.get("BT_MAX_PROMPT_CHARS", "1500"))
# generate_script 默认更长上下文；可用 BT_SCRIPT_MAX_PROMPT_CHARS 单独覆盖
SCRIPT_MAX_PROMPT_CHARS = int(
    os.environ.get("BT_SCRIPT_MAX_PROMPT_CHARS", os.environ.get("BT_MAX_PROMPT_CHARS", "3500"))
)

# 基础人设摘要（char_persona 切片，对话时必带）
PERSONA_SUMMARY_MAX = int(os.environ.get("BT_PERSONA_SUMMARY_MAX", "900"))
PERSONA_DETAIL_MAX = int(os.environ.get("BT_PERSONA_DETAIL_MAX", "400"))

# ==========================
# 检索重排序（MMR）
# ==========================
RERANK_RECALL_K = int(os.environ.get("BT_RERANK_RECALL_K", "5"))
RERANK_FINAL_K = int(os.environ.get("BT_RERANK_FINAL_K", "2"))
MMR_LAMBDA = float(os.environ.get("BT_MMR_LAMBDA", "0.7"))

# ==========================
# 语义切片
# ==========================
SEMANTIC_SIMILARITY_THRESHOLD = float(os.environ.get("BT_SEMANTIC_THRESHOLD", "0.72"))
SEMANTIC_OVERLAP_SIZE = int(os.environ.get("BT_SEMANTIC_OVERLAP", "50"))

# ==========================
# 日志 & 失败记录
# ==========================
LOG_LEVEL = os.environ.get("BT_LOG_LEVEL", "INFO")
LOG_DIR = os.path.join(BASE_DATA_DIR, "logs", "")
LOG_FILE = os.environ.get("BT_LOG_FILE", os.path.join(LOG_DIR, "btai.log"))
CHUNK_FAILED_DIR = os.path.join(BASE_DATA_DIR, "切片失败记录", "")

# ==========================
# 高级 RAG 工具
# ==========================
SERPAPI_KEY = os.environ.get("SERPAPI_KEY", "")
SEARCH_ENGINE_URL = os.environ.get("SEARCH_ENGINE_URL", "")
ADVANCED_RAG_LLM_MODEL = os.environ.get("ADVANCED_RAG_LLM_MODEL", "qwen2.5:7b")

# ==========================
# 应用默认项（bt / generate_script）
# ==========================
DEFAULT_LLM_MODEL = os.environ.get("BT_DEFAULT_MODEL", "qwen2.5:3b")
CHAT_HISTORY_DIR = os.environ.get("BT_HISTORY_DIR", os.path.join(BASE_DATA_DIR, "对话历史", ""))
GENERATED_CONTENT_DIR = os.environ.get("BT_OUTPUT_DIR", os.path.join(BASE_DATA_DIR, "生成内容", ""))

# AIGC 云端文生图（百炼 DashScope）
CLOUD_IMG_API_KEY = os.environ.get("DASHSCOPE_API_KEY", os.environ.get("LLM_API_KEY", ""))
CLOUD_IMG_MODEL = os.environ.get("CLOUD_IMG_MODEL", "wanx-v1")
