"""
崩铁AI - RAG 检索增强生成引擎
================================
核心功能：
  1. 使用 Ollama 本地 Embedding 模型生成向量
  2. ChromaDB 向量存储与检索
  3. 角色对话场景：1段基础人设 + 2段匹配切片，总字数 ≤ 800
  4. 剧情文案场景：1段设定 + 1~2段连续剧情切片，总字数 ≤ 1200
  5. 混合场景：1段角色人设 + 1段剧情场景，总字数 ≤ 1000

说明：
  - 向量 Embedding 走 Ollama 本地（本模块内 ollama.embed）
  - 文本生成 / 对话 / 摘要等 LLM 调用请使用 llm_client.py（bt.py、generate_script.py 等已接入）

依赖：
  pip install chromadb ollama
"""

import os

# 🔴 faulthandler：原生段错误�?xC0000005）时打印 Python 调用栈到 stderr
# 默认关闭（不生成额外文件），仅在发生原生崩溃时自动输出到控制�?
# 这样 PyCharm �?Run 窗口也能看到崩溃位置，不再只�?逢�出代�?0xC0000005"
import faulthandler
faulthandler.enable()

# ⚠️ 必须�?import numpy/chromadb 之前设置，防�?OpenBLAS 内存分配失败
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

# ⚠️ 彻底关闭 ChromaDB 遥测（环境变量级别优先于 Settings，防�?1.5.x capture() 参数 bug 刷屏�?
os.environ["ANONYMIZED_TELEMETRY"] = "False"

os.environ["CHROMA_TELEMETRY"] = "False"

from config import (
    BASE_DATA_DIR, CHROMA_DB_DIR, CHROMADB_BACKUP_FILE,
    EMBEDDING_MODEL, EMBEDDING_BATCH_SIZE, EMBEDDING_BATCH_SLEEP,
    MAX_CHAR_CONTEXT, MAX_STORY_CONTEXT, MAX_MIXED_CONTEXT,
    OLLAMA_NUM_GPU, EMBEDDING_NUM_GPU,
    RERANK_RECALL_K, RERANK_FINAL_K, MMR_LAMBDA,
    CHUNK_FAILED_DIR,
)
from bt_log import get_logger

logger = get_logger("rag")

# 兼容旧代码中的私有环境变量名
_OLLAMA_NUM_GPU = OLLAMA_NUM_GPU
_EMBEDDING_NUM_GPU = EMBEDDING_NUM_GPU

import json
import hashlib
from ollama_client import ollama
import chromadb
from chromadb.config import Settings

# 切片类型定义
CHUNK_TYPES = {
    # 角色类
    "char_persona": "基础人设",
    "char_emotion": "情绪反应",
    "char_relation": "人际关系",
    "char_relation_graph": "关系图谱",
    "char_guide": "角色养成",
    # 剧情类（含角色对白，无独立台词库）
    "story_scene": "剧情对白",
    "story_plot": "情节单元",
    "story_world": "世界观设定",
    # 攻略类（崩铁知识库）
    "guide_dungeon": "副本攻略",
    "guide_lightcone": "光锥",
    "guide_system": "系统知识",
    "guide_resource": "养成资源计算",
    # world_type 可选值：势力 / 地理 / 规则 / 历史
}


# ==========================
# MMR 重排序（多样性检索）
# ==========================
def _text_overlap_ratio(a: str, b: str) -> float:
    """字符级 Jaccard，用于 MMR 多样性惩罚"""
    if not a or not b:
        return 0.0
    sa, sb = set(a), set(b)
    union = sa | sb
    if not union:
        return 0.0
    return len(sa & sb) / len(union)


def mmr_select(candidates, k, lambda_mult=MMR_LAMBDA):
    """
    Maximal Marginal Relevance 选择。
    candidates: [{text, metadata, distance}, ...]，distance 越小越相关。
    """
    if not candidates or k <= 0:
        return []
    if len(candidates) <= k:
        return list(candidates)

    remaining = sorted(candidates, key=lambda x: x.get("distance", 1.0))
    selected = [remaining.pop(0)]

    while len(selected) < k and remaining:
        best_score = float("-inf")
        best_idx = 0
        for i, cand in enumerate(remaining):
            rel = 1.0 - min(cand.get("distance", 1.0), 1.0)
            div = max(_text_overlap_ratio(cand["text"], s["text"]) for s in selected)
            score = lambda_mult * rel - (1.0 - lambda_mult) * div
            if score > best_score:
                best_score = score
                best_idx = i
        selected.append(remaining.pop(best_idx))
    return selected


# ==========================
# ChromaDB 向量数据库管理
# ==========================
class VectorStore:
    """ChromaDB 向量存储封装（含进程锁、优雅关闭、JSON备份和安全恢复）"""

    # 仅匹配真正的 HNSW 物理损坏（排�?SQLite 忙等等临时错误）
    _HNSW_CORRUPTION_KEYWORDS = [
        "hnsw lib failed",               # HNSW 底层库加载失败（物理损坏）
        "error in hnsw search",          # HNSW 搜索阶段损坏（物理损坏）
        "failed to load hnsw",           # 加载失败（物理损坏）
        "error loading hnsw index",      # HNSW 索引文件损坏
        "cannot open header file",       # HNSW header.bin 文件不存在或损坏
    ]

    # SQLite 文件损坏关键词（chroma.sqlite3 是无效二进制文件时触发）
    # ⚠️ 必须精准！宽泛词（如"sqlite3"）会把正常的锁等�?约束冲突也当成损坏，误触发删库！
    _SQLITE_CORRUPTION_KEYWORDS = [
        "database disk image is malformed",   # SQLite 经典磁盘损坏
        "file is not a database",             # 文件头魔数不对（如被覆写成乱码）
        "database is malformed",              # 数据库结构损坏
        "invalid binary",                     # ChromaDB 报告的二进制文件无效
        "unable to open database file",       # 文件不可读/权限/损坏
        "disk i/o error",                     # 底层磁盘 I/O 错误
    ]
    # 已移除的宽泛词（会误匹配正常错误）：
    #   "sqlite3" �?几乎扢��?SQLite 操作报错（锁等待/约束冲突/连接超时）都含此�?    #               误匹配会�?数据库被占用"误判�?文件损坏"，导致正常数据库被核弹删除！

    # JSON 备份文件路径（存在向量数据库同级目录，不受 ChromaDB 删库影响）
    _BACKUP_FILE = CHROMADB_BACKUP_FILE

    def __init__(self, persist_dir=CHROMA_DB_DIR):
        os.makedirs(persist_dir, exist_ok=True)
        self._persist_dir = persist_dir
        self._lock_path = os.path.join(persist_dir, ".chromadb.lock")

        # 🔒 进程锁：防止多个进程同时访问 ChromaDB 导致索引损坏
        self._acquire_lock()

        # 磁盘空间预检：磁盘写满会导致 SQLite 写到一半截断损坏。
        self._check_disk_space()

        # 🔴 预检：扫�?HNSW 集合目录，检测残�?损坏
        # 必须�?PersistentClient 之前执行！因�?hnswlib C++ 代码加载损坏目录�?        # 会触发原生段错误�?xC0000005），Python try/except 无法捕获
        if self._preflight_hnsw_dirs():
            # 发现损坏，已清理，走核弹恢复流程
            self._nuke_and_restore_from_backup()
        else:
            # 目录正常，正常初始化
            # PersistentClient 构造时如果 chroma.sqlite3 已损坏会抛异常。
            # 捕获后自动清理并从 JSON 备份恢复。
            try:
                self.client = chromadb.PersistentClient(
                    path=persist_dir,
                    settings=Settings(anonymized_telemetry=False)
                )
                # 两个集合：角色数�?+ 剧情数据
                self.char_collection = self._safe_get_or_create_collection("character_chunks")
                self.story_collection = self._safe_get_or_create_collection("story_chunks")
                self._last_batch_result = None
            except Exception as e:
                err_str = str(e).lower()
                # '_type' KeyError：旧版本数据库 schema 与当前版本不兼容。
                is_schema_incompatible = "'_type'" in str(e) or "_type" == str(e).strip("'\"")
                if self._is_sqlite_corrupted(err_str) or is_schema_incompatible:
                    reason = "schema版本不兼容（�?.x数据库）" if is_schema_incompatible else "chroma.sqlite3损坏"
                    print(f"  ⚠️ {reason}，自动清理旧数据库并从JSON备份恢复...")
                    print(f"     错误详情: {e}")
                    self._nuke_and_restore_from_backup()
                else:
                    # 非 SQLite 损坏，直接抛出
                    self._release_lock()
                    raise

        # 🔌 注册优雅关闭：确保进程退出时释放锁和 flush 数据
        import atexit
        atexit.register(self._cleanup)

    # --------------------------------------------------
    # 进程锁机制（防止多进程并发写导致索引损坏）
    # --------------------------------------------------
    def _acquire_lock(self):
        """
        获取进程锁，如果其他进程正在使用则等待。
        增强：检查锁持有进程是否仍存活，僵尸锁立即清理。
        """
        import time
        max_wait = 30  # 最多等30秒
        waited = 0

        while waited < max_wait:
            if not os.path.exists(self._lock_path):
                break

            # 读取锁文件中�?PID，检查该进程是否还活睢�
            lock_pid = self._read_lock_pid()
            if lock_pid and not self._is_process_alive(lock_pid):
                print(f"  ⚠️ 锁持有进�?PID={lock_pid})已不存在，清理僵尸锁")
                try:
                    os.remove(self._lock_path)
                except OSError:
                    pass
                break

            # 棢�查锁文件是否过期（持有进程可能已崩溃�?PID 被复用）
            try:
                lock_age = time.time() - os.path.getmtime(self._lock_path)
                if lock_age > 300:  # 超过5分钟的锁视为过期
                    print(f"  ⚠️ 发现过期锁文件（{lock_age:.0f}秒前），自动清理")
                    os.remove(self._lock_path)
                    break
            except OSError:
                break

            if waited == 0:
                print(f"  �?ChromaDB 正被其他进程(PID={lock_pid})使用，等待释�?..")
                print(f"     💡 如果 bt.py 正在运行，请先关闭它再运行此脚本")
            time.sleep(1)
            waited += 1

        if waited >= max_wait:
            print("")
            print("")
            print("")
            print(f"     {self._lock_path}")
            # 不再强制获取，��是抛出异常阻止并发（根治索引损坏）
            raise RuntimeError(
                f""
                f"\n请先关闭占用进程（如 bt.py），或手动删除锁文件：{self._lock_path}"
            )

        # 写入当前进程信息
        try:
            with open(self._lock_path, "w") as f:
                f.write(f"PID={os.getpid()}\nTIME={time.time()}\n")
        except OSError:
            pass

    def _read_lock_pid(self):
        """从锁文件中读�?PID"""
        try:
            with open(self._lock_path, "r") as f:
                for line in f:
                    if line.startswith("PID="):
                        return int(line.strip().split("=")[1])
        except (OSError, ValueError):
            pass
        return None

    def _is_process_alive(self, pid):
        """??"""
        try:
            # Windows: kernel32.OpenProcess 棢�查；跨平台用 os.kill(pid, 0)
            os.kill(pid, 0)  # 不发送信号，只检查进程是否存�?            return True
        except (OSError, ProcessLookupError):
            return False
        except Exception:
            return True  # 无法判断时保守处理，假设存活

    def _release_lock(self):
        """??"""
        try:
            if os.path.exists(self._lock_path):
                os.remove(self._lock_path)
        except OSError:
            pass

    def _apply_wal_pragma(self):
        """
        �?chroma.sqlite3 显式设置 WAL 日志模式 + synchronous=NORMAL�?
        为什么要显式设置�?          ChromaDB 内部虽然会用 SQLite，但不保证用户层可感知的 WAL pragma 已生效��?          WAL 模式下：进程崩溃/强杀 �?SQLite 下次打开时自�?WAL recovery，不留损坏文件��?          DELETE 模式（默认）：崩溃时正在写的页直接损坏，无法自愈�?
        synchronous=NORMAL�?          �?synchronous=FULL 快，同时保证 WAL checkpoint 后数据落盘，
          �?synchronous=OFF 安全（断电不会损坏已提交事务）��?
        直接操作 SQLite 文件，不经过 ChromaDB API（ChromaDB 没有暴露此配置）�?        """
        import sqlite3 as _sqlite3
        db_path = os.path.join(self._persist_dir, "chroma.sqlite3")
        if not os.path.exists(db_path):
            return  # 文件还不存在（全新库），ChromaDB 创建时会自动生成
        try:
            conn = _sqlite3.connect(db_path, timeout=5)
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute("PRAGMA wal_autocheckpoint=1000;")  # �?000页自动checkpoint
            conn.commit()
            conn.close()
            print(f"  �?SQLite WAL 模式已启用（崩溃自愈保护已激活）")
        except Exception as e:
            # 失败不影响正常使用，仅警告。
            print(f"  ⚠️ WAL pragma 设置失败（不影响运行，但崩溃保护减弱）: {e}")

    def _check_disk_space(self, min_mb=500):
        """
        棢�查数据库扢�在磁盘可用空间��?        低于 min_mb（默�?500MB）时打印醒目警告�?        磁盘写满会导�?SQLite 写到丢�半截�?�?文件损坏，提前警告比事后修复好得多��?        """
        try:
            import shutil as _shutil
            usage = _shutil.disk_usage(self._persist_dir)
            free_mb = usage.free / (1024 * 1024)
            total_mb = usage.total / (1024 * 1024)
            if free_mb < min_mb:
                print(f"  ⚠️ ⚠️ ⚠️ 磁盘空间不足！可�? {free_mb:.0f}MB / 总计: {total_mb:.0f}MB")
                print("")
                print(f"     数据库目�? {self._persist_dir}")
            else:
                print(f"  💿 磁盘空间: 可用 {free_mb:.0f}MB / 总计 {total_mb:.0f}MB")
        except Exception:
            pass  # 棢�测失败不影响正常使用

    def _preflight_hnsw_dirs(self):
        """
        🔴 预检 HNSW 集合目录完整性（�?PersistentClient 创建之前调用！）

        问题：hnswlib C++ 代码加载损坏/空的集合目录时会触发原生段错误（0xC0000005），
        Python try/except 无法捕获，进程直接被操作系统杢�掉��?        现有�?_safe_get_or_create_collection 自动修复�?PersistentClient 之后执行�?        根本执行不到�?
        解决：在 PersistentClient 之前扫描扢��?UUID 命名的集合子目录�?        如果发现任何目录为空（无 header.bin）或完全空目录，
        说明上次崩溃导致 HNSW 索引丢失，返�?True 触发核弹清理+备份恢复�?
        返回：True = 发现损坏（已打印警告，需调用方走恢复流程�?              False = 目录正常或无集合目录（可安全创建 PersistentClient�?        """
        import re
        uuid_pattern = re.compile(r'^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$')
        corrupted_dirs = []

        try:
            entries = os.listdir(self._persist_dir)
        except OSError:
            return False  # 目录不存在或不可读，全新�?
        for entry in entries:
            entry_path = os.path.join(self._persist_dir, entry)
            if not os.path.isdir(entry_path):
                continue
            if not uuid_pattern.match(entry):
                continue  # 跳过�?UUID 目录（如 .tmp 文件等）

            # 检查集合目录内容
            try:
                files = os.listdir(entry_path)
            except OSError:
                continue

            if len(files) == 0:
                # 空目录：hnswlib 加载时必然段错误
                corrupted_dirs.append(entry_path)
                print(f"  ⚠️ 棢�测到空集合目录（上次崩溃遗留�? {entry}")
            elif not any(f == "header.bin" for f in files):
                # 有文件但没有 header.bin：HNSW 索引不完�?                corrupted_dirs.append(entry_path)
                print(f"  ⚠️ 集合目录缺少 header.bin（HNSW索引不完整）: {entry}")
                print(f"     目录内容: {files}")

        if corrupted_dirs:
            print(f"  Found {len(corrupted_dirs)} corrupted collection dirs")
            print("     Will clean and restore from JSON backup...")
            return True

        return False

    def _refresh_collection(self, collection_name):
        """
        刷新集合引用：从 client 重新获取集合对象�?        解决 ChromaDB Rust 后端 NotFoundError（集�?UUID 过期）问题��?
        触发场景�?          1. _try_recover_collection 核弹路径重建 client 后，另一个集合引用过�?          2. Rust 后端内部状��重置导�?Collection 对象缓存�?UUID 失效
          3. 多次 delete_collection + get_or_create_collection 后旧引用不匹�?        """
        try:
            fresh = self._safe_get_or_create_collection(collection_name)
            if collection_name == "character_chunks":
                self.char_collection = fresh
            else:
                self.story_collection = fresh
            print(f"  🔄 已刷新集合引�? {collection_name}")
            return True
        except Exception as e:
            print(f"  ⚠️ 刷新集合引用失败 {collection_name}: {e}")
            return False

    def _is_not_found_error(self, error):
        """??"""
        err_str = str(error).lower()
        return "does not exist" in err_str or "notfound" in type(error).__name__.lower()

    def close(self):
        """
        优雅关闭 ChromaDB：强�?HNSW flush + 释放连接 + 释放�?+ 重置全局单例�?
        核心问题：chunk_data.py 入库完成后，如果 PersistentClient �?SQLite 连接
        未正确关闭��HNSW 后台 compaction 未完成，下一个进程（bt.py / generate_script.py�?        打开同一目录时就会读到残损的 HNSW 索引�?
        解决（chromadb 0.6.x 同步 HNSW）：
          1. 执行 count() 触发 SQLite WAL checkpoint + HNSW 索引落盘
          2. 置空 client 引用，让 Python GC 回收 PersistentClient（关�?SQLite 句柄�?          3. 释放进程锁文�?          4. 重置全局单例，防止后续调用拿到已关闭的实�?        """
        # 1. 执行 count() 触发 HNSW 索引落盘。
        for col, col_name in [
            (self.char_collection, "char"),
            (self.story_collection, "story"),
        ]:
            if col is None:
                continue
            try:
                col.count()
            except Exception:
                pass

        # 2. 置空引用，让 GC 回收 PersistentClient（关闭底�?SQLite 连接�?
        self.char_collection = None
        self.story_collection = None
        self.client = None

        # 3. 强制 GC：确�?PersistentClient 析构，SQLite 文件句柄已释�?        #    必须�?_apply_wal_pragma 之前执行，否�?ChromaDB 连接还持有锁
        # WAL pragma 霢�要独占访问，与活跃连接并发会破坏 WAL 状��导致损�?
        try:
            import gc as _gc
            _gc.collect()
        except Exception:
            pass

        # 4. 安全设置 WAL 模式：PersistentClient 已关闭，此时独占连接是安全的
        #    WAL 模式下：进程崩溃/强杀 �?SQLite 下次打开时自�?WAL recovery
        # ⚠️ 必须�?client=None + gc.collect() 之后调用，绝不能�?PersistentClient 并发�?
        self._apply_wal_pragma()

        # 5. 释放进程�?
        try:
            self._release_lock()
        except Exception:
            pass

        # 6. 重置全局单例，防止后�?get_vector_store() 返回已关闭的实例
        global _global_store, _global_retriever
        if _global_store is self:
            _global_store = None
        _global_retriever = None

    def _cleanup(self):
        """atexit 回调：优雅关�?ChromaDB 并释放锁"""
        self.close()

    def __del__(self):
        """析构时释放锁"""
        try:
            self._release_lock()
        except Exception:
            pass

    # --------------------------------------------------
    # HNSW 损坏棢�测与安全恢复
    # --------------------------------------------------
    def _is_hnsw_corrupted(self, error_str):
        """
        判断异常是否�?HNSW 索引物理损坏（��非临时性错误）�?        只匹配已确认的损坏模式，避免 SQLite 忙等误触发删库��?        """
        error_lower = error_str.lower()
        return any(kw in error_lower for kw in self._HNSW_CORRUPTION_KEYWORDS)

    def _is_sqlite_corrupted(self, error_str):
        """判断异常是否�?chroma.sqlite3 文件本身损坏（比 HNSW 损坏更底层）"""
        error_lower = error_str.lower()
        return any(kw in error_lower for kw in self._SQLITE_CORRUPTION_KEYWORDS)

    def _nuke_and_restore_from_backup(self):
        """
        SQLite 损坏/版本不兼容的终极恢复：核弹清理整个数据库目录 + �?JSON 备份重建�?        �?__init__ �?PersistentClient 构��失败时调用�?        恢复后设�?self.client / char_collection / story_collection�?        """
        import shutil
        import gc

        # 0. 关键：先关闭 PersistentClient，释�?SQLite 文件句柄
        #    Windows 下文件被占用�?shutil.rmtree 会报 WinError 32
        try:
            self.client = None
            gc.collect()
        except Exception:
            pass

        # 1. 核弹清理：删除整个数据库目录（包含旧 chroma.sqlite3�?
        print(f"  💣 核弹清理旧数据库目录: {self._persist_dir}")
        try:
            if os.path.exists(self._persist_dir):
                shutil.rmtree(self._persist_dir)
            os.makedirs(self._persist_dir, exist_ok=True)
        except Exception as e:
            print(f"  �?目录清理失败: {e}")
            raise RuntimeError(f"无法清理损坏的数据库目录，请手动删除后重�? {self._persist_dir}") from e

        # 释放旧锁、重新写入当�?PID
        self._release_lock()
        self._acquire_lock()

        # 2. 创建全新�?PersistentClient
        try:
            self.client = chromadb.PersistentClient(
                path=self._persist_dir,
                settings=Settings(anonymized_telemetry=False)
            )
        except Exception as e:
            raise RuntimeError(f"重建 ChromaDB 客户端失�? {e}") from e

        # 3. 创建空集合
        self.char_collection = self.client.get_or_create_collection(
            name="character_chunks",
            metadata={"hnsw:space": "cosine"}
        )
        self.story_collection = self.client.get_or_create_collection(
            name="story_chunks",
            metadata={"hnsw:space": "cosine"}
        )

        # 4. �?JSON 备份恢复数据
        if not os.path.exists(self._BACKUP_FILE):
            print("")
            print("")
            return

        char_restored = self._restore_from_backup(self.char_collection, "character_chunks")
        story_restored = self._restore_from_backup(self.story_collection, "story_chunks")

        total = char_restored + story_restored
        if total > 0:
            print(f"  �?数据库已�?JSON 备份恢复！角色切�? {char_restored}, 剧情切片: {story_restored}")
        else:
            print(f"  ⚠️ JSON 备份恢复失败或备份为空，请重新运�?chunk_data.py 入库")

    def _check_hnsw_dir_integrity(self, collection, collection_name):
        """
        棢�测集合的 HNSW 目录是否残缺（有 index_metadata.pickle 但没�?header.bin）��?        
        触发场景�?          集合�?delete+recreate 后，上次 upsert 全部失败（如 Cannot open header file），
          此时目录里只�?index_metadata.pickle，HNSW 实体文件缺失�?          count=0 会跳�?_validate_hnsw_index，但之后任何 upsert 都报 Cannot open header file�?        
        棢�测到残缺时：删除集合重建（空集合，无霢�恢复数据）��?        """
        try:
            # 获取集合�?ChromaDB 目录下的子目�?            # ChromaDB 将每个集合存�?persist_dir/{collection_uuid}/ 目录�?            collection_id = collection.id  # UUID 字符�?            hnsw_dir = os.path.join(self._persist_dir, str(collection_id))
            
            if not os.path.isdir(hnsw_dir):
                return  # 目录不存�?= 全新集合，正�?            
            # 有目录的情况：检�?header.bin 是否存在
            has_metadata = os.path.exists(os.path.join(hnsw_dir, "index_metadata.pickle"))
            has_header = os.path.exists(os.path.join(hnsw_dir, "header.bin"))
            
            if has_metadata and not has_header:
                # 残缺状��：有元数据但没�?HNSW 索引文件
                print(f"  ⚠️ {collection_name} HNSW目录残缺（有index_metadata.pickle但无header.bin），自动重建集合...")
                # 删除并重建集合（清除残缺目录�?
                self.client.delete_collection(collection_name)
                # 触发调用方重�?get_or_create（��过抛出丢�个特殊异常）
                raise RuntimeError(f"__HNSW_DIR_CORRUPT__:{collection_name}")
        except RuntimeError:
            raise  # 重新抛出，让外层 except 接管
        except Exception as e:
            # 获取集合 ID 失败等非关键错误，忽�?
            pass

    def _validate_hnsw_index(self, collection, collection_name):
        """
        用零向量执行丢��?query() 来验�?HNSW 索引是否正常�?        count() 只查 SQLite 行数，不�?HNSW 索引，无法检测索引损坏��?        此方法在初始化阶段调用，�?打开网页就报�?提前�?打开网页就自动修�?�?        
        棢�测到损坏时直�?re-raise，由 _safe_get_or_create_collection �?        已有恢复流程（API抢救 �?JSON备份 �?核弹清理）统丢�处理�?        """
        try:
            # 从已有数据获�?embedding 维度（get 不走 HNSW，安全）
            sample = collection.get(limit=1, include=["embeddings"])
            # 🔴 安全棢�查：ChromaDB 返回�?embedding 可能�?numpy ndarray
            # 不能�?`not array` 判断，会�?"ambiguous truth value" 错误
            emb_list = sample.get("embeddings")
            if emb_list is None or len(emb_list) == 0:
                return  # �?embedding 数据，跳过验�?            first_emb = emb_list[0]
            if first_emb is None:
                return
            dim = len(first_emb)
            # 零向�?query：语义上无意义，但足以触�?HNSW 索引搜索
            collection.query(query_embeddings=[[0.0] * dim], n_results=1)
        except Exception as e:
            err_str = str(e)
            # "Cannot open header file" = HNSW 索引文件（header.bin）根本不存在
            # 这是物理损坏/不完整状态，�?hnsw_lib_failed 同等严重，必须触发重�?            is_missing_file = "cannot open header file" in err_str.lower() or "header file" in err_str.lower()
            if self._is_hnsw_corrupted(err_str) or is_missing_file:
                # 静默 re-raise：让 _safe_get_or_create_collection �?except 块接管恢�?                # 不在这里打印，由外层统一输出修复进度，避免重复报错��成误解
                raise
            # �?HNSW 损坏的错误（如临时忙等），忽略，不打扰用�?
    def _safe_get_or_create_collection(self, name, _retry=0):
        """
        安全地获取或创建集合，如果索引确认损坏则自动删除重建�?        临时性错误会先重试，避免误删库��?        恢复优先级：1) API抢救  2) JSON备份还原  3) 空库重建
        """
        try:
            collection = self.client.get_or_create_collection(
                name=name,
                metadata={"hnsw:space": "cosine"}
            )
            # 验证集合是否可用：count() 查行数（只走 SQLite�?            count = collection.count()

            # ⚠️ 关键修复1：即�?count=0，也棢�测残�?HNSW 目录
            # 场景：集合被 delete+recreate 但上�?upsert 全部失败�?            #       index_metadata.pickle 存在�?header.bin 不存在��?            #       此时 count=0，跳�?validate，但之后任何 upsert 都报 Cannot open header file�?
            self._check_hnsw_dir_integrity(collection, name)

            # ⚠️ 关键修复2：count() 正常不代�?HNSW 索引正常�?            # 必须实际执行丢��?query() 才能棢��?HNSW 索引损坏�?
            if count > 0:
                self._validate_hnsw_index(collection, name)

            return collection
        except Exception as e:
            error_str = str(e)

            # HNSW 目录残缺（由 _check_hnsw_dir_integrity 棢�测并删除集合后抛出）
            # 直接重新 get_or_create_collection（获取全新的干净集合�?
            if "__HNSW_DIR_CORRUPT__" in error_str:
                print(f"  🔄 正在重建干净�?{name} 集合...")
                try:
                    collection = self.client.get_or_create_collection(
                        name=name,
                        metadata={"hnsw:space": "cosine"}
                    )
                    print(f"  �?{name} 集合已重建（HNSW目录已清理）")
                    return collection
                except Exception as e2:
                    print(f"  �?重建集合失败: {e2}")
                    raise RuntimeError(f"无法重建集合 {name}: {e2}") from e2

            # schema 版本不兼容（1.x 数据库被 0.6.x 打开）：'_type' KeyError
            # 这是不可恢复的，重试无意义，直接抛出�?__init__ 外层核弹处理
            is_schema_error = "'_type'" in error_str or error_str.strip("'\"") == "_type"
            if is_schema_error:
                raise

            # 先重试：临时性错误（文件锁��SQLite忙等）可能自行恢�?
            if _retry < 3 and not self._is_hnsw_corrupted(error_str):
                import time
                print(f"  ⚠️ {name} 初始化异常（第{_retry+1}次）�?秒后重试: {e}")
                time.sleep(2)
                return self._safe_get_or_create_collection(name, _retry=_retry+1)

            # 确认�?HNSW 物理损坏才删库重�?
            if self._is_hnsw_corrupted(error_str):
                print(f"  🔄 {name} 索引异常，正在自动修�?..")

                # 优先�?：尝试��过 API 抢救数据
                saved_data = self._try_rescue_data(name)

                # 删库重建
                try:
                    self.client.delete_collection(name)
                    collection = self.client.get_or_create_collection(
                        name=name,
                        metadata={"hnsw:space": "cosine"}
                    )
                except Exception as e2:
                    print(f"  �?删除损坏集合失败，尝试核弹清�? {e2}")
                    self._nuke_persist_dir()
                    self.client = chromadb.PersistentClient(
                        path=self._persist_dir,
                        settings=Settings(anonymized_telemetry=False)
                    )
                    collection = self.client.get_or_create_collection(
                        name=name,
                        metadata={"hnsw:space": "cosine"}
                    )

                # 优先�?：API抢救的数据还�?
                if saved_data:
                    try:
                        self._restore_rescued_data(collection, saved_data)
                        print(f"  �?{name} 已重建（API抢救恢复{saved_data['count']}条数据）")
                        return collection
                    except Exception:
                        print(f"  ⚠️ API抢救数据还原失败，尝试JSON备份...")

                # 优先�?：从 JSON 备份还原（无霢�重新�?Ollama，秒级恢复）
                restored = self._restore_from_backup(collection, name)
                if restored > 0:
                    print(f"  �?{name} 已重建（从JSON备份恢复{restored}条数据）")
                else:
                    print("")
                return collection
            else:
                # 非HNSW损坏的错误，重试也失败，直接抛出
                print(f"  �?{name} 初始化失败（非索引损坏）: {e}")
                raise

    def _try_rescue_data(self, collection_name):
        """??"""
        try:
            # �?get_or_create_collection �?get 方法尝试读取
            collection = self.client.get_or_create_collection(
                name=collection_name,
                metadata={"hnsw:space": "cosine"}
            )
            # 尝试�?get() 而非 query() 读取数据（get 不走 HNSW 索引�?            result = collection.get(include=["documents", "metadatas", "embeddings"])
            if result and result["ids"]:
                print(f"  🆘 抢救�?{len(result['ids'])} 条数据！")
                return {
                    "ids": result["ids"],
                    "documents": result["documents"],
                    "metadatas": result["metadatas"],
                    "embeddings": result["embeddings"],
                    "count": len(result["ids"]),
                }
        except Exception as rescue_err:
            pass  # backfill 失败�?get() 也会失败，直接走 JSON 备份恢复
        return None

    def _restore_rescued_data(self, collection, data):
        """??"""
        try:
            collection.upsert(
                ids=data["ids"],
                documents=data["documents"],
                metadatas=data["metadatas"],
                embeddings=data["embeddings"],
            )
            print("")
        except Exception as e:
            print(f"  ⚠️ 数据恢复写入失败: {e}")

    def _nuke_persist_dir(self):
        """核弹级清理：删除整个 ChromaDB 持久化目录并重建（最后手段）"""
        import shutil
        print(f"  💣 核弹清理：删�?{self._persist_dir}")
        try:
            if os.path.exists(self._persist_dir):
                shutil.rmtree(self._persist_dir)
            os.makedirs(self._persist_dir, exist_ok=True)
            self._release_lock()
            self._acquire_lock()
        except Exception as e:
            print(f"  �?核弹清理失败: {e}")

    # --------------------------------------------------
    # JSON 备份机制（HNSW 损坏时秒级恢复，无需重新�?Ollama�?    # --------------------------------------------------
    def save_backup(self):
        """
        将向量库全部数据保存�?JSON 备份文件�?        入库成功后调用，确保 HNSW 损坏时能快��恢复��?        备份文件存放�?BASE_DATA_DIR（不�?ChromaDB 目录内，删库不受影响）��?
        🔴 原子写入：先写临时文件，写完校验后再 rename 覆盖正式文件�?        防止崩溃/断电时写丢�半导致备�?JSON 截断损坏�?        """
        import time as _time
        backup = {
            "version": 1,
            "timestamp": _time.strftime("%Y-%m-%d %H:%M:%S"),
            "character_chunks": [],
            "story_chunks": [],
        }
        def _to_list(obj):
            """??"""
            if obj is None:
                return None
            if hasattr(obj, "tolist"):
                return obj.tolist()
            if isinstance(obj, list):
                return obj
            return list(obj)

        try:
            result = self.char_collection.get(include=["documents", "metadatas", "embeddings"])
            if result and result["ids"]:
                for i in range(len(result["ids"])):
                    backup["character_chunks"].append({
                        "id": result["ids"][i],
                        "document": result["documents"][i],
                        "metadata": result["metadatas"][i],
                        "embedding": _to_list(result["embeddings"][i]),
                    })
        except Exception as e:
            if self._is_not_found_error(e):
                # 集合引用过期，刷新后重试丢��?
                if self._refresh_collection("character_chunks"):
                    try:
                        result = self.char_collection.get(include=["documents", "metadatas", "embeddings"])
                        if result and result["ids"]:
                            for i in range(len(result["ids"])):
                                backup["character_chunks"].append({
                                    "id": result["ids"][i],
                                    "document": result["documents"][i],
                                    "metadata": result["metadatas"][i],
                                    "embedding": _to_list(result["embeddings"][i]),
                                })
                    except Exception as e2:
                        print(f"  ⚠️ 角色切片备份失败（刷新后仍出错）: {e2}")
                else:
                    print(f"  ⚠️ 角色切片备份失败: {e}")
            else:
                print(f"  ⚠️ 角色切片备份失败: {e}")

        try:
            result = self.story_collection.get(include=["documents", "metadatas", "embeddings"])
            if result and result["ids"]:
                for i in range(len(result["ids"])):
                    backup["story_chunks"].append({
                        "id": result["ids"][i],
                        "document": result["documents"][i],
                        "metadata": result["metadatas"][i],
                        "embedding": _to_list(result["embeddings"][i]),
                    })
        except Exception as e:
            if self._is_not_found_error(e):
                # 集合引用过期，刷新后重试丢��?
                if self._refresh_collection("story_chunks"):
                    try:
                        result = self.story_collection.get(include=["documents", "metadatas", "embeddings"])
                        if result and result["ids"]:
                            for i in range(len(result["ids"])):
                                backup["story_chunks"].append({
                                    "id": result["ids"][i],
                                    "document": result["documents"][i],
                                    "metadata": result["metadatas"][i],
                                    "embedding": _to_list(result["embeddings"][i]),
                                })
                    except Exception as e2:
                        print(f"  ⚠️ 剧情切片备份失败（刷新后仍出错）: {e2}")
                else:
                    print(f"  ⚠️ 剧情切片备份失败: {e}")
            else:
                print(f"  ⚠️ 剧情切片备份失败: {e}")

        try:
            os.makedirs(os.path.dirname(self._BACKUP_FILE), exist_ok=True)

            # 🔴 原子写入：先�?.tmp 文件，成功后 rename 覆盖正式备份
            # 如果写入过程中崩�?断电�?tmp 损坏但正式备份文件仍完好
            tmp_file = self._BACKUP_FILE + ".tmp"
            with open(tmp_file, "w", encoding="utf-8") as f:
                json.dump(backup, f, ensure_ascii=False)
                f.flush()
                os.fsync(f.fileno())  # 强制刷盘，防�?OS 缓存未写�?
            # 校验：读�?.tmp 确认 JSON 完整�?
            try:
                with open(tmp_file, "r", encoding="utf-8") as f:
                    json.load(f)  # 能解�?= 完整
            except (json.JSONDecodeError, Exception) as verify_err:
                print(f"  ⚠️ 备份校验失败（文件可能不完整�? {verify_err}")
                # 不覆盖正式备份，保留上次的好备份
                try:
                    os.remove(tmp_file)
                except OSError:
                    pass
                return

            # 校验通过，原子替换正式备�?            # Windows 不支持原�?rename 覆盖，需先删�?
            try:
                if os.path.exists(self._BACKUP_FILE):
                    os.replace(tmp_file, self._BACKUP_FILE)
                else:
                    os.rename(tmp_file, self._BACKUP_FILE)
            except OSError:
                # rename 失败（极罕见），尝试 copy 方式
                import shutil
                shutil.copy2(tmp_file, self._BACKUP_FILE)
                os.remove(tmp_file)

            char_count = len(backup["character_chunks"])
            story_count = len(backup["story_chunks"])
            print("")
        except Exception as e:
            print(f"  ⚠️ 备份文件写入失败: {e}")

    def _restore_from_backup(self, collection, collection_name):
        """
        �?JSON 备份文件恢复数据到指定集合��?        返回恢复的条目数�? 表示无备份或恢复失败）��?
        🔴 容错解析：即�?JSON 被截断（写一半崩溃），也尝试部分恢复�?        """
        if not os.path.exists(self._BACKUP_FILE):
            return 0

        backup = None

        # 尝试1：正常解�?
        try:
            with open(self._BACKUP_FILE, "r", encoding="utf-8") as f:
                backup = json.load(f)
        except json.JSONDecodeError as e:
            print(f"  ⚠️ 备份 JSON 不完整（可能写入时崩溃），尝试容错恢�?..")
            backup = self._try_parse_truncated_backup(str(e))
        except Exception as e:
            print(f"  ⚠️ 读取备份文件失败: {e}")
            return 0

        if not backup:
            return 0

        # 根据集合名��择对应的备份数�?        key = "character_chunks" if collection_name == "character_chunks" else "story_chunks"
        chunks = backup.get(key, [])
        if not chunks:
            return 0

        try:
            # 分批还原（每�?0条，避免单次写入太大导致低配电脑索引损坏�?            batch_size = 10
            total_restored = 0
            for start in range(0, len(chunks), batch_size):
                batch = chunks[start:start + batch_size]
                # 跳过不完整的条目（缺少必要字段）
                valid_batch = [c for c in batch
                               if all(k in c for k in ("id", "document", "metadata", "embedding"))
                               and c["embedding"] is not None]
                if not valid_batch:
                    continue
                collection.upsert(
                    ids=[c["id"] for c in valid_batch],
                    documents=[c["document"] for c in valid_batch],
                    metadatas=[c["metadata"] for c in valid_batch],
                    embeddings=[c["embedding"] for c in valid_batch],
                )
                total_restored += len(valid_batch)
            print(f"  🆘 从JSON备份恢复 {total_restored} 条数据到 {collection_name}")
            return total_restored
        except Exception as e:
            print(f"  ⚠️ JSON备份恢复失败: {e}")
            return 0

    def _try_parse_truncated_backup(self, error_msg):
        """
        尝试从截断的 JSON 备份中抢救数据��?        策略：��步截断尾部，尝试补�?JSON 括号使其可解析��?        """
        try:
            with open(self._BACKUP_FILE, "r", encoding="utf-8") as f:
                raw = f.read()
        except Exception:
            return None

        if not raw or len(raw) < 50:
            return None

        # 策略1：找到最后一个完整的 "}" �?"]"，截断后面的内容并补�?        # 倒序查找朢�后一个完整的条目结束位置
        for end_marker in ['}]', '}]}', '}}']:
            last_pos = raw.rfind(end_marker)
            if last_pos > 0:
                truncated = raw[:last_pos + len(end_marker)]
                # 尝试补全外层括号
                for suffix in ['', '}', ']}', ']}']:
                    try:
                        candidate = truncated + suffix
                        result = json.loads(candidate)
                        if isinstance(result, dict):
                            char_count = len(result.get("character_chunks", []))
                            story_count = len(result.get("story_chunks", []))
                            print("")
                            return result
                    except (json.JSONDecodeError, Exception):
                        continue

        print("")
        return None

    def _try_recover_collection(self, collection_name):
        """
        HNSW 损坏时恢复：删库重建 �?JSON 备份还原（失败则核弹清理后重建）�?        """
        logger.warning("写入时检测到 %s HNSW 索引损坏，尝试从 JSON 备份恢复", collection_name)

        try:
            self.client.delete_collection(collection_name)
            collection = self.client.get_or_create_collection(
                name=collection_name,
                metadata={"hnsw:space": "cosine"}
            )
        except Exception:
            self._nuke_persist_dir()
            self.client = chromadb.PersistentClient(
                path=self._persist_dir,
                settings=Settings(anonymized_telemetry=False)
            )
            collection = self.client.get_or_create_collection(
                name=collection_name,
                metadata={"hnsw:space": "cosine"}
            )
            other_name = "character_chunks" if collection_name == "story_chunks" else "story_chunks"
            self._refresh_collection(other_name)
            other_collection = (
                self.char_collection if other_name == "character_chunks" else self.story_collection
            )
            self._restore_from_backup(other_collection, other_name)

        restored = self._restore_from_backup(collection, collection_name)
        if not restored:
            logger.warning("%s JSON 备份为空或恢复失败，集合已重建为空库", collection_name)

        if collection_name == "character_chunks":
            self.char_collection = collection
        else:
            self.story_collection = collection

        return True

    def validate_hnsw_index(self):
        """
        验证 HNSW 索引是否可用（��过已有 embedding 做一�?query）��?        解决核心问题：count() 不走 HNSW，导致初始化时检测不到索引损坏，
        直到用户发消�?query() 时才报错�?        本方法用集合内已有的丢��?embedding �?query，如�?HNSW 损坏则自动修复��?        不依�?Ollama（复用已�?embedding），不增加显存压力��?        """
        for name in ["character_chunks", "story_chunks"]:
            collection = self.char_collection if name == "character_chunks" else self.story_collection
            try:
                count = collection.count()
                if count == 0:
                    continue  # 空集合无霢�验证
                # �?get() 取一条已�?embedding（get 不走 HNSW，不会触发损坏错误）
                sample = collection.get(limit=1, include=["embeddings"])
                emb_list = sample.get("embeddings") if sample else None
                if emb_list is None or len(emb_list) == 0:
                    continue
                first_emb = emb_list[0]
                if first_emb is None:
                    continue
                # 用这�?embedding �?query �?这才真正�?HNSW 索引
                collection.query(
                    query_embeddings=[first_emb if isinstance(first_emb, list) else list(first_emb)],
                    n_results=1,
                )
            except Exception as e:
                error_str = str(e)
                if self._is_hnsw_corrupted(error_str):
                    print(f"  ⚠️ {name} HNSW索引验证失败，正在自动修�?..")
                    self._try_recover_collection(name)
                else:
                    # �?HNSW 损坏（如临时锁��网络等），仅警�?
                    print(f"  ⚠️ {name} HNSW验证异常（非索引损坏�? {e}")

    def _get_ollama_options(self):
        """??"""
        opts = {}
        if _OLLAMA_NUM_GPU >= 0:
            opts["num_gpu"] = _OLLAMA_NUM_GPU
        return opts if opts else None

    def _get_embedding_options(self):
        """构建 Embedding 专用 Ollama 选项（强�?GPU 加��）"""
        opts = {"num_gpu": _EMBEDDING_NUM_GPU}
        return opts

    def warmup_embedding_model(self, timeout=30):
        """
        预热 embedding 模型�?        1. 棢��?Ollama 服务是否在线
        2. 棢��?embedding 模型是否已拉�?        3. 发一条短文本强制加载模型�?GPU
        带超时保护（默认30秒），超时则跳过预热直接继续�?        """
        import time as _time
        from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeout

        print(f"  🔥 预热 Embedding 模型（{EMBEDDING_MODEL}，num_gpu={_EMBEDDING_NUM_GPU}�?..")

        # ---- �?步：棢��?Ollama 服务是否在线 ----
        try:
            model_list = ollama.list()
        except Exception as e:
            print("")
            print(f"     错误: {e}")
            print(f"     💡 解决：打弢�终端运行 'ollama serve' 或启�?Ollama 桌面应用")
            return False

        # ---- �?步：棢�查模型是否已拉取 ----
        available_models = []
        try:
            if hasattr(model_list, 'models'):
                # ollama-python >= 0.4
                available_models = [m.model for m in model_list.models]
            elif isinstance(model_list, dict) and "models" in model_list:
                available_models = [m.get("name", m.get("model", "")) for m in model_list["models"]]
        except Exception:
            pass

        # 模型名可能带或不�?:latest 后缀
        model_found = any(
            EMBEDDING_MODEL in name or name.startswith(EMBEDDING_MODEL)
            for name in available_models
        )

        if not model_found:
            print("")
            print(f"     💡 请在终端运行: ollama pull {EMBEDDING_MODEL}")
            print(f"     当前已有模型: {available_models[:5]}")
            return False

        print(f"  �?Ollama 在线，模型已就绪，开始加载到 GPU（超时{timeout}s�?..")

        # ---- �?步：实际预热（带超时�?----
        t0 = _time.time()

        def _do_warmup():
            return ollama.embed(
                model=EMBEDDING_MODEL,
                input="预热测试",
                options=self._get_embedding_options(),
                keep_alive="10m",
            )

        try:
            with ThreadPoolExecutor(max_workers=1) as executor:
                future = executor.submit(_do_warmup)
                result = future.result(timeout=timeout)
            dim = len(result["embeddings"][0]) if result.get("embeddings") else 0
            elapsed = _time.time() - t0
            print("")
            return True
        except FuturesTimeout:
            elapsed = _time.time() - t0
            print("")
            print("")
            print(f"     💡 尝试：ollama stop 其他模型，或等待首批embedding自动加载")
            return False
        except Exception as e:
            elapsed = _time.time() - t0
            print(f"  ⚠️ 预热失败（{elapsed:.1f}s�? {e}")
            print("")
            return False

    def _get_embeddings_batch(self, texts):
        """
        批量生成文本向量�?        分子批次调用 Ollama（每批最�?EMBEDDING_BATCH_SIZE 条）�?        """
        if not texts:
            return []

        import time as _time
        t0 = _time.time()

        # 小批量直接调用（无需拆分�?
        if len(texts) <= EMBEDDING_BATCH_SIZE:
            result = self._embed_one_batch(texts)
            elapsed = _time.time() - t0
            if elapsed > 0.01:
                speed = len(texts) / elapsed
                print(f"  📐 Embedding 完成：{len(texts)} 条，{elapsed:.1f}s（{speed:.0f} �?秒）")
            return result

        # 大批量：分子批次处理
        all_embeddings = []
        total_batches = (len(texts) + EMBEDDING_BATCH_SIZE - 1) // EMBEDDING_BATCH_SIZE

        for i in range(0, len(texts), EMBEDDING_BATCH_SIZE):
            batch_texts = texts[i:i + EMBEDDING_BATCH_SIZE]
            batch_num = i // EMBEDDING_BATCH_SIZE + 1

            if total_batches > 1:
                print(f"  📐 Embedding 子批�?{batch_num}/{total_batches}（{len(batch_texts)}条）...")

            batch_emb = self._embed_one_batch(batch_texts)
            all_embeddings.extend(batch_emb)

            # 🔴 批次间休�?防止GPU/CPU持续100%满载
            if batch_num < total_batches:  # 朢�后一批不霢�要休�?                if EMBEDDING_BATCH_SLEEP > 0:
                    _time.sleep(EMBEDDING_BATCH_SLEEP)  # 可配置休息时�?
        elapsed = _time.time() - t0
        speed = len(texts) / elapsed if elapsed > 0 else 0
        print(f"  📐 Embedding 全部完成：{len(texts)} 条，{elapsed:.1f}s（{speed:.0f} �?秒）")
        return all_embeddings

    def _embed_one_batch(self, texts):
        """??"""
        import time as _time
        t0 = _time.time()
        try:
            result = ollama.embed(
                model=EMBEDDING_MODEL,
                input=texts,
                options=self._get_embedding_options(),
                keep_alive="10m",
            )
            elapsed = _time.time() - t0
            if elapsed > 2:
                # 超过 2 秒才报告，避免刷�?
                print(f"     ⏱️ {len(texts)}�?embedding 耗时 {elapsed:.1f}s "
                      f"({len(texts)/elapsed:.0f} �?�?")
            return result["embeddings"]
        except Exception as e:
            error_str = str(e).lower()
            # 🔴 OOM 时自动���化为 CPU 模式重试�?G 显存常见问题�?
            if any(kw in error_str for kw in ["out of memory", "oom", "cuda", "gpu"]):
                print(f"  ⚠️ GPU Embedding OOM，自动切换到 CPU 模式重试...")
                try:
                    cpu_opts = {"num_gpu": 0}
                    result = ollama.embed(model=EMBEDDING_MODEL, input=texts, options=cpu_opts)
                    return result["embeddings"]
                except Exception as e2:
                    print(f"  �?CPU 模式 Embedding 也失�? {e2}")
                    return [None] * len(texts)
            print(f"  ⚠️ Embedding 子批次失败，逢�化为逐条生成: {e}")
            # 逢�化为逐条生成
            embeddings = []
            for text in texts:
                emb = self._get_embedding(text)
                embeddings.append(emb)
            return embeddings

    def _get_embedding(self, text):
        """??"""
        try:
            result = ollama.embed(model=EMBEDDING_MODEL, input=text, options=self._get_ollama_options())
            return result["embeddings"][0]
        except Exception as e:
            error_str = str(e).lower()
            # 🔴 OOM 时自动���化为 CPU 模式重试
            if any(kw in error_str for kw in ["out of memory", "oom", "cuda", "gpu"]):
                print(f"  ⚠️ GPU Embedding OOM，自动切换到 CPU 模式重试...")
                try:
                    cpu_opts = {"num_gpu": 0}
                    result = ollama.embed(model=EMBEDDING_MODEL, input=text, options=cpu_opts)
                    return result["embeddings"][0]
                except Exception as e2:
                    print(f"  �?CPU 模式 Embedding 也失�? {e2}")
                    return None
            print(f"  ⚠️ Embedding 生成失败: {e}")
            return None

    def _make_id(self, text, metadata):
        """??"""
        raw = (
            f"{metadata.get('character', '')}"
            f"{metadata.get('chunk_type', '')}"
            f"{metadata.get('relation_pair', '')}"
            f"{metadata.get('target_person', '')}"
            f"{metadata.get('emotion', '')}"
            f"{metadata.get('scene', '')}"
            f"{metadata.get('source_file', '')}"
            f"{metadata.get('sequence', '')}"
            f"{metadata.get('world_type', '')}"
            f"{text[:80]}"
        )
        return hashlib.md5(raw.encode()).hexdigest()

    def _save_failed_chunks(self, failed_chunks, kind, label=""):
        """??"""
        if not failed_chunks:
            return
        import time as _time
        os.makedirs(CHUNK_FAILED_DIR, exist_ok=True)
        ts = _time.strftime("%Y%m%d_%H%M%S")
        path = os.path.join(CHUNK_FAILED_DIR, f"{kind}_{label}_{ts}.json")
        try:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(failed_chunks, f, ensure_ascii=False, indent=2)
            logger.warning("已保�?%d 条失败切片到 %s", len(failed_chunks), path)
        except OSError as e:
            logger.error("保存失败切片记录失败: %s", e)

    def _add_chunks_batch(self, chunks, collection_name, label="切片"):
        """
        通用批量入库（流水线 embedding + 写入）��?        返回 {"success": int, "failed": int, "failed_chunks": list}
        """
        empty = {"success": 0, "failed": 0, "failed_chunks": []}
        if not chunks:
            return empty

        collection = (
            self.char_collection if collection_name == "character_chunks"
            else self.story_collection
        )
        kind = "character" if collection_name == "character_chunks" else "story"

        import time as _time
        t0 = _time.time()
        PIPELINE_BATCH = EMBEDDING_BATCH_SIZE
        WRITE_BATCH = 10
        total_success = 0
        failed_chunks = []
        total = len(chunks)

        for pipe_start in range(0, total, PIPELINE_BATCH):
            pipe_end = min(pipe_start + PIPELINE_BATCH, total)
            pipe_chunks = chunks[pipe_start:pipe_end]
            pipe_num = pipe_start // PIPELINE_BATCH + 1
            total_pipes = (total + PIPELINE_BATCH - 1) // PIPELINE_BATCH
            logger.info(
                "流水�?%d/%d�?d条）%s embedding + 写入",
                pipe_num, total_pipes, len(pipe_chunks), label,
            )

            pipe_texts = [c["text"] for c in pipe_chunks]
            try:
                pipe_embeddings = self._embed_one_batch(pipe_texts)
            except Exception as e:
                logger.warning("�?d�?embedding 失败: %s", pipe_num, e)
                for c in pipe_chunks:
                    failed_chunks.append({**c, "_error": f"embedding_batch: {e}"})
                continue

            seen_ids = {}
            ids, valid_embeddings, valid_documents, valid_metadatas = [], [], [], []
            id_to_chunk = {}

            for i, chunk in enumerate(pipe_chunks):
                if i >= len(pipe_embeddings) or pipe_embeddings[i] is None:
                    failed_chunks.append({**chunk, "_error": "embedding_none"})
                    continue
                chunk_id = self._make_id(chunk["text"], chunk["metadata"])
                clean_meta = {k: str(v) for k, v in chunk["metadata"].items()}
                id_to_chunk[chunk_id] = chunk

                if chunk_id in seen_ids:
                    idx = seen_ids[chunk_id]
                    valid_embeddings[idx] = pipe_embeddings[i]
                    valid_documents[idx] = chunk["text"]
                    valid_metadatas[idx] = clean_meta
                else:
                    seen_ids[chunk_id] = len(ids)
                    ids.append(chunk_id)
                    valid_embeddings.append(pipe_embeddings[i])
                    valid_documents.append(chunk["text"])
                    valid_metadatas.append(clean_meta)

            if not ids:
                continue

            for w_start in range(0, len(ids), WRITE_BATCH):
                batch_ids = ids[w_start:w_start + WRITE_BATCH]
                batch_emb = valid_embeddings[w_start:w_start + WRITE_BATCH]
                batch_doc = valid_documents[w_start:w_start + WRITE_BATCH]
                batch_meta = valid_metadatas[w_start:w_start + WRITE_BATCH]

                try:
                    collection.upsert(
                        ids=batch_ids,
                        embeddings=batch_emb,
                        documents=batch_doc,
                        metadatas=batch_meta,
                    )
                    total_success += len(batch_ids)
                    try:
                        collection.count()
                    except Exception:
                        pass
                except Exception as e:
                    error_str = str(e)
                    if self._is_hnsw_corrupted(error_str):
                        if self._try_recover_collection(collection_name):
                            collection = (
                                self.char_collection if collection_name == "character_chunks"
                                else self.story_collection
                            )
                            try:
                                collection.upsert(
                                    ids=batch_ids,
                                    embeddings=batch_emb,
                                    documents=batch_doc,
                                    metadatas=batch_meta,
                                )
                                total_success += len(batch_ids)
                                continue
                            except Exception:
                                pass
                    logger.warning("%s切片批量写入失败: %s", label, e)
                    for j in range(len(batch_ids)):
                        cid = batch_ids[j]
                        try:
                            collection.upsert(
                                ids=[cid],
                                embeddings=[batch_emb[j]],
                                documents=[batch_doc[j]],
                                metadatas=[batch_meta[j]],
                            )
                            total_success += 1
                        except Exception as e2:
                            src = id_to_chunk.get(cid, {})
                            failed_chunks.append({
                                "text": batch_doc[j],
                                "metadata": batch_meta[j],
                                "_error": str(e2),
                                "_chunk_id": cid,
                                "_source": src.get("metadata", {}),
                            })

            del pipe_embeddings, pipe_texts, ids, valid_embeddings, valid_documents, valid_metadatas
            import gc
            gc.collect()

            if pipe_end < total and EMBEDDING_BATCH_SLEEP > 0:
                _time.sleep(EMBEDDING_BATCH_SLEEP)

        elapsed = _time.time() - t0
        speed = total / elapsed if elapsed > 0 else 0
        failed = len(failed_chunks)
        logger.info(
            "%s入库完成：成�?%d/%d，失�?%d�?.1fs�?.0f �?秒）",
            label, total_success, total, failed, elapsed, speed,
        )
        if failed_chunks:
            self._save_failed_chunks(failed_chunks, kind, label)

        result = {"success": total_success, "failed": failed, "failed_chunks": failed_chunks}
        self._last_batch_result = result
        return result

    def add_character_chunks_batch(self, chunks):
        """??"""
        r = self._add_chunks_batch(chunks, "character_chunks", "角色")
        return r["success"]

    def add_story_chunks_batch(self, chunks):
        """??"""
        r = self._add_chunks_batch(chunks, "story_chunks", "剧情")
        return r["success"]

    def _fallback_add_one_by_one(self, chunks, embeddings, collection_type):
        """批量写入失败时���化为逐条写入"""
        success = 0
        for i, chunk in enumerate(chunks):
            if embeddings[i] is None:
                continue
            if collection_type == "character":
                if self.add_character_chunk(chunk["text"], chunk["metadata"]):
                    success += 1
            else:
                if self.add_story_chunk(chunk["text"], chunk["metadata"]):
                    success += 1
        return success

    def add_character_chunk(self, text, metadata):
        """
        添加角色切片到向量库
        metadata 必须包含�?          - character: 角色�?          - chunk_type: char_persona/char_dialogue/char_emotion/char_relation/char_relation_graph
          - emotion: 情绪标签（可选）
          - scene: 场景标签（可选）
          - target_person: 互动对象（可选）
        """
        embedding = self._get_embedding(text)
        if not embedding:
            return False

        chunk_id = self._make_id(text, metadata)

        # 确保 metadata 值都是字符串（ChromaDB 要求�?        clean_meta = {k: str(v) for k, v in metadata.items()}

        try:
            self.char_collection.upsert(
                ids=[chunk_id],
                embeddings=[embedding],
                documents=[text],
                metadatas=[clean_meta]
            )
            return True
        except Exception as e:
            error_str = str(e)
            if self._is_hnsw_corrupted(error_str):
                if self._try_recover_collection("character_chunks"):
                    try:
                        self.char_collection.upsert(
                            ids=[chunk_id],
                            embeddings=[embedding],
                            documents=[text],
                            metadatas=[clean_meta]
                        )
                        return True
                    except Exception:
                        pass
            print(f"  ⚠️ 角色切片入库失败: {e}")
            return False

    def add_story_chunk(self, text, metadata):
        """
        添加剧情切片到向量库
        metadata 必须包含�?          - chunk_type: story_scene/story_plot/story_world
          - source_file: 来源文件�?          - sequence: 序号（保证时序）
          - title: 场景/事件标题（可选）
          - characters: 涉及角色（可选）
        """
        embedding = self._get_embedding(text)
        if not embedding:
            return False

        chunk_id = self._make_id(text, metadata)
        clean_meta = {k: str(v) for k, v in metadata.items()}

        try:
            self.story_collection.upsert(
                ids=[chunk_id],
                embeddings=[embedding],
                documents=[text],
                metadatas=[clean_meta]
            )
            return True
        except Exception as e:
            error_str = str(e)
            if self._is_hnsw_corrupted(error_str):
                if self._try_recover_collection("story_chunks"):
                    try:
                        self.story_collection.upsert(
                            ids=[chunk_id],
                            embeddings=[embedding],
                            documents=[text],
                            metadatas=[clean_meta]
                        )
                        return True
                    except Exception:
                        pass
            print(f"  ⚠️ 剧情切片入库失败: {e}")
            return False

    def query_character(self, query_text, character=None, chunk_type=None,
                        emotion=None, n_results=3):
        """
        棢�索角色切�?        优先语义匹配，可附加过滤条件
        """
        embedding = self._get_embedding(query_text)
        if not embedding:
            return []

        # 构建过滤条件
        where_filters = []
        if character:
            where_filters.append({"character": character})
        if chunk_type:
            where_filters.append({"chunk_type": chunk_type})
        if emotion:
            where_filters.append({"emotion": emotion})

        where = None
        if len(where_filters) == 1:
            where = where_filters[0]
        elif len(where_filters) > 1:
            where = {"$and": where_filters}

        try:
            results = self.char_collection.query(
                query_embeddings=[embedding],
                where=where,
                n_results=n_results,
                include=["documents", "metadatas", "distances"]
            )
            return self._format_results(results)
        except Exception as e:
            error_str = str(e)
            if self._is_hnsw_corrupted(error_str):
                # 查询时遇到索引损坏，尝试修复
                if self._try_recover_collection("character_chunks"):
                    return []  # 修复后返回空结果，需要重新入�?            print(f"  ⚠️ 角色棢�索失�? {e}")
            return []

    def query_story(self, query_text, chunk_type=None, source_file=None,
                    world_type=None, n_results=3):
        """
        棢�索剧情切�?        语义 + 时序双重优先
        world_type: 世界观分类过滤（势力/地理/规则/历史），仅对 story_world 类型切片有效
        """
        embedding = self._get_embedding(query_text)
        if not embedding:
            return []

        where_filters = []
        if chunk_type:
            where_filters.append({"chunk_type": chunk_type})
        if source_file:
            where_filters.append({"source_file": source_file})
        if world_type:
            where_filters.append({"world_type": world_type})

        where = None
        if len(where_filters) == 1:
            where = where_filters[0]
        elif len(where_filters) > 1:
            where = {"$and": where_filters}

        try:
            results = self.story_collection.query(
                query_embeddings=[embedding],
                where=where,
                n_results=n_results,
                include=["documents", "metadatas", "distances"]
            )
            # �?sequence 排序保证时序
            formatted = self._format_results(results)
            formatted.sort(key=lambda x: int(x["metadata"].get("sequence", "0")))
            return formatted
        except Exception as e:
            error_str = str(e)
            if self._is_hnsw_corrupted(error_str):
                if self._try_recover_collection("story_chunks"):
                    return []
            print(f"  ⚠️ 剧情棢�索失�? {e}")
            return []

    def _format_results(self, results):
        """格式�?ChromaDB 返回结果"""
        if not results or not results["documents"] or not results["documents"][0]:
            return []

        formatted = []
        for i, doc in enumerate(results["documents"][0]):
            formatted.append({
                "text": doc,
                "metadata": results["metadatas"][0][i] if results["metadatas"] else {},
                "distance": results["distances"][0][i] if results["distances"] else 0,
            })
        return formatted

    def get_persona_chunk(self, character):
        """获取角色的基硢�人设切片（固定调用）"""
        try:
            results = self.char_collection.get(
                where={"$and": [
                    {"character": character},
                    {"chunk_type": "char_persona"}
                ]},
                include=["documents", "metadatas"]
            )
            if results and results["documents"]:
                text = results["documents"][0]  # 返回第一个人设切�?                # 安全截断，防止异常数据导�?prompt 超长
                return text if len(text) <= MAX_CHAR_CONTEXT else text[:MAX_CHAR_CONTEXT]
        except Exception:
            pass
        return None

    def get_stats(self):
        """??"""
        char_count = self._safe_count("character_chunks")
        story_count = self._safe_count("story_chunks")
        return {
            "character_chunks": char_count,
            "story_chunks": story_count,
        }

    def _safe_collection_get(self, collection_name, where=None, include=None):
        """
        安全的集�?get 操作，自动处理集合引用过期和 HNSW 损坏�?        �?NotFoundError 自动刷新引用重试；对 HNSW 损坏自动恢复重试�?        返回查询结果，失败返�?None�?        """
        collection = self.char_collection if collection_name == "character_chunks" else self.story_collection

        for attempt in range(2):
            try:
                kwargs = {}
                if where is not None:
                    kwargs["where"] = where
                if include is not None:
                    kwargs["include"] = include
                return collection.get(**kwargs)
            except Exception as e:
                error_str = str(e)
                if self._is_not_found_error(e):
                    print(f"  ⚠️ {collection_name} 集合引用已过期，正在刷新...")
                    if self._refresh_collection(collection_name):
                        collection = self.char_collection if collection_name == "character_chunks" else self.story_collection
                        continue  # 刷新后重�?                    return None
                elif self._is_hnsw_corrupted(error_str):
                    print(f"  ⚠️ {collection_name} 查询时检测到 HNSW 损坏，尝试恢�?..")
                    if self._try_recover_collection(collection_name):
                        collection = self.char_collection if collection_name == "character_chunks" else self.story_collection
                        continue  # 恢复后重�?                    return None
                else:
                    print(f"  ⚠️ {collection_name} get 操作失败: {e}")
                    return None
        return None

    def _safe_count(self, collection_name):
        """
        安全获取集合计数，自动处�?NotFoundError（集�?UUID 过期）��?        �?Collection 对象的缓�?UUID 不再�?Rust 后端识别时，
        自动刷新引用并重试��?        """
        collection = self.char_collection if collection_name == "character_chunks" else self.story_collection
        try:
            return collection.count()
        except Exception as e:
            if self._is_not_found_error(e):
                print(f"  ⚠️ {collection_name} 集合引用已过期，正在刷新...")
                if self._refresh_collection(collection_name):
                    collection = self.char_collection if collection_name == "character_chunks" else self.story_collection
                    try:
                        return collection.count()
                    except Exception:
                        pass
            # �?NotFoundError 或刷新后仍失�?�?返回 -1 标记异常
            print(f"  ⚠️ 获取 {collection_name} 计数失败: {e}")
            return -1

    def clear_character(self, character):
        """??"""
        try:
            results = self.char_collection.get(
                where={"character": character},
                include=[]
            )
            if results and results["ids"]:
                self.char_collection.delete(ids=results["ids"])
                return len(results["ids"])
        except Exception as e:
            if self._is_not_found_error(e):
                # 集合引用过期，刷新后重试
                if self._refresh_collection("character_chunks"):
                    try:
                        results = self.char_collection.get(
                            where={"character": character},
                            include=[]
                        )
                        if results and results["ids"]:
                            self.char_collection.delete(ids=results["ids"])
                            return len(results["ids"])
                    except Exception:
                        pass
        return 0

    def clear_all(self):
        """??"""
        try:
            # 尝试删除，如果索引损坏可能导致删除失败，捕获异常后重�?
            try:
                self.client.delete_collection("character_chunks")
            except Exception:
                pass  # 忽略删除失败，下面会重建
            try:
                self.client.delete_collection("story_chunks")
            except Exception:
                pass
            
            # 使用安全方法重建
            self.char_collection = self._safe_get_or_create_collection("character_chunks")
            self.story_collection = self._safe_get_or_create_collection("story_chunks")
        except Exception as e:
            print(f"  ⚠️ 清空失败: {e}")


# ==========================
# RAG 棢��?+ Prompt 组装�?# ==========================
class RAGRetriever:
    """
    RAG 棢�索与 Prompt 组装
    负责根据查询意图组合朢�优切片，控制总字�?    """

    def __init__(self, vector_store=None):
        self.vs = vector_store or VectorStore()

    # --------------------------------------------------
    # 角色对话场景（bt.py 使用�?    # --------------------------------------------------
    def retrieve_for_chat(self, character, user_message, max_chars=MAX_CHAR_CONTEXT,
                          all_characters=None):
        """角色对话检索：人设 + 关系 + 养成；对白从剧情库补充"""
        parts = []
        used_chars = 0

        persona = self.vs.get_persona_chunk(character)
        if persona:
            parts.append(("【角色人设】", persona))
            used_chars += len(persona)

        mentioned = self._detect_mentioned_characters(user_message, character, all_characters)
        if mentioned:
            for target in mentioned[:2]:
                relation_text = self._get_relation_chunk(character, target)
                if relation_text and used_chars + len(relation_text) <= max_chars * 0.7:
                    parts.append(("【关系图谱】", relation_text))
                    used_chars += len(relation_text)

        remaining = max_chars - used_chars
        if remaining > 100:
            recall_k = max(RERANK_FINAL_K, RERANK_RECALL_K)
            matches = self.vs.query_character(
                query_text=user_message,
                character=character,
                n_results=recall_k,
            )
            matches = mmr_select(matches, RERANK_FINAL_K, MMR_LAMBDA)
            guide_keywords = ("配队", "光锥", "遗器", "毕业", "养成", "攻略", "副本", "材料")
            prefer_guide = any(kw in user_message for kw in guide_keywords)
            dialogue_keywords = ("怎么说", "台词", "说话", "对话", "语气", "口头禅", "说什么")
            prefer_story = any(kw in user_message for kw in dialogue_keywords)

            for m in matches:
                if m["metadata"].get("chunk_type") in ("char_persona", "char_relation_graph"):
                    continue
                ctype = m["metadata"].get("chunk_type", "")
                if prefer_guide and ctype not in ("char_guide", "char_emotion"):
                    continue
                if not prefer_guide and ctype == "char_guide":
                    continue
                text = m["text"]
                if used_chars + len(text) <= max_chars:
                    chunk_label = CHUNK_TYPES.get(ctype, "参考")
                    parts.append((f"【{chunk_label}】", text))
                    used_chars += len(text)
                if used_chars >= max_chars * 0.9:
                    break

            if prefer_story and used_chars < max_chars * 0.85:
                story_hits = self.vs.query_story(
                    query_text=f"{character} {user_message}",
                    chunk_type="story_scene",
                    n_results=2,
                )
                for r in story_hits:
                    text = r.get("text", "")
                    if character not in text:
                        continue
                    if used_chars + len(text) > max_chars:
                        continue
                    parts.append(("【剧情对白】", text))
                    used_chars += len(text)
                    break

        return parts, used_chars


    def _detect_mentioned_characters(self, message, current_char, all_characters=None):
        """
        棢�测用户消息中是否提及其他角色名��?        返回提及的角色名列表（不含当前对话角色）�?        """
        if not all_characters:
            return []

        mentioned = []
        for char in all_characters:
            if char != current_char and char in message:
                mentioned.append(char)
        return mentioned

    def _get_relation_chunk(self, character, target_person):
        """
        从向量库中检索角色对目标角色的关系切片��?        优先�?char_relation_graph（LLM分析，按 relation_pair 双向匹配），
        其次�?char_relation（台词提取）�?        """
        try:
            pair_key = "|".join(sorted([character, target_person]))
            results = self.vs.char_collection.get(
                where={"$and": [
                    {"chunk_type": "char_relation_graph"},
                    {"relation_pair": pair_key},
                ]},
                include=["documents"]
            )
            if results and results["documents"]:
                return results["documents"][0]

            # 兼容旧数据：�?character + target_person 单向查询
            results = self.vs.char_collection.get(
                where={"$and": [
                    {"character": character},
                    {"chunk_type": "char_relation_graph"},
                    {"target_person": target_person},
                ]},
                include=["documents"]
            )
            if results and results["documents"]:
                return results["documents"][0]
            results = self.vs.char_collection.get(
                where={"$and": [
                    {"character": target_person},
                    {"chunk_type": "char_relation_graph"},
                    {"target_person": character},
                ]},
                include=["documents"]
            )
            if results and results["documents"]:
                return results["documents"][0]

            # 逢�化：查台词提取的人际关系
            results = self.vs.char_collection.get(
                where={"$and": [
                    {"character": character},
                    {"chunk_type": "char_relation"},
                    {"target_person": target_person},
                ]},
                include=["documents"]
            )
            if results and results["documents"]:
                return results["documents"][0]
        except Exception:
            pass
        return None

    # --------------------------------------------------
    # 剧情文案场景（generate_script.py 使用�?    # --------------------------------------------------

    def retrieve_for_guide(self, query_text, max_chars=MAX_STORY_CONTEXT):
        """攻略检索：系统/副本/光锥/资源计算等知识库切片"""
        parts = []
        used_chars = 0
        recall_k = max(RERANK_FINAL_K, RERANK_RECALL_K)
        results = self.vs.query_story(query_text=query_text, n_results=recall_k)
        guide_types = {"guide_dungeon", "guide_lightcone", "guide_system", "guide_resource", "story_world", "char_guide"}
        results = [r for r in results if r["metadata"].get("chunk_type") in guide_types]
        results = mmr_select(results, RERANK_FINAL_K, MMR_LAMBDA)
        for r in results:
            text = r["text"]
            if used_chars + len(text) > max_chars:
                break
            label = CHUNK_TYPES.get(r["metadata"].get("chunk_type", ""), "攻略")
            parts.append((f"【{label}】", text))
            used_chars += len(text)
        return parts, used_chars

    def retrieve_for_story(self, query_text, mode="general", max_chars=MAX_STORY_CONTEXT):
        """
        剧情文案棢�索：1段设定切�?+ 1~2段连续剧情切�?        mode:
          - "continue": 续写剧情 �?优先棢�索前序场�?          - "general": 通用问答 �?语义匹配
        """
        parts = []
        used_chars = 0

        # 1. 先取丢�段世界观/设定切片
        world_results = self.vs.query_story(
            query_text=query_text,
            chunk_type="story_world",
            n_results=1
        )
        if world_results:
            text = world_results[0]["text"]
            if len(text) <= max_chars * 0.3:
                parts.append((f"?{chunk_label}?", text))
                used_chars += len(text)

        # 2. 取连续剧情切片（多召�?+ MMR�?        remaining = max_chars - used_chars
        if remaining > 200:
            story_results = self.vs.query_story(
                query_text=query_text,
                n_results=max(RERANK_FINAL_K, RERANK_RECALL_K),
            )
            story_results = mmr_select(story_results, RERANK_FINAL_K, MMR_LAMBDA)

            for r in story_results:
                if r["metadata"].get("chunk_type") == "story_world":
                    continue
                text = r["text"]
                if used_chars + len(text) <= max_chars:
                    chunk_label = CHUNK_TYPES.get(
                        r["metadata"].get("chunk_type", ""), "剧情"
                    )
                    parts.append((f"?{chunk_label}?", text))
                    used_chars += len(text)

                if used_chars >= max_chars * 0.9:
                    break

        return parts, used_chars

    # --------------------------------------------------
    # 混合场景（角�?+ 剧情丢�起用�?    # --------------------------------------------------
    def retrieve_mixed(self, character, query_text, max_chars=MAX_MIXED_CONTEXT):
        """
        混合棢�索：1段角色人设切�?+ 1段对应剧情场景切�?        用于「角色在某段剧情里对话��的场景
        """
        parts = []
        used_chars = 0

        # 1. 角色人设
        persona = self.vs.get_persona_chunk(character)
        if persona:
            parts.append(("??????", persona))
            used_chars += len(persona)

        # 2. 匹配剧情场景（多召回 + MMR，取 1 段）
        remaining = max_chars - used_chars
        if remaining > 200:
            story_results = self.vs.query_story(
                query_text=query_text,
                n_results=max(RERANK_FINAL_K, RERANK_RECALL_K),
            )
            story_results = mmr_select(story_results, 1, MMR_LAMBDA)
            for r in story_results:
                text = r["text"]
                if used_chars + len(text) <= max_chars:
                    chunk_label = CHUNK_TYPES.get(
                        r["metadata"].get("chunk_type", ""), "剧情"
                    )
                    parts.append((f"?{chunk_label}?", text))
                    used_chars += len(text)
                    break  # 只取丢��?
        return parts, used_chars

    # --------------------------------------------------
    # 格式化输出（给模型的参��文本）
    # --------------------------------------------------
    @staticmethod
    def format_context(parts):
        """将检索到的切片格式化为给模型的上下文文本"""
        if not parts:
            return ""

        lines = []
        for label, text in parts:
            lines.append(f"{label}")
            lines.append(text)
            lines.append("")

        return "\n".join(lines).strip()


# ==========================
# 便捷接口
# ==========================
_global_store = None
_global_retriever = None


def get_vector_store():
    """获取全局向量存储实例（单例）"""
    global _global_store
    if _global_store is None:
        _global_store = VectorStore()
    return _global_store


def get_retriever():
    """获取全局 RAG 棢�索器实例（单例）"""
    global _global_retriever
    if _global_retriever is None:
        _global_retriever = RAGRetriever(get_vector_store())
    return _global_retriever


# ==========================
# CLI 工具入口
# ==========================
if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("")
    print("=" * 60)

    vs = get_vector_store()
    stats = vs.get_stats()
    print(f"\n  📊 向量数据库统计：")
    print(f"     角色切片数：{stats['character_chunks']}")
    print(f"     剧情切片数：{stats['story_chunks']}")
    print(f"     存储路径：{CHROMA_DB_DIR}")
    print(f"     Embedding模型：{EMBEDDING_MODEL}")

    if stats["character_chunks"] == 0 and stats["story_chunks"] == 0:
        print("")
    else:
        print("")

    print()

