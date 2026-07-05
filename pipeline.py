"""
崩铁AI - 爬虫 → 切片 → 入库 一键流水线
"""
from __future__ import annotations

import time
from typing import List, Optional

from bt_log import get_logger, setup_logging
from config import BASE_DATA_DIR, CHUNK_LOGIC_VERSION

logger = get_logger("pipeline")


def run_chunk_ingest(
    characters: bool = True,
    stories: bool = True,
    force: bool = False,
    vs=None,
) -> dict:
    """
    切片 + 向量入库（增量，除非 force=True）。
    返回 {"characters": n, "stories": n, "total": n}
    """
    from rag_engine import get_vector_store
    from chunk_data import process_all_characters, process_all_stories

    if vs is None:
        vs = get_vector_store()
        vs.warmup_embedding_model()

    result = {"characters": 0, "stories": 0, "total": 0}
    logger.info(
        "开始切片入库 (chars=%s stories=%s force=%s logic_v=%s)",
        characters, stories, force, CHUNK_LOGIC_VERSION,
    )

    if characters:
        result["characters"] = process_all_characters(vs, force=force)
    if stories:
        if result["characters"] > 0:
            time.sleep(2)
            try:
                vs.char_collection.count()
                vs.story_collection.count()
            except Exception:
                pass
        result["stories"] = process_all_stories(vs, force=force)

    result["total"] = result["characters"] + result["stories"]
    logger.info(
        "切片入库完成：角色 %d + 剧情/世界观 %d = %d",
        result["characters"], result["stories"], result["total"],
    )
    return result


def run_full_pipeline(
    *,
    crawl_character: Optional[str] = None,
    crawl_quest: Optional[str] = None,
    source: str = "both",
    post_id: Optional[str] = None,
    quest_url: Optional[str] = None,
    chunk_characters: bool = True,
    chunk_stories: bool = True,
    force_chunk: bool = False,
) -> dict:
    """
    完整流水线：爬取 → 切片入库。
    至少指定 crawl_character 或 crawl_quest 之一。
    """
    setup_logging()
    summary = {
        "crawled": [],
        "chunk": {"characters": 0, "stories": 0, "total": 0},
        "data_dir": BASE_DATA_DIR,
    }

    if not crawl_character and not crawl_quest:
        raise ValueError("请指定 crawl_character 或 crawl_quest")

    from crawler import crawl_character_unified, crawl_quest_unified

    if crawl_character:
        logger.info("爬取角色: %s (source=%s)", crawl_character, source)
        crawl_character_unified(crawl_character, source, post_id=post_id)
        summary["crawled"].append(f"character:{crawl_character}")

    if crawl_quest:
        logger.info("爬取任务: %s (source=%s)", crawl_quest, source)
        crawl_quest_unified(
            crawl_quest, source, url_path=quest_url, post_id=post_id,
        )
        summary["crawled"].append(f"quest:{crawl_quest}")

    # 角色爬取后切片角色；任务爬取后切片剧情
    do_chars = chunk_characters and bool(crawl_character)
    do_stories = chunk_stories and bool(crawl_quest)
    if not do_chars and not do_stories:
        do_chars = chunk_characters
        do_stories = chunk_stories

    summary["chunk"] = run_chunk_ingest(
        characters=do_chars,
        stories=do_stories,
        force=force_chunk,
    )
    return summary


def run_incremental_sync(vs=None) -> dict:
    """仅处理自上次以来有变化的文件（增量）。"""
    setup_logging()
    return run_chunk_ingest(characters=True, stories=True, force=False, vs=vs)


if __name__ == "__main__":
    import argparse

    setup_logging()
    parser = argparse.ArgumentParser(description="崩铁AI 爬虫→切片→入库流水线")
    parser.add_argument("--character", "-n", help="爬取并切片角色")
    parser.add_argument("--quest", "-q", help="爬取并切片任务剧情")
    parser.add_argument(
        "--source", "-s",
        choices=["miyoushe", "mihoyo", "miyouho", "bwiki", "both"],
        default="both",
    )
    parser.add_argument("--post-id", help="米游社 post_id")
    parser.add_argument("--quest-url", help="BWiki 任务路径")
    parser.add_argument("--chunk-only", action="store_true", help="跳过爬取，仅增量切片入库")
    parser.add_argument("--force", action="store_true", help="强制全量重切片")
    parser.add_argument("--no-char", action="store_true", help="不处理角色数据")
    parser.add_argument("--no-story", action="store_true", help="不处理剧情/世界观")
    args = parser.parse_args()

    if args.chunk_only:
        r = run_chunk_ingest(
            characters=not args.no_char,
            stories=not args.no_story,
            force=args.force,
        )
        print(f"完成：角色 {r['characters']} + 剧情 {r['stories']} = {r['total']} 条")
    elif args.character or args.quest:
        s = run_full_pipeline(
            crawl_character=args.character,
            crawl_quest=args.quest,
            source=args.source,
            post_id=args.post_id,
            quest_url=args.quest_url,
            chunk_characters=not args.no_char,
            chunk_stories=not args.no_story,
            force_chunk=args.force,
        )
        print(f"爬取: {s['crawled']}")
        print(f"入库: {s['chunk']}")
    else:
        parser.print_help()
