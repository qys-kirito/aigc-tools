# -*- coding: utf-8 -*-
"""
从 BWiki（主）+ 米游社 Wiki（补充）抓取角色养成材料，写入知识库 Markdown。

输出目录：{BT_KB_DIR}/角色养成/养成_{角色名}.md

用法：
  python sync_character_materials.py
  python sync_character_materials.py --limit 5
  python sync_character_materials.py --char 流萤,丹恒
  python sync_character_materials.py --dry-run
  python sync_character_materials.py --no-mihoyo
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from urllib.parse import quote

from bs4 import BeautifulSoup, Tag

from config import KB_CHAR_DIR, KB_ROOT, KB_UPGRADE_DIR
from crawler import BWikiBaseCrawler, MihoyoWikiCrawler, load_cookie

OUTPUT_DIR = Path(KB_UPGRADE_DIR)
CHAR_KNOWLEDGE_DIR = Path(KB_CHAR_DIR)

MATERIAL_SECTION_KEYS = (
    "角色晋阶材料",
    "技能晋阶材料",
    "行迹",
    "行迹属性加成",
)

# 文件名 -> BWiki 页面标题候选
_BWKI_TITLE_OVERRIDES: Dict[str, List[str]] = {
    "托帕和账账": ["托帕&账账"],
    "丹恒_饮月": ["丹恒•饮月", "丹恒·饮月"],
    "丹恒_腾荒": ["丹恒•腾荒"],
    "三月七_巡猎": ["三月七•巡猎"],
    "开拓者_毁灭": ["开拓者•毁灭"],
    "开拓者_存护": ["开拓者•存护"],
    "开拓者_同谐": ["开拓者•同谐"],
    "开拓者_记忆": ["开拓者•记忆"],
    "开拓者_欢愉": ["开拓者•欢愉"],
    "阮梅": ["阮•梅", "阮·梅"],
}


def _log(msg: str) -> None:
    try:
        print(msg, flush=True)
    except UnicodeEncodeError:
        print(msg.encode("utf-8", errors="replace").decode("utf-8"), flush=True)


def list_characters() -> List[str]:
    names: List[str] = []
    for path in sorted(CHAR_KNOWLEDGE_DIR.glob("角色_*.md")):
        if path.name.startswith("资源计算_"):
            continue
        names.append(path.stem.replace("角色_", "", 1))
    return names


def bwiki_title_candidates(char_id: str) -> List[str]:
    if char_id in _BWKI_TITLE_OVERRIDES:
        return list(_BWKI_TITLE_OVERRIDES[char_id])
    if "_" in char_id and not char_id.startswith("开拓者_"):
        bullet = char_id.replace("_", "•")
        return [bullet, char_id.replace("_", " "), char_id]
    return [char_id.replace("_", " "), char_id]


def resolve_bwiki_title(bwiki: BWikiBaseCrawler, char_id: str) -> Optional[str]:
    candidates = bwiki_title_candidates(char_id)
    existing: List[str] = []
    for title in candidates:
        path = "/" + quote(title, safe="/")
        if bwiki._page_exists(path):
            existing.append(title)
    if not existing:
        return None
    if len(existing) == 1:
        return existing[0]
    # 多个候选页时，优先含晋阶/行迹材料数据的页面（如 阮梅 vs 阮•梅）
    best_title = existing[0]
    best_score = -1
    for title in existing:
        soup = bwiki._fetch_page("/" + quote(title, safe="/"))
        if not soup:
            continue
        data = parse_bwiki_page(soup)
        score = int(bool(data.get("breakthrough"))) * 3
        score += len(data.get("skill_tables") or [])
        score += len(data.get("unlock_materials") or [])
        if score > best_score:
            best_score = score
            best_title = title
    return best_title if best_score > 0 else existing[0]


def parse_basic_info_from_kb(char_id: str) -> Dict[str, str]:
    path = CHAR_KNOWLEDGE_DIR / f"角色_{char_id}.md"
    if not path.is_file():
        return {}
    text = path.read_text(encoding="utf-8")
    info: Dict[str, str] = {"角色名": char_id}
    m = re.search(r"## 基础信息\s*\n(.*?)(?=\n## |\Z)", text, re.S)
    if not m:
        return info
    for line in m.group(1).splitlines():
        line = line.strip()
        if line.startswith("- ") and "：" in line:
            k, _, v = line[2:].partition("：")
            info[k.strip()] = v.strip()
    return info


def _cell_materials(cell: Tag) -> str:
    items: List[str] = []
    for box in cell.select(".cailiaoxiao"):
        name = ""
        img = box.find("img")
        if img:
            name = (img.get("alt") or img.get("title") or "").strip()
        if not name:
            a = box.find("a")
            if a:
                name = (a.get("title") or a.get_text(strip=True) or "").strip()
        qty = ""
        for div in box.find_all("div", recursive=False):
            t = div.get_text(strip=True)
            if t.isdigit() or t.replace(",", "").isdigit():
                qty = t
                break
        if name:
            items.append(f"{name}×{qty}" if qty else name)
    if items:
        return "、".join(items)
    text = cell.get_text(" ", strip=True)
    return re.sub(r"\s+", " ", text)


def wikitable_to_markdown(table: Tag) -> str:
    rows: List[List[str]] = []
    for tr in table.find_all("tr"):
        cells = []
        for cell in tr.find_all(["th", "td"]):
            if cell.select(".cailiaoxiao"):
                cells.append(_cell_materials(cell))
            else:
                cells.append(re.sub(r"\s+", " ", cell.get_text(" ", strip=True)))
        if any(c.strip() for c in cells):
            rows.append(cells)
    if not rows:
        return ""
    width = max(len(r) for r in rows)
    norm = [r + [""] * (width - len(r)) for r in rows]
    lines = [
        "| " + " | ".join(norm[0]) + " |",
        "| " + " | ".join("---" for _ in norm[0]) + " |",
    ]
    for row in norm[1:]:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _section_siblings(start: Tag, stop_tags: Tuple[str, ...] = ("h2",)) -> List[Tag]:
    out: List[Tag] = []
    for sib in start.find_next_siblings():
        if sib.name in stop_tags:
            break
        out.append(sib)
    return out


def parse_breakthrough_section(content: Tag) -> str:
    for h in content.find_all(["h2", "h3"]):
        title = h.get_text(strip=True)
        if title != "角色晋阶材料":
            continue
        parts: List[str] = []
        for sib in _section_siblings(h, ("h2", "h3")):
            if sib.name == "table" and "wikitable" in (sib.get("class") or []):
                md = wikitable_to_markdown(sib)
                if md:
                    parts.append(md)
        return "\n\n".join(parts)
    return ""


def parse_trace_bonus_table(content: Tag) -> str:
    for h in content.find_all("h2"):
        if h.get_text(strip=True) != "行迹":
            continue
        for sib in _section_siblings(h, ("h2",)):
            if sib.name != "table":
                continue
            text = sib.get_text(" ", strip=True)
            if "行迹属性加成" in text or "属性加成" in text:
                md = wikitable_to_markdown(sib)
                if md:
                    return md
    return ""


def parse_skill_expend_tables(content: Tag) -> List[Tuple[str, str]]:
    """返回 [(小节标题, markdown表格), ...]"""
    results: List[Tuple[str, str]] = []
    expend_root = content.select_one(".skill-data-expend-total")
    if expend_root:
        idx = 0
        for table in expend_root.select("table.wikitable"):
            idx += 1
            md = wikitable_to_markdown(table)
            if not md:
                continue
            header = table.find("tr")
            cols = len(header.find_all(["th", "td"])) if header else 0
            if cols >= 9:
                label = f"技能晋阶（九阶表 {idx}）"
            elif cols >= 5:
                label = f"技能晋阶（五阶表 {idx}）"
            else:
                label = f"技能晋阶表 {idx}"
            results.append((label, md))
        if results:
            return results

    for h in content.find_all(["h2", "h3"]):
        if h.get_text(strip=True) != "技能晋阶材料":
            continue
        idx = 0
        for sib in _section_siblings(h, ("h2", "h3")):
            for table in sib.select("table.wikitable") if sib.name != "table" else [sib]:
                if sib.name != "table" and table.parent != sib:
                    continue
                if sib.name != "table":
                    pass
                idx += 1
                md = wikitable_to_markdown(table if sib.name == "table" else table)
                if md:
                    results.append((f"技能晋阶表 {idx}", md))
        break
    return results


def parse_unlock_materials(content: Tag) -> List[Tuple[str, str]]:
    """额外能力 / 属性加成解锁材料"""
    out: List[Tuple[str, str]] = []
    for box in content.select(".skill-more-box"):
        title = ""
        title_el = box.select_one(".r-skill-title-1")
        if title_el:
            title = title_el.get_text(" ", strip=True)
            title = re.sub(r"\s*效果加成\s*", " ", title).strip()
        if not title:
            lines = [x.strip() for x in box.get_text("\n", strip=True).split("\n") if x.strip()]
            for line in lines:
                if line in ("额外能力", "属性加成", "解锁材料", "详细属性"):
                    continue
                if line.startswith("需要") or "解锁材料" in line:
                    break
                if len(line) <= 24:
                    title = line
                    break
        if not title:
            continue
        mat = box.select_one(".skill-material")
        if not mat:
            continue
        cond = ""
        cond_m = re.search(r"(需要[^×\d]+?)(?=\d|$)", mat.get_text(" ", strip=True))
        if cond_m:
            cond = cond_m.group(1).strip()
        items: List[str] = []
        for box2 in mat.select(".cailiaoxiao"):
            items.append(_cell_materials(box2))
        if not items:
            text = mat.get_text(" ", strip=True)
            if text:
                items.append(text)
        body = "、".join(x for x in items if x)
        out.append((title, f"{cond} {body}".strip() if cond else body))
    return out


def parse_bwiki_page(soup: BeautifulSoup) -> Dict[str, object]:
    content = soup.select_one("#mw-content-text") or soup.select_one(".mw-parser-output")
    if not content:
        return {}
    info = BWikiBaseCrawler.extract_infobox(soup)
    return {
        "infobox": info,
        "breakthrough": parse_breakthrough_section(content),
        "trace_bonus": parse_trace_bonus_table(content),
        "skill_tables": parse_skill_expend_tables(content),
        "unlock_materials": parse_unlock_materials(content),
    }


def fetch_mihoyo_sections(wiki: MihoyoWikiCrawler, char_id: str, bwiki_title: str) -> Dict[str, str]:
    names = [bwiki_title, char_id.replace("_", "•"), char_id]
    post_id = None
    for name in dict.fromkeys(names):
        results = wiki.try_search_posts(name, page_size=12)
        best = None
        for post in results:
            subject = post.get("subject", "").strip()
            if name in subject and len(subject) <= len(name) + 8:
                if "攻略" not in subject and "语音" not in subject:
                    best = post
                    break
        if not best:
            for post in results:
                subject = post.get("subject", "")
                if name in subject and "攻略" not in subject:
                    best = post
                    break
        if best:
            post_id = best["post_id"]
            break
    if not post_id:
        return {}
    post = wiki.get_post_full(post_id)
    if not post or not post.get("content"):
        return {}
    sections = wiki.parse_html_to_sections(post["content"], char_id)
    picked: Dict[str, str] = {}
    for key, body in sections.items():
        if any(k in key for k in MATERIAL_SECTION_KEYS):
            picked[key] = body.strip()
    return picked


def build_markdown(
    char_id: str,
    bwiki_title: str,
    bwiki_data: Dict[str, object],
    kb_info: Dict[str, str],
    mihoyo_sections: Dict[str, str],
) -> str:
    infobox: Dict[str, str] = bwiki_data.get("infobox") or {}
    lines: List[str] = [
        f"# 养成_{char_id}",
        "",
        "## 基础信息",
    ]
    star = kb_info.get("星级") or infobox.get("稀有度", "")
    path = kb_info.get("命途") or infobox.get("命途", "")
    element = kb_info.get("属性") or infobox.get("战斗属性", "")
    lines.append(f"- 角色名：{char_id}")
    if star:
        lines.append(f"- 星级：{star}")
    if path:
        lines.append(f"- 命途：{path}")
    if element:
        lines.append(f"- 属性：{element}")
    lines.append(f"- BWiki 页面：{bwiki_title}")
    lines.append("")

    bt = bwiki_data.get("breakthrough") or ""
    if bt:
        lines.extend(["## 角色晋阶材料", "", bt, ""])

    tb = bwiki_data.get("trace_bonus") or ""
    if tb:
        lines.extend(["## 行迹属性加成", "", tb, ""])

    skill_tables: List[Tuple[str, str]] = bwiki_data.get("skill_tables") or []
    if skill_tables:
        lines.append("## 技能晋阶材料")
        lines.append("")
        for label, md in skill_tables:
            lines.extend([f"### {label}", "", md, ""])

    unlocks: List[Tuple[str, str]] = bwiki_data.get("unlock_materials") or []
    if unlocks:
        lines.append("## 额外能力与属性加成解锁材料")
        lines.append("")
        for title, body in unlocks:
            lines.extend([f"### {title}", "", f"- {body}", ""])

    if mihoyo_sections:
        lines.append("## 米游社 Wiki 补充")
        lines.append("")
        for key, body in mihoyo_sections.items():
            lines.extend([f"### {key}", "", body, ""])

    lines.extend([
        "## 信息来源",
        f"- BWiki：https://wiki.biligame.com/sr/{quote(bwiki_title, safe='')}",
        "- 米游社：bbs.mihoyo.com/sr/wiki/",
        f"- 抓取日期：{datetime.now().strftime('%Y-%m-%d')}",
        "- 用途：角色养成资源规划（Dify 角色养成库入库）",
        "",
    ])
    return "\n".join(lines)


def sync_one(
    bwiki: BWikiBaseCrawler,
    wiki: Optional[MihoyoWikiCrawler],
    char_id: str,
    dry_run: bool = False,
) -> Tuple[bool, str]:
    title = resolve_bwiki_title(bwiki, char_id)
    if not title:
        return False, "BWiki 页面不存在"

    path = "/" + quote(title, safe="/")
    soup = bwiki._fetch_page(path)
    if not soup:
        return False, "BWiki 页面抓取失败"

    bwiki_data = parse_bwiki_page(soup)
    if not bwiki_data.get("breakthrough") and not bwiki_data.get("skill_tables"):
        return False, "未解析到晋阶/行迹材料"

    kb_info = parse_basic_info_from_kb(char_id)
    mihoyo_sections: Dict[str, str] = {}
    if wiki:
        try:
            mihoyo_sections = fetch_mihoyo_sections(wiki, char_id, title)
        except Exception as exc:
            _log(f"  [warn] 米游社补充失败: {exc}")

    md = build_markdown(char_id, title, bwiki_data, kb_info, mihoyo_sections)
    out_path = OUTPUT_DIR / f"养成_{char_id}.md"

    if dry_run:
        _log(f"  [dry-run] {char_id} -> {out_path.name} ({len(md)} chars)")
        return True, "dry-run"

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path.write_text(md, encoding="utf-8")
    return True, str(out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="抓取角色养成材料写入知识库")
    parser.add_argument("--char", default="", help="逗号分隔角色名，默认全量")
    parser.add_argument("--limit", type=int, default=0, help="最多处理 N 个（调试）")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-mihoyo", action="store_true", help="不抓米游社补充")
    args = parser.parse_args()

    if args.char.strip():
        chars = [c.strip() for c in args.char.split(",") if c.strip()]
    else:
        chars = list_characters()
    if args.limit > 0:
        chars = chars[: args.limit]

    _log(f"[start] 角色数={len(chars)} 输出={OUTPUT_DIR}")
    bwiki = BWikiBaseCrawler()
    wiki = None
    if not args.no_mihoyo:
        wiki = MihoyoWikiCrawler(cookie=load_cookie())

    ok_n = skip_n = fail_n = 0
    report: List[dict] = []

    for i, char_id in enumerate(chars, 1):
        _log(f"\n[{i}/{len(chars)}] {char_id}")
        try:
            ok, msg = sync_one(bwiki, wiki, char_id, dry_run=args.dry_run)
        except Exception as exc:
            ok, msg = False, f"{type(exc).__name__}: {exc}"
        if ok:
            ok_n += 1
            _log(f"  [ok] {msg}")
        elif "不存在" in msg or char_id == "银狼LV_999":
            skip_n += 1
            _log(f"  [skip] {msg}")
        else:
            fail_n += 1
            _log(f"  [fail] {msg}")
        report.append({"char": char_id, "ok": ok, "msg": msg})
        if i < len(chars):
            time.sleep(0.5)

    summary_path = OUTPUT_DIR / "_sync_report.json"
    if not args.dry_run:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    _log(f"\n[done] ok={ok_n} skip={skip_n} fail={fail_n}")
    if not args.dry_run:
        _log(f"报告：{summary_path}")


if __name__ == "__main__":
    if sys.platform == "win32":
        try:
            sys.stdout.reconfigure(encoding="utf-8")
            sys.stderr.reconfigure(encoding="utf-8")
        except Exception:
            pass
    main()
