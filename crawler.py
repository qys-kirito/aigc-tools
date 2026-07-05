"""
崩铁AI - 米游社Wiki数据爬虫
================================
针对 bbs.mihoyo.com/sr/wiki/ (开拓者笔记) 的专用爬虫
通过米游社BBS API获取Wiki内容（角色人设、台词、世界观、攻略等）

数据分类保存：
  - 角色人设 → F:/崩铁AI数据集/文本/角色人设/角色名_人设.txt
  - 角色台词 → F:/崩铁AI数据集/文本/角色台词/角色名_台词.txt
  - 剧情文案 → F:/崩铁AI数据集/文本/剧情文案/任务名.txt
  - 游戏攻略 → F:/崩铁AI数据集/文本/游戏攻略/（角色攻略/系统攻略/副本配队/地图解密/怪物机制）
  - 游戏系统 → F:/崩铁AI数据集/文本/游戏系统/
  - 世界观设定 → F:/崩铁AI数据集/文本/世界观设定/
  - 角色头像 → F:/崩铁AI数据集/图片/角色头像/
  - JSON备份 → F:/崩铁AI数据集/爬取数据/角色名/

使用方式：
  交互菜单：python crawler.py
  命令行：  python crawler.py --source both --mode character --name 流萤
  数据源：  miyoushe / mihoyo / bwiki / both

依赖安装：
  pip install beautifulsoup4 lxml curl_cffi
"""

import os
import re
import sys
import time
import json
import random
import argparse
from typing import Dict, List, Optional, Optional
from urllib.parse import unquote
from bs4 import BeautifulSoup
from datetime import datetime

# 使用 curl_cffi 模拟浏览器TLS指纹，绕过反爬
from curl_cffi import requests as curl_requests
# 降级方案
import requests as std_requests

# ==========================
# 配置 - 分类存储目录（见 config.py）
# ==========================
from config import (
    BASE_DATA_DIR, TEXT_DIR, IMAGE_DIR, PERSONA_DIR, VOICE_DIR, STORY_DIR,
    RAW_DATA_DIR, AVATAR_DIR, WORLD_DIR, GUIDE_DIR, GUIDE_CHAR_DIR,
    GUIDE_SYSTEM_DIR, GUIDE_DUNGEON_DIR, GUIDE_EXPLORE_DIR, GUIDE_MONSTER_DIR,
    GUIDE_RAW_DIR, GAME_SYSTEM_DIR, JUNK_DIR, MERGE_CACHE_DIR, MERGE_QUEST_DIR,
    MIHOYO_SRC_LABEL, BWKI_SRC_LABEL, GUIDE_CATEGORY_DIRS as _GUIDE_CATEGORY_DIRS,
)

# 米游社BBS API
BBS_API_BASE = "https://bbs-api.miyoushe.com"
WIKI_BASE_URL = "https://bbs.mihoyo.com/sr/wiki/"
SR_GIDS = 6  # 崩坏：星穹铁道 游戏ID

REQUEST_DELAY = 3.0
MAX_RETRIES = 3
RETRY_BASE_WAIT = 10

# Cookie文件（用于登录态API访问，如搜索、列表等）
COOKIE_FILE = os.path.join(BASE_DATA_DIR, "mihoyo_cookie.json")

_STD_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36",
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
    "Referer": "https://bbs.mihoyo.com/",
    "Origin": "https://bbs.mihoyo.com",
    "x-rpc-app_version": "2.80.1",
    "x-rpc-client_type": "4",
}


def load_cookie():
    """从本地文件加载已保存的Cookie"""
    if os.path.exists(COOKIE_FILE):
        try:
            with open(COOKIE_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            cookie_str = data.get("cookie", "")
            if cookie_str:
                saved_time = data.get("saved_at", "")
                print(f"  ✅ 已加载Cookie（保存于{saved_time}）")
                return cookie_str
        except Exception:
            pass
    return None


def save_cookie(cookie_str):
    """保存Cookie到本地文件"""
    from datetime import datetime
    os.makedirs(os.path.dirname(COOKIE_FILE), exist_ok=True)
    data = {"cookie": cookie_str, "saved_at": datetime.now().strftime("%Y-%m-%d %H:%M")}
    with open(COOKIE_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"  ✅ Cookie已保存到 {COOKIE_FILE}")


def setup_cookie():
    """引导用户设置米游社Cookie（用于搜索等需要登录的API）

    如何获取Cookie：
    1. 浏览器打开 https://bbs.mihoyo.com 并登录
    2. 按 F12 打开开发者工具
    3. 点击「Network」(网络) 标签
    4. 随便点一个页面/链接，找到任意一个请求
    5. 在右侧 Headers 里找到 Cookie 字段，复制全部内容
    """
    existing = load_cookie()
    if existing:
        print(f"\n  当前已有Cookie（用于搜索/列表等登录态API）")
        choice = input("  是否重新设置Cookie？(y/n，回车=使用现有)：").strip().lower()
        if choice != "y":
            return existing

    print(f"\n  🍪 设置米游社Cookie（搜索/发现功能需要登录态）")
    print(f"  ─────────────────────────────────────")
    print(f"  获取方法：")
    print(f"  1. 浏览器打开 https://bbs.mihoyo.com 并确保已登录")
    print(f"  2. 按 F12 打开开发者工具")
    print(f"  3. 点击「Network」(网络) 标签")
    print(f"  4. 随便刷新页面，点击列表中第一个请求")
    print(f"  5. 右侧 Headers 里找到 Cookie 字段，复制全部内容")
    print(f"  ─────────────────────────────────────")
    cookie_str = input("  请粘贴Cookie内容（回车跳过）：").strip()
    if not cookie_str:
        print("  ⚠️ 已跳过，搜索功能可能受限")
        return None

    save_cookie(cookie_str)
    return cookie_str


# 全局Cookie（启动时设置）
_MIHOYO_COOKIE = None


# ==========================
# 米游社Wiki API爬虫基类
# ==========================
class MihoyoWikiCrawler:
    """通过米游社BBS API获取Wiki内容"""

    def __init__(self, cookie=None):
        self.session = curl_requests.Session(impersonate="chrome")
        self._consecutive_failures = 0
        self._cookie = cookie or _MIHOYO_COOKIE

    def _get_headers(self):
        """构建请求头，包含Cookie（如果有）"""
        headers = dict(_STD_HEADERS)
        if self._cookie:
            headers["Cookie"] = self._cookie
        return headers

    def _api_get(self, url, params=None):
        """请求米游社BBS API（JSON响应），带重试+降级"""
        if self._consecutive_failures >= 2:
            cooldown = 20 + self._consecutive_failures * 10 + random.uniform(5, 10)
            print(f"  ❄️ 连续失败，冷却 {cooldown:.0f}s...")
            time.sleep(cooldown)
            try:
                self.session.close()
            except Exception:
                pass
            self.session = curl_requests.Session(impersonate="chrome")
            self._consecutive_failures = 0

        delay = REQUEST_DELAY + random.uniform(0.5, 2.0)
        time.sleep(delay)

        for attempt in range(MAX_RETRIES):
            try:
                label = f" (重试{attempt})" if attempt > 0 else ""
                print(f"  📥 API请求：{url[:80]}...{label}")
                resp = self.session.get(url, params=params, headers=self._get_headers(), timeout=30)
                resp.raise_for_status()
                data = resp.json()
                if data.get("retcode", -1) != 0:
                    msg = data.get("message", "未知错误")
                    print(f"  ⚠️ API错误：retcode={data.get('retcode')}, {msg}")
                    if data.get("retcode") in (1101,):
                        return None  # 帖子不存在
                self._consecutive_failures = 0
                return data
            except Exception as e:
                error_msg = str(e)[:80]
                is_conn = "ssl" in error_msg.lower() or "connection" in error_msg.lower()
                print(f"  ⚠️ 出错(尝试{attempt+1}/{MAX_RETRIES})：{type(e).__name__}: {error_msg}")

                if is_conn and attempt == 0:
                    result = self._api_get_fallback(url, params)
                    if result is not None:
                        self._consecutive_failures = 0
                        return result

                if attempt < MAX_RETRIES - 1:
                    wait = RETRY_BASE_WAIT * (attempt + 1) + random.uniform(2, 5)
                    if is_conn:
                        wait += 15
                    print(f"     等待 {wait:.1f}s 后重试...")
                    time.sleep(wait)
                    try:
                        self.session.close()
                    except Exception:
                        pass
                    time.sleep(2)
                    self.session = curl_requests.Session(impersonate="chrome")
                else:
                    result = self._api_get_fallback(url, params)
                    if result is not None:
                        self._consecutive_failures = 0
                        return result
                    print(f"  ❌ API请求最终失败：{e}")
                    self._consecutive_failures += 1
        return None

    def _api_get_fallback(self, url, params=None):
        """降级到标准requests"""
        try:
            resp = std_requests.get(url, params=params, headers=self._get_headers(), timeout=30)
            resp.raise_for_status()
            data = resp.json()
            print(f"  ✅ 标准requests降级成功")
            return data
        except Exception as e2:
            print(f"  ⚠️ 标准requests也失败：{type(e2).__name__}: {str(e2)[:60]}")
            return None

    def get_post_full(self, post_id):
        """获取完整帖子内容（Wiki页面）
        API: GET /post/wapi/getPostFull?post_id=xxx
        返回: {post_id, subject, content(HTML), structured_content(JSON), images, forum, topics}
        """
        url = f"{BBS_API_BASE}/post/wapi/getPostFull"
        data = self._api_get(url, params={"post_id": post_id})
        if not data or data.get("retcode") != 0:
            return None
        post_data = data.get("data", {}).get("post", {})
        inner = post_data.get("post", {})
        return {
            "post_id": str(inner.get("post_id", post_id)),
            "subject": inner.get("subject", ""),
            "content": inner.get("content", ""),
            "structured_content": inner.get("structured_content", ""),
            "images": inner.get("images", []),
            "forum": post_data.get("forum", {}),
            "topics": post_data.get("topics", []),
            "last_modify_time": post_data.get("last_modify_time", 0),
        }

    @staticmethod
    def extract_post_id_from_url(url_or_id):
        """从URL或纯数字中提取post_id
        支持格式:
          - 纯数字: 34539934
          - bbs.mihoyo.com/sr/article/34539934
          - www.miyoushe.com/sr/article/34539934
          - bbs.mihoyo.com/sr/wiki/content/590/detail
        """
        if not url_or_id:
            return None
        url_or_id = url_or_id.strip()
        # 纯数字
        if url_or_id.isdigit():
            return url_or_id
        # 从URL中提取数字ID（取最后一个长数字段）
        parts = re.findall(r'/(\d{5,})', url_or_id)
        if parts:
            return parts[-1]
        return None

    def try_search_posts(self, keyword, page_size=20, max_pages=1):
        """搜索帖子，支持多页翻页
        max_pages: 最多翻几页（每页page_size条）
        返回帖子列表，如果API不可用则返回空列表
        """
        url = f"{BBS_API_BASE}/post/wapi/searchPosts"
        all_results = []
        last_id = 0
        for page in range(max_pages):
            params = {"gids": SR_GIDS, "keyword": keyword,
                      "page_size": page_size, "sort_type": 1}
            if last_id:
                params["last_id"] = last_id
            try:
                delay = 1.5 + random.uniform(0.5, 1.5)
                time.sleep(delay)
                resp = self.session.get(url, params=params, headers=self._get_headers(), timeout=15)
                data = resp.json()
                if data.get("retcode") == 0:
                    posts = data.get("data", {}).get("posts", [])
                    if not posts:
                        break  # 没有更多结果
                    for item in posts:
                        p = item.get("post", {})
                        pid = p.get("post_id")
                        if pid:
                            all_results.append({
                                "post_id": str(pid),
                                "subject": p.get("subject", "")
                            })
                    # 获取下一页游标
                    new_last_id = data.get("data", {}).get("last_id", 0)
                    if not new_last_id or new_last_id == last_id:
                        break  # 没有更多页
                    last_id = new_last_id
                    if page < max_pages - 1:
                        print(f"  📄 已获取第{page+1}页（{len(posts)}条），继续加载...")
                else:
                    msg = data.get("message", "")
                    if "登录" in msg or data.get("retcode") in (-100, 10001):
                        print(f"  ⚠️ 搜索需要登录，请先设置Cookie")
                    break
            except Exception as e:
                break
        return all_results

    def prompt_for_post_id(self, hint="角色/攻略/世界观"):
        """交互式获取post_id：支持URL粘贴或直接输入ID"""
        print(f"\n  💡 如何获取post_id:")
        print(f"     1. 打开米游社Wiki页面（如 https://bbs.mihoyo.com/sr/wiki/...）")
        print(f"     2. 复制浏览器地址栏URL，粘贴到下方")
        print(f"     3. 或直接输入URL中的数字ID")
        user_input = input(f"  请粘贴{hint}的米游社Wiki URL或post_id（回车跳过）：").strip()
        if not user_input:
            return None
        pid = self.extract_post_id_from_url(user_input)
        if pid:
            # 验证post_id是否有效
            print(f"  🔍 验证post_id={pid}...")
            post = self.get_post_full(pid)
            if post:
                print(f"  ✅ 找到帖子：{post['subject'][:50]}")
                return pid
            else:
                print(f"  ⚠️ post_id={pid} 无法获取内容")
        return None

    # ---------- HTML/内容解析工具方法 ----------

    @staticmethod
    def parse_structured_content(structured_content_str):
        """解析米游社结构化内容（Quill Delta JSON）为纯文本"""
        if not structured_content_str:
            return ""
        try:
            ops = json.loads(structured_content_str)
        except (json.JSONDecodeError, TypeError):
            return ""
        parts = []
        for op in ops:
            insert = op.get("insert", "")
            if isinstance(insert, str):
                parts.append(insert)
            elif isinstance(insert, dict) and "image" in insert:
                parts.append("[图片]")
        return "".join(parts).strip()

    @staticmethod
    def parse_html_content(html_content):
        """解析帖子HTML内容为纯文本（保留表格结构）"""
        if not html_content:
            return ""
        soup = BeautifulSoup(html_content, "lxml")
        parts = []
        for table in soup.find_all("table"):
            rows = []
            for row in table.find_all("tr"):
                cells = [c.get_text(strip=True) for c in row.find_all(["td", "th"])]
                cells = [c for c in cells if c]
                if cells:
                    rows.append(" | ".join(cells))
            if rows:
                parts.append("\n".join(rows))
        for p in soup.find_all(["p", "li"]):
            text = p.get_text(strip=True)
            if text and len(text) >= 2:
                if text not in parts:
                    parts.append(text)
        if not parts:
            parts.append(soup.get_text(separator="\n", strip=True))
        return "\n".join(parts)

    def parse_html_to_sections(self, html_content, topic_name=""):
        """将HTML内容按h2/h3标题切分为章节字典"""
        if not html_content:
            return {}
        soup = BeautifulSoup(html_content, "lxml")
        sections = {}
        for h in soup.find_all(["h2", "h3"]):
            title = re.sub(r'\[.*?\]', '', h.get_text(strip=True)).strip()
            if not title or len(title) > 50:
                continue
            parts = []
            for sib in h.find_next_siblings():
                if sib.name in ("h2", "h3"):
                    break
                if sib.name == "table":
                    rows = []
                    for row in sib.find_all("tr"):
                        cells = [c.get_text(strip=True) for c in row.find_all(["td", "th"])]
                        cells = [c for c in cells if c]
                        if cells:
                            rows.append(" | ".join(cells))
                    if rows:
                        parts.append("\n".join(rows))
                else:
                    text = sib.get_text(strip=True)
                    if text and len(text) > 3:
                        parts.append(text)
            if parts:
                sections[title] = "\n".join(parts)
        return sections

    def extract_basic_info(self, html_content, character_name):
        """从Wiki页面HTML提取角色基本信息"""
        info = {"name": character_name}
        if not html_content:
            return info
        soup = BeautifulSoup(html_content, "lxml")
        key_fields = {"稀有度", "性别", "命途", "战斗属性", "阵营", "称号",
                      "昵称/外号", "身份", "体型", "种族", "短信签名",
                      "汉语CV", "日语CV", "派系", "TAG", "角色定位", "星魂TAG"}
        for table in soup.find_all("table"):
            for row in table.find_all("tr"):
                cells = row.find_all(["td", "th"])
                if len(cells) >= 2:
                    key = cells[0].get_text(strip=True)
                    val = cells[1].get_text(strip=True)
                    if key in key_fields or "介绍" in key:
                        info[key] = val
        for td in soup.find_all("td"):
            text = td.get_text(strip=True)
            if "介绍" in text:
                next_td = td.find_next("td")
                if next_td:
                    info.setdefault("介绍", next_td.get_text(strip=True))
        return info

    def extract_stories(self, html_content, character_name):
        """从Wiki页面HTML提取角色故事"""
        stories = []
        if not html_content:
            return stories
        soup = BeautifulSoup(html_content, "lxml")
        # 按章节标题提取
        sections = self.parse_html_to_sections(html_content, character_name)
        for title, content in sections.items():
            if any(kw in title for kw in ["角色故事", "角色详情", "故事", "人物故事"]):
                if len(content) > 20:
                    stories.append({"title": title, "content": content})
        # 表格中的故事行
        for table in soup.find_all("table"):
            for row in table.find_all("tr"):
                header_text = row.get_text(strip=True)
                if any(kw in header_text for kw in ["角色故事", "角色详情"]):
                    next_row = row.find_next_sibling("tr")
                    if next_row:
                        content = next_row.get_text(strip=True)
                        if content and len(content) > 20:
                            if not any(content[:50] in s.get("content", "")[:50] for s in stories):
                                stories.append({"title": header_text[:30], "content": content})
        # 补充长段落
        for td in soup.find_all("td"):
            text = td.get_text(strip=True)
            if len(text) > 100 and character_name in text:
                if not any(text[:50] in s.get("content", "")[:50] for s in stories):
                    if not any(kw in text[:20] for kw in ["等级", "攻击力", "防御力", "信用点"]):
                        stories.append({"title": "补充内容", "content": text})
        return stories

    def extract_voice_lines(self, html_content):
        """从Wiki页面HTML提取语音台词（只提取中文部分）"""
        voice_lines = []
        if not html_content:
            return voice_lines
        soup = BeautifulSoup(html_content, "lxml")
        for table in soup.find_all("table"):
            current_title = ""
            for row in table.find_all("tr"):
                cells = row.find_all(["td", "th"])
                if not cells:
                    continue
                row_text = row.get_text(strip=True)
                # 短单格行视为标题
                if len(cells) == 1 and 1 < len(row_text) < 30:
                    if not any(c in row_text for c in ["中", "日", "英", "韩", "CV"]):
                        current_title = row_text
                        continue
                if len(row_text) > 10:
                    chinese_text = self._extract_chinese_only(row_text)
                    if chinese_text and len(chinese_text) > 5:
                        if current_title and chinese_text.startswith(current_title):
                            chinese_text = chinese_text[len(current_title):].strip()
                        if chinese_text and len(chinese_text) > 3:
                            voice_lines.append({"category": current_title, "text": chinese_text})
        # 去重
        seen, unique = set(), []
        for line in voice_lines:
            key = line["text"][:50]
            if key not in seen:
                seen.add(key)
                unique.append(line)
        return unique

    @staticmethod
    def _extract_chinese_only(mixed_text):
        """从中日英韩混合文本中只提取中文部分"""
        if not mixed_text:
            return ""
        match = re.search(r'[\u3040-\u309F\u30A0-\u30FF]', mixed_text)
        if match:
            jp_start = match.start()
            text_before_jp = mixed_text[:jp_start]
            last_punct = -1
            for i in range(len(text_before_jp) - 1, -1, -1):
                if text_before_jp[i] in '。！？~～…」』）!?':
                    last_punct = i
                    break
            result = (text_before_jp[:last_punct + 1].strip() if last_punct >= 0
                      else text_before_jp.strip())
            if result:
                return result
            # 日文在开头且无标点分隔，返回日文前的全部文本
            return text_before_jp.strip()
        match = re.search(r'[\uAC00-\uD7AF]', mixed_text)
        if match:
            text_before = mixed_text[:match.start()]
            en_match = re.search(r'[A-Z][a-z]{2,}', text_before)
            if en_match:
                text_before = text_before[:en_match.start()]
            last_punct = -1
            for i in range(len(text_before) - 1, -1, -1):
                if text_before[i] in '。！？~～…」』）!?':
                    last_punct = i
                    break
            return (text_before[:last_punct + 1].strip() if last_punct >= 0
                    else text_before.strip())
        return mixed_text.strip()

    def extract_avatar_url(self, html_content, character_name):
        """从Wiki页面HTML中提取角色立绘图片URL"""
        if not html_content:
            return None
        soup = BeautifulSoup(html_content, "lxml")
        candidates = []
        for img in soup.find_all("img"):
            src = img.get("src", "") or img.get("data-src", "")
            alt = img.get("alt", "")
            if not src or "svg" in src or "icon" in src.lower():
                continue
            if any(kw in src for kw in ["/20px-", "/30px-", "/40px-", "/50px-", "Icon_"]):
                continue
            score = 0
            if character_name in alt:
                score += 10
            if character_name in src:
                score += 5
            for kw in ["立绘", "半身", "头像", "portrait", "gacha", "splash"]:
                if kw in src.lower() or kw in alt.lower():
                    score += 8
            parent_table = img.find_parent("table")
            if parent_table:
                tt = parent_table.get_text()[:200]
                if any(kw in tt for kw in ["命途", "属性", "稀有度", character_name]):
                    score += 15
            if score > 0 and src:
                if src.startswith("//"):
                    src = "https:" + src
                candidates.append((score, src))
        if not candidates:
            for img in soup.find_all("img"):
                src = img.get("src", "") or img.get("data-src", "")
                if not src:
                    continue
                if any(kw in src for kw in ["/20px-", "/30px-", "/40px-", "svg", "Icon_"]):
                    continue
                if ".png" in src or ".jpg" in src or ".webp" in src:
                    if src.startswith("//"):
                        src = "https:" + src
                    candidates.append((1, src))
        if candidates:
            candidates.sort(key=lambda x: x[0], reverse=True)
            return candidates[0][1]
        return None

    def download_image(self, img_url, save_dir, filename):
        """下载图片并保存"""
        os.makedirs(save_dir, exist_ok=True)
        try:
            print(f"  📥 下载图片：{img_url[:80]}...")
            time.sleep(REQUEST_DELAY + random.uniform(0.5, 1.0))
            resp = self.session.get(img_url, headers=_STD_HEADERS, timeout=30)
            resp.raise_for_status()
            ct = resp.headers.get("content-type", "")
            if "png" in ct:
                ext = ".png"
            elif "webp" in ct:
                ext = ".webp"
            elif "jpeg" in ct or "jpg" in ct:
                ext = ".jpg"
            elif ".webp" in img_url:
                ext = ".webp"
            elif ".jpg" in img_url or ".jpeg" in img_url:
                ext = ".jpg"
            else:
                ext = ".png"
            save_path = os.path.join(save_dir, f"{filename}{ext}")
            with open(save_path, "wb") as f:
                f.write(resp.content)
            print(f"  ✅ 图片已保存：{save_path} ({len(resp.content)/1024:.1f}KB)")
            return save_path
        except Exception as e:
            print(f"  ⚠️ 图片下载失败：{e}")
            return None

    def close(self):
        try:
            self.session.close()
        except Exception:
            pass


# ==========================
# 角色爬虫（人设+台词+头像）
# ==========================
class CharacterCrawler:
    """爬取米游社Wiki角色数据：人设、台词、头像"""

    def __init__(self, character_name, post_id=None):
        self.character_name = character_name
        self.post_id = post_id
        self.wiki = MihoyoWikiCrawler()
        self.raw_dir = os.path.join(RAW_DATA_DIR, character_name)
        self.character_info = {}
        self.character_stories = []
        self.voice_lines = []
        self._post_data = None
        self._main_html = None
        for d in [PERSONA_DIR, VOICE_DIR, STORY_DIR, self.raw_dir]:
            os.makedirs(d, exist_ok=True)

    def _discover_post_id(self):
        """发现角色Wiki帖子的post_id：先尝试搜索API，再引导用户输入"""
        if self.post_id:
            return True
        print(f"  🔍 搜索角色「{self.character_name}」的Wiki帖子...")

        # 尝试searchPosts API（可能需要登录）
        results = self.wiki.try_search_posts(self.character_name, page_size=10)
        if results:
            # 优先匹配标题最短的（通常是Wiki角色页面）
            best = None
            for post in results:
                subject = post.get("subject", "")
                if self.character_name in subject:
                    if best is None or len(subject) < len(best.get("subject", "")):
                        best = post
            if best:
                self.post_id = best["post_id"]
                print(f"  ✅ 找到Wiki帖子：{best['subject'][:40]} (ID: {self.post_id})")
                return True

        # API搜索无结果，引导用户输入URL/post_id
        print(f"  ⚠️ 搜索API未找到结果（可能需要登录）")
        pid = self.wiki.prompt_for_post_id(hint=f"角色「{self.character_name}」")
        if pid:
            self.post_id = pid
            return True
        return False

    def crawl_main_page(self):
        """爬取角色主页面（基本信息+故事）"""
        if not self._discover_post_id():
            return
        print(f"  📥 获取角色Wiki内容 (post_id={self.post_id})...")
        self._post_data = self.wiki.get_post_full(self.post_id)
        if not self._post_data:
            print(f"  ❌ 无法获取帖子内容")
            return
        html_content = self._post_data["content"]
        self._main_html = html_content
        if html_content:
            self.character_info = self.wiki.extract_basic_info(html_content, self.character_name)
            self.character_stories = self.wiki.extract_stories(html_content, self.character_name)
        else:
            text = self.wiki.parse_structured_content(self._post_data.get("structured_content", ""))
            if text:
                self.character_info = {"name": self.character_name}
                self.character_stories = [{"title": "角色信息", "content": text}]
        print(f"  ✅ 主页面解析完成：{len(self.character_stories)} 条故事, "
              f"{len(self.character_info)} 项基本信息")

    def crawl_voice_page(self):
        """爬取角色语音/台词"""
        # 优先从主页面提取
        if self._main_html:
            self.voice_lines = self.wiki.extract_voice_lines(self._main_html)
            if self.voice_lines:
                print(f"  ✅ 从主页面提取到 {len(self.voice_lines)} 条台词")
                return
        # 搜索语音子页面
        print(f"  🔍 搜索角色语音页面...")
        results = self.wiki.try_search_posts(f"{self.character_name} 语音", page_size=10)
        for post in results:
            subject = post.get("subject", "")
            if self.character_name in subject and "语音" in subject:
                voice_data = self.wiki.get_post_full(post["post_id"])
                if voice_data and voice_data["content"]:
                    self.voice_lines = self.wiki.extract_voice_lines(voice_data["content"])
                    if self.voice_lines:
                        print(f"  ✅ 语音页面解析完成：{len(self.voice_lines)} 条台词")
                        return
        # 尝试让用户提供语音页面URL
        print(f"  ⚠️ 自动搜索未找到语音页面")
        pid = self.wiki.prompt_for_post_id(hint=f"角色「{self.character_name}」语音页面")
        if pid:
            voice_data = self.wiki.get_post_full(pid)
            if voice_data and voice_data["content"]:
                self.voice_lines = self.wiki.extract_voice_lines(voice_data["content"])
                if self.voice_lines:
                    print(f"  ✅ 语音页面解析完成：{len(self.voice_lines)} 条台词")
                    return
        print(f"  ⚠️ 未找到角色「{self.character_name}」的语音数据")

    def crawl_avatar(self):
        """爬取角色立绘头像"""
        os.makedirs(AVATAR_DIR, exist_ok=True)
        for ext in (".png", ".jpg", ".webp"):
            if os.path.exists(os.path.join(AVATAR_DIR, f"{self.character_name}{ext}")):
                print(f"  ℹ️ 角色头像已存在，跳过下载")
                return True
        if not self._main_html:
            print(f"  ⚠️ 无主页面HTML，跳过头像下载")
            return False
        img_url = self.wiki.extract_avatar_url(self._main_html, self.character_name)
        if not img_url:
            print(f"  ⚠️ 未找到角色立绘图片")
            return False
        return bool(self.wiki.download_image(img_url, AVATAR_DIR, self.character_name))

    # --- 完整性检查 ---
    def _has_persona_data(self):
        persona_file = os.path.join(PERSONA_DIR, f"{self.character_name}_人设.txt")
        if os.path.exists(persona_file):
            try:
                with open(persona_file, "r", encoding="utf-8") as f:
                    content = f.read().strip()
                body = content.split("=" * 50)
                return any(s.strip() for s in body[1:]
                           if s.strip() and not s.strip().startswith("#"))
            except Exception:
                pass
        return False

    def _has_voice_data(self):
        voice_file = os.path.join(VOICE_DIR, f"{self.character_name}_台词.txt")
        if os.path.exists(voice_file):
            try:
                with open(voice_file, "r", encoding="utf-8") as f:
                    content = f.read().strip()
                body = content.split("=" * 50)
                return any(s.strip() for s in body[1:]
                           if s.strip() and not s.strip().startswith("#"))
            except Exception:
                pass
        return False

    def _has_avatar(self):
        for ext in (".png", ".jpg", ".webp"):
            if os.path.exists(os.path.join(AVATAR_DIR, f"{self.character_name}{ext}")):
                return True
        return False

    def crawl_all(self):
        """执行完整爬取（已存在部分自动跳过）"""
        has_persona = self._has_persona_data()
        has_voice = self._has_voice_data()
        has_avatar = self._has_avatar()
        if has_persona and has_voice and has_avatar:
            print(f"\n  ⏭️ 角色「{self.character_name}」所有数据已完整，跳过爬取")
            return
        steps = []
        if not has_persona:
            steps.append("主页面")
        if not has_voice:
            steps.append("语音")
        if not has_avatar:
            steps.append("头像")
        skipped = []
        if has_persona:
            skipped.append("人设")
        if has_voice:
            skipped.append("台词")
        if has_avatar:
            skipped.append("头像")
        print(f"\n{'='*60}")
        print(f"  🕷️ 米游社Wiki爬虫 - 开始爬取：{self.character_name}")
        print(f"  目标站点：bbs.mihoyo.com/sr/wiki/")
        if skipped:
            print(f"  ⏭️ 已存在，跳过：{' / '.join(skipped)}")
        print(f"  📋 需要爬取：{' / '.join(steps)}")
        print(f"{'='*60}\n")
        total = len(steps)
        step = 0
        if not has_persona:
            step += 1
            print(f"[{step}/{total}] 爬取角色主页面...")
            self.crawl_main_page()
        if not has_voice:
            step += 1
            print(f"\n[{step}/{total}] 爬取角色语音...")
            self.crawl_voice_page()
        if not has_avatar:
            step += 1
            print(f"\n[{step}/{total}] 下载角色立绘头像...")
            self.crawl_avatar()
        print(f"\n{'='*60}")
        print(f"  📊 爬取汇总：")
        print(f"     基本信息字段：{len(self.character_info)} 项")
        print(f"     角色故事：{len(self.character_stories)} 条")
        print(f"     语音台词：{len(self.voice_lines)} 条")
        print(f"     角色头像：{'✅ 已下载' if self._has_avatar() else '❌ 未获取'}")
        print(f"{'='*60}")

    def save_all(self):
        """保存爬取结果"""
        has_new_persona = bool(self.character_info or self.character_stories)
        has_new_voice = bool(self.voice_lines)
        if not has_new_persona and not has_new_voice:
            print("\n  ℹ️ 本次无新增数据需要保存")
            return
        if has_new_persona:
            self._save_persona_file()
        if has_new_voice:
            self._save_voice_file()
        self._save_json()
        print(f"\n  📂 数据已分类保存：")
        if has_new_persona:
            print(f"     角色人设 → {PERSONA_DIR}")
        if has_new_voice:
            print(f"     角色台词 → {VOICE_DIR}")
        print(f"     原始备份 → {self.raw_dir}")

    def _save_persona_file(self):
        filepath = os.path.join(PERSONA_DIR, f"{self.character_name}_人设.txt")
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(f"# {self.character_name} - 角色人设\n")
            f.write(f"# 来源：bbs.mihoyo.com/sr/wiki/  更新时间：{datetime.now().strftime('%Y-%m-%d %H:%M')}\n")
            f.write(f"{'='*50}\n\n")
            if self.character_info:
                f.write("【基本信息】\n")
                for key, val in self.character_info.items():
                    if val and key != "name":
                        f.write(f"  {key}：{val}\n")
                f.write("\n")
            if self.character_stories:
                f.write("【角色故事】\n")
                for story in self.character_stories:
                    f.write(f"\n  ◆ {story['title']}\n")
                    f.write(f"  {story['content']}\n")
                f.write("\n")
        print(f"  ✅ 角色人设 → {filepath}")

    def _save_voice_file(self):
        if not self.voice_lines:
            return
        filepath = os.path.join(VOICE_DIR, f"{self.character_name}_台词.txt")
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(f"# {self.character_name} - 全部语音台词（中文）\n")
            f.write(f"# 来源：bbs.mihoyo.com/sr/wiki/  共 {len(self.voice_lines)} 条\n")
            f.write(f"{'='*50}\n\n")
            current_cat = ""
            for line in self.voice_lines:
                cat = line.get("category", "未分类")
                if cat != current_cat:
                    current_cat = cat
                    f.write(f"\n--- {current_cat} ---\n")
                f.write(f"{line['text']}\n")
        print(f"  ✅ 角色台词 → {filepath}")

    def _save_json(self):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filepath = os.path.join(self.raw_dir, f"{self.character_name}_完整数据_{timestamp}.json")
        data = {
            "character": self.character_name,
            "source": "bbs.mihoyo.com/sr/wiki/",
            "post_id": self.post_id,
            "crawl_time": datetime.now().isoformat(),
            "basic_info": self.character_info,
            "stories": self.character_stories,
            "voice_lines": self.voice_lines,
        }
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        print(f"  ✅ JSON备份 → {filepath}")


# ==========================
# 批量爬取多角色
# ==========================
def crawl_multiple_characters(char_names):
    """批量爬取多个角色"""
    print(f"\n📋 批量爬取 {len(char_names)} 个角色...")
    print(f"  💡 提示：角色间会等待15~25秒，避免被封禁\n")
    for i, name in enumerate(char_names):
        print(f"\n{'='*50}")
        print(f"  [{i+1}/{len(char_names)}] 开始爬取：{name}")
        print(f"{'='*50}")
        crawler = CharacterCrawler(name)
        crawler.crawl_all()
        crawler.save_all()
        crawler.wiki.close()
        if i < len(char_names) - 1:
            wait = 15 + random.uniform(5, 10)
            print(f"\n  ⏳ 等待 {wait:.0f}s 后爬取下一个角色「{char_names[i+1]}」...")
            time.sleep(wait)
    print(f"\n✅ 全部爬取完成！共 {len(char_names)} 个角色")


# ==========================
# 任务/剧情文案爬虫
# ==========================
_GAME_SYSTEM_KW = ["一览", "总览", "速查", "图鉴", "筛选", "详解", "说明", "倒计时", "版本内容"]
_WORLD_SETTING_KW = ["虚构叙事", "银河编年史", "过场提示"]
_WIKI_JUNK_KW = ["配置css", "配置js", "配置整站", "配置菜单", "编辑教程", "页面贡献者", "特殊页面", "建站说明"]


def _classify_quest_title(title):
    for kw in _WIKI_JUNK_KW:
        if kw in title:
            return JUNK_DIR
    for kw in _GAME_SYSTEM_KW:
        if kw in title:
            for wk in _WORLD_SETTING_KW:
                if wk in title:
                    return os.path.join(TEXT_DIR, "世界观设定/")
            return GAME_SYSTEM_DIR
    for kw in _WORLD_SETTING_KW:
        if kw in title:
            return os.path.join(TEXT_DIR, "世界观设定/")
    return STORY_DIR


class QuestCrawler:
    """通过米游社API爬取开拓任务/同行任务等剧情文案"""

    def __init__(self):
        self.wiki = MihoyoWikiCrawler()
        for d in [STORY_DIR, GAME_SYSTEM_DIR, JUNK_DIR]:
            os.makedirs(d, exist_ok=True)

    def search_quests(self, keyword="开拓任务"):
        """搜索任务列表（尝试API搜索，失败则引导用户输入）"""
        results = self.wiki.try_search_posts(keyword, page_size=30)
        if results:
            return [{"title": p.get("subject", ""), "post_id": p["post_id"]}
                    for p in results if p.get("subject") and len(p["subject"]) > 2]
        # 搜索API无结果，引导用户手动输入
        print(f"  ⚠️ 搜索API未找到结果（可能需要登录）")
        print(f"  💡 请在米游社Wiki中搜索相关任务，复制URL")
        post_ids = []
        while True:
            pid = self.wiki.prompt_for_post_id(hint="任务/剧情页面")
            if not pid:
                break
            post = self.wiki.get_post_full(pid)
            title = post["subject"] if post else f"帖子#{pid}"
            post_ids.append({"title": title, "post_id": pid})
            cont = input("  继续添加更多任务？(y/n): ").strip().lower()
            if cont != 'y':
                break
        return post_ids

    def crawl_quest_detail(self, post_id, quest_title):
        """爬取单个任务详细文案"""
        post = self.wiki.get_post_full(post_id)
        if not post:
            return None
        html_content = post.get("content", "")
        if html_content:
            return self.wiki.parse_html_content(html_content)
        return self.wiki.parse_structured_content(post.get("structured_content", ""))

    def crawl_and_save_quests(self, quest_list, max_count=10):
        """爬取并保存任务文案（自动分类）"""
        n = min(max_count, len(quest_list))
        print(f"\n{'='*60}")
        print(f"  📖 开始爬取任务/剧情文案（自动分类保存）")
        print(f"  共 {len(quest_list)} 个任务，本次爬取前 {n} 个")
        print(f"{'='*60}\n")
        saved_count, category_stats = 0, {}
        for i, quest in enumerate(quest_list[:n]):
            print(f"  [{i+1}/{n}] {quest['title']}")
            content = self.crawl_quest_detail(quest["post_id"], quest["title"])
            if content and len(content) > 100:
                target_dir = _classify_quest_title(quest["title"])
                os.makedirs(target_dir, exist_ok=True)
                safe_title = re.sub(r'[\\/:*?"<>|]', '_', quest["title"])
                filepath = os.path.join(target_dir, f"{safe_title}.txt")
                with open(filepath, "w", encoding="utf-8") as f:
                    f.write(f"# {quest['title']}\n")
                    f.write(f"# 来源：bbs.mihoyo.com/sr/wiki/ (post_id={quest['post_id']})\n")
                    f.write(f"# 爬取时间：{datetime.now().strftime('%Y-%m-%d %H:%M')}\n")
                    f.write(f"{'='*50}\n\n")
                    f.write(content)
                cat_name = os.path.basename(os.path.normpath(target_dir))
                category_stats[cat_name] = category_stats.get(cat_name, 0) + 1
                print(f"     ✅ → {cat_name}/ ({len(content)} 字)")
                saved_count += 1
                save_quest_merge_snapshot(quest["title"], "mihoyo", {
                    "title": quest["title"],
                    "source": MIHOYO_SRC_LABEL,
                    "post_id": quest["post_id"],
                    "content": content,
                    "category": cat_name,
                    "crawl_time": datetime.now().isoformat(),
                })
            else:
                print(f"     ⚠️ 内容过少，跳过")
        print(f"\n  📊 爬取完成：共保存 {saved_count} 个文件")
        if category_stats:
            print(f"  📂 分类统计：")
            for cat, cnt in category_stats.items():
                print(f"     {cat}: {cnt} 个文件")


# ==========================
# 世界观内容预定义列表
# ==========================
WORLDVIEW_PRESETS = {
    "星穹列车": {"keyword": "星穹列车", "world_type": "地理"},
    "黑塔空间站": {"keyword": "黑塔空间站", "world_type": "地理"},
    "雅利洛-VI": {"keyword": "雅利洛", "world_type": "地理"},
    "匹诺康尼": {"keyword": "匹诺康尼", "world_type": "地理"},
    "翁法罗斯": {"keyword": "翁法罗斯", "world_type": "地理"},
    "仙舟罗浮": {"keyword": "仙舟罗浮", "world_type": "地理"},
    "星核猎手": {"keyword": "星核猎手", "world_type": "势力"},
    "银河联邦": {"keyword": "银河联邦", "world_type": "势力"},
    "星际和平公司": {"keyword": "星际和平公司", "world_type": "势力"},
    "天才俱乐部": {"keyword": "天才俱乐部", "world_type": "势力"},
    "流光忆庭": {"keyword": "流光忆庭", "world_type": "势力"},
    "虚无教团": {"keyword": "虚无教团", "world_type": "势力"},
    "反物质军团": {"keyword": "反物质军团", "world_type": "势力"},
    "巡海游侠": {"keyword": "巡海游侠", "world_type": "势力"},
    "银河弓手": {"keyword": "银河弓手", "world_type": "势力"},
    "持明族": {"keyword": "持明族", "world_type": "势力"},
    "掘掘人": {"keyword": "掘掘人", "world_type": "势力"},
    "狐人": {"keyword": "狐人", "world_type": "势力"},
    "星神": {"keyword": "星神", "world_type": "规则"},
    "命途": {"keyword": "命途", "world_type": "规则"},
    "虚数之树": {"keyword": "虚数之树", "world_type": "规则"},
    "量子之海": {"keyword": "量子之海", "world_type": "规则"},
    "星核": {"keyword": "星核", "world_type": "规则"},
    "裂界": {"keyword": "裂界", "world_type": "规则"},
    "帝弓司命": {"keyword": "帝弓司命", "world_type": "历史"},
    "饮月君": {"keyword": "饮月君", "world_type": "历史"},
    "云上五骁": {"keyword": "云上五骁", "world_type": "历史"},
}


# ==========================
# 世界观数据爬虫
# ==========================
class WorldviewCrawler:
    """通过米游社API爬取世界观/地区/势力页面"""

    def __init__(self):
        self.wiki = MihoyoWikiCrawler()
        os.makedirs(WORLD_DIR, exist_ok=True)

    def crawl_worldview_page(self, topic_name, keyword=None, world_type="地理"):
        """爬取单个世界观页面"""
        if keyword is None:
            keyword = topic_name
        safe_name = re.sub(r'[\\/:*?"<>|]', '_', topic_name)
        save_path = os.path.join(WORLD_DIR, f"{safe_name}.txt")
        if os.path.exists(save_path):
            try:
                with open(save_path, "r", encoding="utf-8") as f:
                    existing = f.read().strip()
                body = existing.split("=" * 50)
                if any(s.strip() for s in body[1:] if s.strip() and not s.strip().startswith("#")):
                    print(f"  ⏭️ 「{topic_name}」已有数据，跳过爬取")
                    return True
            except Exception:
                pass
        # 尝试搜索API
        results = self.wiki.try_search_posts(keyword, page_size=10)
        best_post = None
        for post in results:
            subject = post.get("subject", "")
            if keyword in subject or topic_name in subject:
                best_post = post
                break
        if not best_post:
            # 引导用户输入URL
            print(f"  ⚠️ 搜索API未找到「{topic_name}」的世界观帖子")
            pid = self.wiki.prompt_for_post_id(hint=f"「{topic_name}」世界观页面")
            if pid:
                best_post = {"post_id": pid, "subject": topic_name}
        if not best_post:
            return False
        post_data = self.wiki.get_post_full(best_post["post_id"])
        if not post_data:
            print(f"  ❌ 无法获取帖子内容")
            return False
        html_content = post_data.get("content", "")
        content = (self.wiki.parse_html_content(html_content) if html_content
                   else self.wiki.parse_structured_content(post_data.get("structured_content", "")))
        if not content or len(content.strip()) < 50:
            print(f"  ⚠️ 「{topic_name}」帖子内容过少，跳过")
            return False
        source_url = f"https://bbs.mihoyo.com/sr/article/{best_post['post_id']}"
        with open(save_path, "w", encoding="utf-8") as f:
            f.write(f"# {topic_name} - 世界观设定\n")
            f.write(f"# 来源：{source_url}\n")
            f.write(f"# 爬取时间：{datetime.now().strftime('%Y-%m-%d %H:%M')}\n")
            f.write(f"# 分类：{world_type}\n")
            f.write(f"{'='*50}\n\n")
            f.write(content)
        print(f"  ✅ 世界观数据 → {save_path} ({len(content)}字)")
        return True

    def crawl_batch(self, topics=None):
        """批量爬取世界观内容"""
        if topics is None:
            topics = list(WORLDVIEW_PRESETS.keys())
        print(f"\n{'='*60}")
        print(f"  🌍 世界观数据爬取  共 {len(topics)} 个主题")
        print(f"  保存目录：{WORLD_DIR}")
        print(f"{'='*60}\n")
        success, failed = 0, []
        for i, topic in enumerate(topics):
            preset = WORLDVIEW_PRESETS.get(topic, {})
            keyword = preset.get("keyword", topic)
            world_type = preset.get("world_type", "地理")
            print(f"\n[{i+1}/{len(topics)}] 爬取：{topic}（{world_type}类）")
            try:
                if self.crawl_worldview_page(topic, keyword, world_type):
                    success += 1
                else:
                    failed.append(topic)
            except Exception as e:
                print(f"  ❌ 爬取失败：{e}")
                failed.append(topic)
            if i < len(topics) - 1:
                wait = 5 + random.uniform(2, 5)
                print(f"  ⏳ 等待 {wait:.0f}s...")
                time.sleep(wait)
        print(f"\n{'='*60}")
        print(f"  📊 爬取完成：成功 {success}/{len(topics)}")
        if failed:
            print(f"  ❌ 失败：{', '.join(failed)}")
        print(f"{'='*60}")
        return success


# ==========================
# 游戏攻略预定义页面
# ==========================
GUIDE_PRESETS = {
    "遗器": {"keyword": "遗器", "category": "系统攻略", "tags": ["遗器", "位面饰品"]},
    "全角色光锥推荐": {"keyword": "全角色光锥推荐", "category": "系统攻略", "tags": ["光锥", "配装"]},
    "角色阵容搭配参考": {"keyword": "角色阵容搭配", "category": "系统攻略", "tags": ["配队", "阵容"]},
    "养成计划": {"keyword": "养成计划", "category": "系统攻略", "tags": ["养成"]},
    "战斗机制": {"keyword": "战斗机制", "category": "系统攻略", "tags": ["战斗", "机制"]},
    "弱点击破教学": {"keyword": "弱点击破", "category": "系统攻略", "tags": ["击破", "机制"]},
    "能量恢复机制解说": {"keyword": "能量恢复", "category": "系统攻略", "tags": ["能量", "充能"]},
    "面板": {"keyword": "面板 属性", "category": "系统攻略", "tags": ["面板", "属性"]},
    "侵蚀隧洞": {"keyword": "侵蚀隧洞", "category": "副本配队", "tags": ["隧洞", "遗器副本"]},
    "历战余响": {"keyword": "历战余响", "category": "副本配队", "tags": ["周本", "余响"]},
    "拟造花萼": {"keyword": "拟造花萼", "category": "副本配队", "tags": ["花萼", "材料"]},
    "凝滞虚影": {"keyword": "凝滞虚影", "category": "副本配队", "tags": ["虚影", "材料"]},
    "忘却之庭": {"keyword": "忘却之庭", "category": "副本配队", "tags": ["忘却之庭", "深渊"]},
    "混沌回忆": {"keyword": "混沌回忆", "category": "副本配队", "tags": ["混沌回忆"]},
    "虚构叙事": {"keyword": "虚构叙事", "category": "副本配队", "tags": ["虚构叙事"]},
    "末日幻影": {"keyword": "末日幻影", "category": "副本配队", "tags": ["末日幻影"]},
}

MONSTER_PRESETS = [
    "虚卒践踏者", "自动机兵灰熊", "炽燃徘徊者", "蚕食者之影",
    "外宇宙之炎", "金人司阍", "丰饶灵兽长右", "金人勾魂使",
    "惊梦剧团的十七分熟", "咆哮灵柩", "天谴歌队", "黑日狮鹫",
    "史瓦罗", "可可利亚", "守护者之影", "银鬃尉官",
    "丰饶玄鹿", "承露天人", "毁灭者的末路",
]


# ==========================
# 游戏攻略爬虫
# ==========================
class GuideCrawler:
    """通过米游社API爬取游戏攻略页面"""

    def __init__(self):
        self.wiki = MihoyoWikiCrawler()
        for d in _GUIDE_CATEGORY_DIRS.values():
            os.makedirs(d, exist_ok=True)
        os.makedirs(GUIDE_RAW_DIR, exist_ok=True)

    def _get_save_dir(self, category):
        return _GUIDE_CATEGORY_DIRS.get(category, GUIDE_SYSTEM_DIR)

    def _has_valid_file(self, filepath, min_len=80):
        if not os.path.exists(filepath):
            return False
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                body = f.read().strip().split("=" * 50, 1)
            return len(body[-1].strip()) >= min_len
        except Exception:
            return False

    def _search_and_save(self, topic_name, keyword, category, tags, save_path):
        """搜索帖子并保存（攻略/怪物通用，先尝试API再引导用户）"""
        results = self.wiki.try_search_posts(keyword, page_size=15)
        best_post = None
        for post in results:
            subject = post.get("subject", "")
            if topic_name in subject or keyword in subject:
                best_post = post
                break
        if not best_post:
            for post in results:
                if any(kw in post.get("subject", "") for kw in topic_name.split()):
                    best_post = post
                    break
        if not best_post:
            # 引导用户输入URL
            print(f"  ⚠️ 搜索API未找到「{topic_name}」的攻略帖子")
            pid = self.wiki.prompt_for_post_id(hint=f"「{topic_name}」攻略页面")
            if pid:
                best_post = {"post_id": pid, "subject": topic_name}
        if not best_post:
            return False
        post_data = self.wiki.get_post_full(best_post["post_id"])
        if not post_data:
            print(f"  ❌ 无法获取帖子内容")
            return False
        html_content = post_data.get("content", "")
        content = (self.wiki.parse_html_content(html_content) if html_content
                   else self.wiki.parse_structured_content(post_data.get("structured_content", "")))
        if not content or len(content.strip()) < 50:
            print(f"  ⚠️ 「{topic_name}」帖子内容过少，跳过")
            return False
        source_url = f"https://bbs.mihoyo.com/sr/article/{best_post['post_id']}"
        with open(save_path, "w", encoding="utf-8") as f:
            f.write(f"# {topic_name} - 游戏攻略\n")
            f.write(f"# 来源：{source_url}\n")
            f.write(f"# 爬取时间：{datetime.now().strftime('%Y-%m-%d %H:%M')}\n")
            f.write(f"# 分类：{category}\n")
            if tags:
                f.write(f"# 标签：{', '.join(tags)}\n")
            f.write(f"{'='*50}\n\n")
            f.write(content)
        print(f"  ✅ 攻略数据 → {save_path} ({len(content)}字)")
        return True

    def crawl_guide_page(self, topic_name, keyword=None, category="系统攻略", tags=None):
        """爬取单个攻略Wiki页面"""
        if keyword is None:
            keyword = topic_name
        if tags is None:
            tags = []
        save_dir = self._get_save_dir(category)
        safe_name = re.sub(r'[\\/:*?"<>|]', '_', topic_name)
        save_path = os.path.join(save_dir, f"{safe_name}.txt")
        if self._has_valid_file(save_path):
            print(f"  ⏭️ 「{topic_name}」已有攻略数据，跳过")
            return True
        return self._search_and_save(topic_name, keyword, category, tags, save_path)

    def crawl_monster_page(self, monster_name):
        """爬取单个怪物机制页面"""
        safe_name = re.sub(r'[\\/:*?"<>|]', '_', monster_name)
        save_path = os.path.join(GUIDE_MONSTER_DIR, f"{safe_name}.txt")
        if self._has_valid_file(save_path):
            print(f"  ⏭️ 「{monster_name}」已有数据，跳过")
            return True
        return self._search_and_save(monster_name, monster_name, "怪物机制", ["怪物", "机制"], save_path)

    def crawl_batch(self, topics=None, category_filter=None):
        """批量爬取预定义攻略页面"""
        if topics is None:
            topics = list(GUIDE_PRESETS.keys())
            if category_filter:
                topics = [t for t in topics if GUIDE_PRESETS[t].get("category") == category_filter]
        print(f"\n{'='*60}")
        print(f"  📖 游戏攻略爬取  共 {len(topics)} 个主题")
        print(f"  保存目录：{GUIDE_DIR}")
        print(f"{'='*60}\n")
        success, failed = 0, []
        for i, topic in enumerate(topics):
            preset = GUIDE_PRESETS.get(topic, {})
            keyword = preset.get("keyword", topic)
            category = preset.get("category", "系统攻略")
            tags = preset.get("tags", [])
            print(f"\n[{i+1}/{len(topics)}] 爬取：{topic}（{category}）")
            try:
                if self.crawl_guide_page(topic, keyword, category, tags):
                    success += 1
                else:
                    failed.append(topic)
            except Exception as e:
                print(f"  ❌ 爬取失败：{e}")
                failed.append(topic)
            if i < len(topics) - 1:
                wait = 5 + random.uniform(2, 5)
                print(f"  ⏳ 等待 {wait:.0f}s...")
                time.sleep(wait)
        print(f"\n{'='*60}")
        print(f"  📊 攻略爬取完成：成功 {success}/{len(topics)}")
        if failed:
            print(f"  ❌ 失败：{', '.join(failed)}")
        print(f"{'='*60}")
        return success

    def crawl_monsters(self, monsters=None, max_count=None):
        """批量爬取怪物机制数据"""
        if monsters is None:
            monsters = MONSTER_PRESETS
        if max_count is not None:
            monsters = monsters[:max_count]
        print(f"\n{'='*60}")
        print(f"  🦠 怪物机制爬取  共 {len(monsters)} 个目标")
        print(f"{'='*60}\n")
        success, failed = 0, []
        for i, name in enumerate(monsters):
            print(f"\n[{i+1}/{len(monsters)}] 爬取怪物：{name}")
            try:
                if self.crawl_monster_page(name):
                    success += 1
                else:
                    failed.append(name)
            except Exception as e:
                print(f"  ❌ 爬取失败：{e}")
                failed.append(name)
            if i < len(monsters) - 1:
                wait = 5 + random.uniform(2, 5)
                print(f"  ⏳ 等待 {wait:.0f}s...")
                time.sleep(wait)
        print(f"\n{'='*60}")
        print(f"  📊 怪物爬取完成：成功 {success}/{len(monsters)}")
        if failed:
            print(f"  ❌ 失败：{', '.join(failed[:10])}{'...' if len(failed) > 10 else ''}")
        print(f"{'='*60}")
        return success


# ==========================
# 角色攻略爬虫
# ==========================
class CharacterGuideCrawler:
    """爬取单个角色的攻略数据"""

    def __init__(self, character_name):
        self.character_name = character_name
        self.wiki = MihoyoWikiCrawler()
        self.guide_sections = {}
        self.relic_tips = ""
        os.makedirs(GUIDE_CHAR_DIR, exist_ok=True)
        os.makedirs(GUIDE_RAW_DIR, exist_ok=True)

    def _guide_path(self):
        return os.path.join(GUIDE_CHAR_DIR, f"{self.character_name}_攻略.txt")

    def _has_guide_data(self):
        path = self._guide_path()
        if not os.path.exists(path):
            return False
        try:
            with open(path, "r", encoding="utf-8") as f:
                body = f.read().strip().split("=" * 50, 1)
            return len(body[-1].strip()) > 150
        except Exception:
            return False

    def crawl_all(self):
        """爬取角色攻略"""
        if self._has_guide_data():
            print(f"  ⏭️ 角色「{self.character_name}」攻略已存在，跳过")
            return
        print(f"\n{'='*60}")
        print(f"  📖 爬取角色攻略：{self.character_name}")
        print(f"{'='*60}\n")
        print(f"  🔍 搜索角色攻略帖子...")
        results = self.wiki.try_search_posts(f"{self.character_name} 攻略", page_size=10)
        best_post = None
        for post in results:
            subject = post.get("subject", "")
            if self.character_name in subject and ("攻略" in subject or "角色" in subject):
                best_post = post
                break
        if not best_post:
            for post in results:
                if self.character_name in post.get("subject", ""):
                    best_post = post
                    break
        if not best_post:
            print(f"  ⚠️ 搜索API未找到角色「{self.character_name}」的攻略帖子")
            pid = self.wiki.prompt_for_post_id(hint=f"角色「{self.character_name}」攻略页面")
            if pid:
                best_post = {"post_id": pid, "subject": f"{self.character_name}攻略"}
        if not best_post:
            return
        post_data = self.wiki.get_post_full(best_post["post_id"])
        if not post_data:
            print(f"  ❌ 无法获取帖子内容")
            return
        html_content = post_data.get("content", "")
        if html_content:
            sections = self.wiki.parse_html_to_sections(html_content, self.character_name)
            guide_keys = ["属性数据", "行迹", "星魂", "行迹属性加成", "技能晋阶材料",
                          "角色晋阶材料", "光锥", "遗器", "隧洞遗器", "位面饰品"]
            for title, content in sections.items():
                if any(kw in title for kw in guide_keys):
                    self.guide_sections[title] = content
            info = self.wiki.extract_basic_info(html_content, self.character_name)
            combat_lines = []
            for key in ["稀有度", "命途", "战斗属性", "TAG", "角色定位", "星魂TAG", "阵营"]:
                val = info.get(key)
                if val:
                    combat_lines.append(f"  {key}：{val}")
            if combat_lines:
                self.guide_sections["战斗定位与TAG"] = "\n".join(combat_lines)
            if not self.guide_sections:
                full_text = self.wiki.parse_html_content(html_content)
                if full_text and len(full_text) > 100:
                    self.guide_sections["攻略全文"] = full_text
            self.relic_tips = self._build_relic_tips(info)
        else:
            text = self.wiki.parse_structured_content(post_data.get("structured_content", ""))
            if text:
                self.guide_sections["攻略全文"] = text
        print(f"  ✅ 解析完成：{len(self.guide_sections)} 个章节"
              f"{'，含遗器建议' if self.relic_tips else ''}")

    @staticmethod
    def _build_relic_tips(info):
        path, tag = info.get("命途", ""), info.get("TAG", "")
        tips = []
        if path:
            path_relic_map = {
                "毁灭": "优先暴击/攻击类遗器，如焚影、停转的萨尔索图",
                "巡猎": "优先暴击类遗器；躯干暴击/暴伤，脚部攻击鞋",
                "智识": "优先攻击/暴击类遗器；高面板或高双爆",
                "同谐": "速度鞋+充能绳优先；辅助向遗器如信使、过客套",
                "虚无": "效果命中达标后堆攻击/击破；减防套或持续伤害套",
                "存护": "防御/护盾套",
                "丰饶": "治疗量或生命躯干，速度鞋+充能绳",
                "记忆": "按角色机制选择，通常速度+充能或属性伤害",
            }
            for key, hint in path_relic_map.items():
                if key in path:
                    tips.append(f"  命途方向：{hint}")
                    break
        if tag:
            if "击破" in tag:
                tips.append("  TAG含击破：可考虑击破特攻主词条")
            if "持续伤害" in tag or "风化" in tag or "灼烧" in tag:
                tips.append("  TAG含持续伤害：优先持续伤害加成与效果命中")
            if "护盾" in tag:
                tips.append("  TAG含护盾：防御/护盾量主词条优先")
            if "治疗" in tag or "回复" in tag:
                tips.append("  TAG含治疗：治疗量或生命主词条优先")
        return ("【遗器养成要点】\n" + "\n".join(tips)) if tips else ""

    def save(self):
        if not self.guide_sections and not self.relic_tips:
            print("  ℹ️ 无攻略数据需要保存")
            return
        path = self._guide_path()
        with open(path, "w", encoding="utf-8") as f:
            f.write(f"# {self.character_name} - 角色攻略\n")
            f.write(f"# 来源：bbs.mihoyo.com/sr/wiki/\n")
            f.write(f"# 爬取时间：{datetime.now().strftime('%Y-%m-%d %H:%M')}\n")
            f.write(f"{'='*50}\n\n")
            section_order = ["战斗定位与TAG", "属性数据", "行迹", "星魂",
                             "行迹属性加成", "技能晋阶材料", "角色晋阶材料"]
            written = set()
            for key in section_order:
                if key in self.guide_sections:
                    f.write(f"【{key}】\n{self.guide_sections[key]}\n\n")
                    written.add(key)
            for key, val in self.guide_sections.items():
                if key not in written:
                    f.write(f"【{key}】\n{val}\n\n")
            if self.relic_tips:
                f.write(self.relic_tips + "\n\n")
        # JSON备份
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        json_path = os.path.join(GUIDE_RAW_DIR, f"{self.character_name}_攻略_{timestamp}.json")
        data = {
            "character": self.character_name,
            "source": "bbs.mihoyo.com/sr/wiki/",
            "crawl_time": datetime.now().isoformat(),
            "sections": self.guide_sections,
            "relic_tips": self.relic_tips,
        }
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        print(f"  ✅ 角色攻略 → {path}")
        print(f"  ✅ JSON备份 → {json_path}")


def crawl_multiple_character_guides(char_names):
    """批量爬取多个角色的攻略数据"""
    print(f"\n  📖 批量爬取 {len(char_names)} 个角色攻略...\n")
    success = 0
    for i, name in enumerate(char_names):
        print(f"\n--- [{i+1}/{len(char_names)}] {name} ---")
        try:
            cgc = CharacterGuideCrawler(name)
            cgc.crawl_all()
            cgc.save()
            cgc.wiki.close()
            success += 1
        except Exception as e:
            print(f"  ❌ 失败：{e}")
        if i < len(char_names) - 1:
            wait = 8 + random.uniform(3, 6)
            print(f"  ⏳ 等待 {wait:.0f}s...")
            time.sleep(wait)
    print(f"\n  ✅ 角色攻略完成：{success}/{len(char_names)}")


# ==========================
# 批量下载角色头像
# ==========================
def download_all_avatars():
    """为所有已有人设的角色下载头像"""
    if not os.path.exists(PERSONA_DIR):
        print("  ❌ 角色人设目录不存在")
        return
    chars = [f.replace("_人设.txt", "") for f in os.listdir(PERSONA_DIR) if f.endswith("_人设.txt")]
    if not chars:
        print("  ❌ 未找到任何角色人设文件")
        return
    print(f"\n  🖼️ 为 {len(chars)} 个角色下载头像...")
    print(f"  目标目录：{AVATAR_DIR}\n")
    success = 0
    for i, name in enumerate(chars):
        print(f"  [{i+1}/{len(chars)}] {name}")
        crawler = CharacterCrawler(name)
        crawler.crawl_main_page()
        if crawler.crawl_avatar():
            success += 1
        crawler.wiki.close()
    print(f"\n  ✅ 完成！成功下载 {success}/{len(chars)} 个头像")


# ==========================
# Wiki导航配置（对应 bbs.mihoyo.com/sr/wiki/ 导航栏层级结构）
# 注意：Wiki页面使用独立content_id体系，无公开导航树API
# 此处预定义导航分类及搜索策略，通过searchPosts发现相关内容
# ==========================
WIKI_NAV_TREE = {
    "角色一览": {
        "desc": "全角色图鉴与角色解析",
        "search": ["角色 图鉴", "角色 解析", "全角色"],
        "sub": {
            "角色攻略": {"search": ["角色攻略", "角色 培养"]},
            "角色人设": {"search": ["角色 人设", "角色 故事"]},
            "角色语音": {"search": ["角色 语音", "角色 台词"]},
        },
    },
    "光锥一览": {
        "desc": "光锥图鉴与推荐",
        "search": ["光锥 图鉴", "光锥 推荐"],
        "sub": {
            "光锥图鉴": {"search": ["光锥 图鉴"]},
            "光锥推荐": {"search": ["光锥 推荐", "光锥 适配"]},
        },
    },
    "敌对物种": {
        "desc": "怪物图鉴与机制解析",
        "search": ["敌对物种", "怪物 机制"],
        "sub": {
            "怪物图鉴": {"search": ["敌对物种 图鉴", "怪物 图鉴"]},
            "BOSS机制": {"search": ["BOSS 机制", "周本 机制"]},
        },
    },
    "萌新指南": {
        "desc": "新手入门指南与基础攻略",
        "search": ["萌新指南", "萌新 攻略", "新手 入门"],
        "sub": {
            "入门指南": {"search": ["萌新指南", "新手入门"]},
            "系统教程": {"search": ["系统 教程", "机制 解说"]},
        },
    },
    "4.3攻略": {
        "desc": "当前版本攻略与活动",
        "search": ["4.3攻略", "4.3 活动", "4.3 版本"],
        "sub": {
            "版本攻略": {"search": ["4.3 攻略"]},
            "活动攻略": {"search": ["4.3 活动"]},
        },
    },
    "黄金裔WIKI": {
        "desc": "黄金裔角色信息与剧情考据",
        "search": ["黄金裔 WIKI", "黄金裔 角色", "黄金裔"],
        "sub": {},
    },
    "货币战争": {
        "desc": "货币战争玩法攻略",
        "search": ["货币战争", "货币战争 攻略", "货币战争 阵容"],
        "sub": {},
    },
    "地图工具": {
        "desc": "地图探索与宝箱工具",
        "search": ["地图工具", "地图 宝箱", "探索 工具"],
        "sub": {},
    },
    "你的房间家具": {
        "desc": "房间家具与装饰收集",
        "search": ["房间家具", "家具 收集", "你的房间"],
        "sub": {},
    },
    "活动合集": {
        "desc": "活动攻略与奖励汇总",
        "search": ["活动合集", "活动 攻略", "活动 奖励"],
        "sub": {},
    },
}


# ==========================
# Wiki层级导航器
# ==========================
class WikiNavigator:
    """Wiki层级导航器：导航分类 → 搜索结果列表 → 帖子详情/爬取
    模拟Wiki网站的层级结构（导航栏→列表页→详情页）"""

    def __init__(self, cookie=None):
        self.wiki = MihoyoWikiCrawler(cookie=cookie)
        self._search_cache = {}  # 缓存搜索结果，避免重复请求

    def show_nav_tree(self):
        """展示Wiki导航栏"""
        print(f"\n{'=' * 60}")
        print(f"  🧭 Wiki导航浏览（模拟 bbs.mihoyo.com/sr/wiki/ 导航栏）")
        print(f"  💡 选择分类后，将搜索相关内容并展示列表")
        print(f"{'=' * 60}")
        nav_keys = list(WIKI_NAV_TREE.keys())
        for idx, key in enumerate(nav_keys, 1):
            info = WIKI_NAV_TREE[key]
            sub_count = len(info.get('sub', {}))
            sub_hint = f"（含{sub_count}个子分类）" if sub_count else ""
            print(f"  {idx:2d}. {key} - {info['desc']}{sub_hint}")
        print(f"  0. 返回主菜单")
        return nav_keys

    def browse_category(self, category_key):
        """浏览指定分类：展示子分类或直接搜索"""
        info = WIKI_NAV_TREE.get(category_key)
        if not info:
            print(f"  ❗ 未知分类：{category_key}")
            return
        subs = info.get('sub', {})
        if subs:
            # 有子分类，先展示子分类选择
            print(f"\n  📂 {category_key} - {info['desc']}")
            sub_keys = list(subs.keys())
            print(f"  0. 搜索全部“{category_key}”内容")
            for idx, sk in enumerate(sub_keys, 1):
                print(f"  {idx}. {sk}")
            print(f"  b. 返回上级")
            choice = input("  请选择子分类：").strip().lower()
            if choice == 'b':
                return
            if choice == '0' or choice == '':
                # 搜索主分类
                self._search_and_browse(category_key, info['search'])
            elif choice.isdigit() and 1 <= int(choice) <= len(sub_keys):
                sk = sub_keys[int(choice) - 1]
                self._search_and_browse(sk, subs[sk]['search'])
            else:
                print("  ❗ 无效选择")
        else:
            # 无子分类，直接搜索
            self._search_and_browse(category_key, info['search'])

    def _search_and_browse(self, label, keywords):
        """搜索并展示结果列表，支持翻页、查看详情、爬取"""
        all_results = []
        seen_ids = set()
        for kw in keywords:
            cache_key = kw.strip()
            if cache_key in self._search_cache:
                posts = self._search_cache[cache_key]
            else:
                print(f"  🔍 搜索：{kw}（多页加载）...")
                posts = self.wiki.try_search_posts(kw, page_size=20, max_pages=3)
                self._search_cache[cache_key] = posts
            for p in posts:
                pid = p.get('post_id', '')
                if pid and pid not in seen_ids:
                    seen_ids.add(pid)
                    all_results.append(p)
        if not all_results:
            print(f"  ⚠️ 未找到【{label}】相关内容（可能需要Cookie或换个关键词）")
            self._prompt_manual_browse(label)
            return
        # 分页展示结果
        page_size = 20
        total = len(all_results)
        total_pages = (total + page_size - 1) // page_size
        cur_page = 1
        while True:
            start = (cur_page - 1) * page_size
            end = min(start + page_size, total)
            print(f"\n  📝 「{label}」搜索结果（共 {total} 条，第 {cur_page}/{total_pages} 页）：")
            print(f"  {'─' * 55}")
            for idx in range(start, end):
                p = all_results[idx]
                subj = p.get('subject', '(无标题)')
                pid = p.get('post_id', '?')
                print(f"  {idx+1:3d}. [{pid}] {subj[:52]}")
            print(f"  {'─' * 55}")
            # 操作提示
            hints = ["序号=查看", "c+序号=爬取", "ca=全部爬取", "c1-5=范围爬取", "s=搜索"]
            if cur_page < total_pages:
                hints.append("n=下一页")
            if cur_page > 1:
                hints.append("p=上一页")
            hints.append("b=返回")
            print(f"  [{'  |  '.join(hints)}]")
            choice = input("  请选择：").strip().lower()
            if choice == 'b' or choice == '':
                break
            if choice == 's':
                kw = input("  输入自定义搜索关键词：").strip()
                if kw:
                    self._search_and_browse(kw, [kw])
                break
            if choice == 'n' and cur_page < total_pages:
                cur_page += 1
                continue
            if choice == 'p' and cur_page > 1:
                cur_page -= 1
                continue
            if choice == 'ca':
                # 全部爬取
                confirm = input(f"  确认爬取全部 {total} 条？(y/n)：").strip().lower()
                if confirm == 'y':
                    self._batch_crawl(all_results)
                break
            # 范围爬取：c1-5 或 c1,3,5
            range_match = re.match(r'^c(\d+)-(\d+)$', choice)
            if range_match:
                r_start = int(range_match.group(1)) - 1
                r_end = int(range_match.group(2))
                if 0 <= r_start < r_end <= total:
                    batch = all_results[r_start:r_end]
                    confirm = input(f"  确认爬取第{r_start+1}~{r_end}条（共{len(batch)}条）？(y/n)：").strip().lower()
                    if confirm == 'y':
                        self._batch_crawl(batch)
                else:
                    print(f"  ❗ 范围无效，请输入1~{total}之间的范围")
                continue
            list_match = re.match(r'^c([\d,]+)$', choice)
            if list_match and ',' in choice:
                indices = []
                for s in list_match.group(1).split(','):
                    s = s.strip()
                    if s.isdigit():
                        idx = int(s) - 1
                        if 0 <= idx < total:
                            indices.append(idx)
                if indices:
                    batch = [all_results[i] for i in indices]
                    self._batch_crawl(batch)
                else:
                    print("  ❗ 无效的序号列表")
                continue
            # 解析 c+序号 或纯序号
            is_crawl = False
            num_str = choice
            if choice.startswith('c'):
                is_crawl = True
                num_str = choice[1:]
            if num_str.isdigit():
                idx = int(num_str) - 1
                if 0 <= idx < total:
                    post = all_results[idx]
                    if is_crawl:
                        self._crawl_post(post)
                    else:
                        self._view_post(post)
                else:
                    print("  ❗ 序号超出范围")
            else:
                print("  ❗ 无效输入")

    def _view_post(self, post):
        """查看帖子详情（预览前500字）"""
        pid = post.get('post_id', '')
        print(f"\n  📖 获取帖子详情 (post_id={pid})...")
        data = self.wiki.get_post_full(pid)
        if not data:
            print("  ❌ 获取失败")
            return
        html = data.get('content', '')
        text = (self.wiki.parse_html_content(html) if html
                else self.wiki.parse_structured_content(data.get('structured_content', '')))
        print(f"  标题：{data['subject']}")
        print(f"  内容长度：{len(text)} 字符")
        # 提取Wiki子页面链接
        wiki_links = self._extract_wiki_links(html)
        if wiki_links:
            print(f"\n  🔗 包含的Wiki链接（{len(wiki_links)}个）：")
            for i, lk in enumerate(wiki_links[:15], 1):
                print(f"    {i}. [{lk['text'][:25]}] → {lk['href'][:60]}")
        print(f"\n  --- 内容预览（前500字）---")
        print(f"  {text[:500]}")
        print(f"  --- 预览结束 ---")
        # 选项
        save = input("\n  保存全文到文件？(y/n)：").strip().lower()
        if save == 'y':
            self._save_post_text(data, text)

    def _crawl_post(self, post):
        """爬取帖子并智能分类保存"""
        pid = post.get('post_id', '')
        subj = post.get('subject', '')
        print(f"\n  📥 爬取并保存：{subj[:50]}")
        data = self.wiki.get_post_full(pid)
        if not data:
            print("  ❌ 获取失败")
            return
        html = data.get('content', '')
        text = (self.wiki.parse_html_content(html) if html
                else self.wiki.parse_structured_content(data.get('structured_content', '')))
        if not text or len(text) < 50:
            print("  ⚠️ 内容过少，跳过")
            return
        # 智能分类：根据标题判断保存目录
        target_dir = self._classify_post(subj)
        os.makedirs(target_dir, exist_ok=True)
        safe_title = re.sub(r'[\\/:*?"<>|]', '_', subj)[:60]
        filepath = os.path.join(target_dir, f"{safe_title}.txt")
        cat_name = os.path.basename(os.path.normpath(target_dir))
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(f"# {subj}\n")
            f.write(f"# 来源：bbs.mihoyo.com/sr/ (post_id={pid})\n")
            f.write(f"# 爬取时间：{datetime.now().strftime('%Y-%m-%d %H:%M')}\n")
            f.write(f"# 分类：{cat_name}\n")
            f.write(f"{'=' * 50}\n\n")
            f.write(text)
        print(f"  ✅ 已保存到 {cat_name}/{safe_title}.txt ({len(text)}字)")

    def _batch_crawl(self, posts):
        """批量爬取帖子列表，带进度显示和跳过已存在"""
        total = len(posts)
        print(f"\n  🚀 开始批量爬取 {total} 条帖子...")
        success = 0
        skipped = 0
        failed = 0
        for i, post in enumerate(posts, 1):
            pid = post.get('post_id', '')
            subj = post.get('subject', '(无标题)')
            # 检查是否已爬取过
            target_dir = self._classify_post(subj)
            safe_title = re.sub(r'[\\/:*?"<>|]', '_', subj)[:60]
            filepath = os.path.join(target_dir, f"{safe_title}.txt")
            if os.path.exists(filepath):
                skipped += 1
                print(f"  [{i}/{total}] ⏭️ 已存在，跳过：{subj[:40]}")
                continue
            print(f"  [{i}/{total}] 📥 {subj[:45]}...")
            try:
                data = self.wiki.get_post_full(pid)
                if not data:
                    failed += 1
                    print(f"           ❌ 获取失败")
                    continue
                html = data.get('content', '')
                text = (self.wiki.parse_html_content(html) if html
                        else self.wiki.parse_structured_content(data.get('structured_content', '')))
                if not text or len(text) < 50:
                    skipped += 1
                    print(f"           ⚠️ 内容过少，跳过")
                    continue
                os.makedirs(target_dir, exist_ok=True)
                cat_name = os.path.basename(os.path.normpath(target_dir))
                with open(filepath, "w", encoding="utf-8") as f:
                    f.write(f"# {subj}\n")
                    f.write(f"# 来源：bbs.mihoyo.com/sr/ (post_id={pid})\n")
                    f.write(f"# 爬取时间：{datetime.now().strftime('%Y-%m-%d %H:%M')}\n")
                    f.write(f"# 分类：{cat_name}\n")
                    f.write(f"{'=' * 50}\n\n")
                    f.write(text)
                success += 1
                print(f"           ✅ {cat_name}/{safe_title}.txt ({len(text)}字)")
            except Exception as e:
                failed += 1
                print(f"           ❌ 异常：{e}")
        print(f"\n  🏁 批量爬取完成！成功={success} 跳过={skipped} 失败={failed}")

    @staticmethod
    def _classify_post(subject):
        """根据标题智能分类帖子"""
        for kw in ["攻略", "培养", "养成", "一图流"]:
            if kw in subject:
                return GUIDE_CHAR_DIR
        for kw in ["遗器", "光锥", "行迹", "配队", "阵容"]:
            if kw in subject:
                return GUIDE_SYSTEM_DIR
        for kw in ["敌人", "怪物", "BOSS", "周本", "物种"]:
            if kw in subject:
                return GUIDE_MONSTER_DIR
        for kw in ["剧情", "任务", "故事", "开拓"]:
            if kw in subject:
                return STORY_DIR
        for kw in ["世界观", "设定", "编年", "星神", "命途"]:
            if kw in subject:
                return WORLD_DIR
        return os.path.join(TEXT_DIR, "游戏攻略/")

    def _extract_wiki_links(self, html):
        """从帖子HTML中提取Wiki相关链接"""
        if not html:
            return []
        soup = BeautifulSoup(html, 'lxml')
        links = []
        for a in soup.find_all('a', href=True):
            href = a.get('href', '')
            text = a.get_text(strip=True)
            if 'wiki/content' in href or '/sr/article/' in href or 'miyoushe.com/sr' in href:
                # 提取post_id或content_id
                m = re.search(r'/(\d{5,})', href)
                link_id = m.group(1) if m else '?'
                links.append({'text': text, 'href': href, 'id': link_id})
        return links

    def _prompt_manual_browse(self, label):
        """引导用户手动输入URL或关键词"""
        print(f"\n  💡 可以手动输入：")
        print(f"     - 米游社Wiki页面URL（从浏览器地址栏复制）")
        print(f"     - 自定义搜索关键词")
        user_input = input(f"  输入URL/关键词/回车返回：").strip()
        if not user_input:
            return
        # 检查是否是URL
        pid = MihoyoWikiCrawler.extract_post_id_from_url(user_input)
        if pid:
            post = {'post_id': pid, 'subject': f'帖子#{pid}'}
            self._view_post(post)
        else:
            # 当作关键词搜索
            self._search_and_browse(user_input, [user_input])

    def _save_post_text(self, data, text):
        """保存帖子全文到文件"""
        subj = data.get('subject', '无标题')
        pid = data.get('post_id', '?')
        target_dir = self._classify_post(subj)
        os.makedirs(target_dir, exist_ok=True)
        safe_title = re.sub(r'[\\/:*?"<>|]', '_', subj)[:60]
        filepath = os.path.join(target_dir, f"{safe_title}.txt")
        cat_name = os.path.basename(os.path.normpath(target_dir))
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(f"# {subj}\n")
            f.write(f"# 来源：bbs.mihoyo.com/sr/ (post_id={pid})\n")
            f.write(f"# 爬取时间：{datetime.now().strftime('%Y-%m-%d %H:%M')}\n")
            f.write(f"# 分类：{cat_name}\n")
            f.write(f"{'=' * 50}\n\n")
            f.write(text)
        print(f"  ✅ 已保存到 {cat_name}/{safe_title}.txt ({len(text)}字)")

    def close(self):
        self.wiki.close()


# ==========================
# BWiki 爬虫支持（wiki.biligame.com/sr/）
# ==========================

# BWiki 配置
BWKI_BASE_URL = "https://wiki.biligame.com/sr/"
BWKI_REQUEST_DELAY = 2.0  # BWiki 反爬相对宽松
BWKI_MAX_RETRIES = 3
BWKI_RETRY_WAIT = 8

# BWiki 标准请求头
_BWKI_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
    "Accept-Encoding": "gzip, deflate, br",
    "Connection": "keep-alive",
}

# 角色名到 BWiki URL 的映射（处理特殊情况）
_BWKI_CHARACTER_URL_MAP = {
    "开拓者・毁灭": ["开拓者（毁灭）", "Trailblazer_Destruction"],
    "开拓者・存护": ["开拓者（存护）", "Trailblazer_Preservation"],
    "开拓者・同谐": ["开拓者（同谐）", "Trailblazer_Harmony"],
    # 其他角色直接用中文名
}

# BWiki 角色信息表常见字段（用于 wikitable 键值解析）
_BWKI_INFO_KEYS = [
    "稀有度", "性别", "全名/本名", "命途", "战斗属性", "阵营",
    "常驻/限定", "实装日期", "TAG", "星魂TAG", "角色定位",
    "称号", "昵称/外号", "派系", "出身", "跃迁名", "身份", "体型", "种族",
    "短信签名", "汉语CV", "英语CV", "日语CV",
]

# BWiki 任务分类根页面
_BWKI_QUEST_ROOTS = {
    "开拓任务": "/开拓任务",
    "开拓续闻": "/开拓续闻",
    "同行任务": "/同行任务",
    "冒险任务": "/冒险任务",
}

# BWiki 侧栏/导航噪声链接（非任务详情页）
_BWKI_NAV_JUNK_TITLES = {
    "刷新页面", "关于游戏", "新手教程一览", "战斗属性", "光锥详解", "遗器详解",
    "开拓等级", "星际和平指南", "无名勋礼", "生日蛋糕", "角色一览", "角色筛选",
    "角色语音", "角色时装", "角色属性命途速查", "命路歧图", "日常任务", "活动任务",
    "交互事件", "开拓任务", "开拓续闻", "同行任务", "冒险任务", "首页",
}

_BWKI_NAV_JUNK_KEYWORDS = [
    "一览", "图鉴", "筛选", "详解", "教程", "指南", "勋礼", "蛋糕", "语音", "时装",
    "速查", "贡献者", "刷新", "配置", "编辑", "登录", "搜索", "帮助",
]

# 剧情对话切分：说话人 + 全角冒号
_BWKI_DIALOGUE_PATTERN = re.compile(
    r'([\u4e00-\u9fff\?？·•「」『』\-\.a-zA-Z0-9]{1,30})：'
)


# ==========================
# BWiki 基类
# ==========================
class BWikiBaseCrawler:
    """BWiki（wiki.biligame.com/sr/）爬虫基类
    
    支持：
      - MediaWiki 风格页面解析
      - 角色名到 URL 的智能映射
      - 请求延迟、重试、冷却机制
      - infobox 表格提取
      - 章节切分
      - 图片提取与下载
    """
    
    def __init__(self):
        self.session = curl_requests.Session(impersonate="chrome")
        self._consecutive_failures = 0
    
    def _get_headers(self):
        """构建请求头"""
        return dict(_BWKI_HEADERS)

    def _fetch_page_fallback(self, url: str):
        """降级到标准 requests 获取页面"""
        try:
            resp = std_requests.get(url, headers=self._get_headers(), timeout=20)
            resp.raise_for_status()
            print(f"  ✅ 标准requests降级成功")
            return BeautifulSoup(resp.text, "lxml")
        except Exception as e:
            print(f"  ⚠️ 标准requests也失败：{type(e).__name__}: {str(e)[:60]}")
            return None
    
    def _fetch_page(self, url_or_path: str) -> BeautifulSoup:
        """
        请求 BWiki 页面并解析为 BeautifulSoup。
        
        Args:
            url_or_path: 完整 URL 或相对路径（如 "/流萤"）
        
        Returns:
            BeautifulSoup 对象，失败返回 None
        """
        # 处理相对路径（移除末尾斜杠）
        if url_or_path.startswith("/"):
            path = url_or_path.rstrip("/")  # 移除末尾 /
            url = BWKI_BASE_URL + path.lstrip("/")
        else:
            url = url_or_path
        
        # 连续失败冷却
        if self._consecutive_failures >= 2:
            cooldown = 15 + self._consecutive_failures * 8 + random.uniform(3, 8)
            print(f"  ❄️ 连续失败，冷却 {cooldown:.0f}s...")
            time.sleep(cooldown)
            try:
                self.session.close()
            except Exception:
                pass
            self.session = curl_requests.Session(impersonate="chrome")
            self._consecutive_failures = 0
        
        # 请求延迟
        delay = BWKI_REQUEST_DELAY + random.uniform(0.3, 1.5)
        time.sleep(delay)
        
        for attempt in range(BWKI_MAX_RETRIES):
            try:
                label = f" (重试{attempt})" if attempt > 0 else ""
                print(f"  📥 BWiki请求：{url[:80]}...{label}")
                resp = self.session.get(url, headers=self._get_headers(), timeout=20)
                resp.raise_for_status()
                
                soup = BeautifulSoup(resp.text, "lxml")
                self._consecutive_failures = 0
                return soup
            
            except Exception as e:
                error_msg = str(e)[:80]
                is_conn = "ssl" in error_msg.lower() or "connection" in error_msg.lower()
                print(f"  ⚠️ BWiki出错(尝试{attempt+1}/{BWKI_MAX_RETRIES})：{type(e).__name__}: {error_msg}")

                if is_conn and attempt == 0:
                    soup = self._fetch_page_fallback(url)
                    if soup is not None:
                        self._consecutive_failures = 0
                        return soup
                
                if attempt < BWKI_MAX_RETRIES - 1:
                    wait = BWKI_RETRY_WAIT * (attempt + 1) + random.uniform(2, 4)
                    print(f"     等待 {wait:.1f}s 后重试...")
                    time.sleep(wait)
                    try:
                        self.session.close()
                    except Exception:
                        pass
                    self.session = curl_requests.Session(impersonate="chrome")
                else:
                    soup = self._fetch_page_fallback(url)
                    if soup is not None:
                        self._consecutive_failures = 0
                        return soup
                    print(f"  ❌ BWiki请求最终失败：{e}")
                    self._consecutive_failures += 1
        
        return None
    
    def _page_exists(self, path: str) -> bool:
        """检查页面是否存在（HEAD 请求）"""
        path = path.rstrip("/")  # 移除末尾 /
        url = BWKI_BASE_URL + path.lstrip("/")
        try:
            resp = self.session.head(url, headers=self._get_headers(), timeout=10)
            return resp.status_code == 200
        except Exception:
            return False
    
    def _get_character_url(self, character_name: str) -> str:
        """
        获取角色的 BWiki URL 路径。
        
        Args:
            character_name: 中文角色名
        
        Returns:
            BWiki URL 路径（如 "/流萤"）
        """
        # 查映射表
        if character_name in _BWKI_CHARACTER_URL_MAP:
            variants = _BWKI_CHARACTER_URL_MAP[character_name]
            # 尝试多个变体
            for variant in variants:
                path = f"/{variant}"
                if self._page_exists(path):
                    return path
            # 都不存在，返回第一个
            return f"/{variants[0]}"
        
        # 默认直接用中文名
        return f"/{character_name}"
    
    # ---------- 通用解析工具 ----------
    
    @staticmethod
    def extract_infobox(soup: BeautifulSoup) -> Dict[str, str]:
        """
        提取 MediaWiki infobox 表格数据。
        
        Args:
            soup: BeautifulSoup 对象
        
        Returns:
            {字段名: 字段值} 字典
        """
        info = {}
        
        # MediaWiki infobox 通常有 class="infobox" 或 class="infobox_v2"
        infobox = soup.find("table", class_=lambda x: x and "infobox" in x)
        if not infobox:
            return info
        
        # 提取键值对
        for row in infobox.find_all("tr"):
            cells = row.find_all(["td", "th"])
            if len(cells) >= 2:
                # 第一列是键，第二列是值
                key = cells[0].get_text(strip=True)
                val = cells[1].get_text(strip=True)
                
                # 过滤空值和噪声
                if key and val and len(key) < 30 and len(val) < 200:
                    # 清理键名
                    key = re.sub(r'[\s\[\]]+', '', key)
                    info[key] = val
        
        return info

    @staticmethod
    def _parse_flat_key_values(text: str, keys: List[str]) -> Dict[str, str]:
        """从 BWiki 单行交替键值文本中提取字段（如属性表首行）"""
        info = {}
        positions = []
        for key in sorted(keys, key=len, reverse=True):
            idx = 0
            while True:
                pos = text.find(key, idx)
                if pos < 0:
                    break
                positions.append((pos, key))
                idx = pos + len(key)
        positions.sort(key=lambda x: x[0])
        seen_pos = set()
        for i, (pos, key) in enumerate(positions):
            if pos in seen_pos:
                continue
            seen_pos.add(pos)
            start = pos + len(key)
            end = positions[i + 1][0] if i + 1 < len(positions) else len(text)
            val = text[start:end].strip()
            if not val or val in keys:
                continue
            for other_key in keys:
                if other_key != key and val.endswith(other_key) and len(val) > len(other_key):
                    val = val[:-len(other_key)].strip()
            if val and key not in info:
                info[key] = val
        return info

    @staticmethod
    def parse_wikitable_key_values(soup: BeautifulSoup) -> Dict[str, str]:
        """从 BWiki wikitable 提取角色基本信息（支持多列与单行混排）"""
        info = {}
        for table in soup.find_all("table", class_=lambda x: x and "wikitable" in x):
            table_text = table.get_text(" ", strip=True)
            if any(k in table_text for k in ("稀有度", "命途", "称号", "派系")):
                info.update(BWikiBaseCrawler._parse_flat_key_values(table_text, _BWKI_INFO_KEYS))
            for row in table.find_all("tr"):
                cells = [c.get_text(strip=True) for c in row.find_all(["td", "th"])]
                cells = [c for c in cells if c]
                if len(cells) >= 2:
                    for i in range(0, len(cells) - 1, 2):
                        key, val = cells[i], cells[i + 1]
                        if key in _BWKI_INFO_KEYS or any(k in key for k in _BWKI_INFO_KEYS):
                            if key and val and len(key) < 30:
                                info[key] = val
        return info
    
    @staticmethod
    def parse_sections(soup: BeautifulSoup) -> Dict[str, str]:
        """
        按 h2/h3 标题切分页面内容为章节。
        
        Args:
            soup: BeautifulSoup 对象
        
        Returns:
            {章节标题: 章节内容} 字典
        """
        sections = {}
        
        for heading in soup.find_all(["h2", "h3"]):
            title = heading.get_text(strip=True)
            # 清理标题（移除 [编辑] 等按钮文本）
            title = re.sub(r'\[.*?\]', '', title).strip()
            
            if not title or len(title) > 50:
                continue
            
            # 提取章节内容
            parts = []
            for sibling in heading.find_next_siblings():
                # 遇到下一个标题停止
                if sibling.name in ("h2", "h3"):
                    break
                
                # 提取文本
                text = sibling.get_text(strip=True)
                if text and len(text) > 3:
                    parts.append(text)
            
            if parts:
                sections[title] = "\n".join(parts)
        
        return sections
    
    @staticmethod
    def extract_images(soup: BeautifulSoup, keyword: str = "") -> List[Dict]:
        """
        提取页面中的图片 URL。
        
        Args:
            soup: BeautifulSoup 对象
            keyword: 过滤关键词（如角色名）
        
        Returns:
            [{"url": str, "alt": str, "score": int}] 列表
        """
        images = []
        
        for img in soup.find_all("img"):
            src = img.get("data-src") or img.get("src", "")
            alt = img.get("alt", "")
            
            if not src:
                continue
            
            # 补全 URL
            if src.startswith("//"):
                src = "https:" + src
            elif src.startswith("/"):
                src = "https://wiki.biligame.com" + src
            
            # 过滤小图标
            if any(kw in src.lower() for kw in ["/20px-", "/30px-", "/40px-", "icon", "svg"]):
                continue
            
            # 评分
            score = 0
            if keyword and keyword in alt:
                score += 10
            if keyword and keyword in src:
                score += 5
            
            # 关键词匹配（立绘、角色等）
            for kw in ["立绘", "角色", "splash", "portrait", "gacha"]:
                if kw in src.lower() or kw in alt.lower():
                    score += 8
            
            # 在 infobox 中的图片加分
            if img.find_parent("table", class_=lambda x: x and "infobox" in x):
                score += 15
            
            if score > 0 or not keyword:
                images.append({"url": src, "alt": alt, "score": score})
        
        # 按分数排序
        images.sort(key=lambda x: x["score"], reverse=True)
        return images
    
    def download_image(self, img_url: str, save_dir: str, filename: str) -> str:
        """
        下载图片并保存。
        
        Args:
            img_url: 图片 URL
            save_dir: 保存目录
            filename: 文件名（不含扩展名）
        
        Returns:
            保存路径，失败返回 None
        """
        os.makedirs(save_dir, exist_ok=True)
        
        try:
            print(f"  📥 下载图片：{img_url[:80]}...")
            time.sleep(BWKI_REQUEST_DELAY + random.uniform(0.3, 0.8))
            resp = self.session.get(img_url, headers=_BWKI_HEADERS, timeout=20)
            resp.raise_for_status()
            
            # 确定扩展名
            ct = resp.headers.get("content-type", "")
            if "png" in ct:
                ext = ".png"
            elif "webp" in ct:
                ext = ".webp"
            elif "jpeg" in ct or "jpg" in ct:
                ext = ".jpg"
            elif ".webp" in img_url:
                ext = ".webp"
            elif ".jpg" in img_url or ".jpeg" in img_url:
                ext = ".jpg"
            else:
                ext = ".png"
            
            save_path = os.path.join(save_dir, f"{filename}{ext}")
            with open(save_path, "wb") as f:
                f.write(resp.content)
            
            print(f"  ✅ 图片已保存：{save_path} ({len(resp.content)/1024:.1f}KB)")
            return save_path
        
        except Exception as e:
            print(f"  ⚠️ 图片下载失败：{e}")
            return None
    
    @staticmethod
    def get_main_content(soup: BeautifulSoup) -> Optional[BeautifulSoup]:
        """获取 MediaWiki 正文区域（排除侧栏导航）"""
        if not soup:
            return None
        return soup.find("div", class_="mw-parser-output")

    @staticmethod
    def normalize_bwiki_path(href: str) -> str:
        """将 BWiki 链接规范化为 /页面名 路径"""
        if not href:
            return ""
        if "/sr/" in href:
            path = href.split("/sr/", 1)[1].split("?")[0].split("#")[0]
            return "/" + unquote(path)
        return ""

    @staticmethod
    def clean_text(text: str) -> str:
        """
        清理文本（去除多余空白、换行等）。
        
        Args:
            text: 原始文本
        
        Returns:
            清理后的文本
        """
        if not text:
            return ""
        
        # 多个空格 → 单个空格
        text = re.sub(r'[ \t]+', ' ', text)
        # 多个换行 → 双换行
        text = re.sub(r'\n\s*\n+', '\n\n', text)
        # 去除首尾空白
        text = text.strip()
        
        return text
    
    def close(self):
        """关闭 session"""
        try:
            self.session.close()
        except Exception:
            pass


# ==========================
# BWiki 角色爬虫
# ==========================
class BWikiCharacterCrawler(BWikiBaseCrawler):
    """从 BWiki 爬取角色数据：人设、故事、行迹、星魂、立绘
    
    使用示例：
        crawler = BWikiCharacterCrawler("流萤")
        crawler.crawl_all()
        crawler.save_all()
    """
    
    def __init__(self, character_name: str):
        super().__init__()
        self.character_name = character_name
        self.character_url = self._get_character_url(character_name)
        
        # 数据容器
        self.basic_info = {}  # 基本信息
        self.stories = []  # 角色故事
        self.star_rail = []  # 星魂
        self.traces = []  # 行迹
        self.skills = []  # 技能
        self.avatar_urls = []  # 立绘 URL
        
        # Soup 缓存
        self._soup = None
        
        print(f"\n🔍 BWiki角色爬虫初始化：{character_name}")
        print(f"   URL: {BWKI_BASE_URL}{self.character_url.lstrip('/')}")
    
    def _fetch_character_page(self) -> bool:
        """请求角色页面"""
        if self._soup:
            return True
        
        print(f"\n📥 请求角色页面...")
        self._soup = self._fetch_page(self.character_url)
        
        if not self._soup:
            print(f"  ❌ 页面请求失败")
            return False
        
        print(f"  ✅ 页面请求成功")
        return True
    
    def extract_basic_info(self) -> Dict[str, str]:
        """提取角色基本信息（BWiki wikitable 多表合并）"""
        if not self._soup:
            return {}

        print(f"\n🔍 提取基本信息...")
        info = self.parse_wikitable_key_values(self._soup)
        info.setdefault("角色名", self.character_name)

        self.basic_info = info
        print(f"  ✅ 提取到 {len(info)} 个基本信息字段")
        return info
    
    def extract_stories(self) -> List[Dict[str, str]]:
        """提取角色故事"""
        if not self._soup:
            return []
        
        print(f"\n🔍 提取角色故事...")
        
        stories = []
        sections = self.parse_sections(self._soup)
        
        # 查找包含“故事”的章节
        for title, content in sections.items():
            if any(kw in title for kw in ["角色故事", "故事", "角色详情"]):
                if len(content) > 50:
                    stories.append({"title": title, "content": content})
        
        # 如果没找到，尝试“其它信息”
        if not stories and "其它信息" in sections:
            content = sections["其它信息"]
            if len(content) > 100:
                stories.append({"title": "其它信息", "content": content})
        
        self.stories = stories
        print(f"  ✅ 提取到 {len(stories)} 条故事")
        return stories
    
    def extract_star_rail(self) -> List[Dict[str, str]]:
        """提取星魂数据"""
        if not self._soup:
            return []
        
        print(f"\n🔍 提取星魂...")
        
        star_rail = []
        sections = self.parse_sections(self._soup)
        
        if "星魂" in sections:
            content = sections["星魂"]
            # BWiki 星魂区块常为单行混排（桌面+移动表格合并），按「数字+中文名」切分
            matches = re.findall(
                r'(\d)([\u4e00-\u9fff「」『』""\(\)（）《》·、，。！？\s\w%+\-\.]+?)'
                r'(?=\d[\u4e00-\u9fff]|$)',
                content,
            )
            seen_levels = set()
            for num, rest in matches:
                if num in seen_levels or not (1 <= int(num) <= 6):
                    continue
                seen_levels.add(num)
                rest = rest.strip()
                # 名称通常在前，描述在后（以「施」「战技」等动词开头）
                desc_split = re.search(r'(施|「|战技|终结|天赋|完全燃烧|弱点击破)', rest)
                if desc_split and desc_split.start() > 2:
                    name = rest[:desc_split.start()].strip("，、 ")
                    desc = rest[desc_split.start():].strip()
                else:
                    name = rest[:20].strip("，、 ")
                    desc = rest
                star_rail.append({
                    "level": f"星魂{num}",
                    "name": name,
                    "description": desc,
                })
        
        self.star_rail = star_rail
        print(f"  ✅ 提取到 {len(star_rail)} 个星魂")
        return star_rail
    
    def extract_traces(self) -> List[Dict[str, str]]:
        """提取行迹数据"""
        if not self._soup:
            return []
        
        print(f"\n🔍 提取行迹...")
        
        traces = []
        sections = self.parse_sections(self._soup)
        
        if "行迹" in sections:
            content = sections["行迹"]
            # 按表格或列表解析
            lines = content.split("\n")
            current_trace = {}
            
            for line in lines:
                line = line.strip()
                if not line:
                    continue
                
                # 检测行迹名称（通常包含“|”或“：”）
                if "|" in line or "：" in line:
                    if current_trace:
                        traces.append(current_trace)
                    parts = re.split(r'[|：]', line, 1)
                    current_trace = {"name": parts[0].strip(), "effect": parts[1].strip() if len(parts) > 1 else ""}
                else:
                    if current_trace:
                        current_trace["effect"] += "\n" + line
            
            if current_trace:
                traces.append(current_trace)
        
        self.traces = traces
        print(f"  ✅ 提取到 {len(traces)} 个行迹")
        return traces
    
    def extract_skills(self) -> List[Dict[str, str]]:
        """提取技能数据"""
        if not self._soup:
            return []
        
        print(f"\n🔍 提取技能...")
        
        skills = []
        sections = self.parse_sections(self._soup)
        
        # 查找技能相关章节
        skill_keywords = ["技能", "普攻", "战技", "终结技", "天赋", "秘技"]
        for title, content in sections.items():
            if any(kw in title for kw in skill_keywords):
                skills.append({"name": title, "description": content})
        
        self.skills = skills
        print(f"  ✅ 提取到 {len(skills)} 个技能")
        return skills
    
    def extract_avatars(self) -> List[str]:
        """提取角色立绘 URL"""
        if not self._soup:
            return []
        
        print(f"\n🔍 提取角色立绘...")
        
        images = self.extract_images(self._soup, keyword=self.character_name)
        
        # 过滤立绘（通常包含“立绘”字样或分数高）
        avatars = []
        for img in images:
            if any(kw in img["alt"].lower() for kw in ["立绘", "splash", "portrait", "gacha"]):
                avatars.append(img["url"])
            elif img["score"] >= 15:  # 高分图片也可能是立绘
                avatars.append(img["url"])
        
        # 去重
        avatars = list(dict.fromkeys(avatars))
        
        self.avatar_urls = avatars[:3]  # 最多保留3张
        print(f"  ✅ 提取到 {len(self.avatar_urls)} 张立绘")
        return self.avatar_urls
    
    def crawl_all(self):
        """执行完整爬取"""
        print(f"\n{'='*60}")
        print(f"  🕷️ BWiki角色爬虫 - 开始爬取：{self.character_name}")
        print(f"  目标站点：{BWKI_BASE_URL}{self.character_url.lstrip('/')}")
        print(f"{'='*60}")
        
        # 1. 请求页面
        if not self._fetch_character_page():
            return False
        
        # 2. 提取数据
        self.extract_basic_info()
        self.extract_stories()
        self.extract_star_rail()
        self.extract_traces()
        self.extract_skills()
        self.extract_avatars()
        
        # 3. 汇总
        print(f"\n{'='*60}")
        print(f"  📊 爬取汇总：")
        print(f"     基本信息：{len(self.basic_info)} 项")
        print(f"     角色故事：{len(self.stories)} 条")
        print(f"     星魂：{len(self.star_rail)} 个")
        print(f"     行迹：{len(self.traces)} 个")
        print(f"     技能：{len(self.skills)} 个")
        print(f"     立绘：{len(self.avatar_urls)} 张")
        print(f"{'='*60}")
        
        return True
    
    def save_all(self):
        """保存所有数据"""
        if not self.basic_info and not self.stories:
            print("\n  ℹ️ 无数据需要保存")
            return
        
        print(f"\n📂 保存数据...")
        
        # 1. 保存角色人设
        if self.basic_info or self.stories:
            self._save_persona()
        
        # 2. 保存星魂+行迹+技能（作为攻略）
        if self.star_rail or self.traces or self.skills:
            self._save_guide()
        
        # 3. 保存 JSON 备份
        self._save_json()
        
        # 4. 下载立绘
        if self.avatar_urls:
            self._download_avatars()
    
    def _save_persona(self):
        """保存角色人设"""
        filepath = os.path.join(PERSONA_DIR, f"{self.character_name}_人设.txt")
        
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(f"# {self.character_name} - 角色人设（BWiki）\n")
            f.write(f"# 来源：{BWKI_BASE_URL}{self.character_url.lstrip('/')}\n")
            f.write(f"# 爬取时间：{datetime.now().strftime('%Y-%m-%d %H:%M')}\n")
            f.write(f"{'='*50}\n\n")
            
            if self.basic_info:
                f.write("【基本信息】\n")
                for key, val in self.basic_info.items():
                    f.write(f"  {key}：{val}\n")
                f.write("\n")
            
            if self.stories:
                f.write("【角色故事】\n")
                for story in self.stories:
                    f.write(f"\n  ◆ {story['title']}\n")
                    f.write(f"  {story['content']}\n")
                f.write("\n")
        
        print(f"  ✅ 角色人设 → {filepath}")
    
    def _save_guide(self):
        """保存攻略数据（星魂+行迹+技能）"""
        filepath = os.path.join(GUIDE_CHAR_DIR, f"{self.character_name}_攻略.txt")
        
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(f"# {self.character_name} - 角色攻略（BWiki）\n")
            f.write(f"# 来源：{BWKI_BASE_URL}{self.character_url.lstrip('/')}\n")
            f.write(f"# 爬取时间：{datetime.now().strftime('%Y-%m-%d %H:%M')}\n")
            f.write(f"{'='*50}\n\n")
            
            if self.skills:
                f.write("【技能】\n")
                for skill in self.skills:
                    f.write(f"\n  ◆ {skill['name']}\n")
                    f.write(f"  {skill['description']}\n")
                f.write("\n")
            
            if self.star_rail:
                f.write("【星魂】\n")
                for sr in self.star_rail:
                    name = sr.get("name", "")
                    header = f"{sr['level']} {name}".strip()
                    f.write(f"\n  ◆ {header}\n")
                    f.write(f"  {sr.get('description', '')}\n")
                f.write("\n")
            
            if self.traces:
                f.write("【行迹】\n")
                for trace in self.traces:
                    f.write(f"\n  ◆ {trace['name']}\n")
                    f.write(f"  {trace['effect']}\n")
                f.write("\n")
        
        print(f"  ✅ 角色攻略 → {filepath}")
    
    def _save_json(self):
        """保存 JSON 备份"""
        os.makedirs(os.path.join(RAW_DATA_DIR, self.character_name), exist_ok=True)
        filepath = os.path.join(RAW_DATA_DIR, self.character_name, f"{self.character_name}_bwiki.json")
        
        data = {
            "character": self.character_name,
            "source": "wiki.biligame.com/sr/",
            "url": f"{BWKI_BASE_URL}{self.character_url.lstrip('/')}",
            "crawl_time": datetime.now().isoformat(),
            "basic_info": self.basic_info,
            "stories": self.stories,
            "star_rail": self.star_rail,
            "traces": self.traces,
            "skills": self.skills,
            "avatar_urls": self.avatar_urls,
        }
        
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        
        print(f"  ✅ JSON备份 → {filepath}")
    
    def _download_avatars(self):
        """下载角色立绘"""
        os.makedirs(AVATAR_DIR, exist_ok=True)
        
        for i, url in enumerate(self.avatar_urls):
            suffix = f"_{i+1}" if i > 0 else ""
            self.download_image(url, AVATAR_DIR, f"{self.character_name}{suffix}")


# ==========================
# BWiki 任务树发现器
# ==========================
class BWikiQuestTreeDiscovery(BWikiBaseCrawler):
    """从 BWiki 发现任务列表（按分类根页面抓取 + 噪声过滤）"""

    def discover_all_roots(self, max_depth: int = 1) -> List[Dict[str, str]]:
        """发现所有预定义分类下的任务"""
        all_quests = []
        for cat_name, root_path in _BWKI_QUEST_ROOTS.items():
            print(f"\n📂 分类：{cat_name} ({root_path})")
            quests = self.discover_quests(root_path, category_name=cat_name, max_depth=max_depth)
            all_quests.extend(quests)
        return self._dedupe_quests(all_quests)

    def discover_quests(
        self,
        category_path: str = "/开拓任务",
        category_name: str = None,
        max_depth: int = 1,
    ) -> List[Dict[str, str]]:
        """
        从分类页发现任务列表。

        Args:
            category_path: 分类根路径（如 "/开拓任务"）
            category_name: 分类显示名
            max_depth: 子分类递归深度（0=仅当前页，1=含一层子分类页）

        Returns:
            [{"title": str, "url": str, "category": str, "chapter": str}]
        """
        category_path = "/" + category_path.strip("/")
        category_name = category_name or category_path.strip("/")
        print(f"\n🔍 发现任务树：{category_path}（深度≤{max_depth}）")

        all_quests = []
        visited = set()

        def _visit(path: str, depth: int, cat: str):
            norm = "/" + path.strip("/")
            if norm in visited or depth > max_depth:
                return
            visited.add(norm)

            print(f"  📥 爬取分类：{norm} (深度{depth})")
            soup = self._fetch_page(norm)
            if not soup:
                return

            all_quests.extend(self._extract_quest_links(soup, cat))

            if depth < max_depth:
                for sub_path in self._extract_subcategory_links(soup, norm):
                    _visit(sub_path, depth + 1, cat)

        _visit(category_path, 0, category_name)
        deduped = self._dedupe_quests(all_quests)
        print(f"\n✅ [{category_name}] 发现 {len(deduped)} 个任务（原始 {len(all_quests)} 条）")
        return deduped

    @staticmethod
    def _dedupe_quests(quests: List[Dict[str, str]]) -> List[Dict[str, str]]:
        """按 URL 去重，保留信息更完整的条目"""
        seen = {}
        for q in quests:
            url = q.get("url", "")
            if not url:
                continue
            if url not in seen or len(q.get("title", "")) > len(seen[url].get("title", "")):
                seen[url] = q
        return list(seen.values())

    def _is_junk_link(self, title: str, path: str) -> bool:
        """过滤侧栏导航与非任务页"""
        if not title or len(title) < 2:
            return True
        if title in _BWKI_NAV_JUNK_TITLES:
            return True
        if any(kw in title for kw in _BWKI_NAV_JUNK_KEYWORDS):
            return True
        if any(kw in path for kw in ["/分类:", "/文件:", "/模板:", "Special:", "index.php"]):
            return True
        # 其它任务分类根页面（不是具体任务剧情）
        if title in _BWKI_QUEST_ROOTS and path.strip("/") in [p.strip("/") for p in _BWKI_QUEST_ROOTS.values()]:
            return True
        return False

    def _extract_subcategory_links(self, soup: BeautifulSoup, current_path: str) -> List[str]:
        """提取可能的子分类页（同分类前缀、路径更深）"""
        links = []
        current_path = "/" + current_path.strip("/")
        content = self.get_main_content(soup)
        if not content:
            return links

        for a in content.find_all("a", href=True):
            rel_path = self.normalize_bwiki_path(a["href"])
            title = a.get_text(strip=True)
            if not rel_path or self._is_junk_link(title, rel_path):
                continue
            # 子分类：路径更深，且标题像章节（含「幕」或 •）
            if (rel_path.startswith(current_path + "/") or
                    (rel_path != current_path and "•" in title and len(title) > 6)):
                if rel_path.count("/") >= current_path.count("/") and rel_path not in links:
                    links.append(rel_path)
        return links[:20]  # 限制子分类数量，避免爆炸

    def _extract_quest_links(self, soup: BeautifulSoup, category: str) -> List[Dict[str, str]]:
        """从正文区域提取任务详情页链接，并记录所属章节"""
        quests = []
        content = self.get_main_content(soup)
        if not content:
            return quests

        current_chapter = category
        seen_urls = set()

        for elem in content.find_all(["h2", "h3", "a"]):
            if elem.name in ("h2", "h3"):
                title = re.sub(r"\[.*?\]", "", elem.get_text(strip=True)).strip()
                if title and title not in ("目录", "WIKI功能"):
                    current_chapter = title
                continue

            href = elem.get("href", "")
            title = elem.get_text(strip=True)
            rel_path = self.normalize_bwiki_path(href)
            if not rel_path or rel_path in seen_urls:
                continue
            if self._is_junk_link(title, rel_path):
                continue
            if len(title) < 3:
                continue

            seen_urls.add(rel_path)
            quests.append({
                "title": title,
                "url": rel_path,
                "category": category,
                "chapter": current_chapter,
            })

        return quests

    def save_quest_index(self, quests: List[Dict[str, str]], filepath: str = None):
        """保存任务索引 JSON"""
        if filepath is None:
            os.makedirs(RAW_DATA_DIR, exist_ok=True)
            filepath = os.path.join(RAW_DATA_DIR, "bwiki_quest_index.json")
        data = {
            "source": "wiki.biligame.com/sr/",
            "crawl_time": datetime.now().isoformat(),
            "count": len(quests),
            "quests": quests,
        }
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        print(f"  ✅ 任务索引 → {filepath}（{len(quests)} 条）")


# ==========================
# BWiki 剧情爬虫
# ==========================
class BWikiQuestCrawler(BWikiBaseCrawler):
    """从 BWiki 爬取剧情/任务文案
    
    支持：
      - 开拓任务
      - 同行任务
      - 冒险任务
      - 隐藏任务
    
    使用示例：
        crawler = BWikiQuestCrawler()
        crawler.crawl_quest("最初的相遇", "/最初的相遇")
        crawler.save_quest()
    """
    
    def __init__(self):
        super().__init__()
        self.quest_title = ""
        self.quest_url = ""
        self.quest_category = ""
        
        # 解析结果
        self.dialogues = []  # [{"speaker": str, "text": str}]
        self.narration = []  # 旁白/描述
        self.raw_content = ""  # 原始内容
        
        self._soup = None
    
    def crawl_quest(self, title: str, url_path: str, category: str = "开拓任务"):
        """
        爬取单个任务剧情。
        
        Args:
            title: 任务标题
            url_path: BWiki URL 路径（如 "/最初的相遇"）
            category: 任务分类
        """
        self.quest_title = title
        self.quest_url = url_path
        self.quest_category = category
        
        print(f"\n{'='*60}")
        print(f"  📖 BWiki剧情爬虫 - 爬取任务：{title}")
        print(f"  目标站点：{BWKI_BASE_URL}{url_path.lstrip('/')}")
        print(f"  分类：{category}")
        print(f"{'='*60}")
        
        # 1. 请求页面
        print(f"\n📥 请求任务页面...")
        self._soup = self._fetch_page(url_path)
        
        if not self._soup:
            print(f"  ❌ 页面请求失败")
            return False
        
        print(f"  ✅ 页面请求成功")
        
        # 2. 解析内容
        self._parse_quest_content()
        
        # 3. 汇总
        print(f"\n📊 解析结果：")
        print(f"     对话：{len(self.dialogues)} 条")
        print(f"     旁白：{len(self.narration)} 条")
        print(f"     总字数：{len(self.raw_content)} 字")
        
        return True
    
    def _parse_quest_content(self):
        """解析任务内容（剧情梗概 + 对话 + 旁白）"""
        if not self._soup:
            return

        print(f"\n🔍 解析任务内容...")

        self.dialogues = []
        self.narration = []
        self.raw_content = ""

        content = self.get_main_content(self._soup)
        if not content:
            content = self._soup

        # 1. 剧情梗概 → 旁白
        self._parse_plot_summary(content)

        # 2. 剧情内容区块 → 对话（BWiki 主要格式：div/ul 内「角色：台词」）
        self._parse_plot_dialogues(content)

        # 3. 表格对话（部分页面）
        if not self.dialogues:
            self._parse_table_dialogues(content)

        # 4. 纯文本 <b>角色</b>：台词
        if not self.dialogues:
            self._parse_text_dialogues(content)

        # 5. 补充旁白段落
        self._extract_narration()

        # 6. 原始章节备份
        sections = self.parse_sections(content)
        if sections:
            self.raw_content = "\n\n".join([f"【{k}】\n{v}" for k, v in sections.items()])
        else:
            self.raw_content = content.get_text(separator="\n", strip=True)

        print(f"  ✅ 解析完成：{len(self.dialogues)} 条对话，{len(self.narration)} 条旁白")

    def _find_section_heading(self, content, keywords):
        """按 keywords 优先级查找章节标题（先匹配靠前的关键词）"""
        for kw in keywords:
            for h in content.find_all(["h2", "h3"]):
                title = h.get_text(strip=True)
                if kw in title:
                    return h
        return None

    def _iter_section_siblings(self, heading):
        """遍历标题后、下一同级标题前的节点"""
        if not heading:
            return
        level = heading.name
        for sib in heading.find_next_siblings():
            if sib.name == level:
                break
            yield sib

    def _parse_plot_summary(self, content):
        """提取剧情梗概作为旁白"""
        heading = self._find_section_heading(content, ["剧情梗概", "任务描述"])
        if not heading:
            return
        for sib in self._iter_section_siblings(heading):
            text = sib.get_text("\n", strip=True)
            if text and len(text) > 15:
                self.narration.append(text)

    def _parse_plot_dialogues(self, content):
        """解析「剧情内容」区块（BWiki 折叠 div / ul / li 格式）"""
        heading = self._find_section_heading(content, ["剧情内容", "剧情对话"])
        if not heading:
            heading = self._find_section_heading(content, ["任务流程"])
        if not heading:
            return

        scene = ""
        for sib in self._iter_section_siblings(heading):
            if sib.name in ("h3", "h4"):
                scene = re.sub(r"\[.*?\]", "", sib.get_text(strip=True)).strip()
                continue

            if sib.name == "ul":
                for li in sib.find_all("li", recursive=False):
                    li_text = li.get_text("", strip=True)
                    label = scene or self._extract_scene_label(li_text)
                    self.dialogues.extend(self._parse_dialogues_from_text(li_text, label))
            elif sib.name in ("div", "p", "li", "blockquote", "dl", "table"):
                block_text = sib.get_text("", strip=True)
                label = scene or self._extract_scene_label(block_text)
                self.dialogues.extend(self._parse_dialogues_from_text(block_text, label))

        self.dialogues = self._dedupe_dialogues(self.dialogues)

    @staticmethod
    def _is_valid_speaker(speaker: str) -> bool:
        """判断是否为合法说话人（过滤叙事短语误匹配）"""
        if not speaker or len(speaker) > 22:
            return False
        invalid = [
            "毕竟", "没写在", "剧本", "轻声呼唤", "调查", "动画", "对话", "折叠",
            "额外", "奖励", "任务", "出场", "内容按", "阅读", "编辑",
        ]
        if any(k in speaker for k in invalid):
            return False
        return bool(re.search(r"[\u4e00-\u9fff\?？]", speaker))

    @staticmethod
    def _extract_scene_label(text: str) -> str:
        """从折叠块提取场景标签，如「开场动画「一幕短剧」」"""
        if not text:
            return ""
        m = re.match(r"^(.+?)折叠", text)
        if m:
            return m.group(1).strip()
        m = re.match(r"^((?:开场|过场|调查|额外对话|战斗|挑战).+?)(?=[\u4e00-\u9fff\?？])", text)
        if m:
            return m.group(1).strip()
        return ""

    def _parse_dialogues_from_text(self, text: str, scene: str = "") -> List[Dict[str, str]]:
        """从文本块解析「说话人：台词」序列"""
        if not text:
            return []
        text = re.sub(r"\s*折叠\s*", " ", text).strip()
        scene = scene or self._extract_scene_label(text)

        skip_speakers = {
            "任务奖励", "系列任务", "任务条件", "出场人物", "任务相关",
            "内容按CC", "阅读", "最新编辑",
        }

        dialogues = []
        matches = list(_BWKI_DIALOGUE_PATTERN.finditer(text))
        for i, m in enumerate(matches):
            speaker = m.group(1).strip()
            if not self._is_valid_speaker(speaker):
                continue
            if any(kw in speaker for kw in skip_speakers):
                continue
            start = m.end()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
            line = text[start:end].strip()
            if line and len(line) >= 2:
                entry = {"speaker": speaker, "text": line}
                if scene:
                    entry["scene"] = scene
                dialogues.append(entry)
        return dialogues

    @staticmethod
    def _dedupe_dialogues(dialogues: List[Dict[str, str]]) -> List[Dict[str, str]]:
        """对话去重（相邻重复）"""
        seen = set()
        unique = []
        for d in dialogues:
            key = (d.get("speaker", ""), d.get("text", "")[:80])
            if key not in seen:
                seen.add(key)
                unique.append(d)
        return unique

    def _parse_table_dialogues(self, root=None):
        """解析表格格式的对话"""
        root = root or self._soup
        for table in root.find_all("table"):
            table_class = " ".join(table.get("class", []))
            is_dialogue = any(kw in table_class for kw in ["dialogue", "dialog", "对话"])
            rows = table.find_all("tr")
            if not is_dialogue:
                # 两列表格：左说话人右台词
                sample = table.get_text(" ", strip=True)[:80]
                is_dialogue = "：" not in sample and len(rows) >= 2

            for row in rows:
                cells = row.find_all(["td", "th"])
                if len(cells) >= 2:
                    speaker = cells[0].get_text(strip=True)
                    text = cells[1].get_text(strip=True)
                    if speaker and text and len(text) > 3 and "：" not in speaker[:5]:
                        self.dialogues.append({"speaker": speaker, "text": text})

    def _parse_text_dialogues(self, root=None):
        """解析 <b>角色</b>：台词 格式"""
        root = root or self._soup
        for p in root.find_all("p"):
            text = p.get_text(strip=True)
            if not text or len(text) < 10:
                continue
            bold = p.find("b")
            if bold and "：" in text:
                speaker = bold.get_text(strip=True)
                dialogue_text = text.split("：", 1)[-1].strip()
                if speaker and dialogue_text and len(dialogue_text) > 3:
                    self.dialogues.append({"speaker": speaker, "text": dialogue_text})

    def _extract_narration(self):
        """补充：无说话人标记的描述性段落"""
        content = self.get_main_content(self._soup) or self._soup
        heading = self._find_section_heading(content, ["剧情内容"])
        if not heading:
            return
        for sib in self._iter_section_siblings(heading):
            if sib.name != "p":
                continue
            text = sib.get_text(strip=True)
            if not text or len(text) < 20:
                continue
            if "：" in text and sib.find("b"):
                continue
            if text not in self.narration:
                self.narration.append(text)
    
    def save_quest(self, save_dir: str = None):
        """保存任务剧情（自动分类目录）"""
        if not self.dialogues and not self.raw_content:
            print("\n  ℹ️ 无数据需要保存")
            return

        if save_dir is None:
            save_dir = _classify_quest_title(self.quest_title)
        
        os.makedirs(save_dir, exist_ok=True)
        
        # 安全文件名
        safe_title = re.sub(r'[\\/:*?"<>|]', '_', self.quest_title)
        filepath = os.path.join(save_dir, f"{safe_title}.txt")
        
        print(f"\n📂 保存任务剧情...")
        
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(f"# {self.quest_title} - 剧情文案（BWiki）\n")
            f.write(f"# 来源：{BWKI_BASE_URL}{self.quest_url.lstrip('/')}\n")
            f.write(f"# 分类：{self.quest_category}\n")
            f.write(f"# 爬取时间：{datetime.now().strftime('%Y-%m-%d %H:%M')}\n")
            f.write(f"{'='*50}\n\n")
            
            # 1. 保存对话
            if self.dialogues:
                f.write("【对话】\n\n")
                current_scene = ""
                current_speaker = ""
                for d in self.dialogues:
                    scene = d.get("scene", "")
                    if scene and scene != current_scene:
                        current_scene = scene
                        f.write(f"\n=== {current_scene} ===\n")
                    if d["speaker"] != current_speaker:
                        current_speaker = d["speaker"]
                        f.write(f"\n--- {current_speaker} ---\n")
                    f.write(f"{d['text']}\n")
                f.write("\n")
            
            # 2. 保存旁白
            if self.narration:
                f.write("【旁白】\n\n")
                for n in self.narration:
                    f.write(f"{n}\n\n")
                f.write("\n")
            
            # 3. 保存完整内容
            if self.raw_content:
                f.write("【完整内容】\n\n")
                f.write(self.raw_content)
        
        print(f"  ✅ 任务剧情 → {filepath}")
        print(f"     对话：{len(self.dialogues)} 条")
        print(f"     旁白：{len(self.narration)} 条")
        print(f"     总字数：{len(self.raw_content)} 字")
        save_quest_merge_snapshot(self.quest_title, "bwiki", {
            "title": self.quest_title,
            "source": BWKI_SRC_LABEL,
            "url": f"{BWKI_BASE_URL}{self.quest_url.lstrip('/')}",
            "category": self.quest_category,
            "dialogues": self.dialogues,
            "narration": self.narration,
            "raw_content": self.raw_content,
            "crawl_time": datetime.now().isoformat(),
        })
    
    def crawl_and_save_batch(self, quest_list: List[Dict[str, str]], save_dir: str = None):
        """
        批量爬取并保存任务。
        
        Args:
            quest_list: [{"title": str, "url": str, "category": str}]
            save_dir: 保存目录
        """
        print(f"\n{'='*60}")
        print(f"  📖 批量爬取任务剧情：共 {len(quest_list)} 个")
        print(f"{'='*60}")
        
        success_count = 0
        failed_list = []
        
        for i, quest in enumerate(quest_list):
            print(f"\n[{i+1}/{len(quest_list)}] {quest['title']}")
            
            try:
                success = self.crawl_quest(
                    title=quest["title"],
                    url_path=quest["url"],
                    category=quest.get("category", "开拓任务")
                )
                
                if success:
                    self.save_quest(save_dir)
                    success_count += 1
                else:
                    failed_list.append(quest["title"])
                
                # 请求间隔
                if i < len(quest_list) - 1:
                    wait = 3 + random.uniform(1, 3)
                    print(f"  ⏳ 等待 {wait:.1f}s...")
                    time.sleep(wait)
            
            except Exception as e:
                print(f"  ❌ 异常：{e}")
                failed_list.append(quest["title"])
        
        print(f"\n{'='*60}")
        print(f"  📊 爬取完成：成功 {success_count}/{len(quest_list)}")
        if failed_list:
            print(f"  ❌ 失败：{', '.join(failed_list[:5])}{'...' if len(failed_list) > 5 else ''}")
        print(f"{'='*60}")
        
        return success_count


# ==========================
# 合并缓存 & 数据源统一调度（P2）
# ==========================
def normalize_data_source(source: str) -> str:
    """规范化数据源参数（支持 miyoushe/mihoyo/miyouho 别名）"""
    source = (source or "both").strip().lower()
    if source in ("mihoyo", "miyoushe", "miyouho", "mys"):
        return "mihoyo"
    if source == "bwiki":
        return "bwiki"
    if source == "both":
        return "both"
    raise ValueError(f"未知数据源：{source}，可选 miyoushe/mihoyo/bwiki/both")


def save_quest_merge_snapshot(title: str, source_key: str, payload: dict):
    """保存任务剧情合并快照（按数据源分文件，供 DataSourceMerger 使用）"""
    safe_title = re.sub(r'[\\/:*?"<>|]', '_', title)
    os.makedirs(MERGE_QUEST_DIR, exist_ok=True)
    filepath = os.path.join(MERGE_QUEST_DIR, f"{safe_title}_{source_key}.json")
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


class DataSourceMerger:
    """合并米游社 + BWiki 数据，去重后输出统一 txt/json"""

    @staticmethod
    def _content_similar(a: str, b: str, prefix_len: int = 50) -> bool:
        if not a or not b:
            return False
        a, b = a.strip(), b.strip()
        if a == b:
            return True
        if len(a) >= prefix_len and len(b) >= prefix_len and a[:prefix_len] == b[:prefix_len]:
            return True
        return a in b or b in a

    @classmethod
    def _dedupe_stories(cls, stories: List[dict]) -> List[dict]:
        unique = []
        for story in stories:
            content = story.get("content", "")
            if not content:
                continue
            if any(cls._content_similar(content, u.get("content", "")) for u in unique):
                continue
            unique.append(story)
        return unique

    @classmethod
    def _dedupe_dialogues(cls, dialogues: List[dict]) -> List[dict]:
        seen = set()
        unique = []
        for d in dialogues:
            key = (d.get("speaker", ""), d.get("text", "")[:80])
            if key in seen:
                continue
            seen.add(key)
            unique.append(d)
        return unique

    def _load_latest_mihoyo_json(self, name: str) -> Optional[dict]:
        raw_dir = os.path.join(RAW_DATA_DIR, name)
        if not os.path.isdir(raw_dir):
            return None
        files = sorted(
            [f for f in os.listdir(raw_dir) if f.startswith(f"{name}_完整数据") and f.endswith(".json")],
            reverse=True,
        )
        if not files:
            return None
        with open(os.path.join(raw_dir, files[0]), "r", encoding="utf-8") as f:
            return json.load(f)

    def _load_bwiki_json(self, name: str) -> Optional[dict]:
        path = os.path.join(RAW_DATA_DIR, name, f"{name}_bwiki.json")
        if not os.path.exists(path):
            return None
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    def load_mihoyo_character(self, name: str) -> dict:
        data = self._load_latest_mihoyo_json(name)
        if data:
            return data
        return {"character": name, "basic_info": {}, "stories": [], "voice_lines": []}

    def load_bwiki_character(self, name: str) -> dict:
        data = self._load_bwiki_json(name)
        if data:
            return data
        return {"character": name, "basic_info": {}, "stories": []}

    def merge_character_persona(self, name: str) -> dict:
        """合并角色人设，写入 PERSONA_DIR/{name}_人设.txt"""
        m_data = self.load_mihoyo_character(name)
        b_data = self.load_bwiki_character(name)

        m_info = m_data.get("basic_info") or {}
        b_info = b_data.get("basic_info") or {}
        m_stories = m_data.get("stories") or []
        b_stories = b_data.get("stories") or []

        sources = []
        if m_info or m_stories:
            sources.append("mihoyo")
        if b_info or b_stories:
            sources.append("bwiki")
        if not sources:
            print(f"  ⚠️ 角色「{name}」无米游社/BWiki JSON 可合并，请先爬取")
            return {}

        basic_info = dict(b_info)
        basic_info.update(m_info)  # 米游社字段优先
        stories = self._dedupe_stories(m_stories + b_stories)
        voice_lines = m_data.get("voice_lines") or []

        merged = {
            "character": name,
            "sources": sources,
            "basic_info": basic_info,
            "stories": stories,
            "voice_lines": voice_lines,
            "merge_time": datetime.now().isoformat(),
            "stats": {
                "mihoyo_stories": len(m_stories),
                "bwiki_stories": len(b_stories),
                "merged_stories": len(stories),
                "mihoyo_fields": len(m_info),
                "bwiki_fields": len(b_info),
                "merged_fields": len(basic_info),
            },
        }

        self._save_merged_persona(merged)
        self._print_character_merge_stats(merged)
        return merged

    def _save_merged_persona(self, merged: dict):
        name = merged["character"]
        sources_label = "+".join(merged["sources"])
        filepath = os.path.join(PERSONA_DIR, f"{name}_人设.txt")
        os.makedirs(PERSONA_DIR, exist_ok=True)

        with open(filepath, "w", encoding="utf-8") as f:
            f.write(f"# {name} - 角色人设（合并）\n")
            f.write(f"# 来源：{sources_label}\n")
            f.write(f"# 合并时间：{datetime.now().strftime('%Y-%m-%d %H:%M')}\n")
            f.write(f"{'='*50}\n\n")
            if merged["basic_info"]:
                f.write("【基本信息】\n")
                for key, val in merged["basic_info"].items():
                    if val and key != "name":
                        f.write(f"  {key}：{val}\n")
                f.write("\n")
            if merged["stories"]:
                f.write("【角色故事】\n")
                for story in merged["stories"]:
                    f.write(f"\n  ◆ {story.get('title', '故事')}\n")
                    f.write(f"  {story.get('content', '')}\n")
                f.write("\n")

        json_path = os.path.join(RAW_DATA_DIR, name, f"{name}_merged.json")
        os.makedirs(os.path.dirname(json_path), exist_ok=True)
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(merged, f, ensure_ascii=False, indent=2)
        print(f"  ✅ 合并人设 → {filepath}")
        print(f"  ✅ 合并JSON → {json_path}")

    def _print_character_merge_stats(self, merged: dict):
        st = merged["stats"]
        raw_stories = st["mihoyo_stories"] + st["bwiki_stories"]
        removed = raw_stories - st["merged_stories"]
        rate = (removed / raw_stories * 100) if raw_stories else 0
        print(f"\n  📊 合并统计：")
        print(f"     基本信息：米游社 {st['mihoyo_fields']} + BWiki {st['bwiki_fields']} → {st['merged_fields']} 项")
        print(f"     角色故事：{st['mihoyo_stories']} + {st['bwiki_stories']} → {st['merged_stories']} 条"
              f"（去重 {removed} 条，重复率 {rate:.1f}%）")

    def _load_quest_snapshot(self, title: str, source_key: str) -> Optional[dict]:
        safe_title = re.sub(r'[\\/:*?"<>|]', '_', title)
        path = os.path.join(MERGE_QUEST_DIR, f"{safe_title}_{source_key}.json")
        if not os.path.exists(path):
            return None
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    def merge_quest_story(self, title: str) -> bool:
        """合并任务剧情快照，写入剧情文案目录"""
        m_data = self._load_quest_snapshot(title, "mihoyo")
        b_data = self._load_quest_snapshot(title, "bwiki")
        if not m_data and not b_data:
            print(f"  ⚠️ 任务「{title}」无合并快照，请先分别以两源爬取")
            return False

        sources = []
        if m_data:
            sources.append("mihoyo")
        if b_data:
            sources.append("bwiki")

        dialogues = []
        narration = []
        body_parts = []

        if m_data and m_data.get("content"):
            body_parts.append(f"【米游社原文】\n{m_data['content']}")
        if b_data:
            dialogues = self._dedupe_dialogues(b_data.get("dialogues") or [])
            narration = b_data.get("narration") or []
            if b_data.get("raw_content"):
                body_parts.append(f"【BWiki原文】\n{b_data['raw_content']}")

        save_dir = _classify_quest_title(title)
        os.makedirs(save_dir, exist_ok=True)
        safe_title = re.sub(r'[\\/:*?"<>|]', '_', title)
        filepath = os.path.join(save_dir, f"{safe_title}.txt")

        with open(filepath, "w", encoding="utf-8") as f:
            f.write(f"# {title} - 剧情文案（合并）\n")
            f.write(f"# 来源：{'+'.join(sources)}\n")
            f.write(f"# 合并时间：{datetime.now().strftime('%Y-%m-%d %H:%M')}\n")
            f.write(f"{'='*50}\n\n")
            if dialogues:
                f.write("【对话】（BWiki 结构化）\n\n")
                current_speaker = ""
                for d in dialogues:
                    if d["speaker"] != current_speaker:
                        current_speaker = d["speaker"]
                        f.write(f"\n--- {current_speaker} ---\n")
                    f.write(f"{d['text']}\n")
                f.write("\n")
            if narration:
                f.write("【旁白】\n\n")
                for n in narration:
                    f.write(f"{n}\n\n")
            if body_parts:
                f.write("【数据源原文】\n\n")
                f.write("\n\n".join(body_parts))

        m_len = len(m_data.get("content", "")) if m_data else 0
        b_len = len(b_data.get("raw_content", "")) if b_data else 0
        print(f"  ✅ 合并剧情 → {filepath}")
        print(f"     来源：{'+'.join(sources)} | 米游社 {m_len} 字 | BWiki {b_len} 字 | 对话 {len(dialogues)} 条")
        return True


def crawl_character_unified(character_name: str, source: str = "both", post_id: str = None):
    """按数据源爬取角色并可选合并"""
    source = normalize_data_source(source)
    print(f"\n{'='*60}")
    print(f"  🎭 角色爬取：{character_name} | 数据源={source}")
    print(f"{'='*60}")

    if source in ("mihoyo", "both"):
        crawler = CharacterCrawler(character_name, post_id=post_id)
        crawler.crawl_all()
        crawler.save_all()
        crawler.wiki.close()

    if source in ("bwiki", "both"):
        bc = BWikiCharacterCrawler(character_name)
        if bc.crawl_all():
            bc.save_all()
        bc.close()

    if source == "both":
        DataSourceMerger().merge_character_persona(character_name)


def crawl_quest_unified(
    quest_title: str,
    source: str = "both",
    url_path: str = None,
    post_id: str = None,
):
    """按数据源爬取任务剧情并可选合并"""
    source = normalize_data_source(source)
    print(f"\n{'='*60}")
    print(f"  📖 任务爬取：{quest_title} | 数据源={source}")
    print(f"{'='*60}")

    def _save_mihoyo_quest(content: str, pid: str):
        target_dir = _classify_quest_title(quest_title)
        os.makedirs(target_dir, exist_ok=True)
        safe_title = re.sub(r'[\\/:*?"<>|]', '_', quest_title)
        filepath = os.path.join(target_dir, f"{safe_title}.txt")
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(f"# {quest_title}\n")
            f.write(f"# 来源：{MIHOYO_SRC_LABEL} (post_id={pid})\n")
            f.write(f"# 爬取时间：{datetime.now().strftime('%Y-%m-%d %H:%M')}\n")
            f.write(f"{'='*50}\n\n")
            f.write(content)
        save_quest_merge_snapshot(quest_title, "mihoyo", {
            "title": quest_title,
            "source": MIHOYO_SRC_LABEL,
            "post_id": pid,
            "content": content,
            "crawl_time": datetime.now().isoformat(),
        })
        print(f"  ✅ 米游社剧情 → {filepath}")

    if source in ("mihoyo", "both"):
        qc = QuestCrawler()
        if post_id:
            content = qc.crawl_quest_detail(post_id, quest_title)
            if content and len(content) > 100:
                _save_mihoyo_quest(content, post_id)
        else:
            results = qc.wiki.try_search_posts(quest_title, page_size=5)
            if results:
                best = results[0]
                content = qc.crawl_quest_detail(best["post_id"], quest_title)
                if content and len(content) > 100:
                    _save_mihoyo_quest(content, best["post_id"])
            else:
                print(f"  ⚠️ 米游社未搜索到「{quest_title}」（可能需要 Cookie）")
        qc.wiki.close()

    if source in ("bwiki", "both"):
        path = url_path or f"/{quest_title}"
        bqc = BWikiQuestCrawler()
        if bqc.crawl_quest(quest_title, path):
            # both 模式仅写合并快照，最终由 merge 输出；单 bwiki 模式写 txt
            if source == "bwiki":
                bqc.save_quest()
            else:
                save_quest_merge_snapshot(quest_title, "bwiki", {
                    "title": quest_title,
                    "source": BWKI_SRC_LABEL,
                    "url": f"{BWKI_BASE_URL}{path.lstrip('/')}",
                    "category": bqc.quest_category,
                    "dialogues": bqc.dialogues,
                    "narration": bqc.narration,
                    "raw_content": bqc.raw_content,
                    "crawl_time": datetime.now().isoformat(),
                })
                print(f"  ✅ BWiki 快照已缓存（{len(bqc.dialogues)} 条对话）")
        bqc.close()

    if source == "both":
        DataSourceMerger().merge_quest_story(quest_title)
    elif source == "mihoyo":
        pass  # 已在 _save_mihoyo_quest 写入


def build_arg_parser():
    parser = argparse.ArgumentParser(
        description="崩铁AI Wiki 爬虫（米游社 + BWiki）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例：
  python crawler.py --source both --mode character --name 流萤
  python crawler.py -s bwiki -m quest -q 混乱行至深处
  python crawler.py -s both -m merge-character -n 流萤
  python crawler.py                    # 无参数进入交互菜单
        """,
    )
    parser.add_argument(
        "--source", "-s",
        choices=["miyoushe", "mihoyo", "miyouho", "bwiki", "both"],
        default=None,
        help="数据源：miyoushe/mihoyo/bwiki/both（默认 both）",
    )
    parser.add_argument(
        "--mode", "-m",
        choices=["character", "quest", "discover-quests", "merge-character", "merge-quest", "menu"],
        default=None,
        help="运行模式",
    )
    parser.add_argument("--name", "-n", help="角色名")
    parser.add_argument("--quest", "-q", help="任务名")
    parser.add_argument("--quest-url", help="BWiki 任务路径，如 /混乱行至深处")
    parser.add_argument("--post-id", help="米游社 Wiki post_id")
    parser.add_argument("--batch", type=int, default=None, help="discover-quests 时限制输出预览数")
    parser.add_argument(
        "--chunk-after",
        action="store_true",
        help="爬取完成后自动切片入库（调用 pipeline.py）",
    )
    parser.add_argument(
        "--force-chunk",
        action="store_true",
        help="与 --chunk-after 联用：强制全量重切片",
    )
    return parser


def parse_cli_args():
    return build_arg_parser().parse_args()


def _maybe_run_chunk_after(args, *, character=None, quest=None):
    """爬取成功后触发增量切片入库"""
    if not getattr(args, "chunk_after", False):
        return
    try:
        from pipeline import run_chunk_ingest
        from bt_log import setup_logging
        setup_logging()
        do_chars = bool(character)
        do_stories = bool(quest)
        if not do_chars and not do_stories:
            do_chars = do_stories = True
        force = getattr(args, "force_chunk", False)
        print("\n  ⏳ 爬取完成，开始自动切片入库...")
        r = run_chunk_ingest(characters=do_chars, stories=do_stories, force=force)
        print(f"  ✅ 切片入库：角色 {r['characters']} + 剧情 {r['stories']} = {r['total']} 条")
    except Exception as e:
        print(f"  ⚠️ 自动切片入库失败: {e}")
        print("     可手动运行: python pipeline.py --chunk-only")


def run_cli(args):
    """命令行模式入口"""
    global _MIHOYO_COOKIE

    if args.mode == "menu":
        run_interactive_menu()
        return

    source = normalize_data_source(args.source or "both")
    _MIHOYO_COOKIE = load_cookie()

    if args.mode in (None, "character") and args.name:
        crawl_character_unified(args.name, source, post_id=args.post_id)
        _maybe_run_chunk_after(args, character=args.name)
        return

    if args.mode == "quest":
        if not args.quest:
            print("❌ --mode quest 需要 --quest 任务名")
            sys.exit(1)
        crawl_quest_unified(args.quest, source, url_path=args.quest_url, post_id=args.post_id)
        _maybe_run_chunk_after(args, quest=args.quest)
        return

    if args.mode == "discover-quests":
        discovery = BWikiQuestTreeDiscovery()
        quests = discovery.discover_all_roots(max_depth=0)
        discovery.save_quest_index(quests)
        preview = args.batch or 20
        for i, q in enumerate(quests[:preview], 1):
            print(f"  {i:3d}. [{q.get('chapter', '')[:12]}] {q['title']}")
        discovery.close()
        return

    if args.mode == "merge-character":
        if not args.name:
            print("❌ --mode merge-character 需要 --name")
            sys.exit(1)
        DataSourceMerger().merge_character_persona(args.name)
        return

    if args.mode == "merge-quest":
        if not args.quest:
            print("❌ --mode merge-quest 需要 --quest")
            sys.exit(1)
        DataSourceMerger().merge_quest_story(args.quest)
        return

    print("❌ 参数不完整。示例：python crawler.py -s both -m character -n 流萤")
    build_arg_parser().print_help()
    sys.exit(1)


def main():
    args = parse_cli_args()
    if args.mode == "menu":
        run_interactive_menu()
        return
    actionable = args.mode or args.name or args.quest
    if actionable:
        run_cli(args)
    else:
        run_interactive_menu()


# ==========================
# 入口（交互菜单）
# ==========================
def run_interactive_menu():
    global _MIHOYO_COOKIE
    print("\n" + "="*60)
    print("  🕷️ 崩铁AI - 米游社Wiki数据爬虫")
    print("  目标站点：bbs.mihoyo.com/sr/wiki/")
    print("  数据目录：{}".format(BASE_DATA_DIR))
    print("="*60)

    # 启动时加载/设置Cookie
    print(f"\n  🍪 Cookie状态：")
    _MIHOYO_COOKIE = load_cookie()
    if not _MIHOYO_COOKIE:
        print("  ⚠️ 未设置Cookie，搜索/发现功能将不可用")
        print("  💡 菜单选择 8 设置Cookie")

    while True:
        print("\n请选择模式：")
        print("  1. 🧭 Wiki导航浏览（分类→列表→详情/爬取）")
        print("  2. 🎭 爬取单个角色（人设+台词+头像）")
        print("  3. 👥 批量爬取多个角色")
        print("  4. 📖 爬取任务/剧情文案")
        print("  5. 🖼️ 批量下载角色头像（为已有角色补充立绘）")
        print("  6. 🌍 爬取世界观设定（地区/势力/规则/历史）")
        print("  7. 📚 爬取游戏攻略（遗器/光锥/配队/解密/怪物机制）")
        print("  8. 🍪 设置米游社Cookie（搜索功能需要）")
        print("  9. 📄 通过URL/post_id直接获取Wiki帖子")
        print(" 10. 🌐 BWiki爬取单个角色（人设+故事+攻略）")
        print(" 11. 🗂️ BWiki发现任务列表（开拓/同行/冒险）")
        print(" 12. 📖 BWiki爬取任务剧情（单个或批量）")
        print(" 13. 🔀 双源爬取角色（mihoyo+bwiki 自动合并）")
        print("  0. 退出")
        print("  💡 命令行：python crawler.py -s both -m character -n 角色名")
        print()

        mode = input("请输入选项 (0-13)：").strip()

        if mode == "0":
            print("👋 再见！")
            break

        elif mode == "1":
            # Wiki导航浏览（层级式）
            nav = WikiNavigator(cookie=_MIHOYO_COOKIE)
            while True:
                nav_keys = nav.show_nav_tree()
                choice = input("\n  请选择导航分类（序号/回车返回）：").strip()
                if not choice or choice == '0':
                    break
                if choice.isdigit() and 1 <= int(choice) <= len(nav_keys):
                    nav.browse_category(nav_keys[int(choice) - 1])
                else:
                    print("  ❗ 无效选项")
            nav.close()

        elif mode == "2":
            while True:
                name = input("\n请输入要爬取的角色名（如：三月七）：").strip()
                if name:
                    pid_input = input("如已知Wiki帖子post_id请输入（直接回车跳过搜索）：").strip()
                    post_id = pid_input if pid_input else None
                    crawler = CharacterCrawler(name, post_id=post_id)
                    crawler.crawl_all()
                    crawler.save_all()
                    crawler.wiki.close()
                    break
                print("❌ 角色名不能为空，请重新输入")

        elif mode == "3":
            print("\n请输入要爬取的角色名（用逗号分隔，如：三月七,丹恒,银狼）")
            while True:
                names_input = input("角色列表：").strip()
                char_names = [n.strip() for n in names_input.replace("，", ",").split(",") if n.strip()]
                if char_names:
                    crawl_multiple_characters(char_names)
                    break
                print("❌ 未输入有效角色名，请重新输入")

        elif mode == "4":
            print("\n正在搜索任务列表...")
            qc = QuestCrawler()
            quest_list = qc.search_quests("开拓任务")
            if quest_list:
                print(f"\n  找到 {len(quest_list)} 个任务，显示前20个：")
                for i, q in enumerate(quest_list[:20]):
                    print(f"    {i+1}. {q['title']}")
                print()
                while True:
                    count_input = input("要爬取多少个？（直接回车默认10个，输入0爬全部）：").strip()
                    if not count_input:
                        count = 10; break
                    if count_input == "0":
                        count = len(quest_list); break
                    if count_input.isdigit():
                        count = int(count_input); break
                    print("❌ 请输入有效数字，或直接按回车")
                qc.crawl_and_save_quests(quest_list, max_count=count)
            else:
                print("❌ 搜索任务列表失败")
            qc.wiki.close()

        elif mode == "5":
            download_all_avatars()

        elif mode == "6":
            print("\n  🌍 世界观设定爬取")
            categories = {}
            for nm, info in WORLDVIEW_PRESETS.items():
                cat = info["world_type"]
                categories.setdefault(cat, []).append(nm)
            for cat, names in categories.items():
                print(f"  [{cat}] {', '.join(names)}")
            print("\n  直接回车：爬取全部 | 输入主题名（逗号分隔）：只爬指定主题")
            user_input = input("  请输入：").strip()
            wc = WorldviewCrawler()
            if not user_input:
                wc.crawl_batch()
            else:
                names = [n.strip() for n in user_input.replace("，", ",").split(",") if n.strip()]
                if names:
                    wc.crawl_batch(topics=names)
                else:
                    print("  ❌ 未输入有效主题")
            wc.wiki.close()

        elif mode == "7":
            print("\n  📚 游戏攻略爬取")
            print("    1. 爬取单个角色攻略    2. 批量爬取角色攻略")
            print("    3. 爬取系统攻略        4. 爬取副本配队攻略")
            print("    5. 爬取地图解密攻略    6. 爬取怪物机制")
            print("    7. 爬取全部预定义攻略  8. 自定义搜索关键词")
            sub = input("\n  请输入子选项 (1-8)：").strip()
            gc = GuideCrawler()
            if sub == "1":
                while True:
                    name = input("\n  请输入角色名：").strip()
                    if name:
                        cgc = CharacterGuideCrawler(name)
                        cgc.crawl_all()
                        cgc.save()
                        cgc.wiki.close()
                        break
                    print("  ❌ 角色名不能为空")
            elif sub == "2":
                names_input = input("\n  角色列表（逗号分隔，回车=人设目录全部）：").strip()
                if names_input:
                    char_names = [n.strip() for n in names_input.replace("，", ",").split(",") if n.strip()]
                else:
                    char_names = []
                    if os.path.exists(PERSONA_DIR):
                        char_names = [f.replace("_人设.txt", "") for f in os.listdir(PERSONA_DIR) if f.endswith("_人设.txt")]
                if char_names:
                    crawl_multiple_character_guides(char_names)
                else:
                    print("  ❌ 未找到可爬取的角色")
            elif sub == "3": gc.crawl_batch(category_filter="系统攻略")
            elif sub == "4": gc.crawl_batch(category_filter="副本配队")
            elif sub == "5": gc.crawl_batch(category_filter="地图解密")
            elif sub == "6":
                ci = input(f"  预定义 {len(MONSTER_PRESETS)} 个怪物，回车全部，或输入数量：").strip()
                gc.crawl_monsters(max_count=int(ci) if ci.isdigit() else None)
            elif sub == "7": gc.crawl_batch()
            elif sub == "8":
                ui = input("  请输入搜索关键词（逗号分隔）：").strip()
                for topic in [n.strip() for n in ui.replace("，", ",").split(",") if n.strip()]:
                    gc.crawl_guide_page(topic)
            else:
                print("  ❌ 无效子选项")
            gc.wiki.close()

        elif mode == "8":
            _MIHOYO_COOKIE = setup_cookie()
            if _MIHOYO_COOKIE:
                print("  ✅ Cookie设置成功！搜索功能已启用")
            else:
                print("  ⚠️ Cookie未设置")

        elif mode == "9":
            print("\n  📄 通过URL或post_id直接获取Wiki帖子")
            pid = input("  请输入URL或post_id：").strip()
            if pid:
                wiki = MihoyoWikiCrawler()
                # 支持从URL提取post_id
                extracted = wiki.extract_post_id_from_url(pid)
                actual_pid = extracted if extracted else pid
                post = wiki.get_post_full(actual_pid)
                if post:
                    print(f"\n  标题：{post['subject']}")
                    html = post.get("content", "")
                    text = wiki.parse_html_content(html) if html else wiki.parse_structured_content(post.get("structured_content", ""))
                    print(f"  内容长度：{len(text)} 字符\n--- 预览（前500字）---\n{text[:500]}")
                    save = input("\n是否保存到文件？(y/n)：").strip().lower()
                    if save == "y":
                        safe_title = re.sub(r'[\\/:*?"<>|]', '_', post["subject"])[:50]
                        sp = os.path.join(TEXT_DIR, f"{safe_title}.txt")
                        os.makedirs(TEXT_DIR, exist_ok=True)
                        with open(sp, "w", encoding="utf-8") as f:
                            f.write(f"# {post['subject']}\n# post_id: {actual_pid}\n{'=' * 50}\n\n{text}")
                        print(f"  ✅ 已保存到 {sp}")
                else:
                    print("  ❌ 获取帖子失败")
                wiki.close()
            else:
                print("  ❌ post_id不能为空")

        elif mode == "10":
            while True:
                name = input("\n请输入要爬取的 BWiki 角色名（如：流萤）：").strip()
                if name:
                    bc = BWikiCharacterCrawler(name)
                    if bc.crawl_all():
                        bc.save_all()
                    bc.close()
                    break
                print("❌ 角色名不能为空，请重新输入")

        elif mode == "11":
            print("\n  🗂️ BWiki 任务发现")
            print("    1. 仅开拓任务    2. 全部分类（开拓+续闻+同行+冒险）")
            sub = input("  请选择 (1/2，回车=1)：").strip() or "1"
            discovery = BWikiQuestTreeDiscovery()
            if sub == "2":
                quests = discovery.discover_all_roots(max_depth=0)
            else:
                quests = discovery.discover_quests("/开拓任务", category_name="开拓任务", max_depth=0)
            if quests:
                discovery.save_quest_index(quests)
                print(f"\n  前20个任务预览：")
                for i, q in enumerate(quests[:20], 1):
                    print(f"    {i:2d}. [{q.get('chapter', '')[:12]}] {q['title']}")
            discovery.close()

        elif mode == "12":
            print("\n  📖 BWiki 任务剧情爬取")
            print("    1. 输入任务名/URL爬取单个")
            print("    2. 从索引批量爬取（需先执行 11 生成索引）")
            sub = input("  请选择 (1/2)：").strip()
            if sub == "2":
                index_path = os.path.join(RAW_DATA_DIR, "bwiki_quest_index.json")
                if not os.path.exists(index_path):
                    print(f"  ❌ 未找到索引文件：{index_path}")
                    print("  💡 请先运行选项 11 发现任务")
                else:
                    with open(index_path, "r", encoding="utf-8") as f:
                        data = json.load(f)
                    quest_list = data.get("quests", [])
                    count_input = input(f"  索引共 {len(quest_list)} 个，爬取多少个？(回车=5)：").strip()
                    count = int(count_input) if count_input.isdigit() else 5
                    qc = BWikiQuestCrawler()
                    qc.crawl_and_save_batch(quest_list[:count])
                    qc.close()
            else:
                user_input = input("  任务名或 BWiki URL（如：混乱行至深处）：").strip()
                if user_input:
                    if user_input.startswith("http") or user_input.startswith("/"):
                        url_path = BWikiBaseCrawler.normalize_bwiki_path(user_input)
                        title = url_path.strip("/").split("/")[-1]
                    else:
                        title = user_input
                        url_path = f"/{user_input}"
                    qc = BWikiQuestCrawler()
                    if qc.crawl_quest(title, url_path):
                        qc.save_quest()
                    qc.close()
                else:
                    print("  ❌ 输入不能为空")

        elif mode == "13":
            while True:
                name = input("\n请输入角色名（双源爬取+合并，如：流萤）：").strip()
                if name:
                    pid_input = input("米游社 post_id（回车跳过搜索）：").strip()
                    crawl_character_unified(name, "both", post_id=pid_input or None)
                    break
                print("❌ 角色名不能为空")

        else:
            print("❌ 无效选项，请输入 0-13 之间的数字")


if __name__ == "__main__":
    main()
