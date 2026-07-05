"""
C 盘清理助手（Windows）
========================
扫描常见临时/缓存目录，展示占用空间，确认后安全清理。

用法:
  python c_drive_cleaner.py              # 交互模式（默认先扫描）
  python c_drive_cleaner.py --scan       # 仅扫描
  python c_drive_cleaner.py --clean      # 扫描后清理（仍逐项确认）
  python c_drive_cleaner.py --clean -y   # 扫描后全部清理（跳过逐项确认）

  python c_drive_cleaner.py --bigfiles              # 大文件扫描（默认 ≥100MB，Top 50）
  python c_drive_cleaner.py --bigfiles --min-mb 500 # 自定义阈值
  python c_drive_cleaner.py --bigfiles --full       # 全盘 C:\\ 扫描（较慢）
  python c_drive_cleaner.py --bigfiles --path D:\\downloads

注意:
  - 不会删除系统关键文件、Program Files、用户文档
  - 部分目录需管理员权限才能完全清理，失败项会跳过并提示
"""
from __future__ import annotations

import argparse
import heapq
import os
import shutil
import stat
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path


def _configure_console() -> None:
    if sys.platform == "win32":
        try:
            sys.stdout.reconfigure(encoding="utf-8")
            sys.stderr.reconfigure(encoding="utf-8")
        except Exception:
            pass


_configure_console()


# ---------------------------------------------------------------------------
# 清理目标定义
# ---------------------------------------------------------------------------

@dataclass
class CleanTarget:
    key: str
    label: str
    paths: list[Path]
    note: str = ""
    recursive: bool = True          # True=删目录内内容保留目录；False=删整个目录内容到文件级
    skip_missing: bool = True


def _env_paths(*names: str) -> list[Path]:
    out: list[Path] = []
    for name in names:
        val = os.environ.get(name, "").strip()
        if val:
            out.append(Path(val))
    return out


def _user_local() -> Path:
    return Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))


def _user_roaming() -> Path:
    return Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming"))


def build_targets() -> list[CleanTarget]:
    local = _user_local()
    roaming = _user_roaming()
    user_profile = Path(os.environ.get("USERPROFILE", Path.home()))

    return [
        CleanTarget(
            key="user_temp",
            label="用户临时文件夹 (%TEMP%)",
            paths=_env_paths("TEMP", "TMP") or [local / "Temp"],
            note="应用程序临时文件，可安全清理",
        ),
        CleanTarget(
            key="windows_temp",
            label="Windows 临时目录 (C:\\Windows\\Temp)",
            paths=[Path(r"C:\Windows\Temp")],
            note="系统临时文件，部分文件可能占用中",
        ),
        CleanTarget(
            key="inet_cache",
            label="IE/Edge 旧版缓存 (INetCache)",
            paths=[local / "Microsoft" / "Windows" / "INetCache"],
            note="浏览器缓存",
        ),
        CleanTarget(
            key="edge_cache",
            label="Microsoft Edge 缓存",
            paths=[
                local / "Microsoft" / "Edge" / "User Data" / "Default" / "Cache",
                local / "Microsoft" / "Edge" / "User Data" / "Default" / "Code Cache",
                local / "Microsoft" / "Edge" / "User Data" / "Default" / "GPUCache",
            ],
            note="关闭 Edge 后清理更彻底",
        ),
        CleanTarget(
            key="chrome_cache",
            label="Google Chrome 缓存",
            paths=[
                local / "Google" / "Chrome" / "User Data" / "Default" / "Cache",
                local / "Google" / "Chrome" / "User Data" / "Default" / "Code Cache",
                local / "Google" / "Chrome" / "User Data" / "Default" / "GPUCache",
            ],
            note="关闭 Chrome 后清理更彻底",
        ),
        CleanTarget(
            key="thumbcache",
            label="缩略图缓存 (ThumbCache)",
            paths=[local / "Microsoft" / "Windows" / "Explorer"],
            note="仅清理 thumbcache_*.db 文件",
            recursive=False,
        ),
        CleanTarget(
            key="recent",
            label="最近使用记录 (Recent)",
            paths=[roaming / "Microsoft" / "Windows" / "Recent"],
            note="快捷方式记录，不影响实际文件",
        ),
        CleanTarget(
            key="pip_cache",
            label="pip 下载缓存",
            paths=[local / "pip" / "cache"],
            note="Python pip 包缓存，删除后下次安装会重新下载",
        ),
        CleanTarget(
            key="npm_cache",
            label="npm 缓存",
            paths=[local / "npm-cache"],
            note="Node.js npm 缓存",
        ),
        CleanTarget(
            key="delivery_opt",
            label="传递优化缓存 (Delivery Optimization)",
            paths=[local / "Microsoft" / "Windows" / "DeliveryOptimization" / "Cache"],
            note="Windows 更新 P2P 缓存",
        ),
        CleanTarget(
            key="recycle",
            label="回收站",
            paths=[],  # 特殊处理
            note="清空当前用户回收站",
        ),
        CleanTarget(
            key="prefetch",
            label="预读取 (Prefetch)",
            paths=[Path(r"C:\Windows\Prefetch")],
            note="可加速启动的缓存，删除后会自动重建",
        ),
        CleanTarget(
            key="logs",
            label="用户与临时日志",
            paths=[
                local / "CrashDumps",
                user_profile / "AppData" / "LocalLow",
            ],
            note="崩溃转储等，LocalLow 仅清理 *.log / *.tmp",
            recursive=True,
        ),
    ]


# ---------------------------------------------------------------------------
# 扫描 / 删除
# ---------------------------------------------------------------------------

@dataclass
class ScanResult:
    target: CleanTarget
    exists: bool = False
    file_count: int = 0
    dir_count: int = 0
    size_bytes: int = 0
    errors: list[str] = field(default_factory=list)


def _on_rm_error(func, path, _exc_info):
    """删除只读文件时尝试改权限后重试。"""
    try:
        os.chmod(path, stat.S_IWRITE)
        func(path)
    except OSError:
        pass


def _dir_size(path: Path, thumbcache_only: bool = False) -> tuple[int, int, int, list[str]]:
    """返回 (size_bytes, file_count, dir_count, errors)。"""
    if not path.exists():
        return 0, 0, 0, []

    total = files = dirs = 0
    errors: list[str] = []

    if path.is_file():
        try:
            return path.stat().st_size, 1, 0, []
        except OSError as e:
            return 0, 0, 0, [str(e)]

    try:
        for root, dirnames, filenames in os.walk(path, topdown=True, onerror=lambda e: errors.append(str(e))):
            dirs += len(dirnames)
            for name in filenames:
                if thumbcache_only and not name.lower().startswith("thumbcache"):
                    continue
                fp = Path(root) / name
                try:
                    total += fp.stat().st_size
                    files += 1
                except OSError as e:
                    errors.append(f"{fp}: {e}")
    except OSError as e:
        errors.append(str(e))

    return total, files, dirs, errors


def scan_target(target: CleanTarget) -> ScanResult:
    res = ScanResult(target=target)

    if target.key == "recycle":
        try:
            import ctypes
            from ctypes import wintypes

            class SHQUERYRBINFO(ctypes.Structure):
                _fields_ = [
                    ("cbSize", wintypes.DWORD),
                    ("i64Size", ctypes.c_longlong),
                    ("i64NumItems", ctypes.c_longlong),
                ]

            rb = SHQUERYRBINFO()
            rb.cbSize = ctypes.sizeof(SHQUERYRBINFO)
            # 0 = 无根目录，查全局回收站信息
            if ctypes.windll.shell32.SHQueryRecycleBinW(None, ctypes.byref(rb)) == 0:
                res.exists = rb.i64NumItems > 0
                res.size_bytes = rb.i64Size
                res.file_count = int(rb.i64NumItems)
            else:
                res.exists = False
        except Exception as e:
            res.errors.append(str(e))
        return res

    thumbcache_only = target.key == "thumbcache"
    seen: set[Path] = set()

    for p in target.paths:
        rp = p.resolve() if p.exists() else p
        if rp in seen:
            continue
        seen.add(rp)
        if not p.exists():
            continue
        res.exists = True
        sz, fc, dc, errs = _dir_size(p, thumbcache_only=thumbcache_only)
        res.size_bytes += sz
        res.file_count += fc
        res.dir_count += dc
        res.errors.extend(errs[:3])

    return res


def _clear_recycle_bin() -> tuple[int, list[str]]:
    errors: list[str] = []
    try:
        import ctypes
        # SHERB_NOCONFIRMATION | SHERB_NOPROGRESSUI | SHERB_NOSOUND
        flags = 0x00000001 | 0x00000002 | 0x00000004
        hr = ctypes.windll.shell32.SHEmptyRecycleBinW(None, None, flags)
        if hr != 0:
            errors.append(f"SHEmptyRecycleBin 返回码: {hr}")
        return 0, errors
    except Exception as e:
        return 0, [str(e)]


def _delete_path_contents(path: Path, thumbcache_only: bool = False) -> tuple[int, int, list[str]]:
    """删除目录内容或匹配文件，返回 (freed_bytes, deleted_count, errors)。"""
    freed = deleted = 0
    errors: list[str] = []

    if not path.exists():
        return 0, 0, []

    if path.is_file():
        try:
            sz = path.stat().st_size
            path.unlink()
            return sz, 1, []
        except OSError as e:
            return 0, 0, [f"{path}: {e}"]

    if thumbcache_only:
        for fp in path.glob("thumbcache_*.db"):
            try:
                sz = fp.stat().st_size
                fp.unlink()
                freed += sz
                deleted += 1
            except OSError as e:
                errors.append(f"{fp}: {e}")
        return freed, deleted, errors

    # logs 特殊：LocalLow 只删 log/tmp
    if path.name == "LocalLow":
        for root, _, files in os.walk(path):
            for name in files:
                if not (name.endswith(".log") or name.endswith(".tmp")):
                    continue
                fp = Path(root) / name
                try:
                    sz = fp.stat().st_size
                    fp.unlink()
                    freed += sz
                    deleted += 1
                except OSError as e:
                    errors.append(f"{fp}: {e}")
        return freed, deleted, errors

    for item in path.iterdir():
        try:
            if item.is_file() or item.is_symlink():
                sz = item.stat().st_size
                item.unlink()
                freed += sz
                deleted += 1
            elif item.is_dir():
                sz, cnt, _, _ = _dir_size(item)
                shutil.rmtree(item, onerror=_on_rm_error)
                freed += sz
                deleted += cnt
        except OSError as e:
            errors.append(f"{item}: {e}")

    return freed, deleted, errors


def clean_target(target: CleanTarget, scan: ScanResult) -> tuple[int, int, list[str]]:
    if not scan.exists or scan.size_bytes == 0 and target.key != "recycle":
        return 0, 0, []

    if target.key == "recycle":
        _, errs = _clear_recycle_bin()
        return scan.size_bytes, scan.file_count, errs

    freed = deleted = 0
    errors: list[str] = []
    thumbcache_only = target.key == "thumbcache"
    seen: set[Path] = set()

    for p in target.paths:
        rp = p.resolve() if p.exists() else p
        if rp in seen:
            continue
        seen.add(rp)
        f, d, errs = _delete_path_contents(p, thumbcache_only=thumbcache_only)
        freed += f
        deleted += d
        errors.extend(errs)

    return freed, deleted, errors


# ---------------------------------------------------------------------------
# 展示 / 交互
# ---------------------------------------------------------------------------

def fmt_size(n: int) -> str:
    if n < 1024:
        return f"{n} B"
    if n < 1024 ** 2:
        return f"{n / 1024:.1f} KB"
    if n < 1024 ** 3:
        return f"{n / 1024 ** 2:.1f} MB"
    return f"{n / 1024 ** 3:.2f} GB"


def print_scan_table(results: list[ScanResult]) -> int:
    total = sum(r.size_bytes for r in results if r.exists)
    print("\n" + "=" * 72)
    print("  C 盘清理助手 — 扫描结果")
    print("=" * 72)
    print(f"  {'编号':<4} {'类别':<28} {'大小':>10}  {'文件数':>8}")
    print("-" * 72)

    idx_map: dict[int, ScanResult] = {}
    n = 0
    for r in results:
        if not r.exists or r.size_bytes == 0:
            continue
        n += 1
        idx_map[n] = r
        fc = str(r.file_count) if r.file_count else "-"
        print(f"  [{n:<2}] {r.target.label:<28} {fmt_size(r.size_bytes):>10}  {fc:>8}")
        if r.target.note:
            print(f"       └ {r.target.note}")
        if r.errors:
            print(f"       ⚠ 部分无法读取: {r.errors[0][:60]}")

    print("-" * 72)
    print(f"  可清理合计: {fmt_size(total)}")
    print("=" * 72)
    return total


def _disk_usage(drive: str = "C:\\") -> tuple[int, int, int]:
    usage = shutil.disk_usage(drive)
    return usage.total, usage.used, usage.free


def print_disk_info(label: str = "") -> None:
    total, used, free = _disk_usage()
    pct = used / total * 100 if total else 0
    prefix = f"{label} " if label else ""
    print(f"\n  💾 {prefix}C: 总 {fmt_size(total)} | 已用 {fmt_size(used)} ({pct:.1f}%) | 可用 {fmt_size(free)}")


def run_scan() -> list[ScanResult]:
    print("🔍 正在扫描 C 盘可清理项，请稍候...")
    targets = build_targets()
    results: list[ScanResult] = []
    for i, t in enumerate(targets, 1):
        print(f"   [{i}/{len(targets)}] {t.label}...", end="\r", flush=True)
        results.append(scan_target(t))
    print(" " * 60)
    return results


def interactive_clean(results: list[ScanResult], auto_yes: bool = False) -> None:
    total = print_scan_table(results)
    if total == 0:
        print("\n✅ 未发现可清理内容。")
        return

    selectable = [r for r in results if r.exists and r.size_bytes > 0]
    if not selectable:
        return

    print("\n清理选项:")
    print("  [a] 全部清理")
    print("  [1-N] 清理指定编号（逗号分隔，如 1,3,5）")
    print("  [q] 取消")

    if auto_yes:
        choice = "a"
        print("\n👉 自动模式: 全部清理")
    else:
        choice = input("\n👉 请选择: ").strip().lower()

    if choice in ("q", "quit", "n", "no", ""):
        print("已取消。")
        return

    if choice == "a":
        picked = selectable
    else:
        idx_map = {i + 1: r for i, r in enumerate(selectable)}
        picked = []
        for part in choice.replace("，", ",").split(","):
            part = part.strip()
            if not part:
                continue
            try:
                idx = int(part)
                if idx in idx_map:
                    picked.append(idx_map[idx])
            except ValueError:
                pass
        if not picked:
            print("❌ 无效选择。")
            return

    print_disk_info("清理前")
    t0 = time.time()
    total_freed = 0
    total_deleted = 0

    print("\n🧹 开始清理...")
    for r in picked:
        print(f"   ▶ {r.target.label}...", end=" ", flush=True)
        freed, deleted, errs = clean_target(r.target, r)
        total_freed += freed
        total_deleted += deleted
        print(f"释放 {fmt_size(freed)}", end="")
        if errs:
            print(f"  ⚠ {len(errs)} 项跳过", end="")
        print()

    elapsed = time.time() - t0
    print_disk_info("清理后")
    print(f"\n🎉 完成！释放约 {fmt_size(total_freed)}，处理 {total_deleted} 个文件，耗时 {elapsed:.1f}s")


# ---------------------------------------------------------------------------
# 大文件扫描
# ---------------------------------------------------------------------------

# 跳过这些目录名（遍历时不进入，加快速度、减少权限错误）
_SKIP_DIR_NAMES = {
    "$recycle.bin",
    "system volume information",
    "winsxs",
    "recovery",
    "config.msi",
    "msocache",
    "windowsapps",
    "application data",
    "cookies",
    "history",
    "temporary internet files",
}

# 大文件扫描默认根目录（快速模式）
def _bigfile_quick_roots() -> list[Path]:
    user = Path(os.environ.get("USERPROFILE", Path.home()))
    roots = [
        user,
        Path(r"C:\Program Files"),
        Path(r"C:\Program Files (x86)"),
        Path(r"C:\ProgramData"),
        Path(r"C:\Windows\Temp"),
        Path(r"C:\Temp"),
    ]
    return [p for p in roots if p.exists()]


@dataclass(order=True)
class BigFileEntry:
    size: int
    path: str = field(compare=False)
    mtime: float = field(compare=False, default=0.0)

    @property
    def mtime_str(self) -> str:
        if not self.mtime:
            return "-"
        return datetime.fromtimestamp(self.mtime).strftime("%Y-%m-%d %H:%M")


def _should_skip_dir(name: str) -> bool:
    return name.lower() in _SKIP_DIR_NAMES or name.startswith("$")


def _walk_large_files(
    root: Path,
    min_bytes: int,
    stats: dict,
) -> None:
    """递归遍历，符合条件的文件 yield 到 stats['files'] 由 heap 维护。"""
    stack = [root]
    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as it:
                for entry in it:
                    try:
                        if entry.is_symlink():
                            continue
                        if entry.is_dir(follow_symlinks=False):
                            if _should_skip_dir(entry.name):
                                stats["skipped_dirs"] += 1
                                continue
                            stack.append(Path(entry.path))
                            stats["scanned_dirs"] += 1
                        elif entry.is_file(follow_symlinks=False):
                            stats["scanned_files"] += 1
                            st = entry.stat(follow_symlinks=False)
                            if st.st_size >= min_bytes:
                                stats["matched"] += 1
                                yield BigFileEntry(st.st_size, entry.path, st.st_mtime)
                    except OSError:
                        stats["errors"] += 1
        except OSError:
            stats["errors"] += 1
            continue

        if stats["scanned_files"] % 5000 == 0 and stats["scanned_files"] > 0:
            print(
                f"   已扫描 {stats['scanned_files']:,} 个文件，"
                f"命中 {stats['matched']:,} 个 ≥{fmt_size(min_bytes)} ...",
                end="\r",
                flush=True,
            )


def scan_large_files(
    roots: list[Path],
    min_bytes: int = 100 * 1024 * 1024,
    top_n: int = 50,
) -> tuple[list[BigFileEntry], dict]:
    """扫描多个根目录，返回按大小降序的 Top N 大文件。"""
    heap: list[BigFileEntry] = []
    stats = {
        "scanned_files": 0,
        "scanned_dirs": 0,
        "skipped_dirs": 0,
        "matched": 0,
        "errors": 0,
    }

    for root in roots:
        print(f"   📂 扫描: {root}")
        for entry in _walk_large_files(root, min_bytes, stats):
            if len(heap) < top_n:
                heapq.heappush(heap, entry)
            elif entry.size > heap[0].size:
                heapq.heapreplace(heap, entry)

    print(" " * 70)
    result = sorted(heap, key=lambda x: x.size, reverse=True)
    stats["total_large_bytes"] = sum(e.size for e in result)
    return result, stats


def print_bigfile_table(entries: list[BigFileEntry], min_bytes: int, stats: dict) -> None:
    print("\n" + "=" * 90)
    print(f"  大文件扫描 — ≥ {fmt_size(min_bytes)}，显示 Top {len(entries)}")
    print("=" * 90)
    print(f"  {'#':<4} {'大小':>10}  {'修改时间':<18}  路径")
    print("-" * 90)

    for i, e in enumerate(entries, 1):
        path = e.path
        if len(path) > 52:
            path = "..." + path[-49:]
        print(f"  {i:<4} {fmt_size(e.size):>10}  {e.mtime_str:<18}  {path}")

    print("-" * 90)
    print(
        f"  扫描文件: {stats['scanned_files']:,} | "
        f"命中: {stats['matched']:,} | "
        f"跳过目录: {stats['skipped_dirs']:,} | "
        f"无法访问: {stats['errors']:,}"
    )
    if entries:
        print(f"  Top {len(entries)} 合计: {fmt_size(stats['total_large_bytes'])}")
    print("=" * 90)


def _save_bigfile_report(entries: list[BigFileEntry], min_bytes: int, stats: dict, out_path: Path) -> None:
    lines = [
        f"大文件扫描报告 — {datetime.now():%Y-%m-%d %H:%M:%S}",
        f"阈值: ≥ {fmt_size(min_bytes)}",
        f"扫描文件: {stats['scanned_files']:,} | 命中: {stats['matched']:,}",
        "",
    ]
    for i, e in enumerate(entries, 1):
        lines.append(f"{i:3}. {fmt_size(e.size):>10}  {e.mtime_str}  {e.path}")
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n📄 报告已保存: {out_path}")


def interactive_bigfiles(entries: list[BigFileEntry]) -> None:
    if not entries:
        print("\n✅ 未发现超过阈值的大文件。")
        return

    print("\n操作:")
    print("  [编号] 在资源管理器中打开文件所在文件夹")
    print("  [d 编号] 删除指定文件（需二次确认）")
    print("  [q] 退出")

    while True:
        cmd = input("\n👉 ").strip()
        if not cmd or cmd.lower() in ("q", "quit", "exit"):
            break

        parts = cmd.replace("，", ",").split()
        action = parts[0].lower()
        idx = None

        if action == "d" and len(parts) >= 2:
            try:
                idx = int(parts[1])
            except ValueError:
                print("❌ 无效编号")
                continue
            if not (1 <= idx <= len(entries)):
                print("❌ 编号超出范围")
                continue
            target = Path(entries[idx - 1].path)
            print(f"   将删除: {target}")
            print(f"   大小: {fmt_size(entries[idx - 1].size)}")
            confirm = input("   确认删除? 输入 DELETE 继续: ").strip()
            if confirm != "DELETE":
                print("   已取消")
                continue
            try:
                target.unlink()
                print(f"   ✅ 已删除")
                entries.pop(idx - 1)
                if not entries:
                    print("   列表已空")
                    break
            except OSError as e:
                print(f"   ❌ 删除失败: {e}")
            continue

        try:
            idx = int(parts[0])
        except ValueError:
            print("❌ 无效命令")
            continue

        if not (1 <= idx <= len(entries)):
            print("❌ 编号超出范围")
            continue

        folder = str(Path(entries[idx - 1].path).parent)
        try:
            os.startfile(folder)  # type: ignore[attr-defined]
            print(f"   📂 已打开: {folder}")
        except OSError as e:
            print(f"   ❌ 打开失败: {e}")


def run_bigfile_scan(
    paths: list[str] | None,
    min_mb: float,
    top_n: int,
    full: bool,
    save_report: str | None,
    interactive: bool,
) -> None:
    min_bytes = int(min_mb * 1024 * 1024)

    if paths:
        roots = [Path(p) for p in paths]
    elif full:
        roots = [Path("C:/")]
    else:
        roots = _bigfile_quick_roots()

    print("=" * 72)
    print("  C 盘清理助手 — 大文件扫描")
    print("=" * 72)
    print_disk_info()
    print(f"\n🔍 阈值: ≥ {min_mb:g} MB | Top {top_n} | 模式: {'全盘' if full else '快速'}")
    print(f"   扫描根目录 ({len(roots)} 个):")
    for r in roots:
        print(f"     • {r}")
    print("   （已跳过 WinSxS、System Volume Information 等系统目录）\n")

    t0 = time.time()
    entries, stats = scan_large_files(roots, min_bytes=min_bytes, top_n=top_n)
    elapsed = time.time() - t0

    print_bigfile_table(entries, min_bytes, stats)
    print(f"\n⏱  耗时 {elapsed:.1f}s")

    if save_report:
        _save_bigfile_report(entries, min_bytes, stats, Path(save_report))

    if interactive and entries:
        interactive_bigfiles(entries)


def main() -> None:
    if sys.platform != "win32":
        print("此工具仅支持 Windows。")
        sys.exit(1)

    parser = argparse.ArgumentParser(description="C 盘清理助手")
    parser.add_argument("--scan", action="store_true", help="仅扫描，不清理")
    parser.add_argument("--clean", action="store_true", help="扫描并进入清理流程")
    parser.add_argument("-y", "--yes", action="store_true", help="清理时不再询问，全部执行")

    # 大文件扫描
    parser.add_argument("--bigfiles", action="store_true", help="大文件扫描模式")
    parser.add_argument("--min-mb", type=float, default=100, help="大文件阈值 MB（默认 100）")
    parser.add_argument("--top", type=int, default=50, help="显示 Top N 大文件（默认 50）")
    parser.add_argument("--full", action="store_true", help="全盘 C:\\ 扫描（默认快速模式）")
    parser.add_argument("--path", action="append", dest="paths", help="指定扫描路径，可多次使用")
    parser.add_argument("--save", dest="save_report", help="保存报告到 txt 文件")
    parser.add_argument("--no-interactive", action="store_true", help="大文件扫描后不进入交互")
    args = parser.parse_args()

    if args.bigfiles:
        run_bigfile_scan(
            paths=args.paths,
            min_mb=args.min_mb,
            top_n=args.top,
            full=args.full,
            save_report=args.save_report,
            interactive=not args.no_interactive,
        )
        return

    print("=" * 72)
    print("  C 盘清理助手")
    print("  安全清理临时文件、缓存、回收站等（不触碰系统核心与用户文档）")
    print("=" * 72)

    print_disk_info()

    results = run_scan()

    if args.scan or (not args.clean and not args.yes):
        print_scan_table(results)
        if not args.scan:
            ans = input("\n是否进入清理? (y/n): ").strip().lower()
            if ans in ("y", "yes"):
                interactive_clean(results, auto_yes=False)
    else:
        interactive_clean(results, auto_yes=args.yes)


if __name__ == "__main__":
    main()
