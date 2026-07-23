"""
把 ComfyUI 生成的图片，复制到虚幻引擎（Unreal）工程里（小白版）
================================================================

你要做的事：
  1. 先在 Epic 启动器里「新建一个虚幻工程」（还没有的话，看下面注释 / 说明书）
  2. 用 ComfyUI 生成图片（目录在 COMFYUI_OUTPUT）
  3. 运行本脚本，第一次粘贴工程里的 Content 文件夹路径
  4. 打开 / 切回虚幻编辑器，内容浏览器里就能看到图

命令行：
  python import_to_unreal.py
  python import_to_unreal.py --latest 5
  python import_to_unreal.py --watch
  python import_to_unreal.py --content "D:\\UnrealProjects\\AIGC_Demo\\Content"
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from datetime import datetime
from pathlib import Path

# ComfyUI 出图目录
COMFYUI_OUTPUT = Path(r"F:\software\ComfyUI-aki\ComfyUI-aki-v3\ComfyUI\output")

# 记住你填过的 Content 路径
CONFIG_FILE = Path(__file__).resolve().parent / ".unreal_import_config.json"

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".tga"}

# 复制到 Content 下的子文件夹（虚幻里会显示为这个文件夹）
UNREAL_SUBFOLDER = "AIGC_Import"


def load_saved_content() -> Path | None:
    if not CONFIG_FILE.is_file():
        return None
    try:
        data = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
        p = Path(data.get("unreal_content", ""))
        if p.is_dir() and p.name.lower() == "content":
            return p
    except (OSError, json.JSONDecodeError, TypeError):
        pass
    return None


def save_content(path: Path) -> None:
    CONFIG_FILE.write_text(
        json.dumps({"unreal_content": str(path)}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\n已记住 Content 路径，下次直接用：\n  {path}")


def ask_content_path() -> Path:
    print("\n========== 第一次需要设置虚幻工程路径 ==========")
    print("你还没有工程的话：先打开 Epic Games 启动器 → 虚幻引擎 → 启动")
    print("→ 新建项目 → 选「游戏」→「空白」→ 创建（记住保存位置）")
    print()
    print("工程建好后，文件夹里会有一个叫 Content 的目录。")
    print("请把 Content 的完整路径粘贴到这里。")
    print("正确示例： D:\\UnrealProjects\\AIGC_Demo\\Content")
    print("错误示例： D:\\UnrealProjects\\AIGC_Demo   （少了 Content）")
    print("也可以粘贴工程根目录或 .uproject 所在目录，脚本会自动找 Content。")
    print("================================================\n")

    while True:
        raw = input("请粘贴路径后回车: ").strip().strip('"').strip("'")
        if not raw:
            print("不能为空，再试一次。")
            continue
        path = Path(raw)

        # 若粘贴的是 .uproject 文件
        if path.is_file() and path.suffix.lower() == ".uproject":
            path = path.parent

        if not path.exists():
            print(f"找不到：{path}")
            continue

        if path.name.lower() != "content":
            candidate = path / "Content"
            if candidate.is_dir():
                print(f"已自动定位到：{candidate}")
                path = candidate
            else:
                print("这里面没有 Content 文件夹。")
                print("请确认：工程已创建成功，并且你粘贴的是工程目录。")
                continue

        save_content(path)
        return path


def resolve_content(cli_path: str | None) -> Path:
    if cli_path:
        path = Path(cli_path.strip().strip('"').strip("'"))
        if path.is_file() and path.suffix.lower() == ".uproject":
            path = path.parent / "Content"
        elif path.name.lower() != "content" and (path / "Content").is_dir():
            path = path / "Content"
        if not path.is_dir():
            raise SystemExit(f"Content 路径无效：{path}")
        save_content(path)
        return path

    saved = load_saved_content()
    if saved is not None:
        print(f"使用已保存的 Content：\n  {saved}")
        return saved
    return ask_content_path()


def list_images(src_dir: Path) -> list[Path]:
    if not src_dir.is_dir():
        raise SystemExit(
            f"找不到 ComfyUI 出图目录：\n  {src_dir}\n"
            "请先确认路径是否正确。"
        )
    files = [
        p for p in src_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    ]
    files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return files


def dest_dir(content: Path) -> Path:
    d = content / UNREAL_SUBFOLDER
    d.mkdir(parents=True, exist_ok=True)
    return d


def copy_one(src: Path, content: Path) -> Path:
    target = dest_dir(content) / src.name
    shutil.copy2(src, target)
    return target


def import_images(
    content: Path,
    *,
    latest: int | None = 5,
    all_files: bool = False,
    name_contains: str | None = None,
) -> list[Path]:
    images = list_images(COMFYUI_OUTPUT)
    if not images:
        print(f"出图目录是空的：\n  {COMFYUI_OUTPUT}")
        print("请先生成至少 1 张图。")
        return []

    if name_contains:
        images = [p for p in images if name_contains.lower() in p.name.lower()]
        if not images:
            print(f"没有文件名包含「{name_contains}」的图片。")
            return []

    chosen = images if all_files else images[:(latest or 5)]

    print(f"\nComfyUI 出图：{COMFYUI_OUTPUT}")
    print(f"虚幻目标：    {dest_dir(content)}")
    print(f"准备复制 {len(chosen)} 张……\n")

    done: list[Path] = []
    for src in chosen:
        dst = copy_one(src, content)
        mtime = datetime.fromtimestamp(src.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
        print(f"  ✓ {src.name}  ({mtime})")
        print(f"    → {dst}")
        done.append(dst)

    print(f"\n完成：已复制 {len(done)} 张。")
    print("接下来请打开虚幻引擎编辑器：")
    print("  1. 切回编辑器窗口")
    print("  2. 若没看到：内容浏览器点右上角「刷新」，或按 Ctrl+Space 再搜 AIGC")
    print(f"  3. 路径：Content / {UNREAL_SUBFOLDER}")
    print("  4. 图片会自动变成 Texture（纹理）；可右键 → 创建材质，再贴到物体上")
    return done


def watch_loop(content: Path, poll_seconds: float = 2.0) -> None:
    print("\n监视模式：ComfyUI 一出新图就自动拷进虚幻。Ctrl+C 停止。\n")
    known = {p.name: p.stat().st_mtime for p in list_images(COMFYUI_OUTPUT)}
    try:
        while True:
            time.sleep(poll_seconds)
            for img in list_images(COMFYUI_OUTPUT):
                mtime = img.stat().st_mtime
                old = known.get(img.name)
                if old is None or mtime > old:
                    known[img.name] = mtime
                    dst = copy_one(img, content)
                    print(f"[{datetime.now().strftime('%H:%M:%S')}] 新图已导入 → {dst}")
    except KeyboardInterrupt:
        print("\n已停止监视。")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="ComfyUI → 虚幻引擎 图片导入（小白版）")
    p.add_argument("--content", default=None, help=r'Content 路径，如 "D:\MyUE\Content"')
    p.add_argument("--latest", type=int, default=5, help="导入最新 N 张（默认 5）")
    p.add_argument("--all", action="store_true", help="导入全部图片")
    p.add_argument("--name", default=None, help="文件名包含关键字才导入")
    p.add_argument("--watch", action="store_true", help="监视自动导入")
    p.add_argument("--reset-path", action="store_true", help="重新填写 Content 路径")
    return p


def main() -> None:
    args = build_parser().parse_args()
    print("=" * 56)
    print("  ComfyUI → 虚幻引擎 图片导入工具（小白版）")
    print("=" * 56)

    if args.reset_path and CONFIG_FILE.exists():
        CONFIG_FILE.unlink()
        print("已清除保存的路径。")

    content = resolve_content(args.content)

    if args.watch:
        watch_loop(content)
        return

    import_images(
        content,
        latest=None if args.all else args.latest,
        all_files=args.all,
        name_contains=args.name,
    )


if __name__ == "__main__":
    main()
