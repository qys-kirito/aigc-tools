"""对已有 AI 出图单独跑 ADetailer 手部修复，不重新生成整图。



用法：

    python fix_hands_only.py

    python fix_hands_only.py path/to/image.jpg

"""

from __future__ import annotations



import argparse

import os

import sys



from AIGC_Unified import (

    LORA_LIST,

    SD_MODEL_LIST,

    apply_adetailer,

    apply_vae,

    get_device,

    load_loras,

    load_pipeline,

    resolve_clip_skip,

)

from PIL import Image



_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

_DEFAULT_INPUT = os.path.join(
    _SCRIPT_DIR, "docs", "portfolio", "ayaka", "ayaka_with_lora_web.jpg"
)

_DEFAULT_OUTPUT = os.path.join(
    _SCRIPT_DIR, "docs", "portfolio", "ayaka", "ayaka_with_lora_handfixed.png"
)



SEED = 4165327690

VAE_NAME = "animevae.pt"

ADETAILER_MODE = "hand"





def _resolve_model_path() -> str:

    return next(

        (p for p in SD_MODEL_LIST if "oukaStar" in os.path.basename(p)),

        SD_MODEL_LIST[0],

    )





def _resolve_lora_config() -> list[dict]:

    for path in LORA_LIST:

        if "kamisato ayaka" in os.path.basename(path).lower():

            return [{"path": path, "weight": 0.5}]

    return []





def main(argv: list[str] | None = None) -> None:

    parser = argparse.ArgumentParser(description="ADetailer 手部修复（不重新生成整图）")

    parser.add_argument(

        "image",

        nargs="?",

        default=_DEFAULT_INPUT,

        help="输入图片路径（默认 docs/portfolio/ayaka/ayaka_with_lora_web.jpg）",

    )

    parser.add_argument(

        "-o",

        "--output",

        default=_DEFAULT_OUTPUT,

        help="输出路径（默认 docs/portfolio/ayaka/ayaka_with_lora_handfixed.png）",

    )

    args = parser.parse_args(argv)



    input_image = os.path.abspath(os.path.expanduser(args.image))

    output_image = os.path.abspath(os.path.expanduser(args.output))

    model_path = _resolve_model_path()

    lora_config = _resolve_lora_config()



    print("=" * 60)

    print("  ADetailer 手部修复（不重新生成整图）")

    print("=" * 60)

    print(f"  输入: {input_image}")

    print(f"  底模: {os.path.basename(model_path)}")

    print(f"  LoRA: {[(os.path.basename(l['path']), l['weight']) for l in lora_config]}")

    print(f"  模式: {ADETAILER_MODE}")

    print(f"  输出: {output_image}")

    print("=" * 60)



    if not os.path.isfile(input_image):

        print(f"[ERR] 找不到输入图: {input_image}")

        print("Tip: 传入图片路径，或把对比图放到 docs/portfolio/ayaka/ayaka_with_lora_web.jpg")

        sys.exit(1)



    with Image.open(input_image) as opened:

        image = opened.convert("RGB").copy()

    print(f"[OK] 已加载图片: {image.size[0]}x{image.size[1]}")



    device = get_device()

    print(f"[OK] 设备: {device}")



    pipe = load_pipeline(model_path, device, controlnets=None)

    vae_path = apply_vae(pipe, VAE_NAME, device)

    print(f"[OK] VAE: {vae_path or '默认'}")



    if lora_config:

        load_loras(pipe, lora_config)

        print(f"[OK] LoRA 已加载: {len(lora_config)} 个")



    clip_skip = resolve_clip_skip(model_path)

    if clip_skip > 1:

        print(f"[OK] CLIP Skip = {clip_skip}")



    print("\n... 开始 ADetailer 手部修复 ...")

    fixed = apply_adetailer(

        pipe,

        image,

        device=device,

        seed=SEED,

        adetailer_mode=ADETAILER_MODE,

        base_prompt=(

            "kamisato ayaka, 1girl, solo, long hair, looking at viewer, "

            "blue eyes, blue hair, ponytail, masterpiece, best quality"

        ),

        clip_skip=clip_skip,

    )



    os.makedirs(os.path.dirname(output_image) or ".", exist_ok=True)

    fixed.save(output_image)

    print(f"\n[OK] 已保存修复图: {output_image}")

    print(f"    尺寸: {fixed.size[0]}x{fixed.size[1]}")

    print("    下一步：用 PS 打开此图 + 原图，做 before/after 对比与精修")





if __name__ == "__main__":

    main()

