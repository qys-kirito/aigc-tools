"""无 GPU / 无 torch 的纯函数测试。"""

from pathlib import Path

from aigc.cli_args import build_arg_parser
from aigc.geometry import box_iou, clamp_box, nms_boxes, round_dim
from aigc.local_runner import apply_cli_overrides
from aigc.prompting import resolve_clip_skip, sanitize_prompt, to_diffusers_clip_skip
from aigc.seeds import build_output_paths, next_batch_seed, next_output_index
from aigc.settings import GenerationConfig


def test_clip_skip_resolution() -> None:
    assert resolve_clip_skip("anything-v5.safetensors") == 2
    assert resolve_clip_skip("sd_xl_base_1.0.safetensors") == 1
    assert resolve_clip_skip("anything-v5.safetensors", override=1) == 1
    assert to_diffusers_clip_skip(1) is None
    assert to_diffusers_clip_skip(2) == 1


def test_sanitize_prompt_replaces_sensitive_words() -> None:
    cleaned, replaced = sanitize_prompt("1girl, breasts, blush, masterpiece")
    assert "chest" in cleaned
    assert "rosy cheeks" in cleaned
    assert "breasts" in replaced
    assert "blush" in replaced


def test_geometry_helpers() -> None:
    assert clamp_box(-10, -10, 40, 40, 100, 100) == (0, 0, 40, 40)
    assert clamp_box(0, 0, 2, 2, 100, 100) == (0, 0, 0, 0)
    assert box_iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert box_iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    kept = nms_boxes(
        [((0, 0, 10, 10), 0.9), ((1, 1, 11, 11), 0.8), ((50, 50, 60, 60), 0.7)],
        iou_thresh=0.5,
        max_keep=2,
    )
    assert kept == [(0, 0, 10, 10), (50, 50, 60, 60)]
    assert round_dim(15) == 8
    assert round_dim(16) == 16


def test_seed_and_output_paths(tmp_path: Path) -> None:
    assert next_batch_seed(100, 3, use_random=False) == 103
    (tmp_path / "img_1.png").write_bytes(b"x")
    (tmp_path / "img_3.png").write_bytes(b"x")
    assert next_output_index(str(tmp_path), "img", ".png") == 4
    paths = build_output_paths(str(tmp_path / "img.png"), 2)
    assert paths == [
        str(tmp_path / "img_4.png"),
        str(tmp_path / "img_5.png"),
    ]


def test_cli_parser_and_overrides() -> None:
    parser = build_arg_parser()
    args = parser.parse_args(
        ["local-generate", "--config", "x.json", "--prompt", "hello", "--seed", "9"]
    )
    cfg = apply_cli_overrides(
        GenerationConfig(prompt="old", seed=-1, model_path="m.safetensors"),
        args,
    )
    assert cfg.prompt == "hello"
    assert cfg.seed == 9
