import json
import os
from pathlib import Path

from PIL import Image

from aigc.persistence import (
    append_manifest,
    atomic_save_image,
    atomic_write_json,
    read_manifest,
    successful_batch_keys,
)
from aigc.settings import GenerationConfig, load_local_paths


def test_generation_config_ignores_unknown_fields(tmp_path: Path) -> None:
    path = tmp_path / "preset.json"
    path.write_text(
        json.dumps({"prompt": "test", "seed": 42, "future_option": True}),
        encoding="utf-8",
    )

    config = GenerationConfig.from_json(path)

    assert config.prompt == "test"
    assert config.seed == 42
    assert "future_option" not in config.to_dict()


def test_local_paths_json_and_environment_precedence(
    tmp_path: Path, monkeypatch
) -> None:
    config_path = tmp_path / "aigc.local.json"
    config_path.write_text(
        json.dumps({"paths": {"output_dir": "json-output", "vae_dir": "json-vae"}}),
        encoding="utf-8",
    )
    monkeypatch.setenv("AIGC_OUTPUT_DIR", "env-output")

    paths = load_local_paths(config_path)

    assert paths.output_dir == "env-output"
    assert paths.vae_dir == "json-vae"


def test_atomic_sidecars_and_manifest(tmp_path: Path) -> None:
    image_path = tmp_path / "image.png"
    json_path = tmp_path / "image.json"
    manifest_path = tmp_path / "manifest.jsonl"
    source = tmp_path / "source.png"

    atomic_save_image(Image.new("RGB", (4, 3), "red"), image_path)
    atomic_write_json(json_path, {"seed": 7})
    append_manifest(
        manifest_path,
        {
            "source_path": str(source),
            "batch_index": 2,
            "status": "success",
        },
    )

    assert Image.open(image_path).size == (4, 3)
    assert json.loads(json_path.read_text(encoding="utf-8")) == {"seed": 7}
    records = read_manifest(manifest_path)
    assert successful_batch_keys(records) == {
        (os.path.normcase(os.path.abspath(str(source))), 2)
    }
