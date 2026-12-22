import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]


def _load_script(name: str):
    path = ROOT / "scripts" / name
    spec = importlib.util.spec_from_file_location(f"_script_{path.stem}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_detect_folder_exports_squirrel_as_animal(tmp_path):
    subprocess.run(
        ["bash", ROOT / "interfaces/cli/get_demo_data.sh"],
        env={**os.environ, "DATA_DIR": str(tmp_path)},
        check=True,
    )
    photo = "alka_squirrels.seqdd0bf15a-2335-4bd0-a534-edadae3ffa99.frame105534.jpg"
    folder = tmp_path / "input"
    folder.mkdir()
    shutil.copyfile(tmp_path / "data/data_example/images/val" / photo, folder / photo)
    output = tmp_path / "detections.json"
    subprocess.run(
        [sys.executable, ROOT / "scripts/detect_folder.py", folder, "--out", output],
        check=True,
    )

    report = json.loads(output.read_text())
    image, = report["images"]
    assert Path(image["file"]).name == photo
    labels = report["detection_categories"]
    assert any(labels[d["category"]] == "animal" for d in image["detections"])


@pytest.mark.parametrize(
    ("fmt", "expected_name"),
    [("megadet", "detections.json"), ("coco", "detections.json"), ("csv", "detections.csv")],
)
def test_detect_folder_default_out_matches_format(tmp_path, monkeypatch, fmt, expected_name):
    mod = _load_script("detect_folder.py")
    img = tmp_path / "sample.jpg"
    img.write_bytes(b"")

    exported = []
    monkeypatch.setattr(mod.spe, "download_model", lambda model: None)
    monkeypatch.setattr(mod.spe, "detect", lambda *a, **kw: [])
    monkeypatch.setattr(
        mod.spe, "export", lambda results, format, out, **kw: exported.append((format, Path(out)))
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["detect_folder.py", str(img), "--format", fmt])

    mod.main()

    assert exported == [(fmt, Path(expected_name))]


@pytest.mark.parametrize(
    ("fmt", "expected_name"),
    [("csv", "pipeline.csv"), ("megadet", "pipeline.json"), ("coco", "pipeline.json")],
)
def test_pipeline_default_out_matches_format(tmp_path, monkeypatch, fmt, expected_name):
    mod = _load_script("pipeline.py")
    img = tmp_path / "sample.jpg"
    img.write_bytes(b"")

    exported = []
    monkeypatch.setattr(mod.spe, "download_models", lambda models: None)
    monkeypatch.setattr(mod.spe, "pipeline", lambda *a, **kw: [])
    monkeypatch.setattr(
        mod.spe, "export", lambda results, format, out, **kw: exported.append((format, Path(out)))
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["pipeline.py", str(img), "--format", fmt])

    mod.main()

    assert exported == [(fmt, Path(expected_name))]


@pytest.mark.parametrize(
    ("script_name", "fmt", "out_rel"),
    [
        ("detect_folder.py", "csv", "nested/dir/custom.out"),
        ("pipeline.py", "megadet", "nested/dir/custom.out"),
    ],
)
def test_explicit_out_preserved_and_parent_created_before_inference(
    tmp_path, monkeypatch, script_name, fmt, out_rel
):
    mod = _load_script(script_name)
    img = tmp_path / "sample.jpg"
    img.write_bytes(b"")
    out_path = tmp_path / out_rel

    parent_existed_before_inference = []
    exported = []

    def fake_infer(*args, **kwargs):
        parent_existed_before_inference.append(out_path.parent.is_dir())
        return []

    if script_name == "detect_folder.py":
        monkeypatch.setattr(mod.spe, "download_model", lambda model: None)
        monkeypatch.setattr(mod.spe, "detect", fake_infer)
    else:
        monkeypatch.setattr(mod.spe, "download_models", lambda models: None)
        monkeypatch.setattr(mod.spe, "pipeline", fake_infer)

    monkeypatch.setattr(
        mod.spe, "export", lambda results, format, out, **kw: exported.append((format, Path(out)))
    )
    monkeypatch.setattr(
        sys, "argv", [script_name, str(img), "--format", fmt, "--out", str(out_path)]
    )

    mod.main()

    assert parent_existed_before_inference == [True]
    assert exported == [(fmt, out_path)]
