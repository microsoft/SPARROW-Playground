import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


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
