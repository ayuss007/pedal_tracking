import json
import subprocess
import sys
from pathlib import Path


def test_cli_run(tmp_path: Path) -> None:
    output = tmp_path / "cli_output.json"
    cmd = [
        sys.executable,
        "-m",
        "padel_vision.cli",
        "run",
        "--video",
        "sample.mp4",
        "--output",
        str(output),
    ]
    completed = subprocess.run(cmd, check=True, capture_output=True, text=True)

    assert "Analysis complete." in completed.stdout
    assert "yolo_loaded=" in completed.stdout
    payload = json.loads(output.read_text())
    assert payload["video_path"] == "sample.mp4"
