from pathlib import Path

from padel_vision.pipeline import PadelVisionPipeline


def test_pipeline_writes_output(tmp_path: Path) -> None:
    out = tmp_path / "analysis.json"
    result = PadelVisionPipeline().run("sample.mp4", str(out))

    assert out.exists()
    assert result["summary"]["total_frames"] == 120
    assert result["summary"]["hits"] > 0
    assert result["summary"]["shots"] == result["summary"]["hits"]
