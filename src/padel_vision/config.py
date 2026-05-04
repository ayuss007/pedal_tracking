from dataclasses import dataclass


@dataclass
class PipelineConfig:
    fps: float = 30.0
    synthetic_frames: int = 120
