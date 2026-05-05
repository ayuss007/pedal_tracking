from dataclasses import dataclass


@dataclass
class PipelineConfig:
    fps: float = 30.0
    synthetic_frames: int = 120
    yolo_model_path: str = "yolov8n.pt"
    yolo_device: str = "cpu"
    yolo_confidence: float = 0.25
    use_synthetic_detections: bool = True
