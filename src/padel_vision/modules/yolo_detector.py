from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class Detection:
    class_name: str
    confidence: float
    bbox_xyxy: tuple[float, float, float, float]


class YoloDetector:
    """Thin YOLOv8 wrapper with optional synthetic fallback.

    If ultralytics or model weights are unavailable, the detector can still return
    deterministic synthetic detections for local development and tests.
    """

    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        device: str = "cpu",
        use_synthetic: bool = True,
        confidence_threshold: float = 0.25,
    ) -> None:
        self.model_path = model_path
        self.device = device
        self.use_synthetic = use_synthetic
        self.confidence_threshold = confidence_threshold
        self._model: Any | None = None
        self._load_error: str | None = None

        if not use_synthetic:
            self._try_load_model()

    @property
    def model_loaded(self) -> bool:
        return self._model is not None

    @property
    def load_error(self) -> str | None:
        return self._load_error

    def _try_load_model(self) -> None:
        try:
            from ultralytics import YOLO  # type: ignore

            model_ref = self.model_path
            if Path(self.model_path).exists() or self.model_path.endswith(".pt"):
                model_ref = self.model_path
            self._model = YOLO(model_ref)
        except Exception as exc:  # noqa: BLE001 - surface runtime load failures
            self._load_error = str(exc)
            self._model = None

    def infer(self, frame_bgr: Any, frame_idx: int = 0) -> list[Detection]:
        if self._model is None:
            return self._synthetic_infer(frame_idx)
        return self._model_infer(frame_bgr)

    def _model_infer(self, frame_bgr: Any) -> list[Detection]:
        results = self._model.predict(
            source=frame_bgr,
            conf=self.confidence_threshold,
            device=self.device,
            verbose=False,
        )

        detections: list[Detection] = []
        if not results:
            return detections

        res0 = results[0]
        names = res0.names
        boxes = res0.boxes
        if boxes is None:
            return detections

        xyxy = boxes.xyxy.cpu().numpy().tolist()
        confs = boxes.conf.cpu().numpy().tolist()
        class_ids = boxes.cls.cpu().numpy().tolist()

        for box, conf, cls_id in zip(xyxy, confs, class_ids):
            class_name = names[int(cls_id)]
            if class_name not in {"person", "sports ball", "tennis racket"}:
                continue
            detections.append(
                Detection(
                    class_name=class_name,
                    confidence=float(conf),
                    bbox_xyxy=(float(box[0]), float(box[1]), float(box[2]), float(box[3])),
                )
            )
        return detections

    def _synthetic_infer(self, frame_idx: int) -> list[Detection]:
        base_x = 220 + frame_idx * 0.4
        return [
            Detection("person", 0.93, (base_x, 260.0, base_x + 120.0, 610.0)),
            Detection("person", 0.91, (780 - frame_idx * 0.35, 250.0, 900.0, 620.0)),
            Detection("tennis racket", 0.82, (base_x + 90.0, 360.0, base_x + 130.0, 470.0)),
        ]
