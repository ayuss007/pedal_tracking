import json
from pathlib import Path
from typing import Any

from padel_vision.config import PipelineConfig
from padel_vision.modules.ball_tracker import BallTracker
from padel_vision.modules.handedness import HandednessDetector
from padel_vision.modules.hit_bounce_detector import HitBounceDetector
from padel_vision.modules.player_identifier import PlayerIdentifier
from padel_vision.modules.pose_estimator import PoseEstimator
from padel_vision.modules.shot_detector import ShotDetector
from padel_vision.modules.yolo_detector import YoloDetector
from padel_vision.types import FrameState


class PadelVisionPipeline:
    def __init__(self, config: PipelineConfig | None = None) -> None:
        self.config = config or PipelineConfig()
        self.ball_tracker = BallTracker()
        self.pose_estimator = PoseEstimator()
        self.player_identifier = PlayerIdentifier()
        self.hit_bounce_detector = HitBounceDetector()
        self.handedness_detector = HandednessDetector()
        self.shot_detector = ShotDetector()
        self.yolo_detector = YoloDetector(
            model_path=self.config.yolo_model_path,
            device=self.config.yolo_device,
            use_synthetic=self.config.use_synthetic_detections,
            confidence_threshold=self.config.yolo_confidence,
        )

    def run(self, video_path: str, output_path: str) -> dict:
        frame_states: list[FrameState] = []
        events = []

        for idx in range(self.config.synthetic_frames):
            ts = idx / self.config.fps
            ball = self.ball_tracker.infer(idx)
            detections = self.yolo_detector.infer(frame_bgr=None, frame_idx=idx)
            players = self.player_identifier.assign(self.pose_estimator.infer(idx, detections))
            frame_states.append(FrameState(idx, ts, ball, players))
            events.extend(self.hit_bounce_detector.detect(idx, ts))

        events.extend(self.shot_detector.label(events))
        handedness = self.handedness_detector.infer()

        summary = {
            "total_frames": len(frame_states),
            "total_events": len(events),
            "hits": sum(1 for e in events if e.event_type == "hit"),
            "bounces": sum(1 for e in events if e.event_type == "bounce"),
            "shots": sum(1 for e in events if e.event_type == "shot"),
            "yolo_model_loaded": self.yolo_detector.model_loaded,
            "yolo_load_error": self.yolo_detector.load_error,
        }

        payload: dict[str, Any] = {
            "video_path": video_path,
            "fps": self.config.fps,
            "handedness": handedness,
            "summary": summary,
            "events": [e.__dict__ for e in events],
            "frames": [fs.__dict__ for fs in frame_states[:10]],
        }

        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(payload, indent=2))
        return payload
