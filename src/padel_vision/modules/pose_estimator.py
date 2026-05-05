from __future__ import annotations

from padel_vision.modules.yolo_detector import Detection


class PoseEstimator:
    """Placeholder RTMO-style pose estimator seeded by player detections."""

    def infer(self, frame_idx: int, detections: list[Detection] | None = None) -> list[dict]:
        players = [d for d in (detections or []) if d.class_name == "person"]
        if players:
            output = []
            for idx, person in enumerate(players, start=1):
                x1, y1, x2, y2 = person.bbox_xyxy
                output.append(
                    {
                        "player_id": idx,
                        "center": [(x1 + x2) / 2.0, (y1 + y2) / 2.0],
                        "bbox": [x1, y1, x2, y2],
                        "det_confidence": person.confidence,
                    }
                )
            return output

        return [
            {"player_id": 1, "center": [250 + frame_idx * 0.3, 400]},
            {"player_id": 2, "center": [650 - frame_idx * 0.25, 420]},
        ]
