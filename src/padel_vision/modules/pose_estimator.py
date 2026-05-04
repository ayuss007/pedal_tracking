class PoseEstimator:
    """Placeholder RTMO-style pose estimator."""

    def infer(self, frame_idx: int) -> list[dict]:
        return [
            {"player_id": 1, "center": [250 + frame_idx * 0.3, 400]},
            {"player_id": 2, "center": [650 - frame_idx * 0.25, 420]},
        ]
