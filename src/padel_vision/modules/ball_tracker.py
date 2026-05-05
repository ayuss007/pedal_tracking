class BallTracker:
    """Placeholder TrackNet-style ball tracker."""

    def infer(self, frame_idx: int) -> tuple[float, float] | None:
        if frame_idx % 5 == 0:
            return None
        return (100.0 + frame_idx * 2.0, 200.0 + frame_idx * 1.2)
