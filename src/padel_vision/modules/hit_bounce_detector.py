from padel_vision.types import Event


class HitBounceDetector:
    def detect(self, frame_idx: int, timestamp_sec: float) -> list[Event]:
        events: list[Event] = []
        if frame_idx % 24 == 0:
            events.append(Event(frame_idx, timestamp_sec, "hit", {"player_id": 1}))
        if frame_idx % 37 == 0:
            events.append(Event(frame_idx, timestamp_sec, "bounce", {"zone": "mid"}))
        return events
