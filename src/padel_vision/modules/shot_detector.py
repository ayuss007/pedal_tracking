from padel_vision.types import Event


class ShotDetector:
    def label(self, events: list[Event]) -> list[Event]:
        labeled: list[Event] = []
        for event in events:
            if event.event_type == "hit":
                labeled.append(
                    Event(
                        frame_idx=event.frame_idx,
                        timestamp_sec=event.timestamp_sec,
                        event_type="shot",
                        payload={"label": "forehand", **event.payload},
                    )
                )
        return labeled
