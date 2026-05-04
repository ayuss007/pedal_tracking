from dataclasses import dataclass
from typing import Any


@dataclass
class FrameState:
    frame_idx: int
    timestamp_sec: float
    ball_xy: tuple[float, float] | None
    players: list[dict[str, Any]]


@dataclass
class Event:
    frame_idx: int
    timestamp_sec: float
    event_type: str
    payload: dict[str, Any]
