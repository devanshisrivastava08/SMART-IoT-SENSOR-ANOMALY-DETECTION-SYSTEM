from dataclasses import dataclass, field
from datetime import datetime
from typing import Iterable


VEHICLE_CLASSES = {
    2: "Car",
    3: "Bike",
    5: "Bus",
    7: "Truck",
}

VEHICLE_COLORS = {
    "Car": (59, 130, 246),
    "Bike": (45, 212, 191),
    "Bus": (250, 204, 21),
    "Truck": (251, 113, 133),
}


@dataclass
class TrafficCounter:
    orientation: str = "Horizontal"
    line_position: float = 0.55
    counts: dict[str, int] = field(
        default_factory=lambda: {"Car": 0, "Bike": 0, "Bus": 0, "Truck": 0}
    )
    previous: dict[int, tuple[float, float]] = field(default_factory=dict)
    counted_ids: set[int] = field(default_factory=set)
    events: list[dict] = field(default_factory=list)

    def reset(self) -> None:
        self.counts = {"Car": 0, "Bike": 0, "Bus": 0, "Truck": 0}
        self.previous.clear()
        self.counted_ids.clear()
        self.events.clear()

    def update(
        self,
        detections: Iterable[tuple[int, int, int, int, int, str]],
        frame_width: int,
        frame_height: int,
        elapsed_seconds: float,
    ) -> dict[int, str]:
        """Update tracks, count a vehicle once when it crosses the counting line."""
        current_track_centers: dict[int, tuple[float, float]] = {}
        labels: dict[int, str] = {}

        for x1, y1, x2, y2, track_id, vehicle_name in detections:
            center_x = (x1 + x2) / 2.0
            center_y = (y1 + y2) / 2.0
            track_key = int(track_id)
            current_track_centers[track_key] = (center_x, center_y)
            labels[track_key] = vehicle_name

            if track_key not in self.counted_ids and track_key in self.previous:
                old_x, old_y = self.previous[track_key]

                if self.orientation == "Horizontal":
                    line_y = int(frame_height * self.line_position)
                    crossed = (old_y - line_y) * (center_y - line_y) <= 0
                else:
                    line_x = int(frame_width * self.line_position)
                    crossed = (old_x - line_x) * (center_x - line_x) <= 0

                if crossed:
                    self.counted_ids.add(track_key)
                    self.counts[vehicle_name] = self.counts.get(vehicle_name, 0) + 1
                    now = datetime.now()
                    self.events.append(
                        {
                            "Timestamp": now,
                            "Hour": now.hour,
                            "Vehicle": vehicle_name,
                            "Track ID": track_key,
                            "Elapsed Seconds": round(elapsed_seconds, 2),
                        }
                    )

        self.previous = current_track_centers
        return labels

    @property
    def total(self) -> int:
        return sum(self.counts.values())

