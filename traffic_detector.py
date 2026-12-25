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


class IoUTracker:
    def __init__(self, max_missed: int = 12, iou_threshold: float = 0.3):
        self.max_missed = max_missed
        self.iou_threshold = iou_threshold
        self.tracks: dict[int, dict] = {}
        self.next_id = 1

    @staticmethod
    def iou(box_a: tuple[int, int, int, int], box_b: tuple[int, int, int, int]) -> float:
        ax1, ay1, ax2, ay2 = box_a
        bx1, by1, bx2, by2 = box_b
        intersection = max(0, min(ax2, bx2) - max(ax1, bx1)) * max(
            0, min(ay2, by2) - max(ay1, by1)
        )
        area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
        area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
        union = area_a + area_b - intersection
        return intersection / union if union else 0.0

    def update(self, detections: list[tuple[int, int, int, int, str]]) -> list[tuple[int, int, int, int, int, str]]:
        matched_track_ids: set[int] = set()
        tracked_detections: list[tuple[int, int, int, int, int, str]] = []

        for x1, y1, x2, y2, vehicle_name in detections:
            box = (x1, y1, x2, y2)
            best_track_id = None
            best_iou = 0.0
            for track_id, track in self.tracks.items():
                if track_id in matched_track_ids or track["name"] != vehicle_name:
                    continue
                overlap = self.iou(box, track["box"])
                if overlap > best_iou:
                    best_iou = overlap
                    best_track_id = track_id

            if best_track_id is not None and best_iou >= self.iou_threshold:
                track_id = best_track_id
                matched_track_ids.add(track_id)
                self.tracks[track_id]["box"] = box
                self.tracks[track_id]["missed"] = 0
            else:
                track_id = self.next_id
                self.next_id += 1
                matched_track_ids.add(track_id)
                self.tracks[track_id] = {"box": box, "name": vehicle_name, "missed": 0}

            tracked_detections.append((x1, y1, x2, y2, track_id, vehicle_name))

        for track_id in list(self.tracks):
            if track_id not in matched_track_ids:
                self.tracks[track_id]["missed"] += 1
                if self.tracks[track_id]["missed"] > self.max_missed:
                    del self.tracks[track_id]

        return tracked_detections

