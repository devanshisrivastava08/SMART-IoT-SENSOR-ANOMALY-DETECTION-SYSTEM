from pathlib import Path

import cv2
import numpy as np


ASSETS_DIR = Path(__file__).resolve().parent / "assets"
ASSETS_DIR.mkdir(parents=True, exist_ok=True)

WIDTH = 1280
HEIGHT = 720
FPS = 24
ROAD_PATH = ASSETS_DIR / "road.jpg"


def draw_vehicle(frame, cx, cy, w, h, color, label, track_id, confidence):
    x1 = int(cx - w / 2)
    y1 = int(cy - h / 2)
    x2 = int(cx + w / 2)
    y2 = int(cy + h / 2)

    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
    cv2.addWeighted(overlay, 0.12, frame, 0.88, 0, frame)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)

    text = f"{label}  ID:{track_id}  {confidence:.0f}%"
    (text_w, text_h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.58, 2)
    cv2.rectangle(frame, (x1, y1 - text_h - 12), (x1 + text_w + 12, y1), color, -1)
    cv2.putText(
        frame,
        text,
        (x1 + 6, y1 - 6),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (8, 12, 22),
        2,
    )


def build_frame(frame_number):
    if ROAD_PATH.exists():
        photo = cv2.imread(str(ROAD_PATH))
        frame = cv2.resize(photo, (WIDTH, HEIGHT))
    else:
        frame = np.full((HEIGHT, WIDTH, 3), (44, 54, 64), dtype=np.uint8)

    # A subtle top overlay keeps the demo label readable without hiding the road.
    cv2.rectangle(frame, (18, 18), (405, 72), (10, 18, 30), -1)
    cv2.putText(
        frame,
        "LIVE TRAFFIC AI DEMO",
        (38, 56),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.78,
        (245, 248, 252),
        2,
    )

    phase = frame_number % (FPS * 12)
    x_offset = int((phase / (FPS * 12)) * 520)

    draw_vehicle(frame, 700 - x_offset, 586, 170, 88, (59, 130, 246), "Car", 1, 96)
    draw_vehicle(frame, 980 - int(x_offset * 0.62), 510, 210, 105, (250, 204, 21), "Bus", 2, 91)
    draw_vehicle(frame, 520 - int(x_offset * 0.78), 610, 92, 58, (45, 212, 191), "Bike", 3, 88)
    draw_vehicle(frame, 1120 - int(x_offset * 0.45), 548, 190, 96, (251, 113, 133), "Truck", 4, 93)

    line_y = 620
    cv2.line(frame, (0, line_y), (WIDTH, line_y), (20, 204, 250), 4)
    cv2.putText(frame, "COUNTING LINE", (28, line_y - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.66, (20, 204, 250), 2)

    return frame


fourcc = cv2.VideoWriter_fourcc(*"mp4v")
writer = cv2.VideoWriter(str(ASSETS_DIR / "demo_traffic.mp4"), fourcc, FPS, (WIDTH, HEIGHT))
for number in range(FPS * 8):
    writer.write(build_frame(number))
writer.release()

cv2.imwrite(str(ASSETS_DIR / "demo_traffic_preview.jpg"), build_frame(80))
print("Created assets/demo_traffic_preview.jpg and assets/demo_traffic.mp4")
