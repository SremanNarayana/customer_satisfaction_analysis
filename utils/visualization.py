from typing import Dict, Iterable, Tuple

import cv2
import numpy as np


EMOTION_COLORS = {
    "happy": (60, 210, 80),
    "surprised": (80, 220, 220),
    "neutral": (210, 210, 210),
    "sad": (210, 140, 50),
    "angry": (40, 40, 230),
    "frustrated": (30, 90, 230),
}


def draw_track(frame: np.ndarray, track: dict, emotion: str, confidence: float, score: float):
    x1, y1, x2, y2 = track["bbox"]
    color = EMOTION_COLORS.get(emotion, (255, 255, 255))
    label = f"ID {track['track_id']} | {emotion} {confidence:.2f} | score {score:.1f}"
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
    cv2.rectangle(frame, (x1, max(0, y1 - th - 10)), (x1 + tw + 8, y1), color, -1)
    cv2.putText(frame, label, (x1 + 4, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2)


def draw_hud(frame: np.ndarray, fps: float, snapshot: Dict, alerts: Iterable[str], wait_zone: Tuple[int, int, int, int]):
    zx1, zy1, zx2, zy2 = wait_zone
    cv2.rectangle(frame, (zx1, zy1), (zx2, zy2), (255, 180, 60), 1)
    cv2.putText(frame, "WAIT", (zx1 + 6, max(18, zy1 + 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 180, 60), 1)

    hud = (
        f"FPS {fps:.1f} | Total {snapshot['total_customers']} | "
        f"Active {snapshot['active_customers']} | Sat {snapshot['satisfaction_percent']:.1f}%"
    )
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.5
    thickness = 1
    (tw, th), _ = cv2.getTextSize(hud, font, scale, thickness)
    x = 10
    y = frame.shape[0] - 12
    cv2.rectangle(frame, (x - 4, y - th - 8), (x + tw + 8, y + 6), (20, 20, 20), -1)
    cv2.putText(frame, hud, (x, y), font, scale, (245, 245, 245), thickness, cv2.LINE_AA)

    alert_y = y - th - 18
    for alert in alerts:
        cv2.putText(frame, f"ALERT: {alert}", (10, alert_y), font, 0.5, (30, 30, 255), 1, cv2.LINE_AA)
        alert_y -= 20
