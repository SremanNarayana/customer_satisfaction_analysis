from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np


class FaceDetector:
    """CPU-friendly OpenCV face detector used on person crops."""

    def __init__(self):
        cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        self.detector = cv2.CascadeClassifier(str(cascade_path))
        if self.detector.empty():
            raise RuntimeError(f"Could not load OpenCV Haar cascade: {cascade_path}")

    def detect_largest_face(self, image: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
        if image.size == 0:
            return None

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        faces = self.detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(32, 32))
        if len(faces) == 0:
            return None

        x, y, w, h = max(faces, key=lambda face: face[2] * face[3])
        return int(x), int(y), int(x + w), int(y + h)

    def crop_face_from_person(self, frame: np.ndarray, person_bbox: Tuple[int, int, int, int]) -> Optional[np.ndarray]:
        x1, y1, x2, y2 = person_bbox
        person_crop = frame[y1:y2, x1:x2]
        face_box = self.detect_largest_face(person_crop)
        if face_box is None:
            return None

        fx1, fy1, fx2, fy2 = face_box
        pad_x = int((fx2 - fx1) * 0.12)
        pad_y = int((fy2 - fy1) * 0.12)
        fx1 = max(0, fx1 - pad_x)
        fy1 = max(0, fy1 - pad_y)
        fx2 = min(person_crop.shape[1], fx2 + pad_x)
        fy2 = min(person_crop.shape[0], fy2 + pad_y)
        face = person_crop[fy1:fy2, fx1:fx2]
        return face if face.size else None
