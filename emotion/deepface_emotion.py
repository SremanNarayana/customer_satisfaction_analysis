from typing import Dict, List, Tuple

import cv2
import numpy as np
from deepface import DeepFace


class EmotionRecognizer:
    """DeepFace emotion wrapper with MVP-friendly label normalization."""

    LABEL_MAP = {
        "happy": "happy",
        "neutral": "neutral",
        "angry": "angry",
        "sad": "sad",
        "surprise": "surprised",
        "surprised": "surprised",
        "fear": "frustrated",
        "disgust": "frustrated",
    }

    def __init__(
        self,
        detector_backend: str = "opencv",
        min_face_confidence: float = 0.01,
        resize_width: int = 640,
    ):
        self.detector_backend = detector_backend
        self.min_face_confidence = min_face_confidence
        self.resize_width = resize_width

    def _normalize_result(self, result: dict) -> Dict[str, object]:
        raw_emotions = result.get("emotion", {}) or {}
        total = float(sum(raw_emotions.values()) or 1.0)
        scores = {self.LABEL_MAP.get(k.lower(), k.lower()): float(v) / total for k, v in raw_emotions.items()}

        dominant = str(result.get("dominant_emotion", "neutral")).lower()
        emotion = self.LABEL_MAP.get(dominant, "neutral")
        confidence = float(scores.get(emotion, 0.0))

        region = result.get("region", {}) or {}
        face_box = (
            int(region.get("x", 0)),
            int(region.get("y", 0)),
            int(region.get("w", 0)),
            int(region.get("h", 0)),
        )
        return {
            "emotion": emotion,
            "confidence": confidence,
            "scores": scores,
            "face_box": face_box,
            "face_confidence": float(result.get("face_confidence", 1.0) or 0.0),
        }

    def analyze_face_crop(self, face_bgr: np.ndarray) -> Dict[str, object]:
        if face_bgr is None or face_bgr.size == 0:
            return {"emotion": "neutral", "confidence": 0.0}

        try:
            result = DeepFace.analyze(
                face_bgr,
                actions=["emotion"],
                enforce_detection=False,
                detector_backend="opencv",
                silent=True,
            )
            result = result[0] if isinstance(result, list) else result
            return self._normalize_result(result)
        except Exception:
            return {"emotion": "neutral", "confidence": 0.0}

    def analyze_frame(self, frame_bgr: np.ndarray) -> List[Dict[str, object]]:
        """Analyze all faces in the full frame using the same robust pattern as debug_emotions.py."""
        input_frame = frame_bgr
        scale_x = 1.0
        scale_y = 1.0
        height, width = frame_bgr.shape[:2]
        if self.resize_width and width > self.resize_width:
            scale = self.resize_width / width
            resized_height = max(1, int(height * scale))
            input_frame = cv2.resize(frame_bgr, (self.resize_width, resized_height), interpolation=cv2.INTER_AREA)
            scale_x = width / self.resize_width
            scale_y = height / resized_height

        try:
            results = DeepFace.analyze(
                input_frame,
                actions=["emotion"],
                enforce_detection=False,
                detector_backend=self.detector_backend,
                silent=True,
            )
            if not isinstance(results, list):
                results = [results]

            faces = []
            for result in results:
                face_confidence = float(result.get("face_confidence", 1.0) or 0.0)
                region = result.get("region", {}) or {}
                area = int(region.get("w", 0)) * int(region.get("h", 0))
                if face_confidence >= self.min_face_confidence and area > 0:
                    face = self._normalize_result(result)
                    x, y, w, h = face["face_box"]
                    face["face_box"] = (
                        int(x * scale_x),
                        int(y * scale_y),
                        int(w * scale_x),
                        int(h * scale_y),
                    )
                    faces.append(face)

            faces.sort(key=lambda item: item["face_box"][2] * item["face_box"][3], reverse=True)
            return faces
        except Exception:
            return []

    analyze = analyze_face_crop


def face_box_to_xyxy(face_box: Tuple[int, int, int, int]) -> Tuple[int, int, int, int]:
    x, y, w, h = face_box
    return x, y, x + w, y + h


def face_matches_person(face_box: Tuple[int, int, int, int], person_bbox: Tuple[int, int, int, int]) -> bool:
    x, y, w, h = face_box
    if w <= 0 or h <= 0:
        return False
    cx = x + w / 2
    cy = y + h / 2
    px1, py1, px2, py2 = person_bbox
    return px1 <= cx <= px2 and py1 <= cy <= py2
