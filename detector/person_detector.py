from typing import List

import numpy as np
from ultralytics import YOLO


class PersonDetector:
    """YOLOv8 person detector with Ultralytics ByteTrack integration."""

    PERSON_CLASS_ID = 0

    def __init__(self, model_path: str, device: str = "cpu", tracker_config: str = "bytetrack.yaml"):
        self.model = YOLO(model_path)
        self.device = device
        self.tracker_config = tracker_config

    def track(self, frame: np.ndarray, conf: float = 0.35, iou: float = 0.45) -> List[dict]:
        results = self.model.track(
            frame,
            persist=True,
            classes=[self.PERSON_CLASS_ID],
            conf=conf,
            iou=iou,
            tracker=self.tracker_config,
            device=self.device,
            verbose=False,
        )
        if not results or results[0].boxes is None:
            return []

        boxes = results[0].boxes
        ids = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else np.arange(len(boxes))
        xyxy = boxes.xyxy.cpu().numpy().astype(int)
        confs = boxes.conf.cpu().numpy()

        tracks = []
        for track_id, box, score in zip(ids, xyxy, confs):
            x1, y1, x2, y2 = box.tolist()
            tracks.append(
                {
                    "track_id": int(track_id),
                    "bbox": (max(0, x1), max(0, y1), max(0, x2), max(0, y2)),
                    "confidence": float(score),
                }
            )
        return tracks
