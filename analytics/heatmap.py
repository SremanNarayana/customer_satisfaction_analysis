from pathlib import Path
from typing import Tuple

import cv2
import numpy as np


class HeatmapGenerator:
    def __init__(self, shape: Tuple[int, int]):
        height, width = shape
        self.heatmap = np.zeros((height, width), dtype=np.float32)

    def update(self, bbox: Tuple[int, int, int, int]):
        x1, y1, x2, y2 = bbox
        cx = max(0, min(self.heatmap.shape[1] - 1, int((x1 + x2) / 2)))
        cy = max(0, min(self.heatmap.shape[0] - 1, int((y1 + y2) / 2)))
        cv2.circle(self.heatmap, (cx, cy), 28, 1.0, -1)

    def overlay(self, frame: np.ndarray, alpha: float = 0.35) -> np.ndarray:
        if self.heatmap.max() <= 0:
            return frame
        norm = cv2.normalize(self.heatmap, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        color = cv2.applyColorMap(norm, cv2.COLORMAP_JET)
        return cv2.addWeighted(frame, 1 - alpha, color, alpha, 0)

    def save(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, self.heatmap)
