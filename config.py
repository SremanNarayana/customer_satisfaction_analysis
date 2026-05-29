from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Tuple


BASE_DIR = Path(__file__).resolve().parent


@dataclass
class AppConfig:
    yolo_model: str = "yolov8n.pt"
    tracker_config: str = "bytetrack.yaml"
    device: str = "cpu"
    confidence_threshold: float = 0.35
    iou_threshold: float = 0.45
    frame_skip: int = 2
    emotion_interval_frames: int = 8
    emotion_backend: str = "opencv"
    emotion_resize_width: int = 640
    min_face_confidence: float = 0.01
    max_track_lost_seconds: float = 3.0
    camera_width: int = 640
    camera_height: int = 480
    overcrowding_threshold: int = 12
    negative_customer_ratio_threshold: float = 0.35
    angry_frustrated_count_threshold: int = 3
    long_wait_seconds: int = 180
    wait_zone: Tuple[float, float, float, float] = (0.0, 0.0, 0.35, 1.0)
    output_dir: Path = BASE_DIR / "outputs"
    sqlite_path: Path = BASE_DIR / "outputs" / "cafe_analytics.db"
    csv_path: Path = BASE_DIR / "outputs" / "analytics_events.csv"
    heatmap_path: Path = BASE_DIR / "outputs" / "heatmap.npy"
    satisfaction_weights: Dict[str, int] = field(
        default_factory=lambda: {
            "happy": 1,
            "surprise": 1,
            "surprised": 1,
            "neutral": 0,
            "sad": -1,
            "angry": -2,
            "frustrated": -2,
            "fear": -2,
            "disgust": -2,
        }
    )


CONFIG = AppConfig()
