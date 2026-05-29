from pathlib import Path
from typing import Union

import cv2


def open_video_source(source: Union[str, int], width: int = 1280, height: int = 720) -> cv2.VideoCapture:
    if isinstance(source, str) and source.isdigit():
        source = int(source)

    cap = cv2.VideoCapture(source)
    if isinstance(source, int):
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {source}")
    return cap


def is_file_source(source: str) -> bool:
    return Path(source).exists()
