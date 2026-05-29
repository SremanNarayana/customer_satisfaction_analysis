from threading import Thread
from typing import Optional, Tuple

import cv2


class AsyncVideoCapture:
    """Small threaded capture wrapper for CCTV/Webcam streams."""

    def __init__(self, cap: cv2.VideoCapture):
        self.cap = cap
        self.running = False
        self.frame = None
        self.ok = False
        self.thread: Optional[Thread] = None

    def start(self):
        self.running = True
        self.thread = Thread(target=self._reader, daemon=True)
        self.thread.start()
        return self

    def _reader(self):
        while self.running:
            ok, frame = self.cap.read()
            self.ok = ok
            if ok:
                self.frame = frame
            else:
                self.running = False

    def read(self) -> Tuple[bool, object]:
        return self.ok, None if self.frame is None else self.frame.copy()

    def release(self):
        self.running = False
        if self.thread:
            self.thread.join(timeout=1.0)
        self.cap.release()
