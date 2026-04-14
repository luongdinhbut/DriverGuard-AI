"""
Camera Handler — OpenCV video capture quản lý.

Hỗ trợ:
- Webcam (source=0, 1, ...)
- Video file (source="path/to/video.mp4")
- Start/Stop/Restart
"""

import cv2
import threading
import time
import numpy as np
from typing import Optional, Union


class CameraHandler:
    """
    Quản lý video capture với thread riêng để đọc frame liên tục.
    Giữ frame mới nhất, drop frame cũ → luôn có frame mới nhất.
    """

    def __init__(self):
        self._cap: Optional[cv2.VideoCapture] = None
        self._frame: Optional[np.ndarray] = None
        self._lock = threading.Lock()
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._source = None
        self._fps = 0.0
        self._frame_count = 0
        self._start_time = 0.0

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def fps(self) -> float:
        return self._fps

    @property
    def frame_count(self) -> int:
        return self._frame_count

    @property
    def source(self):
        return self._source

    def start(self, source: Union[int, str] = 0) -> bool:
        """
        Bắt đầu capture từ source.

        Args:
            source: 0 (webcam default), 1 (webcam khác), hoặc path video file

        Returns:
            True nếu thành công
        """
        if self._running:
            self.stop()

        self._source = source
        self._cap = cv2.VideoCapture(source)

        if not self._cap.isOpened():
            print(f"[Camera] FAILED to open source: {source}")
            return False

        # Optimize camera settings
        if isinstance(source, int):
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            self._cap.set(cv2.CAP_PROP_FPS, 30)
            self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self._running = True
        self._frame_count = 0
        self._start_time = time.time()
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()

        print(f"[Camera] Started. Source: {source}")
        return True

    def stop(self):
        """Dừng capture."""
        self._running = False
        if self._thread:
            self._thread.join(timeout=2.0)
            self._thread = None

        if self._cap:
            self._cap.release()
            self._cap = None

        self._frame = None
        self._frame_count = 0
        print("[Camera] Stopped.")

    def get_frame(self) -> Optional[np.ndarray]:
        """
        Lấy frame mới nhất (BGR numpy array).
        Returns None nếu camera chưa chạy hoặc chưa có frame.
        """
        with self._lock:
            if self._frame is not None:
                return self._frame.copy()
            return None

    def get_video_info(self) -> dict:
        """Lấy thông tin video (nếu source là file)."""
        if self._cap is None:
            return {}

        return {
            "width": int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "fps": self._cap.get(cv2.CAP_PROP_FPS),
            "total_frames": int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            "source": str(self._source),
        }

    def _capture_loop(self):
        """Background thread: đọc frame liên tục."""
        # Get native FPS for video file throttling
        video_fps = 30.0
        if isinstance(self._source, str) and self._cap is not None:
            video_fps = self._cap.get(cv2.CAP_PROP_FPS)
            if video_fps <= 0 or video_fps > 120:
                video_fps = 30.0
            print(f"[Camera] Video native FPS: {video_fps}")

        frame_interval = 1.0 / video_fps  # time between frames

        while self._running:
            if self._cap is None or not self._cap.isOpened():
                time.sleep(0.01)
                continue

            frame_start = time.time()

            ret, frame = self._cap.read()

            if not ret:
                # Video file hết → loop lại từ đầu
                if isinstance(self._source, str):
                    self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                else:
                    time.sleep(0.01)
                    continue

            with self._lock:
                self._frame = frame
                self._frame_count += 1

            # Update FPS
            elapsed = time.time() - self._start_time
            if elapsed > 0:
                self._fps = self._frame_count / elapsed

            # Throttle to match video's native FPS
            frame_elapsed = time.time() - frame_start
            sleep_time = frame_interval - frame_elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

        print("[Camera] Capture loop ended.")

