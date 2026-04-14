"""
Hand Analyzer — MediaPipe Tasks API (HandLandmarker)
Tương thích mediapipe >= 0.10.21 (Tasks API thay thế solutions cũ).
"""

import os
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

# Đường dẫn mặc định tới model file
_DEFAULT_MODEL_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "models", "hand_landmarker.task"
)


class HandAnalyzer:
    def __init__(self, model_path: str = None):
        """
        Khởi tạo MediaPipe HandLandmarker (Tasks API), max_num_hands=2.

        Args:
            model_path: đường dẫn tới hand_landmarker.task
                        Nếu None, dùng models/hand_landmarker.task
        """
        if model_path is None:
            model_path = _DEFAULT_MODEL_PATH

        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Không tìm thấy model: {model_path}\n"
                f"Tải về bằng lệnh:\n"
                f"  curl -L -o models/hand_landmarker.task "
                f"https://storage.googleapis.com/mediapipe-models/"
                f"hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
            )

        base_options = mp_python.BaseOptions(model_asset_path=model_path)
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.6,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._frame_ts_ms = 0  # timestamp counter cho VIDEO mode
        print(f"[HandAnalyzer] Model loaded: {model_path}")

    def analyze(self, frame_rgb: np.ndarray) -> list[dict]:
        """
        Input:  frame RGB numpy array
        Output: list (rỗng nếu không detect tay), mỗi phần tử:
                {
                    "center":     (x, y),           # pixel
                    "bbox":       (x1, y1, x2, y2), # pixel
                    "label":      "Left" | "Right"
                }
        """
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=frame_rgb,
        )

        self._frame_ts_ms += 33  # ~30 FPS
        result = self._landmarker.detect_for_video(mp_image, self._frame_ts_ms)

        if not result.hand_landmarks:
            return []

        h, w = frame_rgb.shape[:2]
        hands = []

        for i, hand_landmarks in enumerate(result.hand_landmarks):
            center, bbox = self._hand_bbox(hand_landmarks, w, h)

            # Lấy label (Left/Right)
            label = "Unknown"
            if result.handedness and i < len(result.handedness):
                label = result.handedness[i][0].category_name

            hands.append({
                "center": center,
                "bbox": bbox,
                "label": label,
            })

        return hands

    def _hand_bbox(self, hand_landmarks, w, h):
        """Tính bounding box và center từ landmarks."""
        xs = [lm.x * w for lm in hand_landmarks]
        ys = [lm.y * h for lm in hand_landmarks]
        x1, y1 = int(min(xs)), int(min(ys))
        x2, y2 = int(max(xs)), int(max(ys))
        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2
        return (cx, cy), (x1, y1, x2, y2)
