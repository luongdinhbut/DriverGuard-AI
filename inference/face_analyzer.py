"""
Face Analyzer — MediaPipe Tasks API (FaceLandmarker)
Tương thích mediapipe >= 0.10.21 (Tasks API thay thế solutions cũ).
"""

import os
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

# Landmark indices (MediaPipe Face Mesh 478 points)
IDX_NOSE_TIP = 1
IDX_LEFT_EAR = 234
IDX_RIGHT_EAR = 454
IDX_CHIN = 152
IDX_FOREHEAD = 10

# Đường dẫn mặc định tới model file
_DEFAULT_MODEL_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "models", "face_landmarker.task"
)


class FaceAnalyzer:
    def __init__(self, model_path: str = None):
        """
        Khởi tạo MediaPipe FaceLandmarker (Tasks API), max_num_faces=1.

        Args:
            model_path: đường dẫn tới face_landmarker.task
                        Nếu None, dùng models/face_landmarker.task
        """
        if model_path is None:
            model_path = _DEFAULT_MODEL_PATH

        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Không tìm thấy model: {model_path}\n"
                f"Tải về bằng lệnh:\n"
                f"  curl -L -o models/face_landmarker.task "
                f"https://storage.googleapis.com/mediapipe-models/"
                f"face_landmarker/face_landmarker/float16/1/face_landmarker.task"
            )

        base_options = mp_python.BaseOptions(model_asset_path=model_path)
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)
        self._frame_ts_ms = 0  # timestamp counter cho VIDEO mode
        print(f"[FaceAnalyzer] Model loaded: {model_path}")

    def analyze(self, frame_rgb: np.ndarray) -> dict | None:
        """
        Input:  frame RGB numpy array
        Output: {
                    "face_center": (x, y),
                    "left_ear":    (x, y),
                    "right_ear":   (x, y),
                    "yaw_score":   float,   # [-1.0, 1.0]
                    "pitch_score": float,   # [-1.0, 1.0]
                }
                hoặc None nếu không detect mặt
        """
        # Tạo MediaPipe Image
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=frame_rgb,
        )

        # Detect — VIDEO mode cần timestamp tăng dần
        self._frame_ts_ms += 33  # ~30 FPS
        result = self._landmarker.detect_for_video(mp_image, self._frame_ts_ms)

        if not result.face_landmarks:
            return None

        landmarks = result.face_landmarks[0]  # list of NormalizedLandmark
        h, w = frame_rgb.shape[:2]

        def px(idx):
            lm = landmarks[idx]
            return int(lm.x * w), int(lm.y * h)

        nose = px(IDX_NOSE_TIP)
        left_ear = px(IDX_LEFT_EAR)
        right_ear = px(IDX_RIGHT_EAR)

        face_center = nose
        yaw_score, pitch_score = self._compute_scores(landmarks, w, h)

        return {
            "face_center": face_center,
            "left_ear": left_ear,
            "right_ear": right_ear,
            "yaw_score": yaw_score,
            "pitch_score": pitch_score,
        }

    def _compute_scores(self, landmarks, w, h):
        def px(idx):
            lm = landmarks[idx]
            return int(lm.x * w), int(lm.y * h)

        nose_x, nose_y = px(IDX_NOSE_TIP)
        left_ear_x, _ = px(IDX_LEFT_EAR)
        right_ear_x, _ = px(IDX_RIGHT_EAR)
        _, chin_y = px(IDX_CHIN)
        _, forehead_y = px(IDX_FOREHEAD)

        eps = 1e-6

        # yaw_score:
        #   > 0  → mặt quay phải (nhìn từ camera)
        #   < 0  → mặt quay trái
        #   ≈ 0  → nhìn thẳng
        dist_left = nose_x - left_ear_x
        dist_right = right_ear_x - nose_x
        yaw_score = (dist_right - dist_left) / (dist_right + dist_left + eps)
        yaw_score = float(np.clip(yaw_score, -1.0, 1.0))

        # pitch_score:
        #   > 0  → cúi xuống
        #   < 0  → ngửa lên
        #   ≈ 0  → nhìn ngang
        dist_chin = chin_y - nose_y
        dist_forehead = nose_y - forehead_y
        pitch_score = (dist_chin - dist_forehead) / (dist_chin + dist_forehead + eps)
        pitch_score = float(np.clip(pitch_score, -1.0, 1.0))

        return yaw_score, pitch_score
