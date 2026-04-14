"""
Phone Detector — Auto-detect backend (.pt → ultralytics, .onnx → onnxruntime)

Usage:
    detector = PhoneDetector("best.pt")     # → dùng ultralytics
    detector = PhoneDetector("best.onnx")   # → dùng onnxruntime
"""

import os
import numpy as np
from inference.config import YOLO_CONF_THRESHOLD

# Tên class phone có thể khác nhau tùy model:
#   - COCO: "cell phone" (class 67)
#   - Fine-tuned: "phone"
PHONE_CLASS_NAMES = {"phone", "cell phone", "cellphone", "mobile phone"}


class PhoneDetector:
    """
    Wrapper tự chọn backend dựa trên file extension.
    Interface thống nhất: detect(frame) và detect_batch(frames).
    """

    def __init__(self, model_path: str, conf_threshold: float = YOLO_CONF_THRESHOLD):
        self.model_path = model_path
        self.conf_threshold = conf_threshold

        ext = os.path.splitext(model_path)[1].lower()

        if ext == ".onnx":
            from inference.phone_detector_onnx import PhoneDetectorONNX
            self._backend = PhoneDetectorONNX(
                model_path=model_path,
                conf_threshold=conf_threshold,
            )
            self._backend_name = "onnxruntime"
        elif ext in (".pt", ".pth"):
            self._backend = _UltralyticsBackend(
                model_path=model_path,
                conf_threshold=conf_threshold,
            )
            self._backend_name = "ultralytics"
        else:
            raise ValueError(
                f"Unsupported model format: '{ext}'. "
                f"Dùng .pt (ultralytics) hoặc .onnx (onnxruntime)."
            )

        print(f"[PhoneDetector] Backend: {self._backend_name}")

    def detect(self, frame: np.ndarray) -> dict:
        return self._backend.detect(frame)

    def detect_batch(self, frames: list[np.ndarray]) -> list[dict]:
        return self._backend.detect_batch(frames)


def _is_phone_class(name: str) -> bool:
    """Check xem tên class có phải phone hay không (hỗ trợ nhiều dataset)."""
    return name.lower().strip() in PHONE_CLASS_NAMES


class _UltralyticsBackend:
    """Backend sử dụng ultralytics YOLO (.pt)."""

    def __init__(self, model_path: str, conf_threshold: float):
        from ultralytics import YOLO
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold

        # Tìm phone class ID
        self._phone_class_ids = set()
        for cls_id, name in self.model.names.items():
            if _is_phone_class(name):
                self._phone_class_ids.add(cls_id)

        print(f"[Ultralytics] Model: {model_path}")
        print(f"[Ultralytics] Total classes: {len(self.model.names)}")
        print(f"[Ultralytics] Phone class IDs: {self._phone_class_ids} "
              f"→ {[self.model.names[i] for i in self._phone_class_ids]}")

    def detect(self, frame: np.ndarray) -> dict:
        results = self.model.predict(frame, conf=self.conf_threshold, verbose=False)
        return self._parse_single_result(results[0])

    def detect_batch(self, frames: list[np.ndarray]) -> list[dict]:
        if not frames:
            return []
        results = self.model.predict(frames, conf=self.conf_threshold, verbose=False)
        return [self._parse_single_result(r) for r in results]

    def _parse_single_result(self, result) -> dict:
        best_bbox = None
        best_conf = 0.0

        for box in result.boxes:
            cls_id = int(box.cls)
            if cls_id in self._phone_class_ids and float(box.conf) > best_conf:
                best_conf = float(box.conf)
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                best_bbox = (x1, y1, x2, y2)

        return {"bbox": best_bbox, "conf": best_conf if best_bbox else None}
