"""
Phone Detector — ONNX Runtime Version
======================================
Tự xử lý preprocessing (letterbox, normalize) và postprocessing (NMS)
thay vì dùng ultralytics.

Ưu điểm:
- Không cần cài ultralytics + torch (tiết kiệm ~2GB)
- Triển khai nhẹ hơn cho production / edge device
- Hỗ trợ GPU qua onnxruntime-gpu

Yêu cầu: pip install onnxruntime (hoặc onnxruntime-gpu cho CUDA)
"""

import numpy as np

try:
    import onnxruntime as ort
except ImportError:
    raise ImportError(
        "onnxruntime chưa được cài. Chạy: pip install onnxruntime "
        "(hoặc pip install onnxruntime-gpu cho CUDA)"
    )

from inference.config import YOLO_CONF_THRESHOLD, YOLO_INPUT_SIZE

# Tên class phone có thể khác nhau tùy model
PHONE_CLASS_NAMES = {"phone", "cell phone", "cellphone", "mobile phone"}


class PhoneDetectorONNX:
    """
    YOLO ONNX detector — tự xử lý pre/postprocess.
    Drop-in replacement cho PhoneDetector (cùng interface).
    """

    def __init__(self, model_path: str,
                 conf_threshold: float = YOLO_CONF_THRESHOLD,
                 iou_threshold: float = 0.45,
                 input_size: int = YOLO_INPUT_SIZE):
        """
        Args:
            model_path:     đường dẫn file .onnx
            conf_threshold: ngưỡng confidence tối thiểu
            iou_threshold:  ngưỡng IoU cho NMS
            input_size:     kích thước đầu vào YOLO (640)
        """
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.input_size = input_size

        # ── Chọn provider tốt nhất ───────────────────
        available = ort.get_available_providers()
        providers = []
        if "CUDAExecutionProvider" in available:
            providers.append("CUDAExecutionProvider")
        providers.append("CPUExecutionProvider")

        self.session = ort.InferenceSession(model_path, providers=providers)

        # ── Đọc metadata ─────────────────────────────
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [o.name for o in self.session.get_outputs()]

        # Class names — lấy từ metadata nếu có, fallback mặc định
        meta = self.session.get_modelmeta().custom_metadata_map
        if "names" in meta:
            import ast
            self.names = ast.literal_eval(meta["names"])
        else:
            # Fallback: fine-tuned model thường chỉ có 1 class
            self.names = {0: "phone"}

        # Tìm tất cả phone class IDs (hỗ trợ COCO "cell phone", custom "phone", etc.)
        self._phone_class_ids = set()
        for cls_id, name in self.names.items():
            if name.lower().strip() in PHONE_CLASS_NAMES:
                self._phone_class_ids.add(int(cls_id))

        if not self._phone_class_ids:
            # Nếu không tìm thấy → mặc định class 0
            self._phone_class_ids = {0}

        self.num_classes = len(self.names)

        provider_used = self.session.get_providers()[0]
        print(f"[PhoneDetectorONNX] Model: {model_path}")
        print(f"[PhoneDetectorONNX] Provider: {provider_used}")
        print(f"[PhoneDetectorONNX] Phone class IDs: {self._phone_class_ids} "
              f"→ {[self.names[i] for i in self._phone_class_ids]}")
        print(f"[PhoneDetectorONNX] Input: {self.input_size}x{self.input_size}")

    # ─────────────────────────────────────────────────
    # Public API (tương thích PhoneDetector)
    # ─────────────────────────────────────────────────

    def detect(self, frame: np.ndarray) -> dict:
        """
        Input:  frame BGR numpy array (H, W, 3)
        Output: {"bbox": (x1, y1, x2, y2), "conf": float}
                hoặc {"bbox": None, "conf": None}
        """
        orig_h, orig_w = frame.shape[:2]

        # Preprocess
        blob, ratio, pad_w, pad_h = self._preprocess(frame)

        # Inference
        outputs = self.session.run(self.output_names, {self.input_name: blob})

        # Postprocess
        detections = self._postprocess(outputs, orig_w, orig_h, ratio, pad_w, pad_h)

        # Lấy detection tốt nhất (class phone, conf cao nhất)
        best_bbox = None
        best_conf = 0.0

        for det in detections:
            x1, y1, x2, y2, conf, cls_id = det
            if int(cls_id) in self._phone_class_ids and conf > best_conf:
                best_conf = conf
                best_bbox = (int(x1), int(y1), int(x2), int(y2))

        return {"bbox": best_bbox, "conf": float(best_conf) if best_bbox else None}

    def detect_batch(self, frames: list[np.ndarray]) -> list[dict]:
        """
        Batch inference: xử lý nhiều frame cùng lúc.
        Input:  list of BGR numpy arrays
        Output: list of {"bbox": ..., "conf": ...}
        """
        if not frames:
            return []

        # Preprocess tất cả frame
        batch_data = [self._preprocess(f) for f in frames]
        blobs = np.concatenate([d[0] for d in batch_data], axis=0)

        # Batch inference
        outputs = self.session.run(self.output_names, {self.input_name: blobs})

        # Postprocess từng frame
        results = []
        for i, frame in enumerate(frames):
            orig_h, orig_w = frame.shape[:2]
            _, ratio, pad_w, pad_h = batch_data[i]

            # Lấy output cho frame i
            frame_outputs = [out[i:i+1] for out in outputs]
            detections = self._postprocess(frame_outputs, orig_w, orig_h, ratio, pad_w, pad_h)

            best_bbox = None
            best_conf = 0.0
            for det in detections:
                x1, y1, x2, y2, conf, cls_id = det
                if int(cls_id) in self._phone_class_ids and conf > best_conf:
                    best_conf = conf
                    best_bbox = (int(x1), int(y1), int(x2), int(y2))

            results.append({
                "bbox": best_bbox,
                "conf": float(best_conf) if best_bbox else None,
            })

        return results

    # ─────────────────────────────────────────────────
    # Preprocessing
    # ─────────────────────────────────────────────────

    def _preprocess(self, frame: np.ndarray):
        """
        Letterbox resize + normalize.

        Returns: (blob, ratio, pad_w, pad_h)
        - blob:  (1, 3, H, W) float32 normalized [0, 1]
        - ratio: scale factor
        - pad_w, pad_h: padding pixels
        """
        img = frame.copy()
        orig_h, orig_w = img.shape[:2]
        target = self.input_size

        # ── Letterbox resize ─────────────────────────
        ratio = min(target / orig_w, target / orig_h)
        new_w = int(orig_w * ratio)
        new_h = int(orig_h * ratio)

        img_resized = cv2_resize(img, new_w, new_h)

        # Padding (center)
        pad_w = (target - new_w) // 2
        pad_h = (target - new_h) // 2

        canvas = np.full((target, target, 3), 114, dtype=np.uint8)
        canvas[pad_h:pad_h + new_h, pad_w:pad_w + new_w] = img_resized

        # ── Normalize + transpose ────────────────────
        blob = canvas.astype(np.float32) / 255.0
        blob = blob.transpose(2, 0, 1)       # HWC → CHW
        blob = blob[np.newaxis, ...]          # (1, 3, H, W)

        return blob, ratio, pad_w, pad_h

    # ─────────────────────────────────────────────────
    # Postprocessing
    # ─────────────────────────────────────────────────

    def _postprocess(self, outputs, orig_w, orig_h, ratio, pad_w, pad_h):
        """
        Parse YOLO output, apply NMS, map coords back to original image.

        YOLOv8 ONNX output format: (1, 4+num_classes, num_detections)
        - rows 0-3: cx, cy, w, h
        - rows 4+:  class confidences

        Returns: list of [x1, y1, x2, y2, conf, class_id]
        """
        output = outputs[0]  # shape: (1, 4+C, N) or (1, N, 4+C)

        # ── Xác định format ──────────────────────────
        if output.ndim == 3:
            _, dim1, dim2 = output.shape
            # YOLOv8: (1, 4+C, N) where N >> 4+C
            if dim1 < dim2:
                predictions = output[0].T  # → (N, 4+C)
            else:
                predictions = output[0]    # → (N, 4+C)
        elif output.ndim == 2:
            predictions = output
        else:
            return []

        num_preds = predictions.shape[0]
        num_cols = predictions.shape[1]

        if num_cols < 5:
            return []

        # ── Parse cx, cy, w, h, class_scores ─────────
        cx = predictions[:, 0]
        cy = predictions[:, 1]
        w = predictions[:, 2]
        h = predictions[:, 3]
        class_scores = predictions[:, 4:]  # (N, num_classes)

        # Best class per detection
        class_ids = np.argmax(class_scores, axis=1)
        confidences = np.max(class_scores, axis=1)

        # ── Filter by confidence ─────────────────────
        mask = confidences > self.conf_threshold
        if not np.any(mask):
            return []

        cx = cx[mask]
        cy = cy[mask]
        w = w[mask]
        h = h[mask]
        confidences = confidences[mask]
        class_ids = class_ids[mask]

        # ── xywh → xyxy (trong letterbox space) ──────
        x1 = cx - w / 2
        y1 = cy - h / 2
        x2 = cx + w / 2
        y2 = cy + h / 2

        # ── Map back to original image coords ────────
        x1 = (x1 - pad_w) / ratio
        y1 = (y1 - pad_h) / ratio
        x2 = (x2 - pad_w) / ratio
        y2 = (y2 - pad_h) / ratio

        # Clip
        x1 = np.clip(x1, 0, orig_w)
        y1 = np.clip(y1, 0, orig_h)
        x2 = np.clip(x2, 0, orig_w)
        y2 = np.clip(y2, 0, orig_h)

        # ── NMS ──────────────────────────────────────
        boxes = np.stack([x1, y1, x2, y2], axis=1)
        indices = self._nms(boxes, confidences, self.iou_threshold)

        detections = []
        for i in indices:
            detections.append([
                x1[i], y1[i], x2[i], y2[i],
                float(confidences[i]),
                int(class_ids[i]),
            ])

        return detections

    # ─────────────────────────────────────────────────
    # NMS (numpy implementation)
    # ─────────────────────────────────────────────────

    @staticmethod
    def _nms(boxes, scores, iou_threshold):
        """
        Non-Maximum Suppression thuần numpy.

        Args:
            boxes:  (N, 4) array of [x1, y1, x2, y2]
            scores: (N,) confidence scores
            iou_threshold: IoU threshold

        Returns: list of kept indices
        """
        x1 = boxes[:, 0]
        y1 = boxes[:, 1]
        x2 = boxes[:, 2]
        y2 = boxes[:, 3]

        areas = (x2 - x1) * (y2 - y1)
        order = scores.argsort()[::-1]

        keep = []
        while order.size > 0:
            i = order[0]
            keep.append(i)

            if order.size == 1:
                break

            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])

            inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
            iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)

            inds = np.where(iou <= iou_threshold)[0]
            order = order[inds + 1]

        return keep


def cv2_resize(img, new_w, new_h):
    """Resize helper — import cv2 chỉ khi cần."""
    import cv2
    return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
