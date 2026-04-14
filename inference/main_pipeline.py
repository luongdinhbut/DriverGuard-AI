"""
Main Pipeline — Entry point duy nhất cho web/backend.

Hỗ trợ:
- process_frame(frame) → FrameResult         (single frame, concurrent)
- process_batch(frames) → list[FrameResult]   (batch, YOLO batched)

Concurrent execution: YOLO / Face / Hand chạy song song bằng ThreadPoolExecutor,
giảm latency từ sequential (A + B + C) xuống ~max(A, B, C).
"""

import time
import numpy as np
from dataclasses import dataclass
from typing import Optional, Tuple, List
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor

from inference.phone_detector import PhoneDetector
from inference.face_analyzer import FaceAnalyzer
from inference.hand_analyzer import HandAnalyzer
from inference.feature_builder import build_features
from inference.risk_engine import classify
from inference.temporal_filter import TemporalFilter
from inference.dynamic_batcher import LatencyBreakdown, _timed
from inference.calibration import (
    CalibrationData, load_calibration, save_calibration
)
from inference.config import (
    CALIBRATION_PATH, AUTO_CALIBRATE_FRAMES, AUTO_CALIBRATE_MIN_SAMPLES
)


@dataclass
class FrameResult:
    # --- Core output ---
    risk_level: int
    risk_label: str
    severity: float
    should_alert: bool
    alert_message: str
    duration_seconds: float

    # --- Phone info ---
    phone_bbox: Optional[Tuple[int, int, int, int]]
    phone_conf: Optional[float]
    phone_held: bool
    phone_occluded: bool                               # True when hand-proxy fallback active

    # --- Head info ---
    head_looking_road: Optional[bool]
    head_yaw_score: Optional[float]
    head_pitch_score: Optional[float]

    # --- Face raw data (for overlay) ---
    face_center: Optional[Tuple[int, int]]             # (x, y) pixel
    face_left_ear: Optional[Tuple[int, int]]           # (x, y) pixel
    face_right_ear: Optional[Tuple[int, int]]          # (x, y) pixel

    # --- Hands raw data (for overlay) ---
    hands_info: List[dict]   # [{"center": (x,y), "bbox": (x1,y1,x2,y2), "label": str}]

    # --- Debug ---
    raw_risk_level: int
    behavior_label: str
    face_detected: bool
    hands_detected: int

    # --- Meta ---
    fps: float
    timestamp: str

    # --- Latency (optional) ---
    latency: Optional[LatencyBreakdown] = None


class PhoneUsageDetector:
    """
    Pipeline chính. Gọi process_frame() cho từng frame.
    Tự động chạy concurrent (YOLO + Face + Hand song song).
    """

    def __init__(self, model_path: str, enable_concurrent: bool = True):
        self._phone_det = PhoneDetector(model_path)
        self._face_an = FaceAnalyzer()
        self._hand_an = HandAnalyzer()
        self._temporal = TemporalFilter()
        self._prev_ts = None
        self._fps = 0.0
        self._enable_concurrent = enable_concurrent

        if enable_concurrent:
            self._executor = ThreadPoolExecutor(max_workers=3)
        else:
            self._executor = None

        # ── Calibration ───────────────────────────────
        self._calibration = load_calibration(CALIBRATION_PATH)
        self._auto_cal_samples = []       # used only during auto-calibrate
        self._auto_cal_done = False

        if self._calibration is None:
            print("[Pipeline] No calibration.json found.")
            print(f"  Auto-calibrating on first {AUTO_CALIBRATE_FRAMES} frames.")
            print("  For better accuracy run: python calibrate.py --source 0")

    def _try_auto_calibrate(self, face_data: dict | None) -> None:
        """Collect samples during first N frames for auto-calibration."""
        if self._auto_cal_done:
            return
        if face_data is None:
            return

        self._auto_cal_samples.append({
            "yaw":   face_data["yaw_score"],
            "pitch": face_data["pitch_score"],
        })

        if len(self._auto_cal_samples) >= AUTO_CALIBRATE_FRAMES:
            yaws    = [s["yaw"]   for s in self._auto_cal_samples]
            pitches = [s["pitch"] for s in self._auto_cal_samples]

            if len(yaws) >= AUTO_CALIBRATE_MIN_SAMPLES:
                data = CalibrationData(
                    yaw_baseline   = float(np.mean(yaws)),
                    pitch_baseline = float(np.mean(pitches)),
                    sample_count   = len(yaws),
                    method         = "auto",
                    timestamp      = datetime.now(tz=timezone.utc).isoformat(),
                )
                self._calibration = data
                save_calibration(data, CALIBRATION_PATH)
                print("[Pipeline] Auto-calibration complete.")
            else:
                print("[Pipeline] Auto-calibration failed - not enough face samples.")
                print("  Running without calibration.")

            self._auto_cal_done = True

    def process_frame(self, frame: np.ndarray) -> FrameResult:
        """
        Xử lý 1 frame BGR.
        Chạy YOLO / Face / Hand concurrent, rồi Feature → Risk → Temporal.
        """
        ts_now = time.time()
        t_total_start = time.perf_counter()

        # FPS
        if self._prev_ts:
            self._fps = 1.0 / max(ts_now - self._prev_ts, 1e-6)
        self._prev_ts = ts_now

        # Convert BGR → RGB
        frame_rgb = frame[:, :, ::-1].copy()

        # ── Detect (concurrent hoặc sequential) ──────
        if self._enable_concurrent and self._executor:
            phone_future = self._executor.submit(_timed, self._phone_det.detect, frame)
            face_future = self._executor.submit(_timed, self._face_an.analyze, frame_rgb)
            hands_future = self._executor.submit(_timed, self._hand_an.analyze, frame_rgb)

            phone_result, yolo_ms = phone_future.result()
            face_data, face_ms = face_future.result()
            hands_data, hand_ms = hands_future.result()
        else:
            phone_result, yolo_ms = _timed(self._phone_det.detect, frame)
            face_data, face_ms = _timed(self._face_an.analyze, frame_rgb)
            hands_data, hand_ms = _timed(self._hand_an.analyze, frame_rgb)

        # ── Auto-calibrate if needed ───────────────────
        if not self._auto_cal_done and self._calibration is None:
            self._try_auto_calibrate(face_data)

        # ── Feature (with calibration) ─────────────────
        features, feature_ms = _timed(
            build_features, phone_result, face_data, hands_data,
            frame.shape, self._calibration
        )

        # ── Risk (per-frame) ──────────────────────────
        risk_out, risk_ms = _timed(classify, features)

        # ── Temporal ──────────────────────────────────
        temporal_out, temporal_ms = _timed(
            self._temporal.update,
            raw_risk_level=risk_out["raw_risk_level"],
            risk_label=risk_out["risk_label"],
            base_severity=risk_out["base_severity"],
            phone_held=features["phone_held"],
            head_looking_road=features["head_looking_road"],
            timestamp=ts_now,
        )

        total_ms = (time.perf_counter() - t_total_start) * 1000

        latency = LatencyBreakdown(
            yolo_ms=yolo_ms,
            face_ms=face_ms,
            hand_ms=hand_ms,
            feature_ms=feature_ms,
            risk_ms=risk_ms,
            temporal_ms=temporal_ms,
            total_ms=total_ms,
            batch_size=1,
        )

        return FrameResult(
            risk_level=temporal_out["risk_level"],
            risk_label=temporal_out["risk_label"],
            severity=temporal_out["severity"],
            should_alert=temporal_out["should_alert"],
            alert_message=temporal_out["alert_message"],
            duration_seconds=temporal_out["duration_seconds"],

            phone_bbox=phone_result["bbox"],
            phone_conf=phone_result["conf"],
            phone_held=features["phone_held"],
            phone_occluded=features.get("phone_occluded", False),

            head_looking_road=features["head_looking_road"],
            head_yaw_score=features["yaw_score"],
            head_pitch_score=features["pitch_score"],

            face_center=face_data["face_center"] if face_data else None,
            face_left_ear=face_data["left_ear"] if face_data else None,
            face_right_ear=face_data["right_ear"] if face_data else None,

            hands_info=hands_data if hands_data else [],

            raw_risk_level=risk_out["raw_risk_level"],
            behavior_label=risk_out["behavior_label"],
            face_detected=face_data is not None,
            hands_detected=len(hands_data),

            fps=round(self._fps, 1),
            timestamp=datetime.fromtimestamp(ts_now, tz=timezone.utc).isoformat(),
            latency=latency,
        )

    def process_batch(self, frames: list[np.ndarray]) -> list[FrameResult]:
        """
        Batch processing: YOLO chạy batch, Face/Hand chạy per-frame concurrent.
        Tối ưu GPU utilization cho YOLO.

        Input:  list of BGR numpy arrays
        Output: list of FrameResult
        """
        if not frames:
            return []

        ts_now = time.time()
        t_total_start = time.perf_counter()

        # ── 1. YOLO batch inference ───────────────────
        phone_results, yolo_total_ms = _timed(self._phone_det.detect_batch, frames)
        yolo_per_frame = yolo_total_ms / len(frames)

        # ── 2. Face + Hand per-frame (concurrent) ────
        results = []
        for i, frame in enumerate(frames):
            frame_rgb = frame[:, :, ::-1].copy()

            if self._enable_concurrent and self._executor:
                face_future = self._executor.submit(_timed, self._face_an.analyze, frame_rgb)
                hands_future = self._executor.submit(_timed, self._hand_an.analyze, frame_rgb)
                face_data, face_ms = face_future.result()
                hands_data, hand_ms = hands_future.result()
            else:
                face_data, face_ms = _timed(self._face_an.analyze, frame_rgb)
                hands_data, hand_ms = _timed(self._hand_an.analyze, frame_rgb)

            # Feature (with calibration)
            features, feature_ms = _timed(
                build_features, phone_results[i], face_data, hands_data,
                frame.shape, self._calibration
            )

            # Risk
            risk_out, risk_ms = _timed(classify, features)

            # FPS update
            if self._prev_ts:
                self._fps = 1.0 / max(ts_now - self._prev_ts, 1e-6)
            self._prev_ts = ts_now

            # Temporal
            temporal_out, temporal_ms = _timed(
                self._temporal.update,
                raw_risk_level=risk_out["raw_risk_level"],
                risk_label=risk_out["risk_label"],
                base_severity=risk_out["base_severity"],
                phone_held=features["phone_held"],
                head_looking_road=features["head_looking_road"],
                timestamp=ts_now + i * 0.033,  # offset nhỏ để temporal filter hoạt động
            )

            total_ms = (time.perf_counter() - t_total_start) * 1000

            latency = LatencyBreakdown(
                yolo_ms=yolo_per_frame,
                face_ms=face_ms,
                hand_ms=hand_ms,
                feature_ms=feature_ms,
                risk_ms=risk_ms,
                temporal_ms=temporal_ms,
                total_ms=total_ms / len(frames),
                batch_size=len(frames),
            )

            results.append(FrameResult(
                risk_level=temporal_out["risk_level"],
                risk_label=temporal_out["risk_label"],
                severity=temporal_out["severity"],
                should_alert=temporal_out["should_alert"],
                alert_message=temporal_out["alert_message"],
                duration_seconds=temporal_out["duration_seconds"],

                phone_bbox=phone_results[i]["bbox"],
                phone_conf=phone_results[i]["conf"],
                phone_held=features["phone_held"],
                phone_occluded=features.get("phone_occluded", False),

                head_looking_road=features["head_looking_road"],
                head_yaw_score=features["yaw_score"],
                head_pitch_score=features["pitch_score"],

                face_center=face_data["face_center"] if face_data else None,
                face_left_ear=face_data["left_ear"] if face_data else None,
                face_right_ear=face_data["right_ear"] if face_data else None,

                hands_info=hands_data if hands_data else [],

                raw_risk_level=risk_out["raw_risk_level"],
                behavior_label=risk_out["behavior_label"],
                face_detected=face_data is not None,
                hands_detected=len(hands_data),

                fps=round(self._fps, 1),
                timestamp=datetime.fromtimestamp(
                    ts_now + i * 0.033, tz=timezone.utc
                ).isoformat(),
                latency=latency,
            ))

        return results

    def shutdown(self):
        """Giải phóng resources."""
        if self._executor:
            self._executor.shutdown(wait=False)
