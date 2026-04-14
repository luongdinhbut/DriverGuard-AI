"""
Dynamic Batching Module
=======================
Tối ưu throughput bằng cách:
1. Chạy YOLO, FaceAnalyzer, HandAnalyzer song song trên mỗi frame (concurrent)
2. Gom nhiều frame thành batch cho YOLO (batch inference)
3. Tự điều chỉnh batch_size dựa trên latency thực tế (adaptive)

Đảm bảo real-time: target < 33ms/frame (30 FPS).
"""

import time
import threading
import queue
from concurrent.futures import ThreadPoolExecutor, Future
from dataclasses import dataclass, field
from typing import Optional, Callable
import numpy as np


# ─────────────────────────────────────────────────────
# 1. Latency Tracker — đo thời gian từng component
# ─────────────────────────────────────────────────────
@dataclass
class LatencyBreakdown:
    """Thời gian xử lý (ms) của từng component trong 1 frame."""
    yolo_ms: float = 0.0
    face_ms: float = 0.0
    hand_ms: float = 0.0
    feature_ms: float = 0.0
    risk_ms: float = 0.0
    temporal_ms: float = 0.0
    total_ms: float = 0.0
    batch_size: int = 1

    def to_dict(self) -> dict:
        return {
            "yolo_ms": round(self.yolo_ms, 2),
            "face_ms": round(self.face_ms, 2),
            "hand_ms": round(self.hand_ms, 2),
            "feature_ms": round(self.feature_ms, 2),
            "risk_ms": round(self.risk_ms, 2),
            "temporal_ms": round(self.temporal_ms, 2),
            "total_ms": round(self.total_ms, 2),
            "batch_size": self.batch_size,
        }


def _timed(fn, *args, **kwargs):
    """Chạy function, trả (result, elapsed_ms)."""
    t0 = time.perf_counter()
    result = fn(*args, **kwargs)
    elapsed = (time.perf_counter() - t0) * 1000
    return result, elapsed


# ─────────────────────────────────────────────────────
# 2. Concurrent Frame Processor
#    Chạy YOLO / Face / Hand song song cho 1 frame
# ─────────────────────────────────────────────────────
class ConcurrentFrameProcessor:
    """
    Chạy 3 detector (YOLO, Face, Hand) song song bằng ThreadPoolExecutor.
    Giảm latency từ sequential (A + B + C) xuống max(A, B, C).
    """

    def __init__(self, phone_detector, face_analyzer, hand_analyzer, max_workers: int = 3):
        self._phone_det = phone_detector
        self._face_an = face_analyzer
        self._hand_an = hand_analyzer
        self._executor = ThreadPoolExecutor(max_workers=max_workers)

    def run(self, frame_bgr: np.ndarray, frame_rgb: np.ndarray) -> tuple:
        """
        Chạy song song 3 detector.
        Returns: (phone_result, face_data, hands_data, latency_dict)
        """
        # Submit tất cả task song song
        phone_future = self._executor.submit(_timed, self._phone_det.detect, frame_bgr)
        face_future = self._executor.submit(_timed, self._face_an.analyze, frame_rgb)
        hands_future = self._executor.submit(_timed, self._hand_an.analyze, frame_rgb)

        # Thu kết quả
        phone_result, yolo_ms = phone_future.result()
        face_data, face_ms = face_future.result()
        hands_data, hand_ms = hands_future.result()

        return phone_result, face_data, hands_data, {
            "yolo_ms": yolo_ms,
            "face_ms": face_ms,
            "hand_ms": hand_ms,
        }

    def run_batch_yolo(self, frames_bgr: list[np.ndarray]) -> tuple:
        """
        Chạy YOLO batch inference trên nhiều frame.
        Returns: (list[phone_result], elapsed_ms)
        """
        t0 = time.perf_counter()
        batch_results = self._phone_det.detect_batch(frames_bgr)
        elapsed = (time.perf_counter() - t0) * 1000
        return batch_results, elapsed

    def shutdown(self):
        self._executor.shutdown(wait=False)


# ─────────────────────────────────────────────────────
# 3. Adaptive Batch Sizer
#    Tự điều chỉnh batch_size dựa trên latency
# ─────────────────────────────────────────────────────
class AdaptiveBatchSizer:
    """
    Tự động điều chỉnh batch_size để giữ latency < target.

    Logic:
    - Nếu avg_latency < target * 0.7  → tăng batch_size (tận dụng GPU)
    - Nếu avg_latency > target * 0.9  → giảm batch_size (giảm delay)
    - Giữ nguyên nếu trong khoảng tốt
    """

    def __init__(self, min_batch: int = 1, max_batch: int = 8,
                 target_ms: float = 33.0, window_size: int = 30):
        self.min_batch = min_batch
        self.max_batch = max_batch
        self.target_ms = target_ms
        self._window_size = window_size
        self._latencies = []
        self._current_batch_size = 1

    @property
    def batch_size(self) -> int:
        return self._current_batch_size

    def update(self, latency_ms: float):
        """Cập nhật latency mới và điều chỉnh batch_size."""
        self._latencies.append(latency_ms)
        if len(self._latencies) > self._window_size:
            self._latencies = self._latencies[-self._window_size:]

        avg = sum(self._latencies) / len(self._latencies)

        if avg < self.target_ms * 0.7 and self._current_batch_size < self.max_batch:
            self._current_batch_size += 1
        elif avg > self.target_ms * 0.9 and self._current_batch_size > self.min_batch:
            self._current_batch_size -= 1

    def reset(self):
        self._latencies.clear()
        self._current_batch_size = 1


# ─────────────────────────────────────────────────────
# 4. Dynamic Batch Stream Processor
#    Xử lý video stream với dynamic batching
# ─────────────────────────────────────────────────────
@dataclass
class BatchFrameEntry:
    """Một entry trong batch queue."""
    frame: np.ndarray
    timestamp: float
    future: Future = field(default_factory=Future)


class DynamicBatchStreamProcessor:
    """
    Xử lý video stream bằng dynamic batching.

    Flow:
    1. Caller gọi submit_frame(frame) → nhận Future[FrameResult]
    2. Worker thread gom frame vào batch
    3. Khi batch đủ size hoặc timeout → xử lý batch
    4. Future được resolve với FrameResult

    Usage:
        processor = DynamicBatchStreamProcessor(detector)
        processor.start()

        for frame in video_frames:
            future = processor.submit_frame(frame)
            result = future.result()  # blocking, hoặc dùng callback

        processor.stop()
    """

    def __init__(self, detector, max_batch_size: int = 4,
                 max_wait_ms: float = 15.0, target_fps: float = 30.0):
        """
        Args:
            detector: PhoneUsageDetector instance
            max_batch_size: batch tối đa
            max_wait_ms: chờ tối đa trước khi xử lý batch chưa đầy
            target_fps: FPS target để adaptive sizing
        """
        self._detector = detector
        self._max_batch_size = max_batch_size
        self._max_wait_sec = max_wait_ms / 1000.0
        self._queue = queue.Queue()
        self._running = False
        self._worker_thread = None
        self._adaptive = AdaptiveBatchSizer(
            min_batch=1,
            max_batch=max_batch_size,
            target_ms=1000.0 / target_fps,
        )

    def start(self):
        """Bắt đầu worker thread."""
        self._running = True
        self._worker_thread = threading.Thread(target=self._worker_loop, daemon=True)
        self._worker_thread.start()

    def stop(self):
        """Dừng worker thread."""
        self._running = False
        if self._worker_thread:
            self._worker_thread.join(timeout=2.0)

    def submit_frame(self, frame: np.ndarray) -> Future:
        """
        Submit frame để xử lý. Non-blocking.
        Returns: Future chứa FrameResult khi xong.
        """
        entry = BatchFrameEntry(
            frame=frame,
            timestamp=time.time(),
            future=Future(),
        )
        self._queue.put(entry)
        return entry.future

    def _worker_loop(self):
        """Worker thread: gom frame và xử lý batch."""
        while self._running:
            batch = self._collect_batch()
            if not batch:
                continue

            try:
                self._process_batch(batch)
            except Exception as e:
                for entry in batch:
                    if not entry.future.done():
                        entry.future.set_exception(e)

    def _collect_batch(self) -> list:
        """Gom frame từ queue, tối đa batch_size hoặc timeout."""
        batch = []
        target_size = self._adaptive.batch_size

        try:
            # Chờ frame đầu tiên (blocking)
            first = self._queue.get(timeout=0.1)
            batch.append(first)
        except queue.Empty:
            return []

        # Gom thêm frame (non-blocking, có timeout)
        deadline = time.time() + self._max_wait_sec
        while len(batch) < target_size and time.time() < deadline:
            try:
                remaining = max(0.001, deadline - time.time())
                entry = self._queue.get(timeout=remaining)
                batch.append(entry)
            except queue.Empty:
                break

        return batch

    def _process_batch(self, batch: list):
        """Xử lý một batch frame."""
        t0 = time.perf_counter()

        for entry in batch:
            try:
                result = self._detector.process_frame(entry.frame)
                entry.future.set_result(result)
            except Exception as e:
                entry.future.set_exception(e)

        elapsed = (time.perf_counter() - t0) * 1000
        per_frame = elapsed / len(batch)
        self._adaptive.update(per_frame)
