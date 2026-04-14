from collections import deque, Counter
from inference.config import (
    SMOOTHING_WINDOW_SEC,
    SMOOTHING_TRIGGER_RATIO,
    CONSECUTIVE_MISS_THRESHOLD,
    DURATION_GENTLE_SEC,
    DURATION_WARNING_SEC,
    DURATION_CRITICAL_SEC,
    ALERT_COOLDOWN_SEC,
)


class TemporalFilter:
    def __init__(self):
        """Khởi tạo buffer và state."""
        self._buffer = deque()  # list frame entries trong cửa sổ
        self._held_start = None  # time.time() khi bắt đầu phone_held
        self._last_alert_t = 0.0  # time.time() của alert gần nhất
        self._last_label = "safe"

    def update(
        self,
        raw_risk_level: int,
        risk_label: str,
        base_severity: float,
        phone_held: bool,
        head_looking_road: bool | None,
        timestamp: float,
    ) -> dict:
        """
        Output: {
            "risk_level":       int,
            "risk_label":       str,
            "severity":         float,
            "duration_seconds": float,
            "should_alert":     bool,
            "alert_message":    str,
        }
        """
        ts = timestamp

        # ── 1. Cập nhật buffer ────────────────────────
        self._buffer.append({
            "ts": ts,
            "risk_level": raw_risk_level,
            "risk_label": risk_label,
            "phone_held": phone_held,
            "phone_bbox_present": raw_risk_level > 0,   # Fix C: track for fast-drop
        })
        cutoff = ts - SMOOTHING_WINDOW_SEC
        while self._buffer and self._buffer[0]["ts"] < cutoff:
            self._buffer.popleft()

        # ── 2. Temporal smoothing ─────────────────────
        total = len(self._buffer)
        high_risk_count = sum(1 for e in self._buffer if e["risk_level"] >= 2)
        high_risk_ratio = high_risk_count / (total + 1e-6)

        # Label chiếm đa số
        label_counts = Counter(e["risk_label"] for e in self._buffer)
        stable_label = label_counts.most_common(1)[0][0]

        # Nếu chưa đủ ratio nguy hiểm → giữ level thấp
        if high_risk_ratio >= SMOOTHING_TRIGGER_RATIO:
            stable_level = raw_risk_level
        else:
            stable_level = min(raw_risk_level, 1)

        # Sync label with level to avoid mismatch
        if stable_level == 0:
            stable_label = "safe"
        elif stable_level == 1:
            stable_label = "phone_visible"

        # ── Fix C: Fast-drop on confirmed phone absence ──
        # If recent consecutive frames all have risk=0, force drop immediately
        recent = list(self._buffer)[-CONSECUTIVE_MISS_THRESHOLD:]
        no_phone_streak = sum(
            1 for e in recent if not e.get("phone_bbox_present", True)
        )
        if no_phone_streak >= CONSECUTIVE_MISS_THRESHOLD:
            stable_level = 0
            stable_label = "safe"
            self._held_start = None      # reset duration
            self._last_alert_t = 0.0     # reset cooldown

        # ── 3. Duration tracking ──────────────────────
        if phone_held:
            if self._held_start is None:
                self._held_start = ts
            duration = ts - self._held_start
        else:
            self._held_start = None
            duration = 0.0

        # ── 4. Severity theo duration ─────────────────
        if duration >= DURATION_CRITICAL_SEC:
            severity = min(base_severity + 0.15, 1.0)
        elif duration >= DURATION_WARNING_SEC:
            severity = min(base_severity + 0.10, 1.0)
        elif duration >= DURATION_GENTLE_SEC:
            severity = min(base_severity + 0.05, 1.0)
        else:
            severity = base_severity

        # ── 5. Alert decision ─────────────────────────
        # Điều kiện cơ bản
        base_alert = stable_level >= 2 and duration >= DURATION_GENTLE_SEC

        # Bypass cooldown nếu texting (level 4)
        cooldown_ok = (
            stable_level == 4
            or (ts - self._last_alert_t) >= ALERT_COOLDOWN_SEC
        )

        should_alert = base_alert and cooldown_ok

        if should_alert:
            self._last_alert_t = ts

        # Reset cooldown nếu risk xuống 0
        if stable_level == 0:
            self._last_alert_t = 0.0

        # ── 6. Alert message ──────────────────────────
        alert_message = _build_message(stable_label, duration, stable_level)

        self._last_label = stable_label

        return {
            "risk_level": stable_level,
            "risk_label": stable_label,
            "severity": round(severity, 3),
            "duration_seconds": round(duration, 2),
            "should_alert": should_alert,
            "alert_message": alert_message,
        }


def _build_message(label: str, duration: float, level: int) -> str:
    base = {
        "safe":          "",
        "phone_visible": "Phone detected in vehicle.",
        "holding":       "Driver is holding a phone.",
        "calling":       "Driver is on a phone call!",
        "distracted":    "Driver is distracted by phone!",
        "texting":       "DANGER: Driver is texting!",
    }.get(label, "")

    if duration >= DURATION_CRITICAL_SEC:
        base += f" ({int(duration)}s elapsed — critical)"
    elif duration >= DURATION_WARNING_SEC:
        base += f" ({int(duration)}s elapsed)"

    return base.strip()
