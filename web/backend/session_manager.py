"""
Session Manager — Quản lý phiên giám sát.

Chức năng:
- Bắt đầu / dừng phiên giám sát
- Ghi violation khi có alert
- Auto-screenshot khi vi phạm
- Tính toán thống kê phiên
"""

import os
import time
import cv2
import numpy as np
from datetime import datetime, timezone
from typing import Optional

from web.backend.models import (
    Session, Violation, RiskTimelineEntry,
    create_tables, get_session_factory
)


SCREENSHOT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "screenshots")


class SessionManager:
    """Quản lý phiên giám sát driver."""

    def __init__(self):
        self._SessionFactory = get_session_factory()
        self._current_session_id: Optional[int] = None
        self._frame_count = 0
        self._risk_sum = 0.0
        self._max_risk = 0
        self._violation_count = 0
        self._start_time: Optional[float] = None

        # Timeline sampling
        self._last_timeline_save = 0.0
        self._timeline_interval = 1.0  # lưu mỗi 1 giây

        # Ensure screenshot dir exists
        os.makedirs(SCREENSHOT_DIR, exist_ok=True)

    @property
    def is_active(self) -> bool:
        return self._current_session_id is not None

    @property
    def current_session_id(self) -> Optional[int]:
        return self._current_session_id

    def start_session(self, source_type: str = "webcam", source_path: str = None) -> dict:
        """Bắt đầu phiên giám sát mới."""
        if self._current_session_id is not None:
            self.stop_session()

        db = self._SessionFactory()
        try:
            session = Session(
                source_type=source_type,
                source_path=source_path,
                is_active=True,
            )
            db.add(session)
            db.commit()
            db.refresh(session)

            self._current_session_id = session.id
            self._frame_count = 0
            self._risk_sum = 0.0
            self._max_risk = 0
            self._violation_count = 0
            self._start_time = time.time()
            self._last_timeline_save = 0.0

            print(f"[Session] Started session #{session.id}")
            return session.to_dict()
        finally:
            db.close()

    def stop_session(self) -> Optional[dict]:
        """Dừng phiên giám sát hiện tại, tính toán thống kê."""
        if self._current_session_id is None:
            return None

        db = self._SessionFactory()
        try:
            session = db.query(Session).filter(Session.id == self._current_session_id).first()
            if session is None:
                self._current_session_id = None
                return None

            # Update summary
            session.ended_at = datetime.now(timezone.utc)
            session.is_active = False
            session.total_frames = self._frame_count
            session.total_violations = self._violation_count
            session.max_risk_level = self._max_risk

            if self._frame_count > 0:
                session.avg_risk_level = self._risk_sum / self._frame_count
            else:
                session.avg_risk_level = 0.0

            # Safety score: 100 - penalty
            # penalty based on avg risk and violations
            if self._start_time:
                session.total_duration_sec = time.time() - self._start_time
            penalty = min(100, (session.avg_risk_level * 15) + (self._violation_count * 5))
            session.safety_score = max(0, 100 - penalty)

            db.commit()
            db.refresh(session)
            result = session.to_dict()

            print(f"[Session] Stopped session #{session.id}. "
                  f"Safety: {session.safety_score:.1f}%, "
                  f"Violations: {self._violation_count}")

            self._current_session_id = None
            return result
        finally:
            db.close()

    def record_frame(self, risk_level: int, severity: float, fps: float):
        """Ghi nhận frame result vào thống kê + timeline."""
        if self._current_session_id is None:
            return

        self._frame_count += 1
        self._risk_sum += risk_level
        if risk_level > self._max_risk:
            self._max_risk = risk_level

        # Save timeline entry (sampled)
        now = time.time()
        if now - self._last_timeline_save >= self._timeline_interval:
            self._last_timeline_save = now
            db = self._SessionFactory()
            try:
                entry = RiskTimelineEntry(
                    session_id=self._current_session_id,
                    risk_level=risk_level,
                    severity=severity,
                    fps=fps,
                )
                db.add(entry)
                db.commit()
            finally:
                db.close()

    def record_violation(
        self,
        risk_level: int,
        risk_label: str,
        severity: float,
        alert_message: str,
        duration_seconds: float,
        phone_held: bool,
        head_looking_road: bool,
        frame: Optional[np.ndarray] = None,
    ) -> Optional[dict]:
        """Ghi violation + auto-screenshot."""
        if self._current_session_id is None:
            return None

        self._violation_count += 1

        # Auto-screenshot
        screenshot_path = None
        if frame is not None:
            timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"session{self._current_session_id}_{timestamp_str}_risk{risk_level}.jpg"
            screenshot_path = os.path.join(SCREENSHOT_DIR, filename)
            try:
                cv2.imwrite(screenshot_path, frame)
            except Exception as e:
                print(f"[Session] Screenshot failed: {e}")
                screenshot_path = None

        db = self._SessionFactory()
        try:
            violation = Violation(
                session_id=self._current_session_id,
                risk_level=risk_level,
                risk_label=risk_label,
                severity=severity,
                alert_message=alert_message,
                duration_seconds=duration_seconds,
                phone_held=phone_held,
                head_looking_road=head_looking_road,
                screenshot_path=screenshot_path,
            )
            db.add(violation)
            db.commit()
            db.refresh(violation)

            print(f"[Session] Violation #{violation.id}: {risk_label} (level={risk_level})")
            return violation.to_dict()
        finally:
            db.close()

    def get_current_session(self) -> Optional[dict]:
        """Lấy thông tin phiên hiện tại."""
        if self._current_session_id is None:
            return None

        db = self._SessionFactory()
        try:
            session = db.query(Session).filter(Session.id == self._current_session_id).first()
            if session:
                result = session.to_dict()
                # Add live stats
                result["live_frame_count"] = self._frame_count
                result["live_violation_count"] = self._violation_count
                result["live_max_risk"] = self._max_risk
                if self._frame_count > 0:
                    result["live_avg_risk"] = round(self._risk_sum / self._frame_count, 2)
                else:
                    result["live_avg_risk"] = 0.0
                if self._start_time:
                    result["live_duration_sec"] = round(time.time() - self._start_time, 1)
                return result
            return None
        finally:
            db.close()

    def get_all_sessions(self) -> list:
        """Lấy danh sách tất cả phiên (mới nhất trước)."""
        db = self._SessionFactory()
        try:
            sessions = db.query(Session).order_by(Session.id.desc()).all()
            return [s.to_dict() for s in sessions]
        finally:
            db.close()

    def get_session_stats(self, session_id: int) -> Optional[dict]:
        """Lấy thống kê chi tiết một phiên."""
        db = self._SessionFactory()
        try:
            session = db.query(Session).filter(Session.id == session_id).first()
            if session is None:
                return None

            violations = (
                db.query(Violation)
                .filter(Violation.session_id == session_id)
                .order_by(Violation.timestamp.asc())
                .all()
            )

            timeline = (
                db.query(RiskTimelineEntry)
                .filter(RiskTimelineEntry.session_id == session_id)
                .order_by(RiskTimelineEntry.timestamp.asc())
                .all()
            )

            # Behavior distribution
            behavior_counts = {}
            for v in violations:
                label = v.risk_label
                behavior_counts[label] = behavior_counts.get(label, 0) + 1

            # Timeline data for charts
            timeline_data = [
                {
                    "timestamp": e.timestamp.isoformat() if e.timestamp else None,
                    "risk_level": e.risk_level,
                    "severity": round(e.severity, 2),
                    "fps": round(e.fps, 1),
                }
                for e in timeline
            ]

            return {
                "session": session.to_dict(),
                "violations": [v.to_dict() for v in violations],
                "timeline": timeline_data,
                "behavior_distribution": behavior_counts,
                "summary": {
                    "total_violations": len(violations),
                    "avg_severity": round(
                        sum(v.severity for v in violations) / max(len(violations), 1), 2
                    ),
                    "max_duration": round(
                        max((v.duration_seconds for v in violations), default=0), 1
                    ),
                    "most_common_violation": (
                        max(behavior_counts, key=behavior_counts.get)
                        if behavior_counts else "none"
                    ),
                },
            }
        finally:
            db.close()
