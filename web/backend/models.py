"""
SQLAlchemy Models — SQLite database cho lịch sử giám sát.

Tables:
- Session: phiên giám sát (start/stop)
- Violation: vi phạm trong phiên (ảnh chụp, loại, thời lượng)
"""

from datetime import datetime, timezone
from sqlalchemy import (
    Column, Integer, String, Float, Boolean, DateTime, Text,
    ForeignKey, create_engine
)
from sqlalchemy.orm import declarative_base, relationship, sessionmaker

DATABASE_URL = "sqlite+aiosqlite:///./web/monitoring.db"
SYNC_DATABASE_URL = "sqlite:///./web/monitoring.db"

Base = declarative_base()


class Session(Base):
    """Phiên giám sát."""
    __tablename__ = "sessions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    started_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    ended_at = Column(DateTime, nullable=True)
    is_active = Column(Boolean, default=True)

    # Source info
    source_type = Column(String(20), default="webcam")  # "webcam" | "video"
    source_path = Column(String(500), nullable=True)

    # Summary stats (updated on stop)
    total_frames = Column(Integer, default=0)
    total_violations = Column(Integer, default=0)
    avg_risk_level = Column(Float, default=0.0)
    max_risk_level = Column(Integer, default=0)
    safety_score = Column(Float, default=100.0)  # 0-100
    total_duration_sec = Column(Float, default=0.0)

    # Relationships
    violations = relationship("Violation", back_populates="session", cascade="all, delete-orphan")
    risk_timeline = relationship("RiskTimelineEntry", back_populates="session", cascade="all, delete-orphan")

    def to_dict(self):
        return {
            "id": self.id,
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "ended_at": self.ended_at.isoformat() if self.ended_at else None,
            "is_active": self.is_active,
            "source_type": self.source_type,
            "source_path": self.source_path,
            "total_frames": self.total_frames,
            "total_violations": self.total_violations,
            "avg_risk_level": round(self.avg_risk_level, 2),
            "max_risk_level": self.max_risk_level,
            "safety_score": round(self.safety_score, 1),
            "total_duration_sec": round(self.total_duration_sec, 1),
        }


class Violation(Base):
    """Vi phạm trong phiên giám sát."""
    __tablename__ = "violations"

    id = Column(Integer, primary_key=True, autoincrement=True)
    session_id = Column(Integer, ForeignKey("sessions.id"), nullable=False)
    timestamp = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    risk_level = Column(Integer, nullable=False)
    risk_label = Column(String(50), nullable=False)
    severity = Column(Float, default=0.0)
    alert_message = Column(Text, nullable=True)
    duration_seconds = Column(Float, default=0.0)

    phone_held = Column(Boolean, default=False)
    head_looking_road = Column(Boolean, default=True)

    screenshot_path = Column(String(500), nullable=True)

    # Relationship
    session = relationship("Session", back_populates="violations")

    def to_dict(self):
        return {
            "id": self.id,
            "session_id": self.session_id,
            "timestamp": self.timestamp.isoformat() if self.timestamp else None,
            "risk_level": self.risk_level,
            "risk_label": self.risk_label,
            "severity": round(self.severity, 2),
            "alert_message": self.alert_message,
            "duration_seconds": round(self.duration_seconds, 1),
            "phone_held": self.phone_held,
            "head_looking_road": self.head_looking_road,
            "screenshot_path": self.screenshot_path,
        }


class RiskTimelineEntry(Base):
    """Timeline risk level cho biểu đồ."""
    __tablename__ = "risk_timeline"

    id = Column(Integer, primary_key=True, autoincrement=True)
    session_id = Column(Integer, ForeignKey("sessions.id"), nullable=False)
    timestamp = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    risk_level = Column(Integer, default=0)
    severity = Column(Float, default=0.0)
    fps = Column(Float, default=0.0)

    session = relationship("Session", back_populates="risk_timeline")


# ── Database setup ────────────────────────────────────
def get_sync_engine():
    """Tạo sync engine cho SQLAlchemy."""
    engine = create_engine(SYNC_DATABASE_URL, echo=False)
    return engine


def create_tables():
    """Tạo tất cả tables."""
    engine = get_sync_engine()
    Base.metadata.create_all(engine)
    return engine


def get_session_factory():
    """Tạo session factory."""
    engine = create_tables()
    return sessionmaker(bind=engine)
