"""
FastAPI Backend — Routes + WebSocket endpoint.

Endpoints:
- WebSocket /ws/monitor     → Stream frame_result real-time
- POST /api/session/start   → Bắt đầu phiên giám sát
- POST /api/session/stop    → Dừng phiên giám sát
- GET  /api/session/current → Trạng thái phiên hiện tại
- GET  /api/sessions        → Danh sách tất cả phiên
- GET  /api/session/{id}/stats → Thống kê chi tiết
- GET  /api/settings        → Cấu hình hiện tại
- PUT  /api/settings        → Cập nhật cấu hình
"""

import os
import sys
import json
import time
import asyncio
import base64
import cv2
import numpy as np
from pathlib import Path
from typing import Optional
from contextlib import asynccontextmanager

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException, Query
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

# ── Paths ─────────────────────────────────────────
ROOT_DIR = Path(__file__).resolve().parent.parent.parent  # FN/
sys.path.insert(0, str(ROOT_DIR))

from web.backend.camera import CameraHandler
from web.backend.session_manager import SessionManager

# ── Global State ──────────────────────────────────
camera = CameraHandler()
session_mgr = SessionManager()

# AI Pipeline (lazy init)
detector = None
stream_processor = None
use_gpu = False

# Settings
app_settings = {
    "model_path": "best.pt",
    "source": "testvideo2.mp4",  #
    "source_type": "video",     # "webcam" | "video"
    "use_gpu": True,
    "use_dynamic_batching": True,
    "max_batch_size": 8,
    "target_fps": 30,
    "jpeg_quality": 60,
}

# WebSocket connections
ws_clients: set[WebSocket] = set()

# Monitor loop
monitor_task: Optional[asyncio.Task] = None


def _init_detector():
    """Khởi tạo AI pipeline (lazy — chỉ khi cần)."""
    global detector, stream_processor, use_gpu

    model_path = str(ROOT_DIR / app_settings["model_path"])
    print(f"[App] Loading AI pipeline: {model_path}")

    from inference.main_pipeline import PhoneUsageDetector

    detector = PhoneUsageDetector(model_path=model_path)

    # Check GPU
    try:
        import torch
        use_gpu = torch.cuda.is_available()
        if use_gpu:
            print(f"[App] GPU detected: {torch.cuda.get_device_name(0)}")
        else:
            print("[App] No GPU — running on CPU (slower)")
    except ImportError:
        use_gpu = False
        print("[App] PyTorch not available — CPU mode")

    # Dynamic batching (only with GPU)
    if use_gpu and app_settings["use_dynamic_batching"]:
        from inference.dynamic_batcher import DynamicBatchStreamProcessor
        stream_processor = DynamicBatchStreamProcessor(
            detector=detector,
            max_batch_size=app_settings["max_batch_size"],
            max_wait_ms=15.0,
            target_fps=app_settings["target_fps"],
        )
        stream_processor.start()
        print(f"[App] Dynamic batching ON (max_batch={app_settings['max_batch_size']})")
    else:
        stream_processor = None
        print("[App] Dynamic batching OFF — using process_frame() directly")


# ── Lifespan ──────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup / shutdown events."""
    print("[App] Starting up...")
    yield
    # Shutdown
    print("[App] Shutting down...")
    if monitor_task and not monitor_task.done():
        monitor_task.cancel()
    camera.stop()
    if stream_processor:
        stream_processor.stop()
    if detector:
        detector.shutdown()


# ── FastAPI App ───────────────────────────────────
app = FastAPI(
    title="Driver Monitoring System",
    description="Real-time driver phone usage detection",
    version="1.0.0",
    lifespan=lifespan,
)

# Serve frontend static files
FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

# Serve screenshots
SCREENSHOT_DIR = Path(__file__).resolve().parent.parent / "screenshots"
SCREENSHOT_DIR.mkdir(exist_ok=True)
app.mount("/screenshots", StaticFiles(directory=str(SCREENSHOT_DIR)), name="screenshots")


# ── Pydantic Models ───────────────────────────────
class StartSessionRequest(BaseModel):
    source: Optional[str] = None  # "0" for webcam, or video path
    source_type: Optional[str] = "video"  # "webcam" | "video"


class SettingsUpdate(BaseModel):
    model_path: Optional[str] = None
    source: Optional[str] = None
    source_type: Optional[str] = None
    use_gpu: Optional[bool] = None
    use_dynamic_batching: Optional[bool] = None
    max_batch_size: Optional[int] = None
    target_fps: Optional[int] = None
    jpeg_quality: Optional[int] = None


# ── Frontend Routes ───────────────────────────────
@app.get("/")
async def serve_index():
    """Serve landing page."""
    index_path = FRONTEND_DIR / "index.html"
    if index_path.exists():
        return FileResponse(str(index_path))
    return JSONResponse({"message": "Frontend not ready. Place index.html in web/frontend/"})


@app.get("/monitor")
async def serve_monitor():
    """Serve monitor page."""
    monitor_path = FRONTEND_DIR / "monitor.html"
    if monitor_path.exists():
        return FileResponse(str(monitor_path))
    return JSONResponse({"message": "monitor.html not found"})


@app.get("/history")
async def serve_history():
    """Serve history page."""
    history_path = FRONTEND_DIR / "history.html"
    if history_path.exists():
        return FileResponse(str(history_path))
    return JSONResponse({"message": "history.html not found"})


# ── REST API ──────────────────────────────────────
@app.post("/api/session/start")
async def start_session(req: StartSessionRequest = None):
    """Bắt đầu phiên giám sát mới."""
    global monitor_task

    if session_mgr.is_active:
        raise HTTPException(400, "A session is already active. Stop it first.")

    # Init AI pipeline if not ready
    if detector is None:
        _init_detector()

    # Determine source
    source = req.source if req and req.source else app_settings["source"]
    source_type = req.source_type if req and req.source_type else app_settings["source_type"]

    # Parse source
    if source_type == "webcam":
        cam_source = int(source) if source.isdigit() else 0
    else:
        cam_source = str(ROOT_DIR / source) if not os.path.isabs(source) else source

    # Start camera
    success = camera.start(cam_source)
    if not success:
        raise HTTPException(500, f"Failed to open camera source: {source}")

    # Start session in DB
    session_data = session_mgr.start_session(
        source_type=source_type,
        source_path=str(source),
    )

    # Start monitor loop
    if monitor_task and not monitor_task.done():
        monitor_task.cancel()
    monitor_task = asyncio.create_task(_monitor_loop())

    return {"status": "started", "session": session_data}


@app.post("/api/session/stop")
async def stop_session():
    """Dừng phiên giám sát."""
    global monitor_task

    if not session_mgr.is_active:
        raise HTTPException(400, "No active session.")

    # Stop monitor loop
    if monitor_task and not monitor_task.done():
        monitor_task.cancel()
        try:
            await monitor_task
        except asyncio.CancelledError:
            pass
        monitor_task = None

    # Stop camera
    camera.stop()

    # Stop session
    session_data = session_mgr.stop_session()

    return {"status": "stopped", "session": session_data}


@app.get("/api/session/current")
async def get_current_session():
    """Trạng thái phiên hiện tại."""
    data = session_mgr.get_current_session()
    if data is None:
        return {"status": "no_active_session", "session": None}
    return {"status": "active", "session": data}


@app.get("/api/sessions")
async def get_all_sessions():
    """Danh sách tất cả phiên."""
    sessions = session_mgr.get_all_sessions()
    return {"sessions": sessions, "total": len(sessions)}


@app.get("/api/session/{session_id}/stats")
async def get_session_stats(session_id: int):
    """Thống kê chi tiết một phiên."""
    stats = session_mgr.get_session_stats(session_id)
    if stats is None:
        raise HTTPException(404, f"Session #{session_id} not found")
    return stats


@app.get("/api/settings")
async def get_settings():
    """Lấy cấu hình hiện tại."""
    return {
        "settings": app_settings,
        "gpu_available": use_gpu,
        "pipeline_loaded": detector is not None,
    }


@app.put("/api/settings")
async def update_settings(update: SettingsUpdate):
    """Cập nhật cấu hình."""
    changes = {}
    for field, value in update.dict(exclude_unset=True).items():
        if value is not None and field in app_settings:
            old = app_settings[field]
            app_settings[field] = value
            changes[field] = {"old": old, "new": value}

    return {"status": "updated", "changes": changes}


# ── WebSocket ─────────────────────────────────────
@app.websocket("/ws/monitor")
async def websocket_monitor(websocket: WebSocket):
    """WebSocket endpoint cho real-time monitoring."""
    await websocket.accept()
    ws_clients.add(websocket)
    print(f"[WS] Client connected. Total: {len(ws_clients)}")

    try:
        while True:
            # Nhận messages từ client (nếu cần)
            data = await websocket.receive_text()
            msg = json.loads(data)

            if msg.get("type") == "ping":
                await websocket.send_json({"type": "pong"})

    except WebSocketDisconnect:
        pass
    except Exception as e:
        print(f"[WS] Error: {e}")
    finally:
        ws_clients.discard(websocket)
        print(f"[WS] Client disconnected. Total: {len(ws_clients)}")


async def _broadcast_to_clients(data: dict):
    """Gửi data đến tất cả WebSocket clients."""
    if not ws_clients:
        return

    dead_clients = set()
    message = json.dumps(data)

    for ws in ws_clients.copy():
        try:
            await ws.send_text(message)
        except Exception:
            dead_clients.add(ws)

    ws_clients.difference_update(dead_clients)


# ── Monitor Loop ──────────────────────────────────
async def _monitor_loop():
    """
    Main monitoring loop:
    1. Đọc frame từ camera
    2. Chạy AI pipeline
    3. Ghi kết quả vào session
    4. Broadcast qua WebSocket
    """
    print("[Monitor] Loop started")
    frame_interval = 1.0 / app_settings["target_fps"]

    try:
        while session_mgr.is_active:
            loop_start = time.time()

            # 1. Get frame
            frame = camera.get_frame()
            if frame is None:
                await asyncio.sleep(0.01)
                continue

            # 2. Run AI pipeline (in thread to not block event loop)
            result = await asyncio.get_event_loop().run_in_executor(
                None, _process_frame_sync, frame
            )

            if result is None:
                await asyncio.sleep(0.01)
                continue

            # Debug: log head pose values occasionally
            if session_mgr._frame_count % 30 == 0:
                print(f"[HeadPose] yaw={result.head_yaw_score}, pitch={result.head_pitch_score}, looking_road={result.head_looking_road}")

            # 3. Record to session
            session_mgr.record_frame(
                risk_level=result.risk_level,
                severity=result.severity,
                fps=result.fps,
            )

            # 4. Record violation if alert
            if result.should_alert:
                session_mgr.record_violation(
                    risk_level=result.risk_level,
                    risk_label=result.risk_label,
                    severity=result.severity,
                    alert_message=result.alert_message,
                    duration_seconds=result.duration_seconds,
                    phone_held=result.phone_held,
                    head_looking_road=result.head_looking_road if result.head_looking_road is not None else False,
                    frame=frame,
                )

            # 5. Encode frame as JPEG base64
            frame_with_overlay = _draw_overlay(frame, result)
            _, jpeg_buf = cv2.imencode(
                ".jpg", frame_with_overlay,
                [cv2.IMWRITE_JPEG_QUALITY, app_settings["jpeg_quality"]]
            )
            frame_b64 = base64.b64encode(jpeg_buf).decode("utf-8")

            # 6. Build WebSocket message
            ws_data = {
                "type": "frame_result",
                "data": {
                    "risk_level": result.risk_level,
                    "risk_label": result.risk_label,
                    "severity": round(result.severity, 2),
                    "should_alert": result.should_alert,
                    "alert_message": result.alert_message,
                    "phone_detected": result.phone_bbox is not None,
                    "phone_held": result.phone_held,
                    "head_looking_road": result.head_looking_road if result.head_looking_road is not None else False,
                    "duration_seconds": round(result.duration_seconds, 1),
                    "fps": result.fps,
                    "timestamp": result.timestamp,
                    "frame_base64": f"data:image/jpeg;base64,{frame_b64}",
                },
            }

            # 7. Broadcast
            await _broadcast_to_clients(ws_data)

            # 8. Throttle to target FPS
            elapsed = time.time() - loop_start
            sleep_time = max(0, frame_interval - elapsed)
            if sleep_time > 0:
                await asyncio.sleep(sleep_time)

    except asyncio.CancelledError:
        print("[Monitor] Loop cancelled")
    except Exception as e:
        print(f"[Monitor] Loop error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        print("[Monitor] Loop ended")


def _process_frame_sync(frame: np.ndarray):
    """Xử lý frame đồng bộ (chạy trong thread)."""
    global stream_processor, detector

    try:
        if stream_processor:
            future = stream_processor.submit_frame(frame)
            return future.result(timeout=5.0)
        elif detector:
            return detector.process_frame(frame)
        return None
    except Exception as e:
        print(f"[Pipeline] Error: {e}")
        return None


def _draw_overlay(frame: np.ndarray, result) -> np.ndarray:
    """Vẽ overlay lên frame (bbox, risk info)."""
    out = frame.copy()

    # Draw phone bounding box
    if result.phone_bbox:
        x1, y1, x2, y2 = result.phone_bbox
        color = _risk_color(result.risk_level)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)

        # Label
        label = f"Phone ({result.phone_conf:.0%})" if result.phone_conf else "Phone"
        cv2.putText(out, label, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    # Draw risk level indicator (top-right corner)
    h, w = out.shape[:2]
    color = _risk_color(result.risk_level)

    # Risk badge
    badge_w, badge_h = 180, 60
    cv2.rectangle(out, (w - badge_w - 10, 10), (w - 10, 10 + badge_h), color, -1)
    cv2.rectangle(out, (w - badge_w - 10, 10), (w - 10, 10 + badge_h), (255, 255, 255), 2)

    cv2.putText(out, f"Risk: {result.risk_level}", (w - badge_w, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(out, result.risk_label, (w - badge_w, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    # FPS (top-left)
    cv2.putText(out, f"FPS: {result.fps}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    # Alert flash border
    if result.should_alert:
        cv2.rectangle(out, (0, 0), (w - 1, h - 1), (0, 0, 255), 6)

    return out


def _risk_color(level: int) -> tuple:
    """Trả về BGR color theo risk level."""
    colors = {
        0: (0, 200, 0),      # Green - safe
        1: (0, 230, 230),    # Yellow light
        2: (0, 200, 255),    # Yellow
        3: (0, 140, 255),    # Orange
        4: (0, 0, 255),      # Red
    }
    return colors.get(level, (200, 200, 200))


# ── Main Entry ────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "web.backend.app:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
    )
