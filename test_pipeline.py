"""
Test Pipeline — Chạy video file, dynamic batch mode, vẽ overlay.

Cấu hình:
    MODEL_PATH: đường dẫn tới model (.pt hoặc .onnx)
    VIDEO_PATH: đường dẫn tới video test

Usage:
    python test_pipeline.py
    python test_pipeline.py --source path/to/video.mp4
    python test_pipeline.py --source path/to/video.mp4 --model best.onnx
"""
import argparse
import cv2
from inference.main_pipeline import PhoneUsageDetector

# ═══════════════════════════════════════════════════
# CẤU HÌNH MẶC ĐỊNH — thay đổi ở đây
# ═══════════════════════════════════════════════════
MODEL_PATH = "best.pt"           # hoặc "best.onnx"
VIDEO_PATH = "testvideo.mp4"     # đường dẫn video mặc định
# ═══════════════════════════════════════════════════

COLORS = {
    0: (0, 255, 0),    # safe      → xanh lá
    1: (255, 255, 0),  # visible   → vàng
    2: (0, 165, 255),  # holding   → cam
    3: (0, 0, 255),    # calling/distracted → đỏ
    4: (0, 0, 180),    # texting   → đỏ đậm
}


import math

# Colors
COL_FACE = (255, 255, 0)      # cyan (BGR)
COL_HAND = (255, 0, 255)      # magenta
COL_EAR = (0, 255, 255)       # yellow
COL_GAZE_OK = (0, 255, 0)     # green — looking at road
COL_GAZE_BAD = (0, 0, 255)    # red — distracted


def get_looking_str(result) -> str:
    from inference.config import YAW_SCORE_THRESHOLD, PITCH_SCORE_THRESHOLD
    if result.head_looking_road is None:
        return "UNKNOWN"
    if result.head_looking_road:
        return "ROAD"
    yaw_triggered   = (result.head_yaw_score is not None
                       and abs(result.head_yaw_score) >= YAW_SCORE_THRESHOLD)
    pitch_triggered = (result.head_pitch_score is not None
                       and result.head_pitch_score >= PITCH_SCORE_THRESHOLD)
    if pitch_triggered:
        return "AWAY (PITCH)"      # pitch dominant — yaw is suppressed anyway
    if yaw_triggered:
        return "AWAY (YAW)"
    return "AWAY"                  # neither axis clearly dominant


def draw_overlay(frame, result):
    color = COLORS.get(result.risk_level, (255, 255, 255))

    # ── Phone bbox ────────────────────────────────
    if result.phone_bbox:
        x1, y1, x2, y2 = result.phone_bbox
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        if result.phone_conf:
            label = f"phone {result.phone_conf:.2f}"
            cv2.putText(frame, label, (x1, y1 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        if result.phone_held:
            cv2.putText(frame, "HELD", (x1, y2 + 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

    # ── Face center + ear markers ─────────────────
    if result.face_center:
        cx, cy = result.face_center
        # Face center dot
        cv2.circle(frame, (cx, cy), 5, COL_FACE, -1)
        cv2.putText(frame, "face", (cx + 8, cy - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, COL_FACE, 1)

    if result.face_left_ear:
        cv2.circle(frame, result.face_left_ear, 4, COL_EAR, -1)
        cv2.putText(frame, "L", (result.face_left_ear[0] - 12, result.face_left_ear[1] - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, COL_EAR, 1)

    if result.face_right_ear:
        cv2.circle(frame, result.face_right_ear, 4, COL_EAR, -1)
        cv2.putText(frame, "R", (result.face_right_ear[0] + 5, result.face_right_ear[1] - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, COL_EAR, 1)

    # ── Gaze direction arrow ──────────────────────
    if result.face_center and result.head_yaw_score is not None:
        cx, cy = result.face_center
        yaw = result.head_yaw_score    # [-1, 1], >0 = right
        pitch = result.head_pitch_score or 0.0  # >0 = down

        # Arrow length proportional to head turn
        arrow_len = 60
        dx = int(yaw * arrow_len)
        dy = int(pitch * arrow_len)
        end_x = cx + dx
        end_y = cy + dy

        gaze_color = COL_GAZE_OK if result.head_looking_road else COL_GAZE_BAD
        cv2.arrowedLine(frame, (cx, cy), (end_x, end_y), gaze_color, 2, tipLength=0.3)

        gaze_label = get_looking_str(result)
        cv2.putText(frame, gaze_label, (cx + 10, cy + 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, gaze_color, 1)

    # ── Hand bounding boxes ───────────────────────
    for hand in result.hands_info:
        hx1, hy1, hx2, hy2 = hand["bbox"]
        cv2.rectangle(frame, (hx1, hy1), (hx2, hy2), COL_HAND, 2)
        hlabel = hand.get("label", "?")
        cv2.putText(frame, f"hand-{hlabel}", (hx1, hy1 - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, COL_HAND, 1)
        # Hand center dot
        hcx, hcy = hand["center"]
        cv2.circle(frame, (hcx, hcy), 3, COL_HAND, -1)

    # ── Phone occluded indicator (Fix A) ──────────
    if getattr(result, "phone_occluded", False):
        cv2.putText(frame, "PHONE OCCLUDED (hand proxy)",
                    (10, frame.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (0, 165, 255), 2)   # orange

    # ── Text info overlay (top bar) ───────────────
    lines = [
        f"Risk: {result.risk_level} | {result.risk_label}",
        f"Severity: {result.severity:.2f} | Dur: {result.duration_seconds:.1f}s",
        f"FPS: {result.fps:.1f} | Face: {'Y' if result.face_detected else 'N'} | Hands: {result.hands_detected}",
    ]
    if result.head_yaw_score is not None:
        lines.append(f"Yaw: {result.head_yaw_score:+.2f} | Pitch: {result.head_pitch_score:+.2f} | "
                     f"Looking: {get_looking_str(result)}")
    if result.latency:
        lines.append(f"Latency: {result.latency.total_ms:.1f}ms "
                     f"(YOLO:{result.latency.yolo_ms:.0f} "
                     f"Face:{result.latency.face_ms:.0f} "
                     f"Hand:{result.latency.hand_ms:.0f})")
    if result.should_alert:
        lines.append(f"ALERT: {result.alert_message}")

    # Semi-transparent background bar
    bar_h = len(lines) * 22 + 12
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (frame.shape[1], bar_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

    for i, line in enumerate(lines):
        cv2.putText(frame, line, (8, 18 + i * 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1)
    return frame


def run(video_path, model_path):
    """Process video with direct frame processing (no queue buildup)."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open video: {video_path}")
        return

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    print(f"[INFO] Video:  {video_path}")
    print(f"[INFO] Frames: {total_frames} | FPS: {video_fps:.1f}")
    print(f"[INFO] Model:  {model_path}")
    print(f"[INFO] Press 'q' to quit\n")

    detector = PhoneUsageDetector(model_path=model_path)

    frame_idx = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        result = detector.process_frame(frame)
        frame_idx += 1

        # Log when phone detected
        if result.raw_risk_level > 0:
            print(f"[Frame {frame_idx:>5}/{total_frames}] "
                  f"raw={result.raw_risk_level} stable={result.risk_level} "
                  f"label={result.risk_label:15s} dur={result.duration_seconds:.1f}s "
                  f"alert={result.should_alert} "
                  f"latency={result.latency.total_ms:.1f}ms")

        frame = draw_overlay(frame, result)
        cv2.imshow("Phone Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    print(f"\n[DONE] Processed {frame_idx}/{total_frames} frames")
    cap.release()
    cv2.destroyAllWindows()
    detector.shutdown()


def main():
    parser = argparse.ArgumentParser(description="Phone Detection — Dynamic Batch")
    parser.add_argument("--source", default=VIDEO_PATH,
                       help=f"Video path (default: {VIDEO_PATH})")
    parser.add_argument("--model", default=MODEL_PATH,
                       help=f"Model path .pt/.onnx (default: {MODEL_PATH})")
    args = parser.parse_args()

    run(args.source, args.model)


if __name__ == "__main__":
    main()
