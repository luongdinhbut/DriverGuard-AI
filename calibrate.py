# calibrate.py
"""
Run this script ONCE after mounting the camera in its final position.
The driver should look straight ahead at the road for the full duration.

Usage:
    python calibrate.py --source 0              # webcam
    python calibrate.py --source dashcam.mp4    # video file
    python calibrate.py --duration 5            # seconds to collect (default 5)
"""

import argparse
import time
from datetime import datetime, timezone

import cv2
import numpy as np

from inference.face_analyzer import FaceAnalyzer
from inference.calibration import CalibrationData, save_calibration
from inference.config import CALIBRATION_COLLECT_SEC


def run_calibration(source, duration_sec: float):
    cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open source: {source}")

    face_analyzer = FaceAnalyzer()

    yaw_samples   = []
    pitch_samples = []

    print(f"\n[Calibration] Starting in 3 seconds...")
    print(f"[Calibration] Look STRAIGHT AHEAD at the road for {duration_sec} seconds.\n")
    time.sleep(3)

    collect_start = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        elapsed   = time.time() - collect_start
        remaining = max(0, duration_sec - elapsed)

        # ── Analyze face ──────────────────────────────
        frame_rgb = frame[:, :, ::-1].copy()
        face_data = face_analyzer.analyze(frame_rgb)

        status_color = (0, 255, 0) if face_data else (0, 0, 255)
        status_text  = "Face detected" if face_data else "NO FACE - look at camera"

        if face_data:
            yaw_samples.append(face_data["yaw_score"])
            pitch_samples.append(face_data["pitch_score"])

        # ── Overlay ───────────────────────────────────
        overlay = frame.copy()
        cv2.putText(overlay, "CALIBRATION MODE", (10, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
        cv2.putText(overlay, "Look STRAIGHT AHEAD at the road", (10, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        cv2.putText(overlay, f"Collecting: {remaining:.1f}s remaining", (10, 105),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 0), 2)
        cv2.putText(overlay, f"Samples: {len(yaw_samples)}", (10, 135),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 0), 2)
        cv2.putText(overlay, status_text, (10, 165),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, status_color, 2)

        if face_data:
            cv2.putText(overlay,
                        f"Raw yaw: {face_data['yaw_score']:.3f}  "
                        f"pitch: {face_data['pitch_score']:.3f}",
                        (10, 195),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.60, (200, 200, 200), 1)

        cv2.imshow("Calibration", overlay)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            print("[Calibration] Cancelled by user.")
            cap.release()
            cv2.destroyAllWindows()
            return

        if elapsed >= duration_sec:
            break

    cap.release()
    cv2.destroyAllWindows()

    # ── Compute baseline ──────────────────────────────
    if len(yaw_samples) < 10:
        print(f"[Calibration] ERROR: Only {len(yaw_samples)} samples collected.")
        print("  Make sure your face is visible to the camera during calibration.")
        return

    yaw_baseline   = float(np.mean(yaw_samples))
    pitch_baseline = float(np.mean(pitch_samples))

    print(f"\n[Calibration] Done. {len(yaw_samples)} samples collected.")
    print(f"  Raw yaw   range : [{min(yaw_samples):.3f}, {max(yaw_samples):.3f}]")
    print(f"  Raw pitch range : [{min(pitch_samples):.3f}, {max(pitch_samples):.3f}]")
    print(f"  yaw_baseline    = {yaw_baseline:.4f}")
    print(f"  pitch_baseline  = {pitch_baseline:.4f}")

    data = CalibrationData(
        yaw_baseline   = yaw_baseline,
        pitch_baseline = pitch_baseline,
        sample_count   = len(yaw_samples),
        method         = "manual",
        timestamp      = datetime.now(tz=timezone.utc).isoformat(),
    )
    save_calibration(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Camera Calibration for Phone Detection")
    parser.add_argument("--source", default="0",
                        help="Camera index or video path")
    parser.add_argument("--duration", type=float, default=CALIBRATION_COLLECT_SEC,
                        help="Seconds to collect samples (default from config)")
    args = parser.parse_args()
    run_calibration(args.source, args.duration)
