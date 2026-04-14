import math
from typing import Optional
from inference.config import (
    PHONE_HAND_DIST_THRESHOLD,
    PHONE_EAR_DIST_THRESHOLD,
    YAW_SCORE_THRESHOLD,
    PITCH_SCORE_THRESHOLD,
)
from inference.calibration import apply_calibration, CalibrationData


def build_features(
    phone_result: dict,
    face_data: dict | None,
    hands_data: list[dict],
    frame_shape: tuple,
    calibration: Optional[CalibrationData] = None,
) -> dict:
    """
    Chuẩn hóa output từ detector + face + hands thành feature dict normalized.

    Output: {
        "phone_center":           (x, y) | None,
        "phone_center_norm":      (xn, yn) | None,    # [0.0, 1.0]
        "phone_bottom_relative":  float | None,
        "min_hand_phone_dist":    float | None,        # normalized by frame_W
        "min_phone_ear_dist":     float | None,        # normalized by frame_W
        "phone_near_ear":         bool,
        "phone_held":             bool,
        "head_looking_road":      bool | None,
        "yaw_score":              float | None,
        "pitch_score":            float | None,
    }
    """
    H, W = frame_shape[:2]
    phone_bbox = phone_result["bbox"]

    # ── Hand-only fallback (DISABLED — too many false positives) ──
    # Previously: if YOLO sees no phone but a hand exists, assume phone occluded.
    # Problem: any visible hand triggers "holding phone" even without a phone.
    # Now: only report phone_held when YOLO actually detects a phone.
    if phone_bbox is None:
        return _empty_features()

    x1, y1, x2, y2 = phone_bbox
    phone_cx = (x1 + x2) // 2
    phone_cy = (y1 + y2) // 2
    phone_center_norm = (phone_cx / W, phone_cy / H)

    # ── phone_bottom_relative ──────────────────────
    # > 0: phone thấp hơn mặt (texting zone)
    # < 0: phone cao hơn mặt  (calling zone)
    if face_data:
        face_cy = face_data["face_center"][1]
        phone_bottom_relative = (y2 - face_cy) / H
    else:
        phone_bottom_relative = None

    # ── Hand–phone distance ────────────────────────
    min_hand_phone_dist = None
    phone_held = False
    if hands_data:
        dists = []
        for hand in hands_data:
            hcx, hcy = hand["center"]
            d = math.hypot(hcx - phone_cx, hcy - phone_cy) / W
            dists.append(d)
        min_hand_phone_dist = min(dists)
        phone_held = min_hand_phone_dist < PHONE_HAND_DIST_THRESHOLD

    # ── Fallback heuristic: phone large + centered → assume held ──
    # MediaPipe Hands often fails when hand is obscured by phone
    if not phone_held:
        phone_w = (x2 - x1)
        phone_h = (y2 - y1)
        phone_area_ratio = (phone_w * phone_h) / (W * H + 1e-6)
        phone_x_center = phone_cx / W  # 0.0=left, 1.0=right
        # If phone is large (>8% frame) and in middle 70% of frame
        if phone_area_ratio > 0.08 and 0.15 < phone_x_center < 0.85:
            phone_held = True

    # ── Phone–ear distance ─────────────────────────
    min_phone_ear_dist = None
    phone_near_ear = False
    if face_data:
        for ear_key in ["left_ear", "right_ear"]:
            ex, ey = face_data[ear_key]
            d = math.hypot(phone_cx - ex, phone_cy - ey) / W
            if min_phone_ear_dist is None or d < min_phone_ear_dist:
                min_phone_ear_dist = d

        phone_near_ear = min_phone_ear_dist < PHONE_EAR_DIST_THRESHOLD

    # ── Head direction (with calibration) ───────────
    head_looking_road = None
    yaw_score = pitch_score = None
    if face_data:
        raw_yaw = face_data["yaw_score"]
        raw_pitch = face_data["pitch_score"]
        yaw_score, pitch_score = apply_calibration(raw_yaw, raw_pitch, calibration)
        # Suppress yaw when pitch is dominant (cross-axis noise)
        if abs(pitch_score) >= PITCH_SCORE_THRESHOLD:
            yaw_score = 0.0
        yaw_ok = abs(yaw_score) < YAW_SCORE_THRESHOLD
        pitch_ok = abs(pitch_score) < PITCH_SCORE_THRESHOLD  # abs() catches both tilt directions
        head_looking_road = yaw_ok and pitch_ok

    return {
        "phone_center": (phone_cx, phone_cy),
        "phone_center_norm": phone_center_norm,
        "phone_bottom_relative": phone_bottom_relative,
        "min_hand_phone_dist": min_hand_phone_dist,
        "min_phone_ear_dist": min_phone_ear_dist,
        "phone_near_ear": phone_near_ear,
        "phone_held": phone_held,
        "head_looking_road": head_looking_road,
        "yaw_score": yaw_score,
        "pitch_score": pitch_score,
        "phone_occluded": False,
    }


def _empty_features():
    return {
        k: None
        for k in [
            "phone_center",
            "phone_center_norm",
            "phone_bottom_relative",
            "min_hand_phone_dist",
            "min_phone_ear_dist",
        ]
    } | {
        "phone_near_ear": False,
        "phone_held": False,
        "head_looking_road": None,
        "yaw_score": None,
        "pitch_score": None,
        "phone_occluded": False,
    }
