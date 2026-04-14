from inference.config import PHONE_FACE_RELATIVE_Y_THRESHOLD


def classify(features: dict) -> dict:
    """
    Phân loại risk level từ feature của một frame. Stateless.

    Output: {
        "raw_risk_level": int,        # 0–4
        "risk_label":     str,
        "behavior_label": str,
        "base_severity":  float,
    }
    """
    phone_held = features["phone_held"]
    phone_near_ear = features["phone_near_ear"]
    head_looking_road = features["head_looking_road"]
    phone_bottom_relative = features["phone_bottom_relative"]

    # ── Level 0: không có phone ───────────────────
    if features["phone_center"] is None:
        return _result(0, "safe", 0.0)

    # ── Level 4: texting ──────────────────────────
    # Điều kiện: cầm phone + không nhìn đường + phone ở vùng thấp
    # Phải check TRƯỚC calling vì severity cao hơn
    if (
        phone_held
        and head_looking_road is False
        and phone_bottom_relative is not None
        and phone_bottom_relative > PHONE_FACE_RELATIVE_Y_THRESHOLD
    ):
        return _result(4, "texting", 0.95)

    # ── Level 3A: calling ─────────────────────────
    # phone_near_ear thường đồng nghĩa phone_bottom_relative < 0 (phone cao ngang tai)
    if phone_held and phone_near_ear:
        return _result(3, "calling", 0.70)

    # ── Level 3B: distracted ──────────────────────
    if phone_held and head_looking_road is False:
        return _result(3, "distracted", 0.75)

    # ── Level 2: holding ──────────────────────────
    if phone_held and head_looking_road is True:
        return _result(2, "holding", 0.40)

    # ── Level 2 fallback: holding, head unknown ───
    if phone_held and head_looking_road is None:
        return _result(2, "holding", 0.35)

    # ── Level 1: phone visible, không cầm ─────────
    return _result(1, "phone_visible", 0.10)


def _result(level, label, severity):
    return {
        "raw_risk_level": level,
        "risk_label": label,
        "behavior_label": label,  # có thể mở rộng sau
        "base_severity": severity,
    }
