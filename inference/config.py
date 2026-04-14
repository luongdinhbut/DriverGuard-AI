# ── YOLO ──────────────────────────────────────────
YOLO_CONF_THRESHOLD = 0.35             # lowered from 0.5 to catch partial occlusion (Fix A)
YOLO_INPUT_SIZE = 640

# ── Distance (normalized 0.0–1.0) ─────────────────
PHONE_HAND_DIST_THRESHOLD = 0.22       # tay cách phone < 22% frame width → phone_held candidate
PHONE_EAR_DIST_THRESHOLD = 0.12        # phone cách tai < 12% frame width → calling candidate
PHONE_FACE_RELATIVE_Y_THRESHOLD = 0.10 # phone thấp hơn face_center > 10% frame height → texting zone

# ── Head score (tương đối, KHÔNG phải độ thật) ────
YAW_SCORE_THRESHOLD = 0.13          # |yaw_score| > 0.18 → đầu quay ngang (lowered for sensitivity)
PITCH_SCORE_THRESHOLD = 0.075           # pitch_score > 0.10 → đầu cúi xuống (lowered to catch phone-looking)

# ── Temporal smoothing ────────────────────────────
SMOOTHING_WINDOW_SEC = 2.5             # cửa sổ thời gian giữ buffer (tăng cho high latency)
SMOOTHING_TRIGGER_RATIO = 0.45         # >= 45% frame trong cửa sổ có risk >= 2 → escalate
CONSECUTIVE_MISS_THRESHOLD = 5         # frames of risk=0 needed to fast-drop (Fix C)
                                       # at ~4 FPS this is ~1.2 seconds

# ── Duration escalation ───────────────────────────
DURATION_GENTLE_SEC = 3.0              # < 3s: chỉ monitoring
DURATION_WARNING_SEC = 5.0             # 3–5s: gentle warning
DURATION_CRITICAL_SEC = 10.0           # > 10s: critical warning

# ── Alert ─────────────────────────────────────────
ALERT_COOLDOWN_SEC = 5.0               # thời gian tối thiểu giữa 2 lần alert
                                       # NGOẠI LỆ: risk_level == 4 bypass cooldown

# ── Calibration ───────────────────────────────────
CALIBRATION_PATH        = "calibration.json"
CALIBRATION_COLLECT_SEC = 5.0          # seconds to collect during manual calibration

# Auto-calibrate fallback (used when calibration.json does not exist)
AUTO_CALIBRATE_FRAMES      = 60        # number of frames to collect on startup
                                       # at ~4 FPS this is ~15 seconds
AUTO_CALIBRATE_MIN_SAMPLES = 20        # minimum valid samples required
