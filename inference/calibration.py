# inference/calibration.py
"""
Camera calibration data: save, load, and apply baseline yaw/pitch correction.
"""

import json
import os
import numpy as np
from dataclasses import dataclass, asdict
from typing import Optional

CALIBRATION_PATH = "calibration.json"


@dataclass
class CalibrationData:
    yaw_baseline:   float = 0.0
    pitch_baseline: float = 0.0
    sample_count:   int   = 0
    method:         str   = "none"   # "manual" | "auto"
    timestamp:      str   = ""


def save_calibration(data: CalibrationData, path: str = CALIBRATION_PATH) -> None:
    with open(path, "w") as f:
        json.dump(asdict(data), f, indent=2)
    print(f"[Calibration] Saved to {path}")
    print(f"  yaw_baseline   = {data.yaw_baseline:.4f}")
    print(f"  pitch_baseline = {data.pitch_baseline:.4f}")
    print(f"  samples        = {data.sample_count}")
    print(f"  method         = {data.method}")


def load_calibration(path: str = CALIBRATION_PATH) -> Optional[CalibrationData]:
    if not os.path.exists(path):
        return None
    with open(path, "r") as f:
        d = json.load(f)
    data = CalibrationData(**d)
    print(f"[Calibration] Loaded from {path}")
    print(f"  yaw_baseline   = {data.yaw_baseline:.4f}")
    print(f"  pitch_baseline = {data.pitch_baseline:.4f}")
    print(f"  method         = {data.method}")
    return data


def apply_calibration(
    yaw_score:   float,
    pitch_score: float,
    calibration: Optional[CalibrationData],
) -> tuple[float, float]:
    """
    Subtract baseline offset from raw scores.
    If no calibration loaded, return raw scores unchanged.
    """
    if calibration is None:
        return yaw_score, pitch_score

    yaw_delta   = yaw_score   - calibration.yaw_baseline
    pitch_delta = pitch_score - calibration.pitch_baseline

    # Clamp after delta — delta can push back outside [-1, 1]
    yaw_delta   = float(np.clip(yaw_delta,   -1.0, 1.0))
    pitch_delta = float(np.clip(pitch_delta, -1.0, 1.0))

    return yaw_delta, pitch_delta
