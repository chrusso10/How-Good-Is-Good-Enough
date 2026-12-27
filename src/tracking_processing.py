"""
Phase 2.2 — Reusable 10 Hz tracking signal preparation.

Preserves original tracking values. Uses finite differences without interpolation.
Provides optional smoothing comparison helpers (raw vs 3-frame moving average).
"""
from __future__ import annotations
import numpy as np
import pandas as pd


def normalize_attempt(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize a single attempt (already sorted by time) so:
    - Origin (0, 0) is the first valid frame.
    - Primary travel axis (+x_rot) aligns with the vector from frame 0 to the
      frame of maximum net displacement (robust to drill orientation across years).
    - Relative elapsed time t_rel starts at 0 s on frame 0.
    Original x, y, s, a, dis, dir are always preserved.
    """
    d = df.sort_values("time").copy()
    t0 = d["time"].iloc[0]
    d["t_rel"] = (d["time"] - t0).dt.total_seconds()
    x0, y0 = float(d["x"].iloc[0]), float(d["y"].iloc[0])
    dx0 = d["x"].to_numpy(float) - x0
    dy0 = d["y"].to_numpy(float) - y0
    disp = np.hypot(dx0, dy0)

    # Use direction toward the first substantial displacement (or max net disp for straight drills)
    i_ref = int(np.argmax(disp)) if len(disp) else 0
    if disp[i_ref] > 1.0:
        # For curved/route drills, align initial stem direction using ~5-yard crossing if available
        stem_idx = np.flatnonzero(disp >= 5.0)
        j = int(stem_idx[0]) if len(stem_idx) else i_ref
        theta = np.arctan2(dy0[j], dx0[j])
    else:
        theta = 0.0

    ct, st = np.cos(-theta), np.sin(-theta)
    d["x_rot"] = dx0 * ct - dy0 * st
    d["y_rot"] = dx0 * st + dy0 * ct

    # Flip lateral sign so mean post-stem lateral excursion is non-negative when present
    if len(d) >= 10 and np.nanmax(np.abs(d["y_rot"].to_numpy(float))) > 1.0:
        y_tail = d["y_rot"].to_numpy(float)[len(d) // 2 :]
        if np.nanmean(y_tail) < 0:
            d["y_rot"] = -d["y_rot"]

    # Frame-to-frame kinematics (no interpolation)
    dt = d["t_rel"].diff().to_numpy(float)
    step_x = np.diff(d["x_rot"].to_numpy(float), prepend=np.nan)
    step_y = np.diff(d["y_rot"].to_numpy(float), prepend=np.nan)
    step_d = np.hypot(step_x, step_y)
    step_d[0] = 0.0
    d["step_coord"] = step_d
    d["cum_path"] = np.nancumsum(step_d)
    d["disp_from_start"] = np.hypot(d["x_rot"].to_numpy(float), d["y_rot"].to_numpy(float))

    with np.errstate(divide="ignore", invalid="ignore"):
        d["vx"] = step_x / dt
        d["vy"] = step_y / dt
        d["s_coord"] = step_d / dt
        d["ds_dt"] = d["s"].diff().to_numpy(float) / dt

    # 3-frame centered moving average of recorded speed s (for sensitivity comparison)
    s_arr = d["s"].to_numpy(float)
    s_sm = s_arr.copy()
    if len(s_arr) >= 3:
        s_sm[1:-1] = (s_arr[:-2] + s_arr[1:-1] + s_arr[2:]) / 3.0
    d["s_smooth3"] = s_sm
    with np.errstate(divide="ignore", invalid="ignore"):
        d["ds_dt_smooth3"] = pd.Series(s_sm).diff().to_numpy(float) / dt

    # Heading from 0.4 s chord (4 frames) when available — reduces 10 Hz jitter
    xr, yr = d["x_rot"].to_numpy(float), d["y_rot"].to_numpy(float)
    heading = np.full(len(d), np.nan)
    if len(d) >= 5:
        h_dx = xr[4:] - xr[:-4]
        h_dy = yr[4:] - yr[:-4]
        heading[2:-2] = np.degrees(np.arctan2(h_dy, h_dx))
    d["heading_deg"] = heading

    # Wrapped angular velocity (deg/s) & curvature (rad/yd)
    ang_vel = np.full(len(d), np.nan)
    if len(d) >= 5:
        unwrapped = np.unwrap(np.radians(np.nan_to_num(heading, nan=0.0)))
        diff_rad = np.diff(unwrapped)
        ok = np.isfinite(heading[1:]) & np.isfinite(heading[:-1]) & np.isfinite(dt[1:]) & (dt[1:] > 0)
        av = np.where(ok, np.degrees(diff_rad) / dt[1:], np.nan)
        ang_vel[1:] = av
    d["ang_vel_deg_s"] = ang_vel
    with np.errstate(divide="ignore", invalid="ignore"):
        d["curvature_rad_yd"] = np.where(
            d["s_coord"].to_numpy(float) > 0.5,
            np.abs(np.radians(ang_vel)) / d["s_coord"].to_numpy(float),
            np.nan,
        )
    return d


def detect_onset(d: pd.DataFrame, speed_col: str = "s", threshold: float = 1.0, min_frames: int = 3) -> int | None:
    """
    Detect movement onset as the first frame where speed exceeds `threshold` yd/s
    for `min_frames` consecutive frames. Returns integer positional index or None.
    """
    s = d[speed_col].to_numpy(float)
    if len(s) < min_frames:
        return None
    above = (s > threshold) & np.isfinite(s)
    # Find first run of length min_frames
    run = 0
    for i, flag in enumerate(above):
        if flag:
            run += 1
            if run >= min_frames:
                return i - min_frames + 1
        else:
            run = 0
    return None


def first_crossing_time(t: np.ndarray, val: np.ndarray, target: float) -> float:
    """
    First observed timestamp t where val >= target (no interpolation beyond
    discrete 10 Hz frames, per Phase 2.2 guidance).
    """
    idx = np.flatnonzero(np.isfinite(val) & (val >= target))
    return float(t[idx[0]]) if len(idx) else np.nan


def value_at_time(t: np.ndarray, val: np.ndarray, target_t: float, tol: float = 0.06) -> float:
    """Nearest observed sample to target_t within tol seconds."""
    if not np.isfinite(target_t):
        return np.nan
    diff = np.abs(t - target_t)
    if not np.isfinite(diff).any():
        return np.nan
    j = int(np.nanargmin(diff))
    return float(val[j]) if diff[j] <= tol else np.nan
