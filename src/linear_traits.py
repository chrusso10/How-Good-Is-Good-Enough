"""
Phase 2.3 A & B — Linear speed, acceleration, and burst traits.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from tracking_processing import first_crossing_time, value_at_time


def compute_linear_traits(d: pd.DataFrame, onset_i: int, drill: str) -> dict[str, float]:
    """Compute linear speed and burst metrics relative to movement onset."""
    t = d["t_rel"].to_numpy(float) - float(d["t_rel"].iloc[onset_i])
    s = d["s"].to_numpy(float)
    s_sm = d["s_smooth3"].to_numpy(float)
    path = d["cum_path"].to_numpy(float) - float(d["cum_path"].iloc[onset_i])
    xr = d["x_rot"].to_numpy(float) - float(d["x_rot"].iloc[onset_i])
    yr = d["y_rot"].to_numpy(float) - float(d["y_rot"].iloc[onset_i])
    disp = np.hypot(xr, yr)

    mask = t >= 0
    tm, sm, sm_s, pm, dm = t[mask], s[mask], s_sm[mask], path[mask], disp[mask]

    peak_speed = float(np.nanmax(sm)) if len(sm) else np.nan
    robust_peak = float(np.nanpercentile(sm_s, 95)) if np.isfinite(sm_s).any() else np.nan

    # Sustained peak: max mean over 6 consecutive frames (0.5 s)
    if len(sm) >= 6:
        roll = pd.Series(sm).rolling(6).mean().to_numpy()
        sustained_peak = float(np.nanmax(roll)) if np.isfinite(roll).any() else np.nan
    else:
        sustained_peak = np.nan

    peak_time = float(tm[int(np.nanargmax(sm_s))]) if np.isfinite(sm_s).any() else np.nan
    early_speed = value_at_time(tm, sm, 1.0)
    speed_0 = float(sm[0]) if len(sm) else np.nan
    speed_2 = value_at_time(tm, sm, 2.0)

    initial_accel = (early_speed - speed_0) / 1.0 if np.isfinite(early_speed) and np.isfinite(speed_0) else np.nan
    sustained_accel = (speed_2 - speed_0) / 2.0 if np.isfinite(speed_2) and np.isfinite(speed_0) else np.nan

    t5 = first_crossing_time(tm, pm, 5.0)
    t10 = first_crossing_time(tm, pm, 10.0)
    i10 = np.flatnonzero(np.isfinite(pm) & (pm >= 10.0))
    speed10 = float(sm[i10[0]]) if len(i10) else np.nan
    early_excess = float(pm[i10[0]] - dm[i10[0]]) if len(i10) else np.nan

    to_seven = first_crossing_time(tm, sm, 7.0)
    to_90 = first_crossing_time(tm, sm_s, 0.90 * robust_peak) if np.isfinite(robust_peak) else np.nan

    # Average speed over 5-10 path yards
    w5_10 = np.isfinite(pm) & (pm >= 5.0) & (pm <= 10.0)
    avg5_10 = float(np.nanmean(sm[w5_10])) if w5_10.sum() >= 2 else np.nan

    # Late-stage sprint speed (30-38 path yards) for 40 and GO only
    if drill in ("FORTY_YARD_DASH", "GO_ROUTE_RIGHT"):
        w30_38 = np.isfinite(pm) & (pm >= 30.0) & (pm <= 38.0)
        late_speed = float(np.nanmean(sm[w30_38])) if w30_38.sum() >= 2 else np.nan
    else:
        late_speed = np.nan

    return dict(
        peak_speed=peak_speed,
        robust_peak=robust_peak,
        sustained_peak=sustained_peak,
        peak_time=peak_time,
        early_speed=early_speed,
        initial_accel=initial_accel,
        sustained_accel=sustained_accel,
        t5=t5,
        t10=t10,
        speed10=speed10,
        to_seven=to_seven,
        to_90=to_90,
        late_speed=late_speed,
        avg5_10=avg5_10,
        early_excess=early_excess,
    )
