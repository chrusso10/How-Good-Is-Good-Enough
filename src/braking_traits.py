"""
Phase 2.3 C — Braking traits around a detected break center.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from tracking_processing import value_at_time


def compute_braking_traits(d: pd.DataFrame, onset_i: int, break_i: int | None) -> dict[str, float]:
    keys = [
        "entry_speed", "min_speed", "lost_speed", "retention",
        "peak_brake", "brake_time", "brake_distance", "brake_intensity",
    ]
    if break_i is None:
        return {k: np.nan for k in keys}

    t = d["t_rel"].to_numpy(float)
    tc = float(t[break_i])
    s = d["s"].to_numpy(float)
    ds = d["ds_dt"].to_numpy(float)
    path = d["cum_path"].to_numpy(float)

    entry_speed = value_at_time(t, s, tc - 0.3)
    win = (t >= tc - 0.31) & (t <= tc + 0.31)
    idx_w = np.flatnonzero(win & np.isfinite(s))
    if len(idx_w) < 3:
        return {k: np.nan for k in keys}

    i_min = int(idx_w[np.nanargmin(s[idx_w])])
    min_speed = float(s[i_min])
    lost_speed = entry_speed - min_speed if np.isfinite(entry_speed) else np.nan
    retention = (min_speed / entry_speed) if (np.isfinite(entry_speed) and entry_speed > 0.5) else np.nan

    ds_w = ds[idx_w]
    peak_brake = float(np.nanmin(ds_w)) if np.isfinite(ds_w).any() else np.nan

    # Braking window: local max before cut minimum through cut minimum
    pre_idx = idx_w[idx_w <= i_min]
    if len(pre_idx) >= 2:
        i_pre = int(pre_idx[np.nanargmax(s[pre_idx])])
        brake_time = float(t[i_min] - t[i_pre])
        brake_distance = float(path[i_min] - path[i_pre])
        brake_intensity = (
            float((s[i_pre] - min_speed) / brake_time) if brake_time > 0 else np.nan
        )
    else:
        brake_time = np.nan
        brake_distance = np.nan
        brake_intensity = np.nan

    return dict(
        entry_speed=entry_speed,
        min_speed=min_speed,
        lost_speed=lost_speed,
        retention=retention,
        peak_brake=peak_brake,
        brake_time=brake_time,
        brake_distance=brake_distance,
        brake_intensity=brake_intensity,
    )
