"""
Phase 2.3 D & E + Phase 2.4 — Direction change, reacceleration, and phase execution traits.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from tracking_processing import value_at_time
from drill_segmentation import find_heading_time


def _wrap_deg(a: float) -> float:
    return float(abs(((a + 180.0) % 360.0) - 180.0))


def compute_direction_and_phase_traits(
    d: pd.DataFrame, onset_i: int, break_i: int | None, entry_speed: float, min_speed: float
) -> dict[str, float]:
    keys = [
        "angle", "omega", "curvature", "radius", "break_depth",
        "redirect_time", "redirect_distance", "turn_efficiency",
        "exit_speed", "speed05", "speed1", "exit_accel", "exit_gain",
        "recovery_time", "stem_time", "exit_time", "arrival", "lateral_time",
    ]
    if break_i is None:
        return {k: np.nan for k in keys}

    t = d["t_rel"].to_numpy(float)
    tc = float(t[break_i])
    t_on = float(t[onset_i])
    xr = d["x_rot"].to_numpy(float)
    yr = d["y_rot"].to_numpy(float)
    s = d["s"].to_numpy(float)
    path = d["cum_path"].to_numpy(float)
    h = d["heading_deg"].to_numpy(float)
    av = np.abs(d["ang_vel_deg_s"].to_numpy(float))
    curv = d["curvature_rad_yd"].to_numpy(float)

    h_pre = value_at_time(t, h, tc - 0.5, tol=0.11)
    h_post = value_at_time(t, h, tc + 0.5, tol=0.11)
    angle = _wrap_deg(h_post - h_pre) if (np.isfinite(h_pre) and np.isfinite(h_post)) else np.nan

    win = (t >= tc - 0.31) & (t <= tc + 0.31)
    omega = float(np.nanmax(av[win])) if np.isfinite(av[win]).any() else np.nan
    curvature = float(np.nanmean(curv[win])) if np.isfinite(curv[win]).any() else np.nan
    radius = float(1.0 / curvature) if (np.isfinite(curvature) and curvature > 1e-4) else np.nan
    break_depth = float(xr[break_i] - xr[onset_i])

    # Heading landmarks (20° -> 70°) for stem vs redirection vs exit
    i20, stem_time = find_heading_time(d, onset_i, 20.0)
    i70, t70 = find_heading_time(d, onset_i, 70.0)
    if i20 is not None and i70 is not None and i70 >= i20:
        redirect_time = float(t[i70] - t[i20])
        redirect_distance = float(path[i70] - path[i20])
        chord = float(np.hypot(xr[i70] - xr[i20], yr[i70] - yr[i20]))
        turn_efficiency = (chord / redirect_distance) if redirect_distance > 0 else np.nan
    else:
        redirect_time = np.nan
        redirect_distance = np.nan
        turn_efficiency = np.nan

    # Exit & reacceleration
    exit_speed = value_at_time(t, s, tc + 0.3)
    speed05 = value_at_time(t, s, tc + 0.5)
    speed1 = value_at_time(t, s, tc + 1.0)
    exit_accel = (speed05 - float(s[break_i])) / 0.5 if np.isfinite(speed05) else np.nan

    # Displacement at +0.5 s from break
    j05 = int(np.nanargmin(np.abs(t - (tc + 0.5))))
    exit_gain = (
        float(np.hypot(xr[j05] - xr[break_i], yr[j05] - yr[break_i]))
        if abs(t[j05] - (tc + 0.5)) <= 0.11
        else np.nan
    )

    # Recovery time: first time after cut min within 1.0 s where s >= entry_speed
    recovery_time = np.nan
    if np.isfinite(entry_speed) and np.isfinite(min_speed):
        rec_win = (t >= tc) & (t <= tc + 1.01) & np.isfinite(s) & (s >= entry_speed)
        rec_idx = np.flatnonzero(rec_win)
        if len(rec_idx):
            recovery_time = float(t[rec_idx[0]] - tc)

    # Lateral landmark: first 3 yd of signed lateral displacement after break center
    sign_lat = np.sign(yr[min(break_i + 3, len(yr) - 1)] - yr[break_i])
    if sign_lat == 0:
        sign_lat = 1.0
    lat_after = sign_lat * (yr[break_i:] - yr[break_i])
    hit_lat = np.flatnonzero(np.isfinite(lat_after) & (lat_after >= 3.0))
    if len(hit_lat):
        j_lat = break_i + int(hit_lat[0])
        lateral_time = float(t[j_lat] - tc)
        arrival = float(t[j_lat] - t_on)
        exit_time = float(t[j_lat] - t[i70]) if (i70 is not None and j_lat >= i70) else np.nan
    else:
        lateral_time = np.nan
        arrival = np.nan
        exit_time = np.nan

    return dict(
        angle=angle,
        omega=omega,
        curvature=curvature,
        radius=radius,
        break_depth=break_depth,
        redirect_time=redirect_time,
        redirect_distance=redirect_distance,
        turn_efficiency=turn_efficiency,
        exit_speed=exit_speed,
        speed05=speed05,
        speed1=speed1,
        exit_accel=exit_accel,
        exit_gain=exit_gain,
        recovery_time=recovery_time,
        stem_time=stem_time,
        exit_time=exit_time,
        arrival=arrival,
        lateral_time=lateral_time,
    )
