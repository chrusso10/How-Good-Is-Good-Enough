"""
Phase 2.1 & 2.4 — Combine drill geometry audit and phase segmentation.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

PRIORITY_DRILLS = [
    "FORTY_YARD_DASH",
    "GO_ROUTE_RIGHT",
    "SPEED_OUT_ROUTE_LEFT",
    "SLANT_ROUTE_LEFT",
    "CURL_ROUTE_RIGHT",
    "COMEBACK_ROUTE_RIGHT",
    "DAGGER_ROUTE_LEFT",
    "POST_CORNER_ROUTE_RIGHT",
    "POST_CORNER_ROUTE_LEFT",
    "GAUNTLET_DRILL",
    "SLOT_SAIL_ROUTE_RIGHT",
    "SLOT_STRIKE_ROUTE_LEFT",
    "RED_ZONE_FADE_RIGHT",
]

TURNING_DRILLS = {
    "SPEED_OUT_ROUTE_LEFT",
    "SLANT_ROUTE_LEFT",
    "CURL_ROUTE_RIGHT",
    "COMEBACK_ROUTE_RIGHT",
    "DAGGER_ROUTE_LEFT",
    "POST_CORNER_ROUTE_RIGHT",
    "POST_CORNER_ROUTE_LEFT",
    "SLOT_SAIL_ROUTE_RIGHT",
    "SLOT_STRIKE_ROUTE_LEFT",
}


def find_break_center(d: pd.DataFrame, onset_i: int) -> int | None:
    """
    Identify primary directional break center after onset as the first frame
    (at least 0.4 s after onset and >= 2 yd downfield) where |heading_deg| >= 45
    (or, for shallow/slant cuts, maximum angular velocity after 0.3 s).
    Returns positional index or None.
    """
    xr = d["x_rot"].to_numpy(float)
    h = np.abs(d["heading_deg"].to_numpy(float))
    n = len(d)
    start = onset_i + 4
    if start >= n - 2:
        return None
    x0 = xr[onset_i]
    idx = np.flatnonzero(
        (np.arange(n) >= start)
        & (np.arange(n) < n - 2)
        & np.isfinite(h)
        & (h >= 45.0)
        & ((xr - x0) >= 2.0)
    )
    if len(idx):
        return int(idx[0])
    # Fallback for shallower cuts: peak angular rate after 3 frames and 2 yd
    av = np.abs(d["ang_vel_deg_s"].to_numpy(float))
    cand = np.flatnonzero((np.arange(n) >= start) & (np.arange(n) < n - 2) & np.isfinite(av) & ((xr - x0) >= 2.0))
    if not len(cand):
        return None
    j = int(cand[np.nanargmax(av[cand])])
    return j if av[j] >= 60.0 else None


def find_heading_time(d: pd.DataFrame, onset_i: int, deg_threshold: float) -> tuple[int | None, float]:
    """First frame after onset where |heading_deg| >= deg_threshold."""
    h = np.abs(d["heading_deg"].to_numpy(float))
    t = d["t_rel"].to_numpy(float)
    t0 = t[onset_i]
    n = len(d)
    idx = np.flatnonzero((np.arange(n) >= onset_i + 2) & np.isfinite(h) & (h >= deg_threshold))
    if not len(idx):
        return None, np.nan
    j = int(idx[0])
    return j, float(t[j] - t0)


def check_attempt_validity(d: pd.DataFrame, onset_i: int | None) -> tuple[bool, str]:
    """Basic recording-quality eligibility check per attempt."""
    if onset_i is None:
        return False, "no_onset"
    if len(d) < 12:
        return False, "too_short"
    dt_max = np.nanmax(d["dt"].to_numpy(float)) if d["dt"].notna().any() else 0.0
    if dt_max > 0.25:
        return False, "frame_gap_gt_0.25s"
    if np.nanmax(d["s"].to_numpy(float)) > 13.5:
        return False, "implausible_speed"
    if d["cum_path"].iloc[-1] < 5.0:
        return False, "path_lt_5yd"
    return True, "ok"


def summarize_drill_geometry(attempts_df: pd.DataFrame) -> pd.DataFrame:
    """Draft-class and drill geometry summary for Phase 2.1 audit."""
    cols = [
        "combine_position", "drill", "draft_year",
    ]
    g = attempts_df.groupby(cols, dropna=False).agg(
        attempts=("event_id", "size"),
        players=("nfl_id", "nunique"),
        valid_attempts=("valid", "sum"),
        valid_players=("nfl_id", lambda s: s[attempts_df.loc[s.index, "valid"]].nunique()),
        median_frames=("n_frames", "median"),
        median_duration_s=("duration_s", "median"),
        median_path_yd=("path_yd", "median"),
        median_peak_speed=("peak_speed", "median"),
        median_angle_deg=("angle", "median"),
        median_break_depth=("break_depth", "median"),
    ).reset_index()
    return g
