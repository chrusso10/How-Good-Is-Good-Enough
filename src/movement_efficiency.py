"""
Phase 2.3 F & Phase 2.4 — Movement efficiency and matched-band phase deltas.
"""
from __future__ import annotations
import numpy as np
import pandas as pd


def compute_efficiency_metrics(d: pd.DataFrame, onset_i: int) -> dict[str, float]:
    xr = d["x_rot"].to_numpy(float)
    yr = d["y_rot"].to_numpy(float)
    path = float(d["cum_path"].iloc[-1] - d["cum_path"].iloc[onset_i])
    net_disp = float(np.hypot(xr[-1] - xr[onset_i], yr[-1] - yr[onset_i]))
    path_eff = (net_disp / path) if path > 0 else np.nan
    excess_yd = path - net_disp
    return dict(path_yd=path, net_disp_yd=net_disp, path_efficiency=path_eff, excess_yd=excess_yd)


def add_matched_phase_deltas(attempts: pd.DataFrame) -> pd.DataFrame:
    """
    Add arrival_delta, stem_gain, redirect_cost, exit_gain_time relative to
    same draft_year, combine_position, drill, and coarse depth/angle bands.
    """
    out = attempts.copy()
    for col in ("arrival_delta", "stem_gain", "redirect_cost", "exit_gain_time"):
        out[col] = np.nan

    mask = out["valid"] & out["break_depth"].notna() & out["angle"].notna()
    if not mask.any():
        return out

    sub = out.loc[mask].copy()
    sub["depth_band"] = (sub["break_depth"] / 2.0).round() * 2.0
    sub["angle_band"] = (sub["angle"] / 20.0).round() * 20.0
    grp_cols = ["combine_position", "draft_year", "drill", "depth_band", "angle_band"]

    med = sub.groupby(grp_cols)[["arrival", "stem_time", "redirect_time", "exit_time"]].transform("median")
    out.loc[mask, "arrival_delta"] = sub["arrival"] - med["arrival"]
    out.loc[mask, "stem_gain"] = med["stem_time"] - sub["stem_time"]
    out.loc[mask, "redirect_cost"] = sub["redirect_time"] - med["redirect_time"]
    out.loc[mask, "exit_gain_time"] = med["exit_time"] - sub["exit_time"]
    return out
