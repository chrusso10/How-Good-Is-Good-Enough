"""
Phase 2 Master Runner — Combine traits, geometry audit, physical adjustments,
NFL movement counterparts, and reliability / trait registry.

Reads strictly from Phase 1.1 outputs in ./processed/.
Does NOT modify raw CSVs, build composite grades, or optimize against NFL outcomes.
"""
from __future__ import annotations
from pathlib import Path
import sys
import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tracking_processing import normalize_attempt, detect_onset
from drill_segmentation import (
    PRIORITY_DRILLS,
    TURNING_DRILLS,
    find_break_center,
    check_attempt_validity,
    summarize_drill_geometry,
)
from linear_traits import compute_linear_traits
from braking_traits import compute_braking_traits
from direction_traits import compute_direction_and_phase_traits
from movement_efficiency import compute_efficiency_metrics, add_matched_phase_deltas
from physical_traits import build_player_athletic_traits
from nfl_movement import run_nfl_movement
from reliability import run_reliability

ROOT = SRC.parent
P = ROOT / "processed"

COMBINE_DEFS = [
    ("peak_speed", "Maximum recorded s from onset", "yd/s", "Observed ceiling within clip"),
    ("robust_peak", "95th percentile of smoothed speed", "yd/s", "Upper movement speed"),
    ("sustained_peak", "Max mean over 6 frames (0.5 s)", "yd/s", "Sustained ceiling"),
    ("peak_time", "First time at max smoothed speed", "s", "Runway to peak"),
    ("early_speed", "Speed at 1.0 s post-onset", "yd/s", "Speed off release"),
    ("initial_accel", "(s[1s]-s[0])/1s", "yd/s^2", "Launch acceleration"),
    ("sustained_accel", "(s[2s]-s[0])/2s", "yd/s^2", "Longer build acceleration"),
    ("t5", "First observed path crossing 5 yd", "s", "Short burst"),
    ("t10", "First observed path crossing 10 yd", "s", "Early travel"),
    ("speed10", "Speed at first 10 path yards", "yd/s", "Speed built at common travel"),
    ("to_seven", "First time at 7 yd/s", "s", "Access to running speed"),
    ("to_90", "First time at 90% of robust peak", "s", "Within-event ramp"),
    ("late_speed", "Mean speed at 30-38 path yd (40/GO)", "yd/s", "Late sprint"),
    ("avg5_10", "Mean speed over 5-10 path yd", "yd/s", "Matched movement window"),
    ("early_excess", "10-yd path minus displacement", "yd", "Early deviation from straight line"),
    ("angle", "Wrapped heading change across +-0.5 s", "deg", "Turn demand"),
    ("omega", "Max |angular velocity| across +-0.3 s", "deg/s", "Turn rate"),
    ("curvature", "Mean curvature across +-0.3 s", "rad/yd", "Path bend"),
    ("radius", "1 / mean curvature", "yd", "Effective turn radius"),
    ("break_depth", "Forward disp at break center", "yd", "Stem depth"),
    ("entry_speed", "Speed 0.3 s before break", "yd/s", "Approach pace"),
    ("min_speed", "Min speed within +-0.3 s", "yd/s", "Floor in cut"),
    ("lost_speed", "Entry minus min speed", "yd/s", "Speed sacrifice"),
    ("retention", "Min / entry speed", "fraction", "Speed preserved in cut"),
    ("peak_brake", "Min signed ds/dt in +-0.3 s", "yd/s^2", "Sharpest deceleration"),
    ("brake_time", "Local pre-min max to min in +-0.3 s", "s", "Observed slowing window"),
    ("brake_distance", "Path distance over braking window", "yd", "Space to slow"),
    ("brake_intensity", "Speed lost / braking duration", "yd/s^2", "Average slowing"),
    ("redirect_time", "Time 20 deg -> 70 deg heading", "s", "Redirect duration"),
    ("redirect_distance", "Path 20 deg -> 70 deg heading", "yd", "Redirect space"),
    ("turn_efficiency", "Chord / path 20->70 deg", "fraction", "Local turn directness"),
    ("exit_speed", "Speed at break + 0.3 s", "yd/s", "Immediate exit"),
    ("speed05", "Speed at break + 0.5 s", "yd/s", "Early recovery"),
    ("speed1", "Speed at break + 1.0 s", "yd/s", "Extended recovery"),
    ("exit_accel", "(s[+0.5s]-s[break])/0.5s", "yd/s^2", "Net post-break build"),
    ("exit_gain", "Displacement at +0.5 s from break", "yd", "Space traversed after break"),
    ("recovery_time", "First post-break time at entry speed (<=1s)", "s", "Conditional recovery"),
    ("stem_time", "Onset to 20 deg heading", "s", "Pre-redirection stem time"),
    ("exit_time", "70 deg heading to 3 yd lateral", "s", "Finish segment"),
    ("arrival", "Onset to 3 yd lateral after break", "s", "Total arrival time"),
    ("lateral_time", "Break center to 3 yd lateral", "s", "Width time after turn"),
    ("arrival_delta", "Arrival minus matched band median", "s", "Local timing delta"),
    ("stem_gain", "Matched median stem minus own", "s", "Relative stem time saved"),
    ("redirect_cost", "Own redirect minus matched median", "s", "Relative turn cost"),
    ("exit_gain_time", "Matched median exit minus own", "s", "Relative finish advantage"),
    ("path_efficiency", "Net displacement / total path", "fraction", "Overall directness"),
    ("excess_yd", "Total path minus net displacement", "yd", "Total excess movement"),
]


def extract_combine_traits() -> tuple[pd.DataFrame, pd.DataFrame]:
    print("--- Phase 2: Extracting Combine receiver traits ---")
    cf = pd.read_parquet(P / "combine_tracking_frames.parquet")
    cf = cf[cf["combine_position"].isin(["WR", "TE"]) & cf["drill"].isin(PRIORITY_DRILLS)].copy()
    print(f"WR/TE priority drill frames: {len(cf):,} across {cf['event_id'].nunique():,} events")

    rows = []
    norm_frames = []
    for (nfl_id, yr, pos, event_id, drill, attempt), grp in cf.groupby(
        ["nfl_id", "draft_year", "combine_position", "event_id", "drill", "attempt"],
        sort=False,
    ):
        d = normalize_attempt(grp)
        onset_i = detect_onset(d, speed_col="s", threshold=1.0, min_frames=3)
        valid, reason = check_attempt_validity(d, onset_i)
        rec = dict(
            nfl_id=nfl_id,
            draft_year=yr,
            position=pos,
            combine_position=pos,
            event_id=event_id,
            drill=drill,
            attempt=attempt,
            n_frames=len(d),
            duration_s=float(d["t_rel"].iloc[-1]),
            valid=valid,
            invalid_reason=reason,
            onset_frame=onset_i if onset_i is not None else np.nan,
            onset_t_s=float(d["t_rel"].iloc[onset_i]) if onset_i is not None else np.nan,
        )
        if valid and onset_i is not None:
            lin = compute_linear_traits(d, onset_i, drill)
            eff = compute_efficiency_metrics(d, onset_i)
            break_i = find_break_center(d, onset_i) if drill in TURNING_DRILLS else None
            brk = compute_braking_traits(d, onset_i, break_i)
            dir_ph = compute_direction_and_phase_traits(
                d, onset_i, break_i, brk["entry_speed"], brk["min_speed"]
            )
            rec.update(lin)
            rec.update(eff)
            rec.update(brk)
            rec.update(dir_ph)
            rec["break_frame"] = break_i if break_i is not None else np.nan
            rec["break_t_s"] = float(d["t_rel"].iloc[break_i]) if break_i is not None else np.nan
        rows.append(rec)
        # Keep slim normalized frame subset for Phase 2 visualizations
        keep = d[["nfl_id", "draft_year", "combine_position", "event_id", "drill", "attempt", "t_rel", "x_rot", "y_rot", "s", "s_smooth3", "ds_dt", "heading_deg"]].copy()
        keep["t_from_break"] = keep["t_rel"] - rec.get("break_t_s", np.nan)
        norm_frames.append(keep)

    att = pd.DataFrame(rows)
    att = add_matched_phase_deltas(att)
    att.to_parquet(P / "combine_attempt_traits.parquet", index=False, compression="zstd")

    nf = pd.concat(norm_frames, ignore_index=True)
    nf.to_parquet(P / "combine_normalized_frames.parquet", index=False, compression="zstd")

    # Drill geometry audit
    geom = summarize_drill_geometry(att)
    geom.to_csv(P / "drill_geometry_audit.csv", index=False)

    # Player x drill aggregation (valid attempts only)
    defs_df = pd.DataFrame(COMBINE_DEFS, columns=["metric", "definition", "units", "interpretation"])
    defs_df.to_csv(P / "combine_defs.csv", index=False)
    metric_cols = [m for m in defs_df["metric"] if m in att.columns]
    v = att[att["valid"]].copy()
    pdt = (
        v.groupby(["nfl_id", "draft_year", "position", "drill"], as_index=False)[metric_cols]
        .mean()
    )
    pdt_cnt = v.groupby(["nfl_id", "draft_year", "position", "drill"]).size().rename("valid_attempts").reset_index()
    pdt = pdt.merge(pdt_cnt, on=["nfl_id", "draft_year", "position", "drill"], validate="1:1")
    pdt["valid"] = True
    pdt.to_parquet(P / "combine_player_drill_traits.parquet", index=False, compression="zstd")

    print(f"Saved combine_attempt_traits.parquet: {len(att):,} attempts ({int(att.valid.sum()):,} valid)")
    print(f"Saved combine_player_drill_traits.parquet: {len(pdt):,} player-drill rows")
    return att, pdt


def main() -> None:
    extract_combine_traits()
    print("\n--- Phase 2: Building physical & adjusted traits ---")
    pat = build_player_athletic_traits(P)
    print(f"Saved player_athletic_traits.parquet: {pat.shape}")
    print("\n--- Phase 2: Running NFL movement counterparts ---")
    run_nfl_movement(P)
    print("\n--- Phase 2: Running reliability, clustering, VIF & trait registry ---")
    run_reliability(P)
    print("\n=== Phase 2 data pipeline complete ===")


if __name__ == "__main__":
    main()
