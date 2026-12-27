"""
Phase 2.5 — NFL movement counterparts from persisted Phase 1.1 Parquet frames.

Operates on processed/nfl_receiver_tracking_frames.parquet and processed/nfl_routes.parquet.
Preserves all 43,162 WR/TE routes and marks valid movement/cut/arrival flags explicitly.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
P = ROOT / "processed"
KEY = ["game_id", "play_id", "nfl_id"]

DEFS = {
    "speed1": ("s[onset+1s]", "yd/s", "Accessible early speed"),
    "accel1": ("(speed1 - s[onset])/1s", "yd/s^2", "First-second speed gain per second"),
    "path1": ("sum of XY steps over first 1s from onset", "yd", "Ground covered early"),
    "direct1": ("chord/path over first 1s", "fraction", "Early straightness (sensitive to release plan)"),
    "stem": ("mean s over 0.3 to 0.7s after onset", "yd/s", "Early route pace"),
    "peak2": ("max s over 2s after onset", "yd/s", "Sustained-window route speed ceiling"),
    "entry": ("s[center-0.3s]", "yd/s", "Speed into break"),
    "depth": ("x[center]-x[snap]", "yd", "Downfield cut location relative to snap"),
    "turn_time": ("center minus onset", "s", "Time to 45-degree heading"),
    "loss": ("entry minus min speed within +-0.3s", "yd/s", "Speed given up around direction change"),
    "exit": ("s[center+0.3s]", "yd/s", "Speed emerging from turn"),
    "retention": ("exit / entry", "ratio", "Speed preserved including early recovery"),
    "post": ("XY chord over 0.5s after center", "yd", "Ground gained after break"),
    "lateral_time": ("first signed lateral gain >=3yd after center, minus center", "s", "Exit to lateral landmark"),
    "arrival": ("turn_time + lateral_time", "s", "Total onset to landmark time"),
}
METRICS = [f"nfl_{k}" for k in DEFS]


def _build_arrays(r: pd.DataFrame, f: pd.DataFrame) -> np.ndarray:
    """Bounded 5-second post-snap tensor (N_routes x 51 ticks x [x, y, s])."""
    f = f.loc[f["tick"].between(0, 50)]
    idx = pd.MultiIndex.from_frame(r[KEY]).get_indexer(pd.MultiIndex.from_frame(f[KEY]))
    ok = idx >= 0
    f = f.loc[ok]
    idx = idx[ok]
    m = np.full((len(r), 51, 3), np.nan)
    m[idx, f["tick"].to_numpy(int)] = f[["x_dir", "y_dir", "s"]].to_numpy(float)
    good = np.isfinite(m).all(axis=2) & (m[:, :, 2] >= 0) & (m[:, :, 2] <= 13.0)
    good[:, 1:] &= np.hypot(np.diff(m[:, :, 0]), np.diff(m[:, :, 1])) <= 1.5
    m[~np.logical_and.accumulate(good, axis=1)] = np.nan
    return m


def _measure(r: pd.DataFrame, m: np.ndarray, variant: str = "base") -> tuple[pd.DataFrame, pd.DataFrame]:
    x, y, s = m.transpose(2, 0, 1)
    i = np.arange(len(s))
    if variant != "raw":
        sm = s.copy()
        sm[:, 1:-1] = (s[:, :-2] + s[:, 1:-1] + s[:, 2:]) / 3.0
        s = sm
    hit = (s[:, :10] > 1) & (s[:, 1:11] > 1) & (s[:, 2:12] > 1)
    shift = int(variant == "late")
    o = hit.argmax(1) + shift
    w = 9 if variant == "short" else 10
    valid = r["in_motion_at_ball_snap"].eq(False).to_numpy(dtype=bool) & hit.any(1) & np.isfinite(s[i, o + w])

    a = i[:, None]
    t = o[:, None] + np.arange(w + 1)
    path = np.hypot(np.diff(x[a, t]), np.diff(y[a, t])).sum(axis=1)
    speed = s[i, o + w]
    d = dict(
        speed1=speed,
        accel1=(speed - s[i, o]) / (w / 10.0),
        path1=path,
        direct1=np.hypot(x[i, o + w] - x[i, o], y[i, o + w] - y[i, o]) / np.where(path > 0, path, np.nan),
        stem=s[a, o[:, None] + np.arange(3, 7 if w == 9 else 8)].mean(1),
        peak2=s[a, o[:, None] + np.arange(w * 2 + 1)].max(1),
    )
    result = pd.DataFrame(d).where(pd.Series(valid), axis=0)
    for k in list(DEFS)[6:]:
        result[k] = np.nan

    flags = pd.DataFrame(
        dict(
            valid=valid,
            onset_s=np.where(hit.any(1), o / 10.0, np.nan),
            tracked_seconds=(np.isfinite(x).sum(axis=1) - 1) / 10.0,
            cut_side="unknown",
            last_lateral_yd=np.nan,
        )
    )
    flags.loc[flags["tracked_seconds"] < 0, "tracked_seconds"] = np.nan

    for j in i[valid & r["route_ran"].eq("OUT").to_numpy()]:
        X, Y, S = x[j], y[j], s[j]
        dx, dy = X[4:] - X[:-4], Y[4:] - Y[:-4]
        angle = np.degrees(np.arctan2(dy, dx))
        idx = np.flatnonzero((np.abs(angle) >= 45) & (X[2:-2] - X[0] >= 2) & (np.arange(2, 49) >= o[j] + 4))
        if not len(idx):
            continue
        c = int(idx[0]) + 2 + shift
        b = 2 if w == 9 else 3
        if c + b >= len(S) or not np.isfinite(S[c + b]) or S[c - b] < 2:
            continue
        sign = np.sign(Y[c + 2] - Y[c - 2])
        if sign == 0:
            continue
        lateral = sign * (Y[c:] - Y[c])
        if abs(angle[c - 2 - b]) > 30 or not (45 <= sign * angle[c - 2] <= 115) or lateral[b] < 0.5:
            continue
        entry, ex = float(S[c - b]), float(S[c + b])
        vals = [entry, float(X[c] - X[0]), (c - o[j]) / 10.0, entry - float(S[c - b : c + b + 1].min()), ex, ex / entry]
        p = c + (4 if w == 9 else 5)
        vals.append(float(np.hypot(X[p] - X[c], Y[p] - Y[c])) if p < len(X) else np.nan)
        reached = np.flatnonzero(lateral >= (2.5 if w == 9 else 3.0))
        lag = float(reached[0]) / 10.0 if len(reached) else np.nan
        vals.extend([lag, vals[2] + lag])
        result.iloc[j, 6:] = vals
        flags.at[j, "cut_side"] = "left" if sign > 0 else "right"
        flags.at[j, "last_lateral_yd"] = float(lateral[np.isfinite(lateral)][-1])

    flags["valid_cut"] = result["entry"].notna()
    flags["valid_arrival"] = result["arrival"].notna()
    result.columns = METRICS
    return result, flags


def run_nfl_movement(processed_dir: Path = P) -> pd.DataFrame:
    r = pd.read_parquet(processed_dir / "nfl_routes.parquet").reset_index(drop=True)
    r["position"] = r["combine_position"]
    r["drill"] = r["route_ran"]

    timed_keys = r.loc[r["timed"], KEY + ["play_direction", "throw_seconds"]]
    f = pd.read_parquet(
        processed_dir / "nfl_receiver_tracking_frames.parquet",
        columns=KEY + ["time", "x", "y", "s", "event"],
    )
    f = f.merge(timed_keys, on=KEY, how="inner")
    snap = f.loc[f["event"] == "ball_snap"].groupby(KEY)["time"].min().rename("snap")
    f = f.join(snap, on=KEY)
    elapsed = (f["time"] - f["snap"]).dt.total_seconds()
    tick = (elapsed * 10).round()
    keep = (elapsed * 10 - tick).abs().lt(0.001) & elapsed.ge(0) & elapsed.le(f["throw_seconds"])
    f = f.loc[keep].copy()
    f["tick"] = tick.loc[keep].astype(int)
    f = f.drop_duplicates(KEY + ["tick"])
    sign = f["play_direction"].map({"right": 1.0, "left": -1.0})
    f["x_dir"] = f["x"] * sign
    f["y_dir"] = f["y"] * sign

    m = _build_arrays(r, f)
    base, flags = _measure(r, m, variant="base")
    out = pd.concat([r, base, flags], axis=1)
    assert len(out) == 43162 and not out.duplicated(KEY).any()
    assert base.loc[~flags["valid"]].isna().all().all()
    assert base["nfl_direct1"].dropna().le(1.000001).all()

    out.to_parquet(processed_dir / "nfl_route_movement.parquet", index=False, compression="zstd")
    pd.DataFrame(
        [[f"nfl_{k}", *v] for k, v in DEFS.items()],
        columns=["metric", "definition", "units", "interpretation"],
    ).to_csv(processed_dir / "nfl_defs.csv", index=False)

    gcols = ["position", "draft_year", "season", "year_in_sample", "drill", "nfl_id"]
    g = out.groupby(gcols)
    prof = (
        g[METRICS]
        .mean()
        .join(g[METRICS].count().add_suffix("_n"))
        .join(g[["valid", "valid_cut", "valid_arrival"]].sum())
        .join(g.size().rename("routes"))
        .reset_index()
    )
    assert prof["routes"].sum() == len(r)
    prof.to_parquet(processed_dir / "player_route_movement_profiles.parquet", index=False, compression="zstd")

    rookie = out.query("year_in_sample == 1")
    ctx_cols = ["position", "drill", "lined_up_position", "in_motion_at_ball_snap", "team_coverage_man_zone", "play_direction", "cut_side"]
    rookie.groupby(ctx_cols, dropna=False).agg(
        routes=("play_id", "size"),
        players=("nfl_id", "nunique"),
        valid=("valid", "sum"),
        cuts=("valid_cut", "sum"),
        arrivals=("valid_arrival", "sum"),
        cushion=("cushion", "median"),
        release=("throw_seconds", "median"),
        depth=("nfl_depth", "median"),
    ).to_csv(processed_dir / "nfl_context.csv")

    # Sensitivity comparison (raw, late, short)
    def avg(z: pd.DataFrame) -> pd.DataFrame:
        return z.loc[rookie.index].groupby([rookie[k] for k in ["drill", "position", "nfl_id"]]).mean()

    orig = avg(base)
    parts = []
    for var in ("raw", "late", "short"):
        other = avg(_measure(r, m, variant=var)[0])
        diff = (orig - other).abs()
        for (dr, pos), grp in diff.groupby(level=[0, 1]):
            part = pd.DataFrame(dict(
                n=grp.count(),
                median_abs_change=grp.median(),
                baseline_n=orig.loc[(dr, pos)].count(),
                alt_n=other.loc[(dr, pos)].count(),
            ))
            parts.append(part.rename_axis("metric").reset_index().assign(drill=dr, position=pos, variant=var))
    pd.concat(parts, ignore_index=True).to_csv(processed_dir / "nfl_sensitivity.csv", index=False)
    print(f"Saved nfl_route_movement.parquet: {len(out):,} rows | valid={int(flags.valid.sum()):,} | cuts={int(flags.valid_cut.sum()):,} | arrivals={int(flags.valid_arrival.sum()):,}")
    return out


if __name__ == "__main__":
    run_nfl_movement()
