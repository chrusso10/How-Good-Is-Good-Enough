"""
Phase 1.1 — Canonical Local Data Foundation & Validation
NFL Big Data Bowl 2027

Runs strictly against read-only raw CSVs in ./nfl-big-data-bowl-2027/.
Writes all outputs to ./processed/, ./figures/phase_1_1/, and ./research/.
Stops after Phase 1.1 validation — does NOT perform Phase 2 trait engineering.
"""
from pathlib import Path
import json
import hashlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "nfl-big-data-bowl-2027"
PROCESSED = ROOT / "processed"
FIGS = ROOT / "figures" / "phase_1_1"
RESEARCH = ROOT / "research"
for d in (PROCESSED, FIGS, RESEARCH):
    if d.resolve().is_relative_to(RAW.resolve()):
        raise ValueError(f"Refusing to write inside raw data dir: {d}")
    d.mkdir(parents=True, exist_ok=True)


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def unique(df: pd.DataFrame, keys: list[str]) -> None:
    check(not df[keys].isna().any().any(), f"Null key values in {keys}")
    check(not df.duplicated(keys).any(), f"Duplicate keys in {keys}")


def main() -> None:
    print("=== Phase 1.1 Local Canonical Pipeline ===")
    key = ["game_id", "play_id", "nfl_id"]
    pid = ["nfl_id", "draft_year"]

    # ------------------------------------------------------------------
    # 1. Player master (all 510 players)
    # ------------------------------------------------------------------
    players = pd.read_csv(RAW / "players.csv")
    results = pd.read_csv(RAW / "combine_results.csv")
    games = pd.read_csv(RAW / "games.csv", usecols=["game_id", "season", "season_type", "week"])
    master = players.merge(results, on=pid, how="left", validate="1:1")
    unique(master, ["nfl_id"])
    check(len(master) == 510, f"Expected 510 players, got {len(master)}")
    check(master["combine_position"].notna().all(), "Missing combine_position linkage")

    receivers = master[master["combine_position"].isin(["WR", "TE"])]
    ids = receivers[pid + ["nfl_position", "combine_position", "display_name"]].copy()
    print(f"Players: {len(master)} | Combine WR: {(master.combine_position=='WR').sum()} | NFL WR: {(master.nfl_position=='WR').sum()}")

    # ------------------------------------------------------------------
    # 2. Combine tracking (PLAYER only, harmonized drills, dual distance)
    # ------------------------------------------------------------------
    print("\n--- Processing Combine tracking ---")
    c_raw = pd.read_csv(RAW / "combine_tracking.csv")
    c = c_raw.loc[c_raw["entity_type"] == "PLAYER"].copy()
    c["source_drill"] = c["drill_name"]
    c["drill"] = c["drill_name"].replace({"SPEED_OUT_LEFT": "SPEED_OUT_ROUTE_LEFT"})
    c["time"] = pd.to_datetime(c["time"], format="ISO8601")
    c = c.merge(
        master[["nfl_id", "combine_position", "nfl_position"]],
        on="nfl_id", how="left", validate="m:1"
    )
    ek = ["nfl_id", "draft_year", "event_id", "attempt"]
    c = c.sort_values(ek + ["time"]).reset_index(drop=True)
    unique(c, ["nfl_id", "event_id", "time"])

    g = c.groupby(ek, sort=False)
    c["frame"] = g.cumcount()
    c["dt"] = g["time"].diff().dt.total_seconds()
    c["dx"] = g["x"].diff()
    c["dy"] = g["y"].diff()
    c["coord_step"] = np.hypot(c["dx"], c["dy"])

    # Normalized coordinates anchored at each attempt's frame-0 position
    x0 = g["x"].transform("first")
    y0 = g["y"].transform("first")
    c["x_norm"] = c["x"] - x0
    c["y_norm"] = c["y"] - y0

    combine_cols = [
        "draft_year", "event_id", "nfl_id", "combine_position", "nfl_position",
        "entity_type", "drill_type", "drill", "source_drill", "attempt",
        "time", "frame", "dt", "x", "y", "x_norm", "y_norm",
        "dx", "dy", "coord_step", "s", "a", "dis", "dir",
    ]
    c[combine_cols].to_parquet(PROCESSED / "combine_tracking_frames.parquet", index=False, compression="zstd")
    print(f"Saved combine_tracking_frames.parquet: {len(c):,} PLAYER frames")

    attempt = c.groupby(
        ["nfl_id", "draft_year", "combine_position", "nfl_position", "event_id", "drill", "source_drill", "attempt"],
        as_index=False,
    ).agg(
        frames=("frame", "size"),
        start=("time", "min"),
        end=("time", "max"),
        max_gap_s=("dt", "max"),
        distance_sum_dis=("dis", "sum"),
        distance_coord=("coord_step", "sum"),
        peak_speed=("s", "max"),
        mean_speed=("s", "mean"),
        peak_accel=("a", "max"),
    )
    attempt["duration_s"] = (attempt["end"] - attempt["start"]).dt.total_seconds()
    attempt["distance_ratio"] = np.where(
        attempt["distance_coord"] > 0,
        attempt["distance_sum_dis"] / attempt["distance_coord"],
        np.nan,
    )
    unique(attempt, ["nfl_id", "event_id"])
    check(attempt["frames"].sum() == len(c), "Lost Combine frames in aggregation")
    attempt.to_parquet(PROCESSED / "combine_attempt_summary.parquet", index=False, compression="zstd")
    attempt.to_csv(PROCESSED / "combine_attempt_summary.csv", index=False)

    # Distance discrepancy audit table
    audit_rows = []
    for scope, grp in [("ALL_PLAYER_ATTEMPTS", attempt)] + [
        (f"YEAR_{yr}", d) for yr, d in attempt.groupby("draft_year")
    ]:
        audit_rows.append(dict(
            scope=scope,
            attempts=len(grp),
            median_sum_dis=grp["distance_sum_dis"].median(),
            median_coord_dist=grp["distance_coord"].median(),
            median_ratio=grp["distance_ratio"].median(),
            p25_ratio=grp["distance_ratio"].quantile(0.25),
            p75_ratio=grp["distance_ratio"].quantile(0.75),
        ))
    forty = attempt[attempt["drill"] == "FORTY_YARD_DASH"]
    for yr, grp in [("ALL", forty)] + [(str(y), d) for y, d in forty.groupby("draft_year")]:
        audit_rows.append(dict(
            scope=f"FORTY_YARD_DASH_{yr}",
            attempts=len(grp),
            median_sum_dis=grp["distance_sum_dis"].median(),
            median_coord_dist=grp["distance_coord"].median(),
            median_ratio=grp["distance_ratio"].median(),
            p25_ratio=grp["distance_ratio"].quantile(0.25),
            p75_ratio=grp["distance_ratio"].quantile(0.75),
        ))
    dist_audit = pd.DataFrame(audit_rows)
    dist_audit.to_csv(PROCESSED / "combine_distance_audit.csv", index=False)
    print(f"Median distance ratio (all PLAYER attempts): {attempt['distance_ratio'].median():.4f}")
    print(f"FORTY_YARD_DASH median sum(dis): {forty['distance_sum_dis'].median():.2f} yd | coord: {forty['distance_coord'].median():.2f} yd")

    # ------------------------------------------------------------------
    # 3. NFL routes (REG, non-nullified, Combine WR/TE)
    # ------------------------------------------------------------------
    print("\n--- Loading player_play & NFL game tracking ---")
    pp_cols = [
        "game_id", "play_id", "nfl_id", "team_abbr", "possession_team",
        "lined_up_position", "down", "yards_to_go", "play_direction",
        "offense_formation", "receiver_alignment", "pass_result", "pass_length",
        "play_nullified_by_penalty", "team_coverage_man_zone", "team_coverage_type",
        "in_motion_at_ball_snap", "target", "rec_yards", "yards_after_catch",
        "expected_yards_after_catch", "route_ran", "separation_at_pass_forward",
        "cushion", "dropback_duration",
    ]
    plays = (
        pd.read_csv(RAW / "player_play.csv", usecols=pp_cols)
        .merge(ids, on="nfl_id", validate="m:1")
        .merge(games, on="game_id", validate="m:1", how="left")
    )
    check(plays["season"].notna().all(), "Unmatched game_id in player_play")
    plays = plays.query("season_type == 'REG' and play_nullified_by_penalty == 'N'").copy()
    plays["year_in_sample"] = plays["season"] - plays["draft_year"] + 1
    routes = plays.dropna(subset=["route_ran"]).copy()
    unique(routes, key)

    routes["family"] = np.select(
        [routes["route_ran"].isin(["GO", "POST"]), routes["route_ran"].isin(["SLANT", "OUT", "HITCH"])],
        ["Vertical", "Breaking"],
        "Other",
    )
    routes["measured"] = routes["separation_at_pass_forward"].notna()
    routes["reception"] = (routes["target"] == True) & (routes["pass_result"] == "C")
    routes["yac_oe"] = np.where(
        routes["yards_after_catch"].notna() & routes["expected_yards_after_catch"].notna(),
        routes["yards_after_catch"] - routes["expected_yards_after_catch"],
        np.nan,
    )

    # Read 2023-2025 NFL frame-level tracking, persist compressed Parquet & compute timing
    timing_parts = []
    nfl_frame_parts = []
    id_set = set(ids["nfl_id"].tolist())
    for year in (2023, 2024, 2025):
        yr_keys = routes.loc[routes["season"] == year, key + ["play_direction", "draft_year", "combine_position", "route_ran"]]
        chunks = []
        use = ["game_id", "play_id", "nfl_id", "time", "x", "y", "s", "a", "dis", "dir", "event"]
        for ch in pd.read_csv(RAW / f"game_tracking_{year}.csv", usecols=use, chunksize=400_000):
            sub = ch[ch["nfl_id"].isin(id_set)]
            if len(sub):
                chunks.append(sub.merge(yr_keys, on=key, validate="m:1"))
        f = pd.concat(chunks, ignore_index=True)
        f["time"] = pd.to_datetime(f["time"], format="ISO8601")
        f = f.sort_values(key + ["time"]).reset_index(drop=True)
        unique(f, key + ["time"])
        f["season"] = year

        fg = f.groupby(key, sort=False)
        f["frame"] = fg.cumcount()
        f["dt"] = fg["time"].diff().dt.total_seconds()
        f["dx"] = fg["x"].diff()
        f["dy"] = fg["y"].diff()
        f["coord_step"] = np.hypot(f["dx"], f["dy"])

        # Normalize play direction so offense moves in +x direction
        sign = f["play_direction"].map({"right": 1.0, "left": -1.0})
        f["x_norm"] = f["x"] * sign
        f["y_norm"] = f["y"] * sign

        # Timing summaries
        for ev in ("ball_snap", "pass_forward"):
            t_ev = f.loc[f["event"] == ev, key + ["time"]].groupby(key)["time"].min().rename(ev)
            f = f.merge(t_ev, on=key, how="left")
        elapsed = (f["time"] - f["ball_snap"]).dt.total_seconds()
        f["throw_seconds"] = (f["pass_forward"] - f["ball_snap"]).dt.total_seconds()
        f["early_speed"] = f["s"].where(elapsed.between(0, 2.5) & (f["time"] <= f["pass_forward"]))
        snap_x = f["x"].where(elapsed == 0).groupby([f[k] for k in key]).transform("max")
        f["dx_throw"] = f["x"].where(f["time"] == f["pass_forward"]) - snap_x

        t_agg = f.groupby(key, as_index=False).agg(
            frames=("time", "size"),
            throw_seconds=("throw_seconds", "first"),
            early_speed=("early_speed", "max"),
            dx_throw=("dx_throw", "first"),
            nfl_distance_sum_dis=("dis", "sum"),
            nfl_distance_coord=("coord_step", "sum"),
        )
        timing_parts.append(t_agg)

        save_cols = [
            "season", "draft_year", "combine_position", "game_id", "play_id", "nfl_id",
            "route_ran", "play_direction", "time", "frame", "dt",
            "x", "y", "x_norm", "y_norm", "dx", "dy", "coord_step",
            "s", "a", "dis", "dir", "event",
        ]
        nfl_frame_parts.append(f[save_cols])
        print(f"  NFL {year}: {len(f):,} frames across {len(t_agg):,} routes")

    nfl_frames = pd.concat(nfl_frame_parts, ignore_index=True)
    nfl_frames.to_parquet(PROCESSED / "nfl_receiver_tracking_frames.parquet", index=False, compression="zstd")
    print(f"Saved nfl_receiver_tracking_frames.parquet: {len(nfl_frames):,} frames")

    timing = pd.concat(timing_parts, ignore_index=True)
    routes = routes.merge(timing, on=key, how="left", validate="1:1")
    routes["timed"] = routes["throw_seconds"].gt(0) & routes["early_speed"].notna()
    routes["depth_at_throw"] = routes.pop("dx_throw") * routes["play_direction"].map({"right": 1.0, "left": -1.0})
    routes.loc[~routes["timed"], ["early_speed", "depth_at_throw"]] = np.nan
    routes["measured_target"] = routes["measured"] & (routes["target"] == True)
    routes["measured_timed"] = routes["measured"] & routes["timed"]

    routes.to_parquet(PROCESSED / "nfl_routes.parquet", index=False, compression="zstd")

    # Rookie Combine WR exports (all 16,931 vs 14,810 separation subset)
    r_wr = routes[(routes["combine_position"] == "WR") & (routes["year_in_sample"] == 1)].copy()
    r_wr.to_csv(PROCESSED / "rookie_wr_routes.csv", index=False)
    r_wr_sep = r_wr[r_wr["measured"]].copy()
    r_wr_sep.to_csv(PROCESSED / "rookie_wr_routes_separation.csv", index=False)
    check(len(r_wr) == 16931, f"Expected 16931 rookie WR routes, got {len(r_wr)}")
    check(len(r_wr_sep) == 14810, f"Expected 14810 measured rookie WR routes, got {len(r_wr_sep)}")
    check(int(r_wr_sep["target"].sum()) == 3025, f"Expected 3025 measured rookie WR targets, got {int(r_wr_sep['target'].sum())}")

    # ------------------------------------------------------------------
    # 4. Production summaries & player-season-route profiles
    # ------------------------------------------------------------------
    def agg_stats(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
        out = df.groupby(group_cols, dropna=False).agg(
            routes=("play_id", "size"),
            games=("game_id", "nunique"),
            targets=("target", "sum"),
            receptions=("reception", "sum"),
            measured=("measured", "sum"),
            timed=("timed", "sum"),
            measured_timed=("measured_timed", "sum"),
            measured_targets=("measured_target", "sum"),
            rec_yards=("rec_yards", "sum"),
            yac=("yards_after_catch", "sum"),
            exp_yac=("expected_yards_after_catch", "sum"),
            yac_oe=("yac_oe", "sum"),
            separation_mean=("separation_at_pass_forward", "mean"),
            separation_median=("separation_at_pass_forward", "median"),
            separation_sd=("separation_at_pass_forward", "std"),
            early_speed_mean=("early_speed", "mean"),
            depth_mean=("depth_at_throw", "mean"),
            cushion_mean=("cushion", "mean"),
        ).reset_index()
        out["unmeasured"] = out["routes"] - out["measured"]
        out["tprr"] = out["targets"] / out["routes"]
        out["catch_pct"] = out["receptions"] / out["targets"].replace(0, np.nan)
        out["yprr"] = out["rec_yards"] / out["routes"]
        out["yac_per_rec"] = out["yac"] / out["receptions"].replace(0, np.nan)
        return out

    # Route-level summary (all 16,931 eligible rookie Combine WRs)
    route_sum = agg_stats(r_wr, ["route_ran"]).sort_values("routes", ascending=False)
    route_sum.to_csv(PROCESSED / "rookie_wr_route_summary.csv", index=False)

    # Player-season rookie WR production summary (80 players)
    prod = agg_stats(r_wr, ["nfl_id", "display_name", "draft_year", "season"])
    prod.to_csv(PROCESSED / "rookie_wr_production.csv", index=False)

    # Player-season-route (and family) profiles (WR + TE, all seasons)
    grp_base = ["nfl_id", "display_name", "nfl_position", "combine_position", "draft_year", "season", "year_in_sample"]
    p_fam = agg_stats(routes, grp_base + ["family"]).rename(columns={"family": "assignment"})
    p_fam["level"] = "family"
    p_rt = agg_stats(routes, grp_base + ["route_ran"]).rename(columns={"route_ran": "assignment"})
    p_rt["level"] = "route_ran"
    profiles = pd.concat([p_fam, p_rt], ignore_index=True)
    check(profiles.groupby("level")["routes"].sum().eq(len(routes)).all(), "Profile route totals mismatch")
    profiles.to_parquet(PROCESSED / "player_route_profiles.parquet", index=False, compression="zstd")

    # ------------------------------------------------------------------
    # 5. Coverage & alignment profiles
    # ------------------------------------------------------------------
    cov_prof = agg_stats(routes, grp_base + ["route_ran", "team_coverage_man_zone"])
    cov_prof.to_parquet(PROCESSED / "player_season_route_coverage.parquet", index=False, compression="zstd")
    cov_prof[(cov_prof["combine_position"] == "WR") & (cov_prof["year_in_sample"] == 1)].to_csv(
        PROCESSED / "rookie_wr_route_coverage.csv", index=False
    )

    aln_prof = agg_stats(routes, grp_base + ["route_ran", "lined_up_position", "receiver_alignment"])
    aln_prof.to_parquet(PROCESSED / "player_season_route_alignment.parquet", index=False, compression="zstd")
    aln_prof[(aln_prof["combine_position"] == "WR") & (aln_prof["year_in_sample"] == 1)].to_csv(
        PROCESSED / "rookie_wr_route_alignment.csv", index=False
    )

    # Player-seasons exposure table (including zeros through 2025)
    season = ids.merge(pd.DataFrame({"season": [2023, 2024, 2025]}), how="cross").query("season >= draft_year").copy()
    season["year_in_sample"] = season["season"] - season["draft_year"] + 1
    off = plays[plays["team_abbr"] == plays["possession_team"]]
    season = season.merge(
        off.groupby(grp_base, as_index=False).agg(
            observed_offensive_rows=("game_id", "size"),
            observed_offensive_games=("game_id", "nunique"),
        ),
        on=grp_base, how="left",
    )
    season = season.merge(
        routes.groupby(grp_base, as_index=False).agg(
            routes=("play_id", "size"),
            measured=("measured", "sum"),
            targets=("target", "sum"),
            timed=("timed", "sum"),
        ),
        on=grp_base, how="left",
    )
    cnt_cols = ["observed_offensive_rows", "observed_offensive_games", "routes", "measured", "targets", "timed"]
    season[cnt_cols] = season[cnt_cols].fillna(0).astype(int)
    season.to_parquet(PROCESSED / "player_seasons.parquet", index=False, compression="zstd")

    master_out = master.merge(
        season.query("year_in_sample == 1")[["nfl_id"] + cnt_cols].set_index("nfl_id").add_prefix("rookie_"),
        on="nfl_id", how="left", validate="1:1",
    )
    master_out.to_parquet(PROCESSED / "player_master.parquet", index=False, compression="zstd")
    master_out.to_csv(PROCESSED / "player_master.csv", index=False)

    # ------------------------------------------------------------------
    # 6. Paired-drill eligibility (Combine-listed vs NFL-listed WR)
    # ------------------------------------------------------------------
    pair_drills = ["SPEED_OUT_ROUTE_LEFT", "CURL_ROUTE_RIGHT"]
    pair_rows = []
    for pop_name, col in [("Combine-listed WR", "combine_position"), ("NFL-listed WR", "nfl_position")]:
        pop_ids = set(master.loc[master[col] == "WR", "nfl_id"])
        sub = attempt[attempt["nfl_id"].isin(pop_ids)]
        tab = pd.crosstab(sub["nfl_id"], sub["drill"]).reindex(columns=pair_drills, fill_value=0)
        both = tab[tab.min(axis=1) > 0]
        rep_both = tab[tab.min(axis=1) > 1]
        op = routes[(routes["year_in_sample"] == 1) & (routes["nfl_id"].isin(both.index))]
        freq = pd.crosstab(op["nfl_id"], op["route_ran"]).reindex(columns=["OUT", "HITCH"], fill_value=0)
        pair_rows.append(dict(
            population=pop_name,
            total_wrs=len(pop_ids),
            both_drills_tracked=len(both),
            both_drills_repeated=len(rep_both),
            rookie_out_ge_10=int((freq["OUT"] >= 10).sum()),
            rookie_hitch_ge_10=int((freq["HITCH"] >= 10).sum()),
            rookie_both_ge_10=int((freq.min(axis=1) >= 10).sum()),
            rookie_both_ge_20=int((freq.min(axis=1) >= 20).sum()),
            note="Difference is Elijah Higgins (nfl_id=56062, 2023): Combine WR -> NFL TE",
        ))
    pair_df = pd.DataFrame(pair_rows)
    pair_df.to_csv(PROCESSED / "paired_drill_eligibility.csv", index=False)
    print("\nPaired-drill eligibility:")
    print(pair_df.drop(columns=["note"]).to_string(index=False))

    # ------------------------------------------------------------------
    # 7. Validation summary + source hashes
    # ------------------------------------------------------------------
    val = [
        ("player_master_count", len(master_out)),
        ("combine_wr_count", int((master_out["combine_position"] == "WR").sum())),
        ("nfl_wr_count", int((master_out["nfl_position"] == "WR").sum())),
        ("combine_player_frames", len(c)),
        ("combine_player_attempts", len(attempt)),
        ("combine_max_gap_s", float(c["dt"].max())),
        ("combine_median_distance_ratio", float(attempt["distance_ratio"].median())),
        ("forty_median_sum_dis", float(forty["distance_sum_dis"].median())),
        ("forty_median_coord_dist", float(forty["distance_coord"].median())),
        ("nfl_receiver_frames", len(nfl_frames)),
        ("nfl_routes_all_wr_te", len(routes)),
        ("rookie_wr_routes_all", len(r_wr)),
        ("rookie_wr_routes_separation", len(r_wr_sep)),
        ("rookie_wr_targets_all", int(r_wr["target"].sum())),
        ("rookie_wr_targets_separation", int(r_wr_sep["target"].sum())),
        ("rookie_wr_receptions_all", int(r_wr["reception"].sum())),
        ("paired_combine_wr_both_drills", int(pair_df.loc[0, "both_drills_tracked"])),
        ("paired_nfl_wr_both_drills", int(pair_df.loc[1, "both_drills_tracked"])),
    ]
    pd.DataFrame(val, columns=["check", "value"]).to_csv(PROCESSED / "phase1_1_validation.csv", index=False)

    hashes = {}
    for p in sorted(RAW.glob("*.csv")):
        h = hashlib.sha256()
        with p.open("rb") as fh:
            for blk in iter(lambda: fh.read(2**20), b""):
                h.update(blk)
        hashes[p.name] = h.hexdigest()
    (PROCESSED / "sources.json").write_text(json.dumps(hashes, indent=2))

    # ------------------------------------------------------------------
    # 8. Exploratory Phase 1.1 visualizations
    # ------------------------------------------------------------------
    navy, teal, orange = "#132d49", "#087f79", "#c05621"
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "text.color": navy})

    # Chart 1: Combine distance discrepancy
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    yr_rows = dist_audit[dist_audit["scope"].str.startswith("YEAR_")].copy()
    yr_labels = [s.replace("YEAR_", "") for s in yr_rows["scope"]]
    axes[0].bar(yr_labels, yr_rows["median_ratio"], color=teal, width=0.55)
    axes[0].axhline(1.0, color=navy, ls="--", lw=1, alpha=0.6)
    axes[0].set(ylim=(0, 1.15), ylabel="Median sum(dis) / coord distance", title="Combine distance ratio by draft year")
    for i, v in enumerate(yr_rows["median_ratio"]):
        axes[0].text(i, v + 0.03, f"{v:.2f}", ha="center", fontweight="bold")

    f_rows = dist_audit[dist_audit["scope"].str.startswith("FORTY_YARD_DASH_") & (dist_audit["scope"] != "FORTY_YARD_DASH_ALL")]
    x = np.arange(len(f_rows))
    axes[1].bar(x - 0.18, f_rows["median_sum_dis"], width=0.34, color=orange, label="sum(dis)")
    axes[1].bar(x + 0.18, f_rows["median_coord_dist"], width=0.34, color=navy, label="Coord-derived")
    axes[1].axhline(40.0, color=teal, ls="--", lw=1, alpha=0.7)
    axes[1].set(xticks=x, xticklabels=[s.split("_")[-1] for s in f_rows["scope"]], ylabel="Median distance (yd)", title="40-yard dash: sum(dis) vs. coord distance")
    axes[1].legend(frameon=False)
    fig.savefig(FIGS / "01_combine_distance_discrepancy.png", dpi=180, facecolor="white")
    plt.close(fig)

    # Chart 2: Top 8 rookie WR routes — TPRR vs separation
    top8 = route_sum.head(8).iloc[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), layout="constrained", sharey=True)
    axes[0].barh(top8["route_ran"], top8["tprr"] * 100, color=navy, height=0.62)
    axes[0].set(xlabel="Target rate on all eligible routes (%)", title="TPRR across top rookie WR routes")
    for i, v in enumerate(top8["tprr"] * 100):
        axes[0].text(v + 0.5, i, f"{v:.1f}%", va="center", fontsize=9, fontweight="bold")

    axes[1].barh(top8["route_ran"], top8["separation_mean"], color=teal, height=0.62, label="Mean")
    axes[1].scatter(top8["separation_median"], np.arange(len(top8)), color=orange, zorder=5, label="Median")
    axes[1].set(xlabel="Separation at pass forward (yd)", xlim=(0, 4.2), title="Separation does not explain TPRR alone")
    axes[1].legend(frameon=False, loc="lower right")
    fig.savefig(FIGS / "02_rookie_wr_route_outcomes.png", dpi=180, facecolor="white")
    plt.close(fig)

    # Chart 3: Coverage & Alignment splits (rookie WRs)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    cov_s = r_wr.groupby("team_coverage_man_zone").agg(routes=("play_id", "size"), sep=("separation_at_pass_forward", "mean"))
    cov_s = cov_s.reindex(["ZONE_COVERAGE", "MAN_COVERAGE"]).dropna()
    axes[0].bar(["Zone", "Man"], cov_s["routes"], color=[navy, teal], width=0.5)
    for i, (rt, sp) in enumerate(zip(cov_s["routes"], cov_s["sep"])):
        axes[0].text(i, rt + 200, f"{rt:,} ({sp:.2f} yd)", ha="center", fontsize=9, fontweight="bold")
    axes[0].set(ylabel="All eligible rookie WR routes", title="Rookie WR volume & mean separation by coverage")

    aln_s = r_wr.groupby("lined_up_position").agg(routes=("play_id", "size"), sep=("separation_at_pass_forward", "mean")).sort_values("routes", ascending=False).head(4)
    axes[1].bar(aln_s.index, aln_s["routes"], color=orange, width=0.55)
    for i, (rt, sp) in enumerate(zip(aln_s["routes"], aln_s["sep"])):
        axes[1].text(i, rt + 200, f"{rt:,}\n({sp:.2f} yd)", ha="center", fontsize=9, fontweight="bold")
    axes[1].set(ylabel="All eligible rookie WR routes", title="Rookie WR volume & mean separation by alignment")
    fig.savefig(FIGS / "03_coverage_alignment_split.png", dpi=180, facecolor="white")
    plt.close(fig)

    print("\n=== Phase 1.1 local pipeline complete ===")


if __name__ == "__main__":
    main()
