"""
Phase 4.4 — Functional Athleticism Gap
Examine Combine vs in-game speed gap by movement archetype.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
P = ROOT / "processed"

# Route families
VERTICAL_ROUTES = ["GO", "POST", "CORNER"]
BREAKING_ROUTES = ["SLANT", "OUT", "HITCH", "IN", "CROSS"]


def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load rookie WR routes, Combine traits, and player master."""
    routes = pd.read_csv(P / "rookie_wr_routes_separation.csv")
    combine = pd.read_parquet(P / "combine_player_drill_traits.parquet")
    master = pd.read_csv(P / "player_master.csv")
    return routes, combine, master


def compute_functional_gap(
    routes: pd.DataFrame, master: pd.DataFrame, min_routes: int = 10
) -> pd.DataFrame:
    """Compute functional gap: Combine peak speed minus median in-game early speed."""
    wr_routes = routes[routes["combine_position"] == "WR"].copy()

    # Assign route families
    wr_routes["route_family"] = wr_routes["route_ran"].apply(
        lambda x: "vertical" if x in VERTICAL_ROUTES else
                 "breaking" if x in BREAKING_ROUTES else "other"
    )

    # Filter to vertical and breaking only
    wr_routes = wr_routes[wr_routes["route_family"] != "other"]

    # Compute median in-game early speed by player
    player_speed = (
        wr_routes.groupby("nfl_id")
        .agg(
            n_routes=("early_speed", "count"),
            median_early_speed=("early_speed", "median"),
        )
        .reset_index()
    )
    player_speed = player_speed[player_speed["n_routes"] >= min_routes]

    # Get Combine robust peak speed
    wr_combine = master[master["combine_position"] == "WR"][["nfl_id", "forty"]]

    # Convert 40 time to approximate peak speed (40 yards / 40 time)
    wr_combine["combine_peak_speed"] = 40.0 / wr_combine["forty"]

    # Merge
    gap_data = player_speed.merge(wr_combine, on="nfl_id", how="inner")

    # Compute functional gap
    gap_data["functional_gap"] = gap_data["combine_peak_speed"] - gap_data["median_early_speed"]

    return gap_data


def analyze_gap_by_archetype(
    gap_data: pd.DataFrame, combine: pd.DataFrame
) -> pd.DataFrame:
    """Examine functional gap by movement archetype (entry/retention from Speed Out)."""
    # Get Speed Out retention ratio (from Phase 3)
    wr_combine = combine[combine["position"] == "WR"].copy()
    speed_out = wr_combine[wr_combine["drill"] == "SPEED_OUT_ROUTE_LEFT"].copy()

    # Compute retention ratio (min_speed / entry_speed)
    if "entry_speed" in speed_out.columns and "min_speed" in speed_out.columns:
        speed_out["retention_ratio"] = speed_out["min_speed"] / speed_out["entry_speed"]
        speed_out = speed_out[["nfl_id", "retention_ratio"]].dropna()
    else:
        print("Warning: entry_speed or min_speed not found in Speed Out data")
        speed_out = pd.DataFrame(columns=["nfl_id", "retention_ratio"])

    # Merge with gap data
    analysis = gap_data.merge(speed_out, on="nfl_id", how="left")

    # Categorize by retention ratio
    if len(analysis) > 0 and "retention_ratio" in analysis.columns:
        median_retention = analysis["retention_ratio"].median()
        analysis["archetype"] = analysis["retention_ratio"].apply(
            lambda x: "high_retention" if x >= median_retention else "low_retention"
        )

        # Summary by archetype
        summary = analysis.groupby("archetype").agg(
            n_players=("nfl_id", "count"),
            mean_gap=("functional_gap", "mean"),
            median_gap=("functional_gap", "median"),
            mean_combine_peak=("combine_peak_speed", "mean"),
            mean_in_game_speed=("median_early_speed", "mean"),
        ).reset_index()
    else:
        summary = pd.DataFrame()
        analysis["archetype"] = "unknown"

    return analysis, summary


def run_functional_gap_analysis(min_routes: int = 10) -> pd.DataFrame:
    """Run functional athleticism gap analysis."""
    print("Loading data...")
    routes, combine, master = load_data()

    print("Computing functional gap...")
    gap_data = compute_functional_gap(routes, master, min_routes=min_routes)
    print(f"Players with gap data: {len(gap_data)}")

    print("\nFunctional gap summary:")
    print(f"Mean gap: {gap_data['functional_gap'].mean():.3f} yd/s")
    print(f"Median gap: {gap_data['functional_gap'].median():.3f} yd/s")
    print(f"Std gap: {gap_data['functional_gap'].std():.3f} yd/s")

    print("\nAnalyzing by movement archetype...")
    analysis, summary = analyze_gap_by_archetype(gap_data, combine)

    if len(summary) > 0:
        print("\nSummary by archetype:")
        print(summary.to_string())

    # Save results
    gap_data.to_csv(P / "phase4_functional_gap.csv", index=False)
    if len(analysis) > 0:
        analysis.to_csv(P / "phase4_functional_gap_by_archetype.csv", index=False)

    print(f"\nSaved {P / 'phase4_functional_gap.csv'}")
    if len(analysis) > 0:
        print(f"Saved {P / 'phase4_functional_gap_by_archetype.csv'}")

    return gap_data


if __name__ == "__main__":
    run_functional_gap_analysis()
