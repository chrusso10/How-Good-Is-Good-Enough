"""
Phase 4.5 — Simple Comparison Cards
Produce side-by-side trait profiles for illustrative WR pairs.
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


def compute_player_family_gaps(
    routes: pd.DataFrame, min_routes: int = 10
) -> pd.DataFrame:
    """Compute separation and speed gaps by player."""
    wr_routes = routes[routes["combine_position"] == "WR"].copy()

    # Assign route families
    wr_routes["route_family"] = wr_routes["route_ran"].apply(
        lambda x: "vertical" if x in VERTICAL_ROUTES else
                 "breaking" if x in BREAKING_ROUTES else "other"
    )

    # Filter to vertical and breaking only
    wr_routes = wr_routes[wr_routes["route_family"] != "other"]

    # Compute player-family means
    outcomes = (
        wr_routes.groupby(["nfl_id", "route_family"])
        .agg(
            n_routes=("separation_at_pass_forward", "count"),
            mean_separation=("separation_at_pass_forward", "mean"),
            mean_early_speed=("early_speed", "mean"),
        )
        .reset_index()
    )

    # Filter by minimum routes
    outcomes = outcomes[outcomes["n_routes"] >= min_routes]

    # Pivot to wide format
    outcomes_wide = outcomes.pivot(
        index="nfl_id", columns="route_family",
        values=["mean_separation", "mean_early_speed", "n_routes"]
    )

    # Flatten column names
    outcomes_wide.columns = [
        f"{col[0]}_{col[1]}" if col[1] else col[0]
        for col in outcomes_wide.columns.values
    ]

    # Compute gaps
    outcomes_wide["separation_gap"] = (
        outcomes_wide.get("mean_separation_vertical", np.nan) -
        outcomes_wide.get("mean_separation_breaking", np.nan)
    )
    outcomes_wide["speed_gap"] = (
        outcomes_wide.get("mean_early_speed_vertical", np.nan) -
        outcomes_wide.get("mean_early_speed_breaking", np.nan)
    )

    return outcomes_wide.reset_index()


def get_combine_traits(combine: pd.DataFrame, master: pd.DataFrame) -> pd.DataFrame:
    """Get Combine traits for comparison."""
    # Get FORTY_YARD_DASH tracking traits
    wr_combine = combine[combine["position"] == "WR"].copy()
    forty = wr_combine[wr_combine["drill"] == "FORTY_YARD_DASH"].copy()
    forty = forty[["nfl_id", "robust_peak", "to_seven", "speed10"]]

    # Get official physical traits
    wr_master = master[master["combine_position"] == "WR"].copy()
    physical = wr_master[["nfl_id", "display_name", "forty", "ten_yd_split", "combine_height", "combine_weight"]]

    # Get Speed Out retention ratio
    speed_out = wr_combine[wr_combine["drill"] == "SPEED_OUT_ROUTE_LEFT"].copy()
    if "entry_speed" in speed_out.columns and "min_speed" in speed_out.columns:
        speed_out["retention_ratio"] = speed_out["min_speed"] / speed_out["entry_speed"]
        speed_out = speed_out[["nfl_id", "retention_ratio"]].dropna()
    else:
        speed_out = pd.DataFrame(columns=["nfl_id", "retention_ratio"])

    # Merge all
    traits = forty.merge(physical, on="nfl_id", how="inner")
    traits = traits.merge(speed_out, on="nfl_id", how="left")

    return traits


def find_similar_40_pairs(
    master: pd.DataFrame, tolerance: float = 0.02, min_pairs: int = 5
) -> list[tuple]:
    """Find WR pairs with similar 40 times."""
    wr = master[master["combine_position"] == "WR"].copy()
    wr = wr[wr["forty"].notna()].copy()

    pairs = []
    for i, row1 in wr.iterrows():
        for j, row2 in wr.iterrows():
            if i >= j:
                continue
            if abs(row1["forty"] - row2["forty"]) <= tolerance:
                pairs.append((row1["nfl_id"], row2["nfl_id"], row1["forty"]))

    # Limit to a reasonable number
    return pairs[:min_pairs]


def generate_comparison_cards(
    min_routes: int = 10, tolerance: float = 0.02
) -> pd.DataFrame:
    """Generate comparison cards for similar-40 WR pairs."""
    print("Loading data...")
    routes, combine, master = load_data()

    print("Computing player family gaps...")
    gaps = compute_player_family_gaps(routes, min_routes=min_routes)

    print("Getting Combine traits...")
    traits = get_combine_traits(combine, master)

    # Merge gaps with traits
    data = gaps.merge(traits, on="nfl_id", how="inner")
    print(f"Players with complete data: {len(data)}")

    # Find similar-40 pairs
    print(f"\nFinding similar-40 pairs (tolerance ±{tolerance}s)...")
    similar_pairs = find_similar_40_pairs(master, tolerance, min_pairs=10)

    cards = []
    for nfl_id1, nfl_id2, forty_time in similar_pairs:
        player1 = data[data["nfl_id"] == nfl_id1]
        player2 = data[data["nfl_id"] == nfl_id2]

        if len(player1) == 0 or len(player2) == 0:
            continue

        p1 = player1.iloc[0]
        p2 = player2.iloc[0]

        cards.append({
            "pair_forty": forty_time,
            "player1_name": p1["display_name"],
            "player1_id": nfl_id1,
            "player1_forty": p1["forty"],
            "player1_ten_split": p1["ten_yd_split"],
            "player1_robust_peak": p1["robust_peak"],
            "player1_to_seven": p1["to_seven"],
            "player1_speed10": p1["speed10"],
            "player1_retention_ratio": p1.get("retention_ratio", np.nan),
            "player1_sep_gap": p1["separation_gap"],
            "player1_speed_gap": p1["speed_gap"],
            "player2_name": p2["display_name"],
            "player2_id": nfl_id2,
            "player2_forty": p2["forty"],
            "player2_ten_split": p2["ten_yd_split"],
            "player2_robust_peak": p2["robust_peak"],
            "player2_to_seven": p2["to_seven"],
            "player2_speed10": p2["speed10"],
            "player2_retention_ratio": p2.get("retention_ratio", np.nan),
            "player2_sep_gap": p2["separation_gap"],
            "player2_speed_gap": p2["speed_gap"],
            "sep_gap_diff": p1["separation_gap"] - p2["separation_gap"],
            "speed_gap_diff": p1["speed_gap"] - p2["speed_gap"],
        })

    cards_df = pd.DataFrame(cards)
    cards_df.to_csv(P / "phase4_comparison_cards.csv", index=False)
    print(f"\nSaved {P / 'phase4_comparison_cards.csv'} ({len(cards_df)} pairs)")

    if len(cards_df) > 0:
        print("\nSample comparison cards:")
        print(cards_df.head(3).to_string())

    return cards_df


if __name__ == "__main__":
    generate_comparison_cards()
