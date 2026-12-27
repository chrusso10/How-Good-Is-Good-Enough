"""
Phase 4.3 — Route-Family Specific Associations
Compute trait × family associations with bootstrap CIs and zero-crossing marks.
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

# Primary traits from eligibility
PRIMARY_TRAITS = ["forty", "robust_peak", "ten_yd_split", "to_seven", "speed10"]


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load rookie WR routes and Combine traits."""
    routes = pd.read_csv(P / "rookie_wr_routes_separation.csv")
    master = pd.read_csv(P / "player_master.csv")
    return routes, master


def compute_player_route_outcomes(
    routes: pd.DataFrame, min_routes: int = 10
) -> pd.DataFrame:
    """Compute mean separation and early speed by player and specific route."""
    wr_routes = routes[routes["combine_position"] == "WR"].copy()

    # Assign route families
    wr_routes["route_family"] = wr_routes["route_ran"].apply(
        lambda x: "vertical" if x in VERTICAL_ROUTES else
                 "breaking" if x in BREAKING_ROUTES else "other"
    )

    # Filter to vertical and breaking only
    wr_routes = wr_routes[wr_routes["route_family"] != "other"]

    # Compute player-route means
    outcomes = (
        wr_routes.groupby(["nfl_id", "route_ran", "route_family"])
        .agg(
            n_routes=("separation_at_pass_forward", "count"),
            mean_separation=("separation_at_pass_forward", "mean"),
            mean_early_speed=("early_speed", "mean"),
        )
        .reset_index()
    )

    # Filter by minimum routes
    outcomes = outcomes[outcomes["n_routes"] >= min_routes]

    return outcomes


def get_combine_traits(master: pd.DataFrame) -> pd.DataFrame:
    """Get official Combine traits from player_master."""
    wr = master[master["combine_position"] == "WR"].copy()
    return wr[["nfl_id", "forty", "ten_yd_split"]]


def bootstrap_correlation_ci(
    x: pd.Series, y: pd.Series, n_bootstrap: int = 1000, seed: int = 2027
) -> dict:
    """Compute Pearson correlation with bootstrap 95% CI."""
    rng = np.random.default_rng(seed)
    valid = pd.concat([x, y], axis=1).dropna()
    n = len(valid)

    if n < 8:
        return {"n": n, "r": np.nan, "ci_lower": np.nan, "ci_upper": np.nan}

    x_vals, y_vals = valid.iloc[:, 0].values, valid.iloc[:, 1].values
    r_obs = np.corrcoef(x_vals, y_vals)[0, 1]

    # Bootstrap
    boot_rs = []
    for _ in range(n_bootstrap):
        idx = rng.integers(n, size=n)
        boot_r = np.corrcoef(x_vals[idx], y_vals[idx])[0, 1]
        if np.isfinite(boot_r):
            boot_rs.append(boot_r)

    if len(boot_rs) < 100:
        return {"n": n, "r": r_obs, "ci_lower": np.nan, "ci_upper": np.nan}

    ci_lower, ci_upper = np.quantile(boot_rs, [0.025, 0.975])

    return {"n": n, "r": r_obs, "ci_lower": ci_lower, "ci_upper": ci_upper}


def compute_trait_family_associations(
    min_routes: int = 10, n_bootstrap: int = 1000, seed: int = 2027
) -> pd.DataFrame:
    """Compute trait × route family associations with bootstrap CIs."""
    print("Loading data...")
    routes, master = load_data()

    print("Computing player-route outcomes...")
    outcomes = compute_player_route_outcomes(routes, min_routes=min_routes)

    print("Getting Combine traits...")
    traits = get_combine_traits(master)

    # Merge
    data = outcomes.merge(traits, on="nfl_id", how="inner")
    print(f"Players in analysis: {data['nfl_id'].nunique()}")

    results = []

    # For each trait, compute correlations by route
    for trait in PRIMARY_TRAITS:
        if trait not in data.columns:
            continue

        for route in data["route_ran"].unique():
            route_data = data[data["route_ran"] == route]
            family = route_data["route_family"].iloc[0] if len(route_data) > 0 else "unknown"

            # Correlation with separation
            sep_ci = bootstrap_correlation_ci(
                route_data[trait], route_data["mean_separation"], n_bootstrap, seed
            )

            # Correlation with early speed
            speed_ci = bootstrap_correlation_ci(
                route_data[trait], route_data["mean_early_speed"], n_bootstrap, seed
            )

            results.append({
                "trait": trait,
                "route": route,
                "route_family": family,
                "n_players": sep_ci["n"],
                "r_separation": sep_ci["r"],
                "r_sep_ci_lower": sep_ci["ci_lower"],
                "r_sep_ci_upper": sep_ci["ci_upper"],
                "r_early_speed": speed_ci["r"],
                "r_speed_ci_lower": speed_ci["ci_lower"],
                "r_speed_ci_upper": speed_ci["ci_upper"],
                "sep_ci_includes_zero": (sep_ci["ci_lower"] <= 0 <= sep_ci["ci_upper"]),
                "speed_ci_includes_zero": (speed_ci["ci_lower"] <= 0 <= speed_ci["ci_upper"]),
            })

    results_df = pd.DataFrame(results)
    results_df.to_csv(P / "phase4_trait_family_associations.csv", index=False)
    print(f"\nSaved {P / 'phase4_trait_family_associations.csv'}")

    # Summary
    print("\nSummary of associations:")
    print(f"Total trait-route combinations: {len(results_df)}")
    print(f"Separation CIs including zero: {results_df['sep_ci_includes_zero'].sum()}")
    print(f"Speed CIs including zero: {results_df['speed_ci_includes_zero'].sum()}")

    # Show strongest associations
    print("\nStrongest separation correlations (|r| > 0.3):")
    strong_sep = results_df[
        (results_df["r_separation"].abs() > 0.3) &
        (~results_df["sep_ci_includes_zero"])
    ]
    if len(strong_sep) > 0:
        print(strong_sep[["trait", "route", "n_players", "r_separation", "r_sep_ci_lower", "r_sep_ci_upper"]].to_string())
    else:
        print("None (all CIs include zero or |r| <= 0.3)")

    print("\nStrongest early speed correlations (|r| > 0.3):")
    strong_speed = results_df[
        (results_df["r_early_speed"].abs() > 0.3) &
        (~results_df["speed_ci_includes_zero"])
    ]
    if len(strong_speed) > 0:
        print(strong_speed[["trait", "route", "n_players", "r_early_speed", "r_speed_ci_lower", "r_speed_ci_upper"]].to_string())
    else:
        print("None (all CIs include zero or |r| <= 0.3)")

    return results_df


if __name__ == "__main__":
    compute_trait_family_associations()
