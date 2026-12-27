"""
Phase 4.2 — Within-40-Band Compensation Tests
Test whether traits improve prediction of separation/early-speed gap inside 40-yard bands.
Leave-one-class-out cross-validation with equal player weights.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
P = ROOT / "processed"

# Route families
VERTICAL_ROUTES = ["GO", "POST", "CORNER"]
BREAKING_ROUTES = ["SLANT", "OUT", "HITCH", "IN", "CROSS"]

# Pre-specified traits for Phase 4.2 (from Phase 3 signals)
PRIMARY_TRAITS = [
    "forty",  # Official 40 time for banding
    "robust_peak",  # 40 robust peak speed
    "ten_yd_split",  # Official 10-yd split (burst)
    "to_seven",  # Access to running speed
    "speed10",  # Speed at 10 yards
]


def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load rookie WR routes, Combine traits, and player master."""
    routes = pd.read_csv(P / "rookie_wr_routes_separation.csv")
    combine = pd.read_parquet(P / "combine_player_drill_traits.parquet")
    master = pd.read_csv(P / "player_master.csv")
    return routes, combine, master


def compute_player_outcomes(
    routes: pd.DataFrame, min_routes: int = 10
) -> pd.DataFrame:
    """Compute mean separation and early speed by player and route family."""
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

    # Compute gaps (vertical - breaking)
    outcomes_wide["separation_gap"] = (
        outcomes_wide.get("mean_separation_vertical", np.nan) -
        outcomes_wide.get("mean_separation_breaking", np.nan)
    )
    outcomes_wide["speed_gap"] = (
        outcomes_wide.get("mean_early_speed_vertical", np.nan) -
        outcomes_wide.get("mean_early_speed_breaking", np.nan)
    )

    return outcomes_wide.reset_index()


def get_combine_traits(combine: pd.DataFrame) -> pd.DataFrame:
    """Extract WR Combine traits for primary analysis."""
    wr_combine = combine[combine["position"] == "WR"].copy()

    # Get FORTY_YARD_DASH tracking traits (robust_peak, to_seven, speed10)
    forty = wr_combine[wr_combine["drill"] == "FORTY_YARD_DASH"].copy()
    forty = forty[["nfl_id", "robust_peak", "to_seven", "speed10"]]

    # Get official physical traits from player_master
    master = pd.read_csv(P / "player_master.csv")
    physical = master[master["combine_position"] == "WR"][["nfl_id", "forty", "ten_yd_split"]]

    # Merge
    traits = forty.merge(physical, on="nfl_id", how="inner")

    return traits


def leave_one_class_out_cv(
    X: pd.DataFrame,
    y: pd.Series,
    classes: pd.Series,
    alpha: float = 20.0,
    seed: int = 2027
) -> dict:
    """Leave-one-class-out cross-validation with Ridge regression."""
    rng = np.random.default_rng(seed)
    unique_classes = classes.unique()
    results = []

    for held_out_class in unique_classes:
        train_mask = classes != held_out_class
        test_mask = classes == held_out_class

        X_train, X_test = X[train_mask], X[test_mask]
        y_train, y_test = y[train_mask], y[test_mask]

        # Standardize
        scaler = StandardScaler()
        X_train_std = scaler.fit_transform(X_train)
        X_test_std = scaler.transform(X_test)

        # Fit Ridge
        model = Ridge(alpha=alpha)
        model.fit(X_train_std, y_train)

        # Predict
        y_pred = model.predict(X_test_std)

        # Metrics
        mae = mean_absolute_error(y_test, y_pred)
        corr = np.corrcoef(y_test, y_pred)[0, 1] if len(y_test) > 1 else np.nan

        results.append({
            "held_out_class": held_out_class,
            "n_train": len(y_train),
            "n_test": len(y_test),
            "mae": mae,
            "correlation": corr,
        })

    # Aggregate
    results_df = pd.DataFrame(results)
    return {
        "by_class": results_df,
        "mean_mae": results_df["mae"].mean(),
        "mean_corr": results_df["correlation"].mean(),
    }


def run_compensation_tests(
    min_routes: int = 10,
    alpha: float = 20.0,
    seed: int = 2027
) -> pd.DataFrame:
    """Run within-40-band compensation tests."""
    print("Loading data...")
    routes, combine, master = load_data()

    print("Computing player outcomes...")
    outcomes = compute_player_outcomes(routes, min_routes=min_routes)
    print(f"Players with both families: {len(outcomes.dropna(subset=['separation_gap']))}")

    print("Extracting Combine traits...")
    traits = get_combine_traits(combine)

    # Merge
    data = outcomes.merge(traits, on="nfl_id", how="inner")
    print(f"Players in analysis: {len(data)}")

    # Add draft class as hold-out group
    master_wr = master[master["combine_position"] == "WR"][["nfl_id", "draft_year"]]
    data = data.merge(master_wr, on="nfl_id", how="left")

    results = []

    # Test each outcome
    for outcome in ["separation_gap", "speed_gap"]:
        y = data[outcome].dropna()
        idx = y.index
        X = data.loc[idx, ["forty", "robust_peak", "ten_yd_split", "to_seven", "speed10"]]
        classes = data.loc[idx, "draft_year"]

        # Baseline: training mean
        baseline_mae = []
        for held_out in classes.unique():
            train_mask = classes != held_out
            test_mask = classes == held_out
            train_mean = y[train_mask].mean()
            pred = np.full(y[test_mask].shape, train_mean)
            baseline_mae.append(mean_absolute_error(y[test_mask], pred))

        # Ridge model
        cv_results = leave_one_class_out_cv(
            X.fillna(X.mean()), y, classes, alpha=alpha, seed=seed
        )

        results.append({
            "outcome": outcome,
            "n_players": len(y),
            "baseline_mae": np.mean(baseline_mae),
            "ridge_mae": cv_results["mean_mae"],
            "ridge_corr": cv_results["mean_corr"],
            "mae_improvement": np.mean(baseline_mae) - cv_results["mean_mae"],
        })

    results_df = pd.DataFrame(results)
    results_df.to_csv(P / "phase4_compensation_results.csv", index=False)
    print(f"\nSaved {P / 'phase4_compensation_results.csv'}")
    print(results_df.to_string())

    return results_df


if __name__ == "__main__":
    run_compensation_tests()
