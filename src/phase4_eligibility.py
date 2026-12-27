"""
Phase 4.1 — Reliability and Coverage Gate
Produce trait eligibility table for Phase 4 modeling.
"""
from __future__ import annotations
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
P = ROOT / "processed"


def phase4_status(row: pd.Series) -> tuple[str, str]:
    """Determine Phase 4 eligibility based on Phase 2 reliability results."""
    if row["status"] == "Retain for primary analysis":
        return (
            "ELIGIBLE_PRIMARY",
            "Meets primary reliability thresholds (n_pairs>=30, lower>=0.30, classes_8==3)",
        )
    elif row["status"] == "Drill-specific measurement":
        if row["n_pairs"] >= 20:
            return (
                "ELIGIBLE_DRILL",
                f"Drill-specific with adequate repeat pairs (n_pairs={int(row['n_pairs'])})",
            )
        else:
            return (
                "EXCLUDE_LOW_REPEATS",
                f"Drill-specific but insufficient repeats (n_pairs={int(row['n_pairs'])}<20)",
            )
    elif row["status"] == "Retain for exploratory analysis":
        if row["n_pairs"] >= 20:
            return (
                "ELIGIBLE_EXPLORATORY",
                f"Exploratory with adequate data (n_pairs={int(row['n_pairs'])})",
            )
        else:
            return (
                "EXCLUDE_LOW_REPEATS",
                f"Exploratory but insufficient data (n_pairs={int(row['n_pairs'])}<20)",
            )
    else:
        return "EXCLUDE", row["rationale"]


def run_eligibility(processed_dir: Path = P) -> pd.DataFrame:
    reg = pd.read_csv(processed_dir / "trait_registry.csv")
    wr = reg[reg["position"] == "WR"].copy()

    wr[["phase4_status", "phase4_rationale"]] = wr.apply(
        lambda row: pd.Series(phase4_status(row)), axis=1
    )

    # Summary
    print("Phase 4 Eligibility Summary (WR):")
    print(wr["phase4_status"].value_counts())
    print()

    # Save eligibility table
    eligibility = wr[
        [
            "source",
            "drill",
            "metric",
            "definition",
            "units",
            "players",
            "n_pairs",
            "pearson",
            "lower",
            "upper",
            "classes_8",
            "status",
            "phase4_status",
            "phase4_rationale",
        ]
    ]
    eligibility.to_csv(processed_dir / "trait_eligibility_phase4.csv", index=False)
    print(f"Saved {processed_dir / 'trait_eligibility_phase4.csv'}")
    print()

    # Show eligible traits
    eligible = wr[wr["phase4_status"].str.startswith("ELIGIBLE")]
    print(f"Eligible traits (n={len(eligible)}):")
    print(
        eligible[["drill", "metric", "n_pairs", "pearson", "lower", "phase4_status"]].to_string()
    )

    return eligibility


if __name__ == "__main__":
    run_eligibility()
