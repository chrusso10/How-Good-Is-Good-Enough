"""Automated validation suite for Phase 2 athletic trait outputs."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
P = ROOT / "processed"
F = ROOT / "figures" / "phase_2"


def test_phase2_files_exist() -> None:
    expected = [
        "combine_attempt_traits.parquet",
        "combine_player_drill_traits.parquet",
        "combine_normalized_frames.parquet",
        "drill_geometry_audit.csv",
        "physical.parquet",
        "player_athletic_traits.parquet",
        "adjustments.csv",
        "nfl_route_movement.parquet",
        "player_route_movement_profiles.parquet",
        "nfl_context.csv",
        "nfl_sensitivity.csv",
        "trait_registry.csv",
        "trait_correlations.csv",
        "trait_clusters.csv",
        "trait_vif.csv",
        "draft_class_stability.csv",
    ]
    missing = [name for name in expected if not (P / name).exists()]
    assert not missing, f"Missing Phase 2 outputs: {missing}"


def test_combine_traits_and_cohorts() -> None:
    att = pd.read_parquet(P / "combine_attempt_traits.parquet")
    pdt = pd.read_parquet(P / "combine_player_drill_traits.parquet")
    pat = pd.read_parquet(P / "player_athletic_traits.parquet")
    assert set(att["combine_position"].unique()).issubset({"WR", "TE"})
    assert att["valid"].sum() > 1500
    assert not pdt.duplicated(["nfl_id", "drill"]).any()
    assert len(pat) == 149
    assert (pat["position"] == "WR").sum() == 107
    assert (pat["position"] == "TE").sum() == 42


def test_nfl_movement_preserves_all_routes() -> None:
    m = pd.read_parquet(P / "nfl_route_movement.parquet")
    p = pd.read_parquet(P / "player_route_movement_profiles.parquet")
    assert len(m) == 43162
    assert p["routes"].sum() == 43162
    assert not m.duplicated(["game_id", "play_id", "nfl_id"]).any()
    assert m["nfl_direct1"].dropna().le(1.000001).all()


def test_trait_registry_complete() -> None:
    reg = pd.read_csv(P / "trait_registry.csv")
    allowed = {
        "Retain for primary analysis",
        "Retain for exploratory analysis",
        "Drill-specific measurement",
        "Insufficient evidence",
        "Redundant",
        "Exclude",
    }
    assert len(reg) > 100
    assert set(reg["status"].unique()).issubset(allowed)
    assert reg["rationale"].notna().all()


def test_phase2_figures_exist() -> None:
    expected = [
        "01_combine_route_atlas.png",
        "02_same_forty.png",
        "03_route_anatomy.png",
        "04_speed_through_break.png",
        "05_cost_of_redirection.png",
        "06_capacity.png",
        "07_trait_correlation_heatmap.png",
        "08_measurement_reliability.png",
        "09_draft_class_comparison.png",
        "10_profiles.png",
    ]
    missing = [fn for fn in expected if not (F / fn).exists() or (F / fn).stat().st_size < 10_000]
    assert not missing, f"Missing or empty Phase 2 figures: {missing}"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS: {name}")
    print("ALL PHASE 2 TESTS PASSED")
