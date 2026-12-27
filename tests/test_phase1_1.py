"""Automated validation suite for Phase 1.1 canonical local outputs."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
P = ROOT / "processed"
F = ROOT / "figures" / "phase_1_1"


def test_required_files_exist() -> None:
    expected = [
        "player_master.parquet",
        "player_master.csv",
        "player_seasons.parquet",
        "combine_tracking_frames.parquet",
        "combine_attempt_summary.parquet",
        "combine_attempt_summary.csv",
        "combine_distance_audit.csv",
        "nfl_receiver_tracking_frames.parquet",
        "nfl_routes.parquet",
        "rookie_wr_routes.csv",
        "rookie_wr_routes_separation.csv",
        "rookie_wr_route_summary.csv",
        "rookie_wr_production.csv",
        "player_route_profiles.parquet",
        "player_season_route_coverage.parquet",
        "player_season_route_alignment.parquet",
        "rookie_wr_route_coverage.csv",
        "rookie_wr_route_alignment.csv",
        "paired_drill_eligibility.csv",
        "phase1_1_validation.csv",
        "sources.json",
    ]
    missing = [name for name in expected if not (P / name).exists()]
    assert not missing, f"Missing processed files: {missing}"


def test_player_master_and_cohorts() -> None:
    m = pd.read_parquet(P / "player_master.parquet")
    assert len(m) == 510
    assert m["nfl_id"].is_unique
    assert (m["combine_position"] == "WR").sum() == 107
    assert (m["nfl_position"] == "WR").sum() == 106
    assert (m["combine_position"] == "TE").sum() == 42


def test_combine_frames_and_distance_discrepancy() -> None:
    cf = pd.read_parquet(P / "combine_tracking_frames.parquet")
    ca = pd.read_parquet(P / "combine_attempt_summary.parquet")
    assert (cf["entity_type"] == "PLAYER").all()
    assert ca["frames"].sum() == len(cf)
    assert ca["distance_sum_dis"].notna().all()
    assert ca["distance_coord"].notna().all()
    assert ca["distance_ratio"].median() < 0.75, "Expected documented sum(dis) < coord discrepancy"
    assert not cf.duplicated(["nfl_id", "event_id", "time"]).any()
    forty = ca[ca["drill"] == "FORTY_YARD_DASH"]
    assert 39.0 <= forty["distance_coord"].median() <= 42.0


def test_rookie_wr_route_counts_and_denominators() -> None:
    r = pd.read_csv(P / "rookie_wr_routes.csv")
    rs = pd.read_csv(P / "rookie_wr_routes_separation.csv")
    prod = pd.read_csv(P / "rookie_wr_production.csv")
    rsum = pd.read_csv(P / "rookie_wr_route_summary.csv")

    assert len(r) == 16931
    assert len(rs) == 14810
    assert int(rs["target"].sum()) == 3025
    assert {"game_id", "play_id", "nfl_id", "team_coverage_man_zone", "receiver_alignment"}.issubset(r.columns)
    assert not r.duplicated(["game_id", "play_id", "nfl_id"]).any()
    assert (r["combine_position"] == "WR").all()
    assert (r["season_type"] == "REG").all()
    assert (r["play_nullified_by_penalty"] == "N").all()
    assert (r["season"] == r["draft_year"]).all()

    # Aggregation consistency
    assert prod["routes"].sum() == 16931
    assert rsum["routes"].sum() == 16931
    assert rsum["measured"].sum() == 14810
    assert rsum["unmeasured"].sum() == 16931 - 14810
    assert {"receptions", "catch_pct", "rec_yards", "yprr", "yac", "exp_yac", "yac_oe", "separation_median", "tprr"}.issubset(prod.columns)
    np.testing.assert_allclose(prod["tprr"], prod["targets"] / prod["routes"], rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(prod["yprr"], prod["rec_yards"] / prod["routes"], rtol=1e-9, atol=1e-12)


def test_profiles_and_paired_drills() -> None:
    nfl_routes = pd.read_parquet(P / "nfl_routes.parquet")
    prof = pd.read_parquet(P / "player_route_profiles.parquet")
    cov = pd.read_parquet(P / "player_season_route_coverage.parquet")
    aln = pd.read_parquet(P / "player_season_route_alignment.parquet")

    assert len(nfl_routes) == 43162
    assert prof.groupby("level")["routes"].sum().eq(43162).all()
    assert cov["routes"].sum() == 43162
    assert aln["routes"].sum() == 43162

    pair = pd.read_csv(P / "paired_drill_eligibility.csv").set_index("population")
    assert int(pair.loc["Combine-listed WR", "both_drills_tracked"]) == 103
    assert int(pair.loc["NFL-listed WR", "both_drills_tracked"]) == 102
    assert int(pair.loc["Combine-listed WR", "rookie_both_ge_10"]) == 44
    assert int(pair.loc["NFL-listed WR", "rookie_both_ge_10"]) == 44


def test_figures_exist() -> None:
    for fn in [
        "01_combine_distance_discrepancy.png",
        "02_rookie_wr_route_outcomes.png",
        "03_coverage_alignment_split.png",
    ]:
        p = F / fn
        assert p.exists() and p.stat().st_size > 10_000, f"Missing or empty figure: {p}"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS: {name}")
    print("ALL PHASE 1.1 TESTS PASSED")
