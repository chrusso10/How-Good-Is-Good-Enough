"""
Phase 2.3 G & H + Phase 2.8 — Physical profile and fold-fittable adjustments.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
P = ROOT / "processed"

FIELDS = {
    "combine_height": ("in", "Standing height"),
    "combine_weight": ("lb", "Playing weight at Combine"),
    "arm_length": ("in", "Single arm reach proxy"),
    "wing_span": ("in", "Two-arm wingspan proxy"),
    "hand_size": ("in", "Hand size measurement"),
    "vertical": ("in", "Vertical jump displacement"),
    "broad_jump": ("in", "Broad jump horizontal distance"),
    "forty": ("s", "Official 40-yard dash time"),
    "ten_yd_split": ("s", "Official 10-yard split time"),
    "relative_span": ("in", "Wingspan minus standing height"),
}


def build_physical(processed_dir: Path = P) -> pd.DataFrame:
    m = pd.read_parquet(processed_dir / "player_master.parquet").rename(
        columns={"combine_position": "position"}
    )
    m["relative_span"] = m["wing_span"] - m["combine_height"]
    cols = ["nfl_id", "draft_year", "position", "display_name", *FIELDS.keys()]
    x = m.loc[m["position"].isin(["WR", "TE"]), cols].copy()
    x["drill"] = "Physical"
    x["valid"] = True
    assert len(x) == x["nfl_id"].nunique() == 149
    x.to_parquet(processed_dir / "physical.parquet", index=False, compression="zstd")
    pd.DataFrame(
        [
            (k, k if k != "relative_span" else "wing_span - combine_height", u, v)
            for k, (u, v) in FIELDS.items()
        ],
        columns=["metric", "definition", "units", "interpretation"],
    ).to_csv(processed_dir / "physical_defs.csv", index=False)
    return x.drop(columns=["drill", "valid"])


class Adjustment:
    """Fold-fittable OLS adjustment with draft-year fixed effects."""

    def __init__(self, target: str, features: list[str]):
        self.target = target
        self.features = features

    def _design(self, d: pd.DataFrame) -> np.ndarray:
        years = np.column_stack([(d["draft_year"] == y).astype(float) for y in self.years])
        feats = d[self.features].to_numpy(float)
        return np.column_stack([np.ones(len(d)), feats, years - self.prop])

    def fit(self, train: pd.DataFrame) -> "Adjustment":
        d = train.dropna(subset=[self.target, *self.features])
        self.years = sorted(d["draft_year"].unique())
        self.prop = np.array([(d["draft_year"] == y).mean() for y in self.years])
        self.beta = np.linalg.lstsq(self._design(d), d[self.target].to_numpy(float), rcond=None)[0]
        return self

    def transform(self, d: pd.DataFrame) -> pd.Series:
        return d[self.target] - self._design(d) @ self.beta


def build_player_athletic_traits(processed_dir: Path = P) -> pd.DataFrame:
    x = build_physical(processed_dir)
    pdt = pd.read_parquet(processed_dir / "combine_player_drill_traits.parquet")
    if "valid" in pdt.columns:
        pdt = pdt[pdt["valid"].astype(bool)]
    defs = pd.read_csv(processed_dir / "combine_defs.csv")["metric"].tolist()

    for drill, prefix in [
        ("FORTY_YARD_DASH", "dash"),
        ("GO_ROUTE_RIGHT", "go"),
        ("SPEED_OUT_ROUTE_LEFT", "out"),
        ("SLANT_ROUTE_LEFT", "slant"),
        ("CURL_ROUTE_RIGHT", "curl"),
    ]:
        sub = pdt.loc[pdt["drill"] == drill].drop_duplicates("nfl_id").set_index("nfl_id")
        use = [c for c in defs if c in sub.columns]
        x = x.join(sub[use].add_prefix(f"{prefix}_"), on="nfl_id", validate="1:1")

    specs = {
        "size_peak": ("dash_robust_peak", ["combine_height", "combine_weight", "relative_span"]),
        "accessible_speed": ("go_robust_peak", ["dash_robust_peak"]),
        "accessible_burst": ("go_initial_accel", ["dash_initial_accel"]),
        "matched_exit": ("out_exit_speed", ["out_entry_speed", "out_break_depth", "out_angle"]),
        "matched_arrival": ("out_arrival", ["out_break_depth", "out_angle"]),
    }

    audit = []
    for pos, g in x.groupby("position"):
        for key, (y, feats) in specs.items():
            if y not in g.columns or not all(f in g.columns for f in feats):
                continue
            t = g.dropna(subset=[y, *feats])
            if len(t) < 25:
                continue
            model = Adjustment(y, feats).fit(t)
            resid = model.transform(t)
            x.loc[t.index, key] = resid
            hold_parts = []
            for yr, h in t.groupby("draft_year"):
                tr = t[t["draft_year"] != yr]
                if len(tr) > len(feats) + 3:
                    hold_parts.append(Adjustment(y, feats).fit(tr).transform(h))
            hold = pd.concat(hold_parts).reindex(t.index) if hold_parts else pd.Series(dtype=float)
            audit.append(dict(
                position=pos,
                metric=key,
                target=y,
                controls=",".join(feats),
                players=len(t),
                residual_sd=float(resid.std()),
                held_year_agreement=float(resid.corr(hold)) if len(hold) else np.nan,
                raw_agreement=float(resid.corr(t[y])),
                coefficients=str([round(float(b), 5) for b in model.beta]),
                years=str(model.years),
            ))

    pd.DataFrame(audit).to_csv(processed_dir / "adjustments.csv", index=False)
    x.to_parquet(processed_dir / "player_athletic_traits.parquet", index=False, compression="zstd")
    return x


if __name__ == "__main__":
    build_player_athletic_traits()
