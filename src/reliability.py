"""
Phase 2.6, 2.7 & 2.10 — Reliability, redundancy, clustering, VIF, and trait registry.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, fcluster, leaves_list
from scipy.spatial.distance import squareform

ROOT = Path(__file__).resolve().parent.parent
P = ROOT / "processed"
ID = "nfl_id"


def _paired_reliability(a: pd.Series, b: pd.Series, rng: np.random.Generator) -> dict[str, float]:
    z = pd.concat([a, b], axis=1).dropna().to_numpy(float)
    n = len(z)
    out = dict(n_pairs=n, pearson=np.nan, spearman=np.nan, lower=np.nan, upper=np.nan, error_sd=np.nan, bias=np.nan)
    if n < 8:
        return out
    x, y = z.T
    out["error_sd"] = float(np.std(x - y, ddof=1) / np.sqrt(2))
    out["bias"] = float(np.mean(y - x))
    if min(x.std(), y.std()) < 1e-10:
        return out
    u, v = z[rng.integers(n, size=(1000, n))].T
    u, v = u - u.mean(0), v - v.mean(0)
    d = np.sqrt((u * u).sum(0) * (v * v).sum(0))
    ok = d > 1e-14
    if ok.sum() >= 950:
        lo, hi = np.quantile((u * v).sum(0)[ok] / d[ok], [0.025, 0.975])
        out["lower"], out["upper"] = float(lo), float(hi)
    ranks = pd.DataFrame(z).rank().to_numpy()
    out["pearson"] = float(np.corrcoef(x, y)[0, 1])
    out["spearman"] = float(np.corrcoef(ranks.T)[0, 1])
    return out


def _corr_and_cluster(x: pd.DataFrame, key: dict, records: list, clusters: list) -> None:
    x = x.loc[:, (x.count() >= 8) & (x.std() > 1e-10)]
    if x.empty:
        return
    x = x.astype(float)
    n = x.notna().astype(int)
    n = n.T @ n
    r = x.corr(min_periods=8)
    s = x.corr(method="spearman", min_periods=8)
    order = list(range(len(r)))
    lab = np.ones(len(r), int)
    if len(r) > 1:
        dist = (1 - r.abs().fillna(0)).clip(lower=0)
        tree = linkage(squareform(dist.values, checks=False), method="average")
        order = leaves_list(tree)
        lab = fcluster(tree, 0.15, criterion="distance")
    for i, j in enumerate(order):
        clusters.append({**key, "metric": r.index[j], "cluster": int(lab[j]), "order": int(i)})
    for k, y in enumerate(x):
        for j, t in enumerate(x):
            records.append({
                **key,
                "metric": y,
                "other": t,
                "players": int(n.iat[k, j]),
                "pearson": float(r.iat[k, j]) if np.isfinite(r.iat[k, j]) else np.nan,
                "spearman": float(s.iat[k, j]) if np.isfinite(s.iat[k, j]) else np.nan,
            })


def _vif(x: pd.DataFrame, key: dict, rows: list) -> None:
    x = x.loc[:, (x.count() >= max(8, len(x) * 0.7)) & (x.std() > 1e-10)].dropna()
    x = x.loc[:, x.std() > 1e-10]
    if len(x.columns) < 2 or len(x) <= len(x.columns) + 2:
        return
    z = ((x - x.mean()) / x.std()).to_numpy()
    for j, m in enumerate(x):
        a, b = np.delete(z, j, axis=1), z[:, j]
        e = b - a @ np.linalg.lstsq(a, b, rcond=None)[0]
        denom = float(e @ e)
        rows.append({
            **key,
            "metric": m,
            "complete_players": len(z),
            "terms": z.shape[1],
            "vif": float((b @ b) / denom) if denom > 1e-12 else np.inf,
            "exact_span": bool(denom <= 1e-12),
        })


def _classify(row: dict) -> tuple[str, str]:
    if row["players"] < 8:
        return "Exclude", "Fewer than 8 players with a valid measurement"
    if not np.isfinite(row["sd"]) or row["sd"] < 1e-10:
        return "Exclude", "No between-player variation"
    if row["source"] == "physical":
        return "Retain for exploratory analysis", "Physical dimension/context only (no independent repeats)"
    if row["n_pairs"] < 15 or not np.isfinite(row["lower"]):
        return "Insufficient evidence", "Fewer than 15 repeat pairs or unstable bootstrap CI"
    if row["pearson"] < 0.20:
        return "Exclude", "Weak repeat association (r < 0.20)"
    if row["lower"] <= 0:
        return "Insufficient evidence", "Bootstrap 95% CI includes zero"
    if row["position"] == "TE":
        return "Retain for exploratory analysis", "Secondary position (TE)"
    if row["n_pairs"] >= 30 and row["lower"] >= 0.30 and row["spearman"] >= 0.50 and row["pearson"] >= 0.60 and row["classes_8"] == 3:
        return "Retain for primary analysis", "Meets primary reliability, rank, and 3-class coverage thresholds"
    if row["source"] == "combine":
        return "Drill-specific measurement", "Positive CI within drill, limited repeat/class support"
    return "Retain for exploratory analysis", "Positive CI below primary reliability threshold"


def run_reliability(processed_dir: Path = P) -> pd.DataFrame:
    rng = np.random.default_rng(2027)
    master = pd.read_parquet(processed_dir / "player_master.parquet")
    sources = {
        "physical": "physical",
        "combine": "combine_attempt_traits",
        "nfl": "nfl_route_movement",
    }

    rows, corrs, clusters, vifs, classes = [], [], [], [], []
    for source, fname in sources.items():
        df = pd.read_parquet(processed_dir / f"{fname}.parquet")
        defs = pd.read_csv(processed_dir / f"{source}_defs.csv").set_index("metric")
        if source == "nfl":
            df = df[df["year_in_sample"] == 1]

        for pos, grp in df.groupby("position"):
            if pos not in ("WR", "TE"):
                continue
            pop = int(master.loc[master["combine_position"] == pos, ID].nunique())
            for drill, g in grp.groupby("drill"):
                key = dict(source=source, position=pos, drill=drill)
                valid = g[g["valid"].fillna(False).astype(bool)].copy()
                ms = [m for m in defs.index if m in valid.columns and valid[m].notna().any()]
                if not ms:
                    continue
                vals = valid.groupby([ID, "draft_year"])[ms].mean().astype(float)
                for yr, f in [("all", vals), *vals.groupby(level="draft_year")]:
                    tag = {**key, "year": yr}
                    _corr_and_cluster(f, tag, corrs, clusters)
                    _vif(f, tag, vifs)
                    if yr != "all":
                        for m, z in f.items():
                            classes.append({**tag, "metric": m, "players": int(z.count()), "mean": float(z.mean()), "sd": float(z.std()), "median": float(z.median())})

                if source == "nfl":
                    v = valid.groupby([ID, "game_id"], sort=True)[ms].mean()
                    odd = v.notna().groupby(level=0).cumsum() % 2 == 1
                    a, b = [v.where(mask).groupby(level=0).mean() for mask in (odd, ~odd)]
                else:
                    v = valid.set_index(ID)[ms]
                    idx = v.notna().groupby(level=0).cumsum()
                    a, b = [v.where(idx.eq(k)).groupby(level=0).mean() for k in (1, 2)]

                q = vals.quantile([0.05, 0.25, 0.5, 0.75, 0.95])
                yr_cnt = vals.groupby(level="draft_year").count()
                for m, z in vals.items():
                    n = int(z.count())
                    p05, q1, med, q3, p95 = [float(v) for v in q[m]]
                    margin = 1.5 * (q3 - q1)
                    outliers = int(((z < q1 - margin) | (z > q3 + margin)).sum())
                    row = {
                        **key,
                        "metric": m,
                        **defs.loc[m].to_dict(),
                        "cohort": pop,
                        "players": n,
                        "missing_pct": 100.0 * (1.0 - n / pop),
                        "observations": int(valid[m].count()),
                        "classes_8": int((yr_cnt[m] >= 8).sum()),
                        "mean": float(z.mean()),
                        "sd": float(z.std()),
                        "p05": p05,
                        "median": med,
                        "p95": p95,
                        "outlier_pct": 100.0 * outliers / n if n else np.nan,
                        **_paired_reliability(a[m], b[m], rng),
                    }
                    row["status"], row["rationale"] = _classify(row)
                    row["bias_sources"] = {
                        "nfl": "Usage, game mix, coverage, throw censoring",
                        "combine": "Attempt selection, drill design, 10 Hz jitter",
                        "physical": "Combine attendance and protocol",
                    }[source]
                    row["limitations"] = "No repeat CI below 8 pairs."
                    rows.append(row)

    reg = pd.DataFrame(rows)
    reg.to_csv(processed_dir / "trait_registry.csv", index=False)
    pd.DataFrame(corrs).to_csv(processed_dir / "trait_correlations.csv", index=False)
    pd.DataFrame(clusters).to_csv(processed_dir / "trait_clusters.csv", index=False)
    pd.DataFrame(vifs).to_csv(processed_dir / "trait_vif.csv", index=False)
    pd.DataFrame(classes).to_csv(processed_dir / "draft_class_stability.csv", index=False)
    print(f"Saved trait_registry.csv: {len(reg):,} rows")
    print(reg["status"].value_counts().to_string())
    return reg


if __name__ == "__main__":
    run_reliability()
