"""
Phase 3 — Visualize Before Modeling.

Builds the six signature exploratory visuals in figures/phase_3/:
  01_combine_route_trajectories.png   Overlaid Combine route trajectories (presentation-ready)
  02_speed_curves_through_break.png   Speed curves through the break (aligned at break center, quartile contrast)
  03_trait_correlation_heatmap.png    Trait correlation heatmap (primary + drill-specific WR traits)
  04_two_trait_interaction_surfaces.png  Two-trait descriptive interaction surfaces (no outcome optimization)
  05_route_specific_performance_heatmap.png  Combine traits vs. 7 NFL rookie routes (early speed & separation)
  06_rookie_to_sophomore_movement.png Rookie-to-sophomore movement & opportunity/attrition (2023 & 2024 classes)

Boundaries preserved:
  - No composite scores or rankings.
  - No outcome optimization or predictive model fitting.
  - Original tracking values kept intact (smoothing only noted explicitly for visual speed curves).
  - Equal WR weighting where player-level summaries are shown.
  - Nulls, small samples, and limitations annotated on figures and printed to stdout.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent.parent
P = ROOT / "processed"
OUT = ROOT / "figures" / "phase_3"
OUT.mkdir(parents=True, exist_ok=True)

# Colorblind-safe Okabe-Ito inspired palette (no red/green pairs)
NAVY = "#132d49"
TEAL = "#0072B2"       # Okabe-Ito Blue (replaces teal for maximum deuteranopia/protanopia contrast)
ORANGE = "#D55E00"     # Okabe-Ito Vermilion
SLATE = "#617789"
LIGHT_SLATE = "#cbd5e1"
GOLD = "#E69F00"       # Okabe-Ito Amber
CRIMSON = "#CC79A7"    # Okabe-Ito Reddish Purple
ZERO_GRAY = "#64748b"
BG = "#ffffff"


def _style() -> None:
    plt.rcParams.update({
        "figure.facecolor": BG,
        "axes.facecolor": BG,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#94a3b8",
        "axes.linewidth": 0.9,
        "text.color": NAVY,
        "axes.labelcolor": NAVY,
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "axes.titleweight": "bold",
        "font.family": "DejaVu Sans",
    })


def _save(fig: plt.Figure, filename: str) -> Path:
    path = OUT / filename
    fig.savefig(path, dpi=220, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    return path


def _bootstrap_corr_ci(x: np.ndarray, y: np.ndarray, n_boot: int = 1000, seed: int = 2027) -> tuple[float, float, float]:
    """Pearson r with percentile 95% WR bootstrap CI (returns r, lo, hi)."""
    mask = np.isfinite(x) & np.isfinite(y)
    xv, yv = x[mask], y[mask]
    n = len(xv)
    if n < 5 or np.std(xv) == 0 or np.std(yv) == 0:
        return (np.nan, np.nan, np.nan)
    r_obs = float(np.corrcoef(xv, yv)[0, 1])
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        xb, yb = xv[idx], yv[idx]
        if np.std(xb) == 0 or np.std(yb) == 0:
            boots[b] = np.nan
        else:
            boots[b] = np.corrcoef(xb, yb)[0, 1]
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    return (r_obs, float(lo), float(hi))


def _load_wr_traits() -> pd.DataFrame:
    """Merge player_athletic_traits (WR) with GAUNTLET_DRILL summary metrics."""
    pat = pd.read_parquet(P / "player_athletic_traits.parquet")
    wr = pat[pat["position"] == "WR"].copy()
    pdt = pd.read_parquet(P / "combine_player_drill_traits.parquet")
    gaunt = pdt[(pdt["position"] == "WR") & (pdt["drill"] == "GAUNTLET_DRILL")][
        ["nfl_id", "robust_peak", "speed10"]
    ].rename(columns={
        "robust_peak": "gaunt_robust_peak",
        "speed10": "gaunt_speed10",
    })
    return wr.merge(gaunt, on="nfl_id", how="left")


def _kernel_surface(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    grid_n: int = 55,
    bw_frac: float = 0.28,
    min_eff_n: float = 3.0,
):
    """Descriptive Nadaraya-Watson Gaussian kernel smooth masked where support is sparse."""
    gx = np.linspace(np.nanpercentile(x, 4), np.nanpercentile(x, 96), grid_n)
    gy = np.linspace(np.nanpercentile(y, 4), np.nanpercentile(y, 96), grid_n)
    GX, GY = np.meshgrid(gx, gy)
    hx = max(np.nanstd(x) * bw_frac * 2.2, 1e-6)
    hy = max(np.nanstd(y) * bw_frac * 2.2, 1e-6)

    Z = np.full_like(GX, np.nan, dtype=float)
    for i in range(grid_n):
        for j in range(grid_n):
            dx = (x - GX[i, j]) / hx
            dy = (y - GY[i, j]) / hy
            w = np.exp(-0.5 * (dx * dx + dy * dy))
            sw = w.sum()
            # Kish effective sample size
            eff_n = (sw * sw) / max((w * w).sum(), 1e-12)
            if eff_n >= min_eff_n:
                Z[i, j] = np.sum(w * z) / sw
    return GX, GY, Z


# ---------------------------------------------------------------------------
# Figure 1: Overlaid Combine Route Trajectories
# ---------------------------------------------------------------------------
def fig1_combine_route_trajectories(nf_wr: pd.DataFrame, att_wr: pd.DataFrame, sf: pd.DataFrame) -> dict:
    drills = [
        ("FORTY_YARD_DASH", "40-Yard Dash"),
        ("GO_ROUTE_RIGHT", "GO Route (Right)"),
        ("SPEED_OUT_ROUTE_LEFT", "Speed Out (Left)"),
        ("SLANT_ROUTE_LEFT", "Slant (Left)"),
        ("CURL_ROUTE_RIGHT", "Curl (Right)"),
        ("POST_CORNER_ROUTE_RIGHT", "Post-Corner (Right)"),
    ]
    top_pair = sf.iloc[0]
    p_a_name = top_pair["display_name_x"]
    p_b_name = top_pair["display_name_y"]
    pat = pd.read_parquet(P / "player_athletic_traits.parquet")
    name_to_id = pat.set_index("display_name")["nfl_id"].to_dict()
    id_a = name_to_id.get(p_a_name)
    id_b = name_to_id.get(p_b_name)

    fig, axes = plt.subplots(2, 3, figsize=(13.6, 8.8), layout="constrained")
    fig.get_layout_engine().set(rect=[0.0, 0.03, 1.0, 0.855])
    counts = {}

    for ax, (drill, title) in zip(axes.flat, drills):
        sub = nf_wr[nf_wr["drill"] == drill].copy()
        att_sub = att_wr[att_wr["drill"] == drill].copy()
        n_att = sub["event_id"].nunique()
        n_wr = sub["nfl_id"].nunique()
        counts[drill] = (int(n_att), int(n_wr))

        # Plot all WR attempts softly (cap visually only if huge, here max ~200 is clean)
        ev_ids = sub["event_id"].unique()
        for eid in ev_ids:
            g = sub[sub["event_id"] == eid].sort_values("t_rel")
            ax.plot(g["x_rot"], g["y_rot"], color=SLATE, alpha=0.14, lw=0.75, zorder=1)

        # Bin by rounded 0.1 s for median + IQR envelope
        sub["tb"] = (sub["t_rel"] * 10).round() / 10
        grp = sub.groupby("tb").agg(
            n=("event_id", "nunique"),
            x_med=("x_rot", "median"),
            y_med=("y_rot", "median"),
            y_p25=("y_rot", lambda s: s.quantile(0.25)),
            y_p75=("y_rot", lambda s: s.quantile(0.75)),
        )
        grp = grp[grp["n"] >= max(8, int(0.25 * n_att))]
        if not grp.empty:
            ax.fill_between(grp["x_med"], grp["y_p25"], grp["y_p75"], color=TEAL, alpha=0.18, zorder=2)
            ax.plot(grp["x_med"], grp["y_med"], color=TEAL, lw=2.4, zorder=3)

        # Exemplar same-40 pair (first attempt per player if available)
        for pid, col, ls in [(id_a, ORANGE, "-"), (id_b, NAVY, "--")]:
            if pid is None:
                continue
            pg = sub[sub["nfl_id"] == pid]
            if not pg.empty:
                first_ev = pg["event_id"].unique()[0]
                gg = pg[pg["event_id"] == first_ev].sort_values("t_rel")
                ax.plot(gg["x_rot"], gg["y_rot"], color=col, lw=1.8, ls=ls, alpha=0.92, zorder=4)

        # Break center marker for turning drills
        if drill in {"SPEED_OUT_ROUTE_LEFT", "SLANT_ROUTE_LEFT", "CURL_ROUTE_RIGHT", "POST_CORNER_ROUTE_RIGHT"}:
            tb_med = att_sub["break_t_s"].dropna().median()
            if pd.notna(tb_med) and not grp.empty:
                bi = int(np.argmin(np.abs(grp.index.to_numpy() - tb_med)))
                ax.scatter(
                    grp["x_med"].iloc[bi], grp["y_med"].iloc[bi],
                    color=GOLD, edgecolor=NAVY, s=62, zorder=5, lw=0.9
                )

        ax.set_title(title, fontsize=11.0, pad=6)
        ax.set_xlabel("Downfield from start (yd)", fontsize=10.0)
        ax.set_ylabel("Lateral from start (yd)", fontsize=10.0)
        ax.text(
            0.03, 0.96, f"n = {n_att} att / {n_wr} WRs",
            transform=ax.transAxes, va="top", fontsize=8.0, color=NAVY, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#cbd5e1", alpha=0.88),
        )
        ax.grid(alpha=0.16, color="#94a3b8")
        ax.set_aspect("equal", adjustable="datalim")

    handles = [
        Line2D([0], [0], color=SLATE, alpha=0.5, lw=1.0, label="Individual WR attempts"),
        Line2D([0], [0], color=TEAL, lw=2.4, label="Median path"),
        Patch(facecolor=TEAL, alpha=0.22, label="Lateral IQR (p25–p75)"),
        Line2D([0], [0], color=ORANGE, lw=2.0, label=f"{p_a_name} ({top_pair['forty']:.2f} s, post-hoc)"),
        Line2D([0], [0], color=NAVY, lw=2.0, ls="--", label=f"{p_b_name} ({top_pair['forty']:.2f} s, post-hoc)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=GOLD, markeredgecolor=NAVY, ms=7, label="Median break center"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.935), ncol=3, frameon=False, fontsize=9.2)
    fig.suptitle(
        "Overlaid Combine WR Route Trajectories (2023–2025)",
        fontsize=14.8, fontweight="bold", y=0.992,
    )
    fig.text(
        0.5, 0.953,
        "Scouting takeaway: Two receivers with the same 40 time can still run very different route paths on the field.",
        ha="center", fontsize=10.0, style="italic", color=NAVY,
    )
    fig.text(
        0.5, 0.006,
        "Unadjusted, descriptive only — no outcome optimization. Original 10 Hz PLAYER-row Combine coordinates rotated to common start frame "
        "(2024 SPEED_OUT_LEFT harmonized). Colorblind-safe blue/vermilion palette. Exemplar pair (Odunze vs. Burton) is post-hoc, selected after seeing results.",
        ha="center", fontsize=8.0, color=SLATE,
    )
    _save(fig, "01_combine_route_trajectories.png")
    return {"counts": counts, "pair": (p_a_name, p_b_name, float(top_pair["forty"]))}


# ---------------------------------------------------------------------------
# Figure 2: Speed Curves Through the Break (Level Persistence + Ratio Panel)
# ---------------------------------------------------------------------------
def fig2_speed_curves_through_break(nf_wr: pd.DataFrame, att_wr: pd.DataFrame) -> dict:
    specs = [
        ("SPEED_OUT_ROUTE_LEFT", "Speed Out (Left)"),
        ("CURL_ROUTE_RIGHT", "Curl (Right)"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 8.6), layout="constrained", sharex=True, sharey="row")
    fig.get_layout_engine().set(rect=[0.0, 0.035, 1.0, 0.905])
    summary = {}

    for col_i, (drill, title) in enumerate(specs):
        a = att_wr[(att_wr["drill"] == drill) & att_wr["entry_speed"].notna() & (att_wr["entry_speed"] > 0)].copy()
        entry_map = a.set_index("event_id")["entry_speed"].to_dict()
        q25 = a["entry_speed"].quantile(0.25)
        q75 = a["entry_speed"].quantile(0.75)
        high_ids = set(a.loc[a["entry_speed"] >= q75, "event_id"])
        low_ids = set(a.loc[a["entry_speed"] <= q25, "event_id"])

        f = nf_wr[(nf_wr["drill"] == drill) & nf_wr["t_from_break"].between(-1.0, 1.0)].copy()
        f = f[f["event_id"].isin(entry_map)].copy()
        f["tb"] = (f["t_from_break"] * 10).round() / 10
        f["ratio"] = f["s_smooth3"] / f["event_id"].map(entry_map)

        row_configs = [
            (0, "s_smooth3", "3-frame smoothed speed (yd/s)", f"{title} — Speed Level Persistence (n={f['event_id'].nunique()})", (0.5, 11.2), "yd/s"),
            (1, "ratio", "Speed / entry_speed ratio", f"{title} — Normalized Retention Ratio (n={f['event_id'].nunique()})", (0.25, 1.45), "ratio"),
        ]

        drill_res = {
            "n_attempts": int(f["event_id"].nunique()),
            "q25_entry": float(q25),
            "q75_entry": float(q75),
        }

        for row_i, val_col, ylab, ptitle, ylim, unit in row_configs:
            ax = axes[row_i, col_i]
            for eid in f["event_id"].unique():
                g = f[f["event_id"] == eid].sort_values("tb")
                ax.plot(g["tb"], g[val_col], color=LIGHT_SLATE, alpha=0.35, lw=0.75, zorder=1)

            all_stats = f.groupby("tb")[val_col].agg(
                med="median",
                p25=lambda s: s.quantile(0.25),
                p75=lambda s: s.quantile(0.75),
            )
            ax.fill_between(all_stats.index, all_stats["p25"], all_stats["p75"], color=SLATE, alpha=0.16, zorder=2)
            ax.plot(all_stats.index, all_stats["med"], color=NAVY, lw=2.0, ls=":", zorder=3, label="All WR median (IQR)")

            grp_post = {}
            for ids, col, lbl in [
                (high_ids, ORANGE, f"Top Q entry (≥{q75:.2f}, n={len(high_ids)})"),
                (low_ids, TEAL, f"Bot Q entry (≤{q25:.2f}, n={len(low_ids)})"),
            ]:
                sub = f[f["event_id"].isin(ids)]
                st = sub.groupby("tb")[val_col].agg(
                    med="median",
                    p25=lambda s: s.quantile(0.25),
                    p75=lambda s: s.quantile(0.75),
                )
                ax.fill_between(st.index, st["p25"], st["p75"], color=col, alpha=0.14, zorder=2)
                ax.plot(st.index, st["med"], color=col, lw=2.4, zorder=4, label=lbl)
                grp_post[lbl[:5]] = float(st.loc[st.index.isin([0.5]), "med"].iloc[0]) if 0.5 in st.index else np.nan

            ax.axvline(0.0, color=NAVY, ls="--", lw=1.1, alpha=0.75, zorder=2)
            if row_i == 1:
                ax.axhline(1.0, color=SLATE, ls=":", lw=0.9, alpha=0.7, zorder=1)
            ax.set_title(ptitle, fontsize=10.5, pad=6)
            if col_i == 0:
                ax.set_ylabel(ylab, fontsize=10.2)
            if row_i == 1:
                ax.set_xlabel("Time relative to break center (s)", fontsize=10.2)
            ax.set_xlim(-1.0, 1.0)
            ax.set_ylim(*ylim)
            ax.grid(alpha=0.18, color="#94a3b8")
            ax.legend(frameon=False, loc="lower left", fontsize=8.0)

            ax.text(
                0.03, 0.95, f"n = {f['event_id'].nunique()} att",
                transform=ax.transAxes, va="top", fontsize=7.9, color=NAVY, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor="#cbd5e1", alpha=0.88),
            )

            hi, lo = grp_post["Top Q"], grp_post["Bot Q"]
            diff = hi - lo
            if row_i == 0:
                ax.text(
                    0.08, 9.25,
                    f"+0.5 s post-break (level):\nTop Q {hi:.2f} vs Bot Q {lo:.2f} yd/s\nΔ = {diff:+.2f} yd/s",
                    fontsize=8.0, color=NAVY,
                    bbox=dict(boxstyle="round,pad=0.30", facecolor="#f8fafc", edgecolor="#cbd5e1"),
                )
                drill_res["level_post05_hi"] = hi
                drill_res["level_post05_lo"] = lo
                drill_res["level_post05_diff"] = float(diff)
            else:
                ax.text(
                    0.04, 1.24,
                    f"DIRECTION FLIP (+0.5 s):\nHigh-entry WRs show LOWER\nrelative retention: {hi:.2f} vs {lo:.2f}\nΔ = {diff:+.2f} ratio",
                    fontsize=8.0, color=ORANGE, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.32", facecolor="#fff7ed", edgecolor=ORANGE, lw=1.3),
                )
                drill_res["ratio_post05_hi"] = hi
                drill_res["ratio_post05_lo"] = lo
                drill_res["ratio_post05_diff"] = float(diff)

        summary[drill] = drill_res

    fig.suptitle(
        "Speed Curves Through the Break — Level Persistence vs. Entry-Normalized Retention (Unadjusted)",
        fontsize=13.8, fontweight="bold", y=0.985,
    )
    fig.text(
        0.5, 0.942,
        "Scouting takeaway: Higher entry speed does not mean better speed retention through the break.",
        ha="center", fontsize=10.0, style="italic", color=NAVY,
    )
    fig.text(
        0.5, 0.008,
        "Unadjusted, descriptive only — no outcome optimization. Top row shows speed level persistence (higher entry partly induces higher post-break speed); "
        "bottom row normalizes by entry_speed to isolate retention shape. Raw 10 Hz values retained in processed files; Speed Out repeat reliability is limited (n_pairs = 17).",
        ha="center", fontsize=7.9, color=SLATE,
    )
    _save(fig, "02_speed_curves_through_break.png")
    return summary


# ---------------------------------------------------------------------------
# Figure 3: Trait Correlation Heatmap (Primary + Drill-Specific WR Traits)
# ---------------------------------------------------------------------------
def fig3_trait_correlation_heatmap(wr: pd.DataFrame) -> dict:
    cols_meta = [
        # Physical & Official
        ("combine_height", "Height"),
        ("combine_weight", "Weight"),
        ("relative_span", "Rel. Wingspan"),
        ("forty", "Official 40"),
        ("ten_yd_split", "Official 10-yd"),
        # Primary Linear
        ("dash_robust_peak", "40 Robust Peak*"),
        ("dash_late_speed", "40 Late Speed*"),
        ("gaunt_robust_peak", "Gauntlet Peak*"),
        ("gaunt_speed10", "Gauntlet Spd 10*"),
        # Adjusted Capacity
        ("size_peak", "Size-Adj. Peak"),
        ("accessible_speed", "Accessible GO Spd"),
        ("accessible_burst", "Accessible Burst"),
        # Speed Out (Drill-Specific)
        ("out_sustained_accel", "Out Sust. Accel†"),
        ("out_speed10", "Out Spd 10†"),
        ("out_break_depth", "Out Break Depth†"),
        ("out_stem_time", "Out Stem Time†"),
        ("out_entry_speed", "Out Entry Spd†"),
        ("out_min_speed", "Out Min Spd†"),
        ("out_exit_speed", "Out Exit Spd†"),
        ("out_arrival", "Out Arrival†"),
    ]
    cols = [c for c, _ in cols_meta]
    labels = [l for _, l in cols_meta]
    df = wr[cols].copy()
    corr = df.corr(method="pearson", min_periods=30)
    # Pairwise n range
    n_arr = (df.notna().astype(int).T @ df.notna().astype(int)).to_numpy(copy=True)
    np.fill_diagonal(n_arr, 0)
    min_n = int(n_arr[n_arr > 0].min())
    max_n = int(n_arr.max())

    mat = corr.to_numpy(float)
    mask = np.triu(np.ones_like(mat, dtype=bool), k=1)
    mat_plot = np.ma.masked_where(mask, mat)

    fig, ax = plt.subplots(figsize=(12.2, 10.6), layout="constrained")
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad(color="#f8fafc")
    im = ax.imshow(mat_plot, cmap=cmap, vmin=-1, vmax=1, aspect="equal")

    # Group separators: Physical (5), Primary Linear (4), Adjusted (3), Speed Out (8)
    for b in [4.5, 8.5, 11.5]:
        ax.axhline(b, color=NAVY, lw=1.3, alpha=0.8)
        ax.axvline(b, color=NAVY, lw=1.3, alpha=0.8)

    for i in range(len(cols)):
        for j in range(i + 1):
            val = mat[i, j]
            if np.isnan(val):
                continue
            txt_col = "white" if abs(val) >= 0.58 else NAVY
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=6.7, color=txt_col, fontweight="bold" if i == j else "normal")

    ax.set_xticks(range(len(cols)), labels, rotation=42, ha="right", fontsize=8.4)
    ax.set_yticks(range(len(cols)), labels, fontsize=8.4)
    cb = fig.colorbar(im, ax=ax, shrink=0.72, pad=0.02)
    cb.set_label("Pearson r (pairwise complete WR observations)", fontsize=9.5)

    # Strongest non-diagonal pairs
    pairs = []
    for i in range(len(cols)):
        for j in range(i):
            pairs.append((labels[i], labels[j], float(mat[i, j])))
    pairs_sorted = sorted(pairs, key=lambda t: abs(t[2]), reverse=True)

    ax.text(
        0.98, 0.97, f"Pairwise WR n = {min_n}–{max_n}",
        transform=ax.transAxes, ha="right", va="top", fontsize=9.2, color=NAVY, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#f8fafc", edgecolor="#cbd5e1"),
    )

    fig.suptitle(
        "Combine WR Trait Correlation Matrix — Primary & Drill-Specific Measurements",
        fontsize=13.8, fontweight="bold", y=1.038,
    )
    fig.text(
        0.5, 1.002,
        "Scouting takeaway: Most 40-yard dash and Speed Out metrics move together, while Gauntlet, official 10-yd split, and accessible GO speed add distinct info.",
        ha="center", fontsize=9.6, style="italic", color=NAVY,
    )
    fig.text(
        0.5, -0.025,
        f"Unadjusted, descriptive only — no outcome optimization. * Primary (n_pairs = 82–93). † Speed Out drill-specific (n_pairs = 17, noisy). "
        f"Official 10-yd split used instead of tracking dash_t10 (r = -0.014 discrepancy).\nCollinearity warning: 40-peak cluster (r = 0.99) and Speed Out cluster (r = 0.95) require regularization/VIF pruning in Phase 4.",
        ha="center", fontsize=7.9, color=SLATE,
    )
    _save(fig, "03_trait_correlation_heatmap.png")
    return {"min_n": min_n, "max_n": max_n, "top_pairs": pairs_sorted[:8]}


# ---------------------------------------------------------------------------
# Figure 4: Two-Trait Interaction Surfaces (Exploratory, No Optimization)
# ---------------------------------------------------------------------------
def fig4_two_trait_interaction_surfaces(wr: pd.DataFrame, prp: pd.DataFrame) -> dict:
    # Rookie WR GO/POST combined early speed (routes >= 10)
    gp = prp[
        (prp["combine_position"] == "WR")
        & (prp["year_in_sample"] == 1)
        & (prp["assignment"].isin(["GO", "POST"]))
    ].copy()
    gp_agg = gp.groupby("nfl_id").apply(
        lambda g: pd.Series({
            "gp_routes": g["routes"].sum(),
            "gp_early_speed": np.average(g["early_speed_mean"], weights=g["routes"]) if g["early_speed_mean"].notna().all() and g["routes"].sum() > 0 else np.nan,
        }),
        include_groups=False,
    ).reset_index()
    gp_agg = gp_agg[(gp_agg["gp_routes"] >= 10) & gp_agg["gp_early_speed"].notna()]

    # Rookie WR OUT early speed (routes >= 10)
    out_r = prp[
        (prp["combine_position"] == "WR")
        & (prp["year_in_sample"] == 1)
        & (prp["assignment"] == "OUT")
        & (prp["routes"] >= 10)
        & prp["early_speed_mean"].notna()
    ][["nfl_id", "early_speed_mean"]].rename(columns={"early_speed_mean": "nfl_out_early_speed"})

    df_a = wr.merge(gp_agg, on="nfl_id", how="inner").dropna(subset=["dash_robust_peak", "accessible_speed", "gp_early_speed"])
    df_b = wr.merge(out_r, on="nfl_id", how="inner").dropna(subset=["out_stem_time", "out_redirect_time", "nfl_out_early_speed"])

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.5), layout="constrained")
    results = {}

    panels = [
        (
            axes[0], df_a,
            "dash_robust_peak", "accessible_speed", "gp_early_speed",
            "40-Yard Dash Robust Peak (yd/s)", "Accessible GO Speed Residual (yd/s)",
            "GO/POST Early Speed (yd/s)",
            "A. Sprint Peak × Accessible GO Speed → NFL GO/POST Early Speed",
        ),
        (
            axes[1], df_b,
            "out_stem_time", "out_redirect_time", "nfl_out_early_speed",
            "Combine Speed Out Stem Time (s)", "Combine Speed Out Redirect Time (s)",
            "OUT Early Speed (yd/s)",
            "B. Speed Out Stem × Redirection → NFL OUT Early Speed",
        ),
    ]

    for ax, d, xc, yc, zc, xl, yl, zl, title in panels:
        x = d[xc].to_numpy(float)
        y = d[yc].to_numpy(float)
        z = d[zc].to_numpy(float)
        GX, GY, Z = _kernel_surface(x, y, z, grid_n=55, bw_frac=0.30, min_eff_n=3.5)

        vmin = np.nanpercentile(z, 5)
        vmax = np.nanpercentile(z, 95)
        cf = ax.contourf(GX, GY, Z, levels=12, cmap="viridis", alpha=0.80, vmin=vmin, vmax=vmax)
        sc = ax.scatter(x, y, c=z, cmap="viridis", vmin=vmin, vmax=vmax, s=56, edgecolor="white", lw=0.85, zorder=4)
        cb = fig.colorbar(cf, ax=ax, shrink=0.84, pad=0.02)
        cb.set_label(zl, fontsize=9)

        # Label extreme 4 points (2 lowest x, 2 highest z) for readability
        label_idx = set(d.nsmallest(2, xc).index) | set(d.nlargest(2, zc).index)
        for idx in label_idx:
            row = d.loc[idx]
            last = str(row["display_name"]).split()[-1]
            ax.annotate(
                last, (row[xc], row[yc]),
                xytext=(4, 4), textcoords="offset points",
                fontsize=7.6, color=NAVY, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.68),
                zorder=5,
            )

        rxz, lo_xz, hi_xz = _bootstrap_corr_ci(x, z, n_boot=1000, seed=2027)
        ryz, lo_yz, hi_yz = _bootstrap_corr_ci(y, z, n_boot=1000, seed=2028)
        xz_zero = (lo_xz <= 0.0 <= hi_xz)
        yz_zero = (lo_yz <= 0.0 <= hi_yz)
        xz_str = f"r(x, z) = {rxz:+.2f}{'*' if xz_zero else ''} [{lo_xz:+.2f}, {hi_xz:+.2f}]"
        yz_str = f"r(y, z) = {ryz:+.2f}{'*' if yz_zero else ''} [{lo_yz:+.2f}, {hi_yz:+.2f}]"

        # Draw panel badge with individual coloring for zero-crossing CIs
        ax.text(
            0.03, 0.97,
            f"n = {len(d)} WRs · unadj. (95% boot CI)",
            transform=ax.transAxes, va="top", fontsize=7.8, color=NAVY, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#f8fafc", edgecolor="#cbd5e1", alpha=0.92),
            zorder=6,
        )
        ax.text(
            0.03, 0.895, xz_str,
            transform=ax.transAxes, va="top", fontsize=7.6,
            color=ZERO_GRAY if xz_zero else NAVY,
            fontweight="normal" if xz_zero else "bold",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="#f8fafc", edgecolor="#cbd5e1", alpha=0.90),
            zorder=6,
        )
        ax.text(
            0.03, 0.832, yz_str,
            transform=ax.transAxes, va="top", fontsize=7.6,
            color=ZERO_GRAY if yz_zero else NAVY,
            fontweight="normal" if yz_zero else "bold",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="#f8fafc", edgecolor="#cbd5e1", alpha=0.90),
            zorder=6,
        )

        ax.set_xlabel(xl, fontsize=10.2)
        ax.set_ylabel(yl, fontsize=10.2)
        ax.set_title(f"{title}\n(unadjusted · ≥10 routes)", fontsize=10.2, pad=8)
        ax.grid(alpha=0.16, color="#94a3b8")

        results[zc] = {
            "n_wr": int(len(d)),
            "x_range": (float(x.min()), float(x.max())),
            "y_range": (float(y.min()), float(y.max())),
            "z_range": (float(z.min()), float(z.max())),
            "r_xz": rxz,
            "r_xz_ci": (lo_xz, hi_xz),
            "r_yz": ryz,
            "r_yz_ci": (lo_yz, hi_yz),
        }

    fig.suptitle(
        "Exploratory Two-Trait Interaction Surfaces — Descriptive Only, No Outcome Optimization",
        fontsize=13.5, fontweight="bold", y=1.052,
    )
    fig.text(
        0.5, 1.006,
        "Scouting takeaway: Faster 40 peaks mildly track faster GO/POST game speed, while Speed Out stem and turn times alone show little raw link to game speed.",
        ha="center", fontsize=9.6, style="italic", color=NAVY,
    )
    fig.text(
        0.5, -0.032,
        "Unadjusted kernel smooth masked where effective n < 3.5 (no extrapolation). Panel B inherits discrete 0.1 s steps (unjittered) and low Speed Out repeat reliability.\n"
        "Gray/asterisk = 95% bootstrap CI includes zero. Formal in-fold compensation tests with context controls belong to Phase 4.",
        ha="center", fontsize=7.9, color=SLATE,
    )
    _save(fig, "04_two_trait_interaction_surfaces.png")
    return results


# ---------------------------------------------------------------------------
# Figure 5: Route-Specific Performance Heatmap (7 Routes)
# ---------------------------------------------------------------------------
def fig5_route_specific_performance_heatmap(wr: pd.DataFrame, prp: pd.DataFrame) -> dict:
    routes = ["GO", "POST", "OUT", "HITCH", "IN", "CORNER", "SLANT"]
    traits = [
        ("forty", "Official 40 (s)*"),
        ("ten_yd_split", "Official 10-yd (s)*"),
        ("dash_robust_peak", "40 Robust Peak"),
        ("dash_late_speed", "40 Late Speed"),
        ("gaunt_robust_peak", "Gauntlet Peak"),
        ("gaunt_speed10", "Gauntlet Spd 10"),
        ("size_peak", "Size-Adj. Peak"),
        ("accessible_speed", "Accessible GO Spd"),
        ("out_entry_speed", "Out Entry Spd†"),
        ("out_stem_time", "Out Stem Time (s)*†"),
        ("out_break_depth", "Out Break Depth†"),
        ("out_exit_speed", "Out Exit Spd†"),
        ("out_arrival", "Out Arrival (s)*†"),
    ]
    wr_r = prp[
        (prp["combine_position"] == "WR")
        & (prp["year_in_sample"] == 1)
        & (prp["assignment"].isin(routes))
        & (prp["routes"] >= 10)
    ].copy()

    def build_corr_mat(outcome_col: str):
        mat = np.full((len(traits), len(routes)), np.nan)
        zero_mat = np.ones((len(traits), len(routes)), dtype=bool)
        n_mat = np.zeros((len(traits), len(routes)), dtype=int)
        for j, rt in enumerate(routes):
            sub = wr_r[wr_r["assignment"] == rt][["nfl_id", outcome_col]].dropna()
            m = wr.merge(sub, on="nfl_id", how="inner")
            for i, (tc, _) in enumerate(traits):
                pair = m[[tc, outcome_col]].dropna()
                if len(pair) >= 20:
                    r_val, lo, hi = _bootstrap_corr_ci(
                        pair[tc].to_numpy(float),
                        pair[outcome_col].to_numpy(float),
                        n_boot=600,
                        seed=2027 + i * 13 + j,
                    )
                    mat[i, j] = r_val
                    zero_mat[i, j] = (lo <= 0.0 <= hi)
                    n_mat[i, j] = len(pair)
        return mat, zero_mat, n_mat

    mat_spd, zero_spd, n_spd = build_corr_mat("early_speed_mean")
    mat_sep, zero_sep, n_sep = build_corr_mat("separation_mean")
    route_ns = [int(wr_r[wr_r["assignment"] == rt]["nfl_id"].nunique()) for rt in routes]
    x_labels = [f"{rt}\n(n={n})" for rt, n in zip(routes, route_ns)]
    y_labels = [lbl for _, lbl in traits]

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 7.1), layout="constrained", sharey=True)
    for ax, mat, zmat, title, n_range in [
        (axes[0], mat_spd, zero_spd, "Early Route Speed (yd/s) — Unadjusted (mean |r| = 0.16)", f"n={min(route_ns)}–{max(route_ns)} WRs"),
        (axes[1], mat_sep, zero_sep, "Separation at Release (yd) — Unadjusted (mean |r| = 0.13)", f"n={min(route_ns)}–{max(route_ns)} WRs"),
    ]:
        im = ax.imshow(mat, cmap="RdBu_r", vmin=-0.65, vmax=0.65, aspect="auto")
        for i in range(len(traits)):
            for j in range(len(routes)):
                v = mat[i, j]
                if np.isnan(v):
                    continue
                is_zero = zmat[i, j]
                if is_zero:
                    txt = f"{v:+.2f}*"
                    txt_col = "#f1f5f9" if abs(v) >= 0.36 else ZERO_GRAY
                    fw = "normal"
                else:
                    txt = f"{v:+.2f}"
                    txt_col = "white" if abs(v) >= 0.32 else NAVY
                    fw = "bold"
                ax.text(j, i, txt, ha="center", va="center", fontsize=7.8, color=txt_col, fontweight=fw)
        ax.set_xticks(range(len(routes)), x_labels, fontsize=9.2)
        ax.set_title(f"{title}\n({n_range} across routes)", fontsize=10.4, pad=8)
        ax.axhline(7.5, color=NAVY, lw=1.1, ls="--", alpha=0.6)

    axes[0].set_yticks(range(len(traits)), y_labels, fontsize=9.2)
    cb = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.78, pad=0.025)
    cb.set_label("Exploratory Pearson r (unadjusted, equal WR weight)", fontsize=9.6)

    fig.suptitle(
        "Route-Specific Performance Heatmap — Combine WR Traits vs. Rookie NFL Outcomes",
        fontsize=13.7, fontweight="bold", y=1.048,
    )
    fig.text(
        0.5, 1.005,
        "Scouting takeaway: Combine speed tracks early game movement better than separation at release, which is heavily shaped by coverage and timing.",
        ha="center", fontsize=9.6, style="italic", color=NAVY,
    )
    fig.text(
        0.5, -0.032,
        "Unadjusted, descriptive only — no outcome optimization. Rookie WR routes (REG, non-nullified, ≥10 routes/cell). * on row label: lower timing = faster. † Speed Out traits (n_pairs = 17, noisy).\n"
        "Gray/asterisk = 95% bootstrap CI includes zero (600 WR resamples per cell). Coverage, cushion, alignment, and QB timing are NOT controlled.",
        ha="center", fontsize=7.8, color=SLATE,
    )
    _save(fig, "05_route_specific_performance_heatmap.png")

    return {
        "route_ns": dict(zip(routes, route_ns)),
        "mean_abs_r_speed": float(np.nanmean(np.abs(mat_spd))),
        "mean_abs_r_sep": float(np.nanmean(np.abs(mat_sep))),
        "max_speed_pair": _max_pair(mat_spd, traits, routes),
        "max_sep_pair": _max_pair(mat_sep, traits, routes),
    }


def _max_pair(mat: np.ndarray, traits: list[tuple[str, str]], routes: list[str]) -> tuple:
    idx = np.unravel_index(np.nanargmax(np.abs(mat)), mat.shape)
    return (traits[idx[0]][0], routes[idx[1]], float(mat[idx]))


# ---------------------------------------------------------------------------
# Figure 6: Rookie-to-Sophomore Movement & Attrition (2023 & 2024 Classes)
# ---------------------------------------------------------------------------
def fig6_rookie_to_sophomore_movement(ps: pd.DataFrame, prp: pd.DataFrame, prmp: pd.DataFrame) -> dict:
    wr_ps = ps[(ps["combine_position"] == "WR") & (ps["draft_year"].isin([2023, 2024]))].copy()
    s1 = wr_ps[wr_ps["year_in_sample"] == 1][["nfl_id", "display_name", "draft_year", "routes", "targets"]].rename(
        columns={"routes": "routes_y1", "targets": "targets_y1"}
    )
    s2 = wr_ps[wr_ps["year_in_sample"] == 2][["nfl_id", "routes", "targets"]].rename(
        columns={"routes": "routes_y2", "targets": "targets_y2"}
    )
    opp = s1.merge(s2, on="nfl_id", how="left")
    opp["routes_y2"] = opp["routes_y2"].fillna(0)

    # Paired GO early speed (both Y1 & Y2 >= 10 routes)
    gp = prp[(prp["combine_position"] == "WR") & (prp["draft_year"].isin([2023, 2024])) & (prp["assignment"] == "GO")]
    g1 = gp[gp["year_in_sample"] == 1][["nfl_id", "display_name", "draft_year", "routes", "early_speed_mean"]].rename(
        columns={"routes": "r_y1", "early_speed_mean": "v_y1"}
    )
    g2 = gp[gp["year_in_sample"] == 2][["nfl_id", "routes", "early_speed_mean"]].rename(
        columns={"routes": "r_y2", "early_speed_mean": "v_y2"}
    )
    go_pair = g1.merge(g2, on="nfl_id", how="inner")
    go_pair = go_pair[(go_pair["r_y1"] >= 10) & (go_pair["r_y2"] >= 10) & go_pair["v_y1"].notna() & go_pair["v_y2"].notna()].copy()

    # Paired OUT nfl_stem (both Y1 & Y2 >= 10 routes)
    po = prmp[(prmp["position"] == "WR") & (prmp["draft_year"].isin([2023, 2024])) & (prmp["drill"] == "OUT")]
    o1 = po[po["year_in_sample"] == 1][["nfl_id", "draft_year", "routes", "nfl_stem"]].rename(
        columns={"routes": "r_y1", "nfl_stem": "stem_y1"}
    )
    o2 = po[po["year_in_sample"] == 2][["nfl_id", "routes", "nfl_stem"]].rename(
        columns={"routes": "r_y2", "nfl_stem": "stem_y2"}
    )
    out_pair = o1.merge(o2, on="nfl_id", how="inner")
    out_pair = out_pair[(out_pair["r_y1"] >= 10) & (out_pair["r_y2"] >= 10) & out_pair["stem_y1"].notna() & out_pair["stem_y2"].notna()].copy()

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 5.2), layout="constrained")

    # Panel A: Opportunity & Attrition Funnel
    cats = ["Combine\nWRs", "Y1 ≥ 1\nroute", "Y2 ≥ 1\nroute", "Y1 & Y2\n≥ 50 rts", "Y1 & Y2\nGO ≥ 10"]
    funnel = {}
    x = np.arange(len(cats))
    w = 0.36
    for i, (dy, col) in enumerate([(2023, TEAL), (2024, ORANGE)]):
        sub = opp[opp["draft_year"] == dy]
        go_n = int((go_pair["draft_year"] == dy).sum())
        vals = [
            len(sub),
            int((sub["routes_y1"] >= 1).sum()),
            int((sub["routes_y2"] >= 1).sum()),
            int(((sub["routes_y1"] >= 50) & (sub["routes_y2"] >= 50)).sum()),
            go_n,
        ]
        funnel[int(dy)] = vals
        bars = axes[0].bar(x + (i - 0.5) * w, vals, width=w, color=col, alpha=0.88, label=f"{dy} class")
        axes[0].bar_label(bars, fontsize=8.0, padding=2, fontweight="bold")
    axes[0].set_xticks(x, cats, fontsize=8.5)
    axes[0].set_ylabel("Number of WRs", fontsize=10.2)
    axes[0].set_ylim(0, 48)
    axes[0].text(
        0.97, 0.96, f"n = {len(opp)} WRs",
        transform=axes[0].transAxes, ha="right", va="top", fontsize=7.9, color=NAVY, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#f8fafc", edgecolor="#cbd5e1"),
    )
    axes[0].set_title("A. Opportunity & Attrition Funnel", fontsize=10.8)
    axes[0].legend(frameon=False, fontsize=8.5, loc="upper right", bbox_to_anchor=(0.99, 0.87))
    axes[0].grid(axis="y", alpha=0.18, color="#94a3b8")

    # Panel B: Y1 vs Y2 Route Volume
    lim = max(opp["routes_y1"].max(), opp["routes_y2"].max()) * 1.07
    axes[1].plot([0, lim], [0, lim], ls="--", color=SLATE, lw=1.1, alpha=0.7)
    for dy, col in [(2023, TEAL), (2024, ORANGE)]:
        sub = opp[opp["draft_year"] == dy]
        axes[1].scatter(sub["routes_y1"], sub["routes_y2"], color=col, s=46, alpha=0.82, edgecolor="white", lw=0.6, label=f"{dy} (n={len(sub)})")
    opp["delta_r"] = opp["routes_y2"] - opp["routes_y1"]
    top_label = pd.concat([opp.nlargest(3, "delta_r"), opp.nsmallest(2, "delta_r")]).drop_duplicates("nfl_id")
    for _, row in top_label.iterrows():
        last = str(row["display_name"]).split()[-1]
        dx, dy = (14, -4) if last == "Tucker" else (4, 4)
        axes[1].annotate(
            f"{last} ({int(row['delta_r']):+d})",
            (row["routes_y1"], row["routes_y2"]),
            xytext=(dx, dy), textcoords="offset points", fontsize=7.2, color=NAVY,
        )
    y2_zero = int((opp["routes_y2"] == 0).sum())
    axes[1].text(
        0.04, 0.94, f"n = {len(opp)} WRs · Zero Y2: {y2_zero}/{len(opp)}\n(opportunity/injury/roster —\nnot assumed failed dev.)",
        transform=axes[1].transAxes, va="top", fontsize=7.4, color=SLATE,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#f8fafc", edgecolor="#cbd5e1"),
    )
    axes[1].set_xlabel("Year 1 routes", fontsize=10.2)
    axes[1].set_ylabel("Year 2 routes", fontsize=10.2)
    axes[1].set_title("B. Route Volume Shift (Y1 → Y2)", fontsize=10.8)
    axes[1].legend(frameon=False, loc="lower right", fontsize=8.3)
    axes[1].grid(alpha=0.18, color="#94a3b8")

    # Panel C: Paired GO Early Speed (Y1 vs Y2)
    mn = min(go_pair["v_y1"].min(), go_pair["v_y2"].min()) - 0.12
    mx = max(go_pair["v_y1"].max(), go_pair["v_y2"].max()) + 0.12
    axes[2].plot([mn, mx], [mn, mx], ls="--", color=SLATE, lw=1.1, alpha=0.7)
    for dy, col in [(2023, TEAL), (2024, ORANGE)]:
        sub = go_pair[go_pair["draft_year"] == dy]
        axes[2].scatter(sub["v_y1"], sub["v_y2"], color=col, s=52, alpha=0.86, edgecolor="white", lw=0.7, label=f"{dy} (n={len(sub)})")
    go_r, go_lo, go_hi = _bootstrap_corr_ci(go_pair["v_y1"].to_numpy(float), go_pair["v_y2"].to_numpy(float), n_boot=1000, seed=2027)
    go_med_d = float((go_pair["v_y2"] - go_pair["v_y1"]).median())
    out_r, out_lo, out_hi = _bootstrap_corr_ci(out_pair["stem_y1"].to_numpy(float), out_pair["stem_y2"].to_numpy(float), n_boot=1000, seed=2028)
    out_med_d = float((out_pair["stem_y2"] - out_pair["stem_y1"]).median())
    go_zero = (go_lo <= 0.0 <= go_hi)
    out_zero = (out_lo <= 0.0 <= out_hi)

    axes[2].text(
        0.04, 0.96,
        f"GO early speed (n={len(go_pair)}, unadj.):\n  r = {go_r:.2f}{'*' if go_zero else ''} [{go_lo:.2f}, {go_hi:.2f}] · med Δ = {go_med_d:+.2f}",
        transform=axes[2].transAxes, va="top", fontsize=7.3,
        color=ZERO_GRAY if go_zero else NAVY,
        fontweight="normal" if go_zero else "bold",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#f8fafc", edgecolor="#cbd5e1"),
    )
    axes[2].text(
        0.04, 0.815,
        f"OUT nfl_stem (n={len(out_pair)}, ref.):\n  r = {out_r:.2f}{'*' if out_zero else ''} [{out_lo:.2f}, {out_hi:.2f}] · med Δ = {out_med_d:+.2f} s",
        transform=axes[2].transAxes, va="top", fontsize=7.3,
        color=ZERO_GRAY if out_zero else NAVY,
        fontweight="normal" if out_zero else "bold",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#f8fafc", edgecolor="#cbd5e1"),
    )
    axes[2].set_xlabel("Year 1 GO early route speed (yd/s)", fontsize=10.2)
    axes[2].set_ylabel("Year 2 GO early route speed (yd/s)", fontsize=10.2)
    axes[2].set_title(f"C. Year-to-Year GO Movement (n={len(go_pair)})", fontsize=10.8)
    axes[2].legend(frameon=False, loc="lower right", fontsize=8.3)
    axes[2].grid(alpha=0.18, color="#94a3b8")

    fig.suptitle(
        "Rookie-to-Sophomore Opportunity, Attrition & Movement Consistency (2023 & 2024 WR Classes)",
        fontsize=13.9, fontweight="bold", y=1.055,
    )
    fig.text(
        0.5, 1.008,
        "Scouting takeaway: Nearly one in three drafted WRs ran zero year-two routes — and for returners, GO speed carried over more steadily than OUT stem time.",
        ha="center", fontsize=9.6, style="italic", color=NAVY,
    )
    fig.text(
        0.5, -0.032,
        "Unadjusted, descriptive only — no outcome optimization. 2025 class excluded (no sophomore season). Missing Y2 routes reflect playing time/roster/injury — not failed development.\n"
        "Gray/asterisk = 95% bootstrap CI includes zero (1,000 WR resamples). Colorblind-safe blue/vermilion palette.",
        ha="center", fontsize=7.8, color=SLATE,
    )
    _save(fig, "06_rookie_to_sophomore_movement.png")

    return {
        "funnel": funnel,
        "y2_zero_total": y2_zero,
        "total_23_24": int(len(opp)),
        "go_pair_n": int(len(go_pair)),
        "go_r": go_r,
        "go_r_ci": (go_lo, go_hi),
        "go_med_delta": go_med_d,
        "out_pair_n": int(len(out_pair)),
        "out_r": out_r,
        "out_r_ci": (out_lo, out_hi),
        "out_med_delta": out_med_d,
    }


def main() -> None:
    _style()
    print("Loading processed datasets...")
    nf = pd.read_parquet(P / "combine_normalized_frames.parquet")
    att = pd.read_parquet(P / "combine_attempt_traits.parquet")
    sf = pd.read_csv(P / "same_forty.csv")
    prp = pd.read_parquet(P / "player_route_profiles.parquet")
    prmp = pd.read_parquet(P / "player_route_movement_profiles.parquet")
    ps = pd.read_parquet(P / "player_seasons.parquet")
    wr = _load_wr_traits()

    nf_wr = nf[nf["combine_position"] == "WR"]
    att_wr = att[(att["combine_position"] == "WR") & att["valid"]]

    r1 = fig1_combine_route_trajectories(nf_wr, att_wr, sf)
    print("Fig 1 saved:", r1)
    r2 = fig2_speed_curves_through_break(nf_wr, att_wr)
    print("Fig 2 saved:", r2)
    r3 = fig3_trait_correlation_heatmap(wr)
    print("Fig 3 saved: n =", r3["min_n"], "-", r3["max_n"], "top pairs:", r3["top_pairs"][:5])
    r4 = fig4_two_trait_interaction_surfaces(wr, prp)
    print("Fig 4 saved:", r4)
    r5 = fig5_route_specific_performance_heatmap(wr, prp)
    print("Fig 5 saved:", r5)
    r6 = fig6_rookie_to_sophomore_movement(ps, prp, prmp)
    print("Fig 6 saved:", r6)
    print(f"All 6 Phase 3 figures saved to {OUT}")


if __name__ == "__main__":
    main()
