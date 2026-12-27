"""
Phase 2.9 — All 10 exploratory visualizations.
High-resolution PNGs saved to figures/phase_2/. No composite grades or NFL outcome optimization.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
P = ROOT / "processed"
F = ROOT / "figures" / "phase_2"
F.mkdir(parents=True, exist_ok=True)

NAVY, TEAL, ORANGE, SLATE = "#132d49", "#087f79", "#c05621", "#617789"


def _save(fig: plt.Figure, name: str) -> None:
    fig.savefig(F / name, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def generate_all() -> None:
    plt.rcParams.update({
        "axes.spines.top": False,
        "axes.spines.right": False,
        "text.color": NAVY,
        "axes.labelcolor": NAVY,
        "axes.titleweight": "bold",
    })

    nf = pd.read_parquet(P / "combine_normalized_frames.parquet")
    att = pd.read_parquet(P / "combine_attempt_traits.parquet")
    pat = pd.read_parquet(P / "player_athletic_traits.parquet")
    reg = pd.read_csv(P / "trait_registry.csv")
    corrs = pd.read_csv(P / "trait_correlations.csv")
    geom = pd.read_csv(P / "drill_geometry_audit.csv")

    nf_wr = nf[nf["combine_position"] == "WR"]
    att_wr = att[(att["combine_position"] == "WR") & att["valid"]]
    pat_wr = pat[pat["position"] == "WR"].copy()

    # 1. Combine route atlas
    atlas_drills = [
        "FORTY_YARD_DASH", "GO_ROUTE_RIGHT", "SPEED_OUT_ROUTE_LEFT",
        "SLANT_ROUTE_LEFT", "CURL_ROUTE_RIGHT", "COMEBACK_ROUTE_RIGHT",
        "DAGGER_ROUTE_LEFT", "POST_CORNER_ROUTE_RIGHT", "RED_ZONE_FADE_RIGHT",
    ]
    fig, axes = plt.subplots(3, 3, figsize=(12, 10), layout="constrained")
    for ax, dr in zip(axes.flat, atlas_drills):
        sub = nf_wr[nf_wr["drill"] == dr]
        if sub.empty:
            ax.set_visible(False)
            continue
        ev_ids = sub["event_id"].unique()[:35]
        for eid in ev_ids:
            g = sub[sub["event_id"] == eid]
            ax.plot(g["x_rot"], g["y_rot"], color=SLATE, alpha=0.22, lw=0.9)
        # Representative median path by rounded t_rel
        sub_m = sub.assign(tb=(sub["t_rel"] * 10).round() / 10).groupby("tb")[["x_rot", "y_rot"]].median()
        ax.plot(sub_m["x_rot"], sub_m["y_rot"], color=TEAL, lw=2.3)
        ax.set_title(dr.replace("_ROUTE_", " ").replace("_", " ").title(), fontsize=10)
        ax.set_aspect("equal", adjustable="datalim")
        ax.grid(alpha=0.15)
    fig.suptitle("Combine WR Route Atlas — Normalized Individual & Median Trajectories", fontsize=14, fontweight="bold")
    _save(fig, "01_combine_route_atlas.png")

    # 2. Same speed, different movement (identical official 40, largest exit gap)
    cols = ["dash_robust_peak", "go_robust_peak", "out_entry_speed", "out_exit_speed"]
    labels = ["40 robust peak", "GO robust peak", "Speed Out entry", "Speed Out exit"]
    g = pat_wr.dropna(subset=["forty", *cols])
    pairs = g.merge(g, on=["draft_year", "forty"])
    pairs = pairs[pairs["nfl_id_x"] < pairs["nfl_id_y"]].copy()
    pairs["contrast"] = (pairs["out_exit_speed_x"] - pairs["out_exit_speed_y"]).abs()
    pairs = pairs.sort_values("contrast", ascending=False)
    pairs[["draft_year", "forty", "display_name_x", "display_name_y", "contrast"]].to_csv(P / "same_forty.csv", index=False)

    q = pairs.iloc[0]
    pair = g.set_index("nfl_id").loc[[q["nfl_id_x"], q["nfl_id_y"]]].sort_values("out_exit_speed")
    fig, ax = plt.subplots(figsize=(9, 4.6), layout="constrained")
    for i, (_, a) in enumerate(pair.iterrows()):
        bars = ax.barh(
            np.arange(4) + (0.17 if i else -0.17),
            a[cols].astype(float),
            height=0.31,
            color=[ORANGE, TEAL][i],
            label=a["display_name"],
        )
        ax.bar_label(bars, fmt="%.2f", padding=4, fontsize=9)
    ax.set(yticks=range(4), yticklabels=labels, xlabel="Speed (yd/s)", xlim=(0, 12.6))
    ax.invert_yaxis()
    ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.14))
    ax.set_title(f"Same Official 40 ({q['forty']:.2f} s, {int(q['draft_year'])}) — Different Functional Movement", loc="left", pad=32)
    _save(fig, "02_same_forty.png")

    # 3. Anatomy of a single Speed Out route
    so = att_wr[(att_wr["drill"] == "SPEED_OUT_ROUTE_LEFT") & att_wr["break_t_s"].notna()].sort_values("arrival")
    sample_row = so.iloc[len(so) // 2]
    sg = nf_wr[nf_wr["event_id"] == sample_row["event_id"]].sort_values("t_rel")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    axes[0].plot(sg["x_rot"], sg["y_rot"], color=NAVY, lw=2.2)
    tb = float(sample_row["break_t_s"])
    bi = int(np.argmin(np.abs(sg["t_rel"].to_numpy() - tb)))
    axes[0].scatter(sg["x_rot"].iloc[bi], sg["y_rot"].iloc[bi], color=ORANGE, s=90, zorder=5, label="Break center")
    axes[0].set(xlabel="Downfield (yd)", ylabel="Lateral (yd)", title="Normalized Speed Out Path")
    axes[0].legend(frameon=False)
    axes[0].grid(alpha=0.18)

    axes[1].plot(sg["t_rel"], sg["s"], color=SLATE, lw=1.4, label="Raw s (10 Hz)")
    axes[1].plot(sg["t_rel"], sg["s_smooth3"], color=TEAL, lw=2.2, label="3-frame smoothed")
    axes[1].axvline(tb, color=ORANGE, ls="--", lw=1.5, label="Break center")
    axes[1].set(xlabel="Elapsed time (s)", ylabel="Speed (yd/s)", title="Speed Curve Through Route Phases")
    axes[1].legend(frameon=False)
    axes[1].grid(alpha=0.18)
    _save(fig, "03_route_anatomy.png")

    # 4. Speed through the break (Speed Out, aligned at break center)
    so_f = nf_wr[(nf_wr["drill"] == "SPEED_OUT_ROUTE_LEFT") & nf_wr["t_from_break"].between(-1.0, 1.0)].copy()
    so_f["tb"] = (so_f["t_from_break"] * 10).round() / 10
    fig, ax = plt.subplots(figsize=(9, 4.8), layout="constrained")
    for eid in so_f["event_id"].unique()[:30]:
        gg = so_f[so_f["event_id"] == eid].sort_values("tb")
        ax.plot(gg["tb"], gg["s_smooth3"], color=SLATE, alpha=0.22, lw=1.0)
    med = so_f.groupby("tb")["s_smooth3"].agg(["median", lambda s: s.quantile(0.25), lambda s: s.quantile(0.75)])
    med.columns = ["median", "p25", "p75"]
    ax.fill_between(med.index, med["p25"], med["p75"], color=TEAL, alpha=0.2, label="IQR")
    ax.plot(med.index, med["median"], color=NAVY, lw=2.5, label="Median")
    ax.axvline(0.0, color=ORANGE, ls="--", lw=1.5, label="Break center")
    ax.set(xlabel="Time relative to break center (s)", ylabel="Smoothed speed (yd/s)", title="Speed Through the Break — Speed Out (WR)")
    ax.legend(frameon=False)
    ax.grid(alpha=0.18)
    _save(fig, "04_speed_through_break.png")

    # 5. Cost of changing direction
    turn = att_wr.dropna(subset=["entry_speed", "lost_speed", "angle"]).copy()
    fig, ax = plt.subplots(figsize=(8.8, 5.0), layout="constrained")
    sc = ax.scatter(turn["entry_speed"], turn["lost_speed"], c=turn["angle"], cmap="viridis", alpha=0.6, s=26)
    cb = fig.colorbar(sc, ax=ax)
    cb.set_label("Heading change angle (deg)")
    ax.set(xlabel="Entry speed into break (yd/s)", ylabel="Speed lost in break (yd/s)", title="Cost of Changing Direction Across WR Turning Drills")
    ax.grid(alpha=0.18)
    _save(fig, "05_cost_of_redirection.png")

    # 6. Athletic capacity vs functional movement
    fig, ax = plt.subplots(figsize=(8.2, 5.0), layout="constrained")
    cap = pat_wr.dropna(subset=["dash_robust_peak", "go_robust_peak", "accessible_speed"])
    for (yr, a), c in zip(cap.groupby("draft_year"), [TEAL, ORANGE, NAVY]):
        ax.scatter(a["dash_robust_peak"], a["go_robust_peak"], color=c, label=f"{int(yr)} (n={len(a)})", alpha=0.78)
        b = a.sort_values("dash_robust_peak")
        ax.plot(b["dash_robust_peak"], b["go_robust_peak"] - b["accessible_speed"], color=c, lw=1.1, alpha=0.7)
    ax.set(xlabel="40-yard dash robust peak (yd/s)", ylabel="GO route robust peak (yd/s)", title="How Much Sprint Speed Shows Up on a GO Route?")
    ax.legend(frameon=False)
    ax.grid(alpha=0.18)
    _save(fig, "06_capacity.png")

    # 7. Trait correlation heatmap (WR Speed Out core traits)
    hm_traits = [
        "robust_peak", "initial_accel", "t5", "t10", "break_depth",
        "entry_speed", "lost_speed", "retention", "redirect_time",
        "exit_speed", "exit_accel", "stem_time", "arrival", "path_efficiency",
    ]
    csub = corrs[
        (corrs["source"] == "combine")
        & (corrs["position"] == "WR")
        & (corrs["drill"] == "SPEED_OUT_ROUTE_LEFT")
        & (corrs["year"] == "all")
        & corrs["metric"].isin(hm_traits)
        & corrs["other"].isin(hm_traits)
    ]
    if not csub.empty:
        mat = csub.pivot(index="metric", columns="other", values="pearson").reindex(index=hm_traits, columns=hm_traits)
        fig, ax = plt.subplots(figsize=(9.5, 8.0), layout="constrained")
        im = ax.imshow(mat.to_numpy(float), cmap="coolwarm", vmin=-1, vmax=1)
        ax.set_xticks(range(len(hm_traits)), hm_traits, rotation=45, ha="right", fontsize=8.5)
        ax.set_yticks(range(len(hm_traits)), hm_traits, fontsize=8.5)
        fig.colorbar(im, ax=ax, shrink=0.8, label="Pearson r")
        ax.set_title("WR Speed Out — Engineered Trait Correlation Matrix")
        _save(fig, "07_trait_correlation_heatmap.png")

    # 8. Measurement reliability (NFL rookie WR game split-half with bootstrap CIs)
    rel = reg[(reg["source"] == "nfl") & (reg["position"] == "WR") & reg["pearson"].notna() & (reg["n_pairs"] >= 15)].copy()
    rel = rel.sort_values("pearson", ascending=True).tail(20)
    if not rel.empty:
        lbl = rel["drill"] + " · " + rel["metric"]
        fig, ax = plt.subplots(figsize=(9.5, 6.2), layout="constrained")
        y = np.arange(len(rel))
        ax.barh(y, rel["pearson"], color=TEAL, height=0.62, alpha=0.85)
        xerr = np.vstack([
            np.clip(rel["pearson"] - rel["lower"], 0, 2),
            np.clip(rel["upper"] - rel["pearson"], 0, 2),
        ])
        ax.errorbar(rel["pearson"], y, xerr=xerr, fmt="none", ecolor=NAVY, capsize=3, lw=1.2)
        ax.set(yticks=y, yticklabels=lbl, xlabel="Split-half game Pearson r (95% bootstrap CI)", xlim=(-0.2, 1.05))
        ax.set_title("Top NFL Rookie WR Movement Repeatability Estimates (n_pairs >= 15)")
        ax.grid(axis="x", alpha=0.2)
        _save(fig, "08_measurement_reliability.png")

    # 9. Draft-class comparison (2023, 2024, 2025)
    dc = geom[(geom["combine_position"] == "WR") & geom["drill"].isin(["FORTY_YARD_DASH", "GO_ROUTE_RIGHT", "SPEED_OUT_ROUTE_LEFT", "SLANT_ROUTE_LEFT", "CURL_ROUTE_RIGHT"])]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained")
    for yr, col in [(2023, TEAL), (2024, ORANGE), (2025, NAVY)]:
        s = dc[dc["draft_year"] == yr].sort_values("drill")
        axes[0].plot(s["drill"].str.replace("_ROUTE_", " ").str.replace("_", " ").str.title(), s["median_peak_speed"], marker="o", color=col, label=str(yr))
        axes[1].plot(s["drill"].str.replace("_ROUTE_", " ").str.replace("_", " ").str.title(), s["median_path_yd"], marker="o", color=col, label=str(yr))
    for ax, yl, tt in [
        (axes[0], "Median peak speed (yd/s)", "Peak Speed by Draft Class"),
        (axes[1], "Median path length (yd)", "Drill Path Distance by Draft Class"),
    ]:
        ax.tick_params(axis="x", rotation=25)
        ax.set(ylabel=yl, title=tt)
        ax.legend(frameon=False)
        ax.grid(alpha=0.18)
    _save(fig, "09_draft_class_comparison.png")

    # 10. Individual receiver movement profiles (same-40 pair, measured traits only)
    fig, axs = plt.subplots(1, 2, figsize=(10.2, 5.0), layout="constrained")
    show_fields = [
        ("forty", "Official 40", "s"),
        ("wing_span", "Wingspan", "in"),
        ("dash_robust_peak", "40 robust peak", "yd/s"),
        ("go_robust_peak", "GO robust peak", "yd/s"),
        ("out_entry_speed", "Out entry speed", "yd/s"),
        ("out_exit_speed", "Out exit speed", "yd/s"),
        ("out_arrival", "Out arrival", "s"),
    ]
    for ax, (_, a), color in zip(axs, pair.iterrows(), [ORANGE, TEAL]):
        ax.axis("off")
        ax.text(0.02, 0.94, a["display_name"], fontsize=17, weight="bold", color=color)
        ax.text(0.02, 0.86, f"{int(a['draft_year'])}  /  WR  •  {a['combine_height']:.2f} in  •  {a['combine_weight']:.0f} lb", fontsize=10)
        for j, (field, label, unit) in enumerate(show_fields):
            yy = 0.74 - j * 0.095
            ax.axhline(yy - 0.032, color="#dce6ec")
            ax.text(0.02, yy, label, fontsize=10)
            val = a[field]
            ax.text(0.96, yy, f"{val:.2f} {unit}" if pd.notna(val) else "Unobserved", ha="right", weight="bold", color=color, fontsize=10)
        ax.text(0.02, 0.02, "Combine measured traits only  /  No composite grade", fontsize=8.5, color=SLATE)
    _save(fig, "10_profiles.png")

    print("Saved all 10 Phase 2 exploratory figures to figures/phase_2/")


if __name__ == "__main__":
    generate_all()
