# Figure gallery

Original analysis figures generated from the NFL Big Data Bowl 2027 competition data by the pipeline in `src/`. The underlying competition data is not included in this repository (CC BY-NC 4.0); these are the visual outputs of the analysis only.

Some exploratory figures annotate individual players by name. Player names are public information; the figures show derived descriptive statistics only.

## Kaggle writeup figures

The nine figures used in the Kaggle submission writeup.

![Washington and Vele comparison](../assets/figures/kaggle/01.png)

*Same 40 time, different movement: Washington vs. Vele comparison.*

![Speed Out paths and speed curves](../assets/figures/kaggle/02.png)

*Speed Out route paths and speed curves.*

![Overlap across eight selected measures](../assets/figures/kaggle/02a.png)

*Overlap across eight selected Combine measures.*

![Repeatability of three dash measures](../assets/figures/kaggle/03.png)

*Repeatability of three dash measures across attempts.*

![Rookie separation and early-speed gaps](../assets/figures/kaggle/04.png)

*Rookie separation and early-speed gaps by route family.*

![Combine measures and separation on individual routes](../assets/figures/kaggle/04a.png)

*Combine measures and separation on individual routes.*

![Held-out prediction error across four models](../assets/figures/kaggle/05.png)

*Held-out prediction error across four models.*

![Changes in error by held-out class](../assets/figures/kaggle/06.png)

*Changes in error by held-out draft class.*

![Scouting applications and limits](../assets/figures/kaggle/07.png)

*Scouting applications and limits of the tracking traits tested.*

## Phase 3 — exploratory signature visuals

Six descriptive visuals from `src/phase3_viz.py`. All are marked unadjusted / descriptive only — no outcome optimization.

![Overlaid Combine WR route trajectories](../assets/figures/phase_3/01_combine_route_trajectories.png)

*Overlaid Combine WR route trajectories.*

![Speed curves through the break](../assets/figures/phase_3/02_speed_curves_through_break.png)

*Speed curves through the break — speed-level persistence vs. entry-normalized retention (the retention "flip").*

![Trait correlation heatmap](../assets/figures/phase_3/03_trait_correlation_heatmap.png)

*Trait correlation heatmap with bootstrap confidence intervals.*

![Two-trait interaction surfaces](../assets/figures/phase_3/04_two_trait_interaction_surfaces.png)

*Two-trait descriptive interaction surfaces.*

![Route-specific performance heatmap](../assets/figures/phase_3/05_route_specific_performance_heatmap.png)

*Combine traits vs. seven rookie routes (early speed and separation).*

![Rookie-to-sophomore movement](../assets/figures/phase_3/06_rookie_to_sophomore_movement.png)

*Rookie-to-sophomore opportunity, attrition, and movement.*

## Phase 2 — exploratory figures

Ten exploratory figures from `src/visualization.py`.

![Combine route atlas](../assets/figures/phase_2/01_combine_route_atlas.png)

*Combine route atlas: representative median paths by drill.*

![Same 40, different movement](../assets/figures/phase_2/02_same_forty.png)

*Same official 40 time, different movement profiles.*

![Route anatomy](../assets/figures/phase_2/03_route_anatomy.png)

*Anatomy of a single Speed Out route.*

![Speed through the break](../assets/figures/phase_2/04_speed_through_break.png)

*Speed through the break on Speed Out, aligned at break center.*

![Cost of redirection](../assets/figures/phase_2/05_cost_of_redirection.png)

*Cost of changing direction.*

![Capacity](../assets/figures/phase_2/06_capacity.png)

*Athletic capacity vs. functional movement.*

![Trait correlation heatmap](../assets/figures/phase_2/07_trait_correlation_heatmap.png)

*WR Speed Out core-trait correlation heatmap.*

![Measurement reliability](../assets/figures/phase_2/08_measurement_reliability.png)

*Measurement reliability: NFL rookie WR game split-half with bootstrap CIs.*

![Draft-class comparison](../assets/figures/phase_2/09_draft_class_comparison.png)

*Draft-class comparison (2023–2025).*

![Profiles](../assets/figures/phase_2/10_profiles.png)

*Individual receiver movement profiles (same-40 pair, measured traits only).*

## Phase 1.1 — pipeline validation figures

Three pipeline-output charts from `src/phase1_1.py`.

![Combine distance discrepancy](../assets/figures/phase_1_1/01_combine_distance_discrepancy.png)

*Combine tracking distance vs. coordinate-derived distance by draft year and drill.*

![Rookie WR route outcomes](../assets/figures/phase_1_1/02_rookie_wr_route_outcomes.png)

*Target rate vs. separation for the top-8 rookie WR routes.*

![Coverage and alignment split](../assets/figures/phase_1_1/03_coverage_alignment_split.png)

*Rookie WR route volume and mean separation by coverage and alignment.*
