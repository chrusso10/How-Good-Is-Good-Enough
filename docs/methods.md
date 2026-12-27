# Methods

## Question

When rookie wide receivers test alike on traditional Combine measures, can additional movement traits extracted from Combine tracking drills predict which receiver is better suited to vertical versus breaking route families?

## Sample

- Source: NFL Big Data Bowl 2027 competition data.
- Combine participants: 510 rookies drafted or signed from 2023–2025; 107 were listed as WRs at the Combine.
- NFL outcomes: rookie regular-season routes with separation at the pass forward.
- Primary Phase 4 sample: 61 WRs with at least 10 routes in each route family and complete predictor data.
- Separation-eligible rookie route sample: 14,810 routes.

## Route families

Vertical routes: `GO`, `POST`, `CORNER`.

Breaking routes: `SLANT`, `OUT`, `HITCH`, `IN`, `CROSS`.

These groups describe assignments imperfectly. A post still requires a cut, and coverage, cushion, alignment, and throw timing can change the measured gaps.

## Outcomes

- **Separation gap:** mean separation at the pass forward on vertical routes minus breaking routes.
- **Early-speed gap:** mean early route speed on vertical routes minus breaking routes. Early speed is the maximum tracked speed from the snap to the throw or 2.5 seconds, whichever comes first.

Positive values favor vertical routes.

## Predictors

The primary model used official Combine measures plus a small set of reliable dash-tracking traits:

- 40-yard dash time
- 10-yard split
- dash robust peak speed
- access-to-running-speed measure
- speed at 10 path yards

Broader trait engineering covered linear speed, braking, redirection, reacceleration, path efficiency, and movement consistency. Traits were screened for repeat reliability before modeling.

## Validation design

- Leave-one-draft-class-out cross-validation: train on two classes, predict the held-out class, rotate through 2023, 2024, and 2025.
- Equal player weights so high-volume receivers do not dominate.
- Baseline: training-mean prediction.
- Model: Ridge regression with fixed alpha and training-only standardization.
- Uncertainty: 1,000-resample bootstrap confidence intervals for trait-route associations.

## What was intentionally not done

- No composite athletic score.
- No player ranking or deployment recommendation from unvalidated traits.
- No treatment of exploratory Phase 3 patterns as validated effects.
- No redistribution of competition data or player-level derived tables.

## Limitations

- Small effective sample: 61 WRs in the primary test.
- Results apply to rookie-season route-family fit, not career development.
- Coverage, cushion, alignment, and QB timing were not fully controlled in the primary model.
- Several drill-specific traits had insufficient repeat data for primary analysis.
- The tested tracking traits were limited to a reliability-gated subset; this does not prove every possible tracking feature is useless.
