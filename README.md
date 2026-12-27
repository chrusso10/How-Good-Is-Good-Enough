# How Good Is Good Enough?
Quantifying compensating traits and functional athleticism in NFL receiver evaluation.

![Project cover](assets/social/cover-1200x630.png)

## The answer

Among rookie wide receivers who tested alike, Combine movement traits beyond the traditional 40-yard dash did **not** reliably improve out-of-sample prediction of which player was better suited to vertical versus breaking route families.

This is an honest null result. The exploratory patterns were real descriptions of the data, but they did not survive leave-one-draft-class-out validation.

## Key findings

- **Sample:** 107 Combine WRs from the 2023–2025 draft classes; 61 WRs had enough routes in both route families for the primary Phase 4 test.
- **Routes:** 14,810 rookie regular-season routes with separation data; routes were grouped into vertical (`GO`, `POST`, `CORNER`) and breaking (`SLANT`, `OUT`, `HITCH`, `IN`, `CROSS`) families.
- **Validation:** Leave-one-draft-class-out cross-validation with Ridge regression versus a training-mean baseline and equal player weights.
- **Result:** Adding tracking traits worsened prediction error on both outcomes.
  - Separation gap MAE: baseline `0.365 yd` → model `0.389 yd` (**+0.024 yd worse**)
  - Early-speed gap MAE: baseline `0.230 yd/s` → model `0.240 yd/s` (**+0.011 yd/s worse**)
- **Associations:** 15 of 16 separation correlations and 13 of 16 early-speed correlations had 95% bootstrap intervals including zero.
- **Practical read:** When WRs test alike, the 40, split, and gauntlet drills, film evaluation, on-field production, usage context, and opportunity remain more reliable than the extra Combine tracking traits tested here.

## Figures

The exploratory pattern that did not survive validation — speed-level persistence vs. entry-normalized retention through the break:

![Speed curves through the break](assets/figures/phase_3/02_speed_curves_through_break.png)

Full gallery of 28 analysis figures (Kaggle writeup figures plus Phase 1.1–3 exploratory outputs): **[docs/figures.md](docs/figures.md)**

## Repository map

- `src/` — reproducible pipeline and analysis scripts
- `tests/` — local validation checks for processed outputs
- `docs/` — methods, aggregate results, reproducibility, and Kaggle submission notes
- `assets/` — original public graphics and analysis figures used by the README and docs
- `tools/` — asset generation utilities

## Quickstart

Python 3.14 environment:

```bash
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Download the NFL Big Data Bowl 2027 competition CSVs from Kaggle and place them in `nfl-big-data-bowl-2027/`. Then run:

```bash
python src/phase1_1.py
python src/run_phase2.py
python src/phase3_viz.py
python src/phase4_eligibility.py
python src/phase4_compensation.py
python src/phase4_route_family.py
python src/phase4_functional_gap.py
python src/phase4_comparison_cards.py
```

Processed outputs are written to `processed/` and are not committed to this repository.

## Data and license

The NFL Big Data Bowl 2027 competition data is **not included** in this repository. Obtain it from the official Kaggle competition page. Competition data is licensed CC BY-NC 4.0; this repository does not redistribute it.

Code and documentation in this repository are released under the MIT License. The illustrated Kaggle writeup/notebook is the evidence host for the submission and is pending public release with the competition writeups.

## Links

- Kaggle competition: https://www.kaggle.com/competitions/nfl-big-data-bowl-2027
- Kaggle writeup: https://www.kaggle.com/competitions/nfl-big-data-bowl-2027/writeups/new-writeup-1798315539089
