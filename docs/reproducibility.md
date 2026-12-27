# Reproducibility

## Data

This repository does not include NFL Big Data Bowl 2027 competition data. Download the CSVs from the official Kaggle competition page and place them in:

```text
nfl-big-data-bowl-2027/
```

The pipeline expects the original nine competition CSV filenames.

## Environment

```bash
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Pipeline order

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

## Outputs

Processed tables are written to `processed/` and figures to `figures/`. These directories are intentionally not committed.

Key public-facing outputs are summarized in `docs/results.md`; the illustrated Kaggle writeup/notebook is the evidence host for the submission.

## Checks

```bash
python -m compileall src tests tools
python tests/test_phase1_1.py
python tests/test_phase2.py
```

The tests validate local processed outputs and figures; they require the pipeline outputs to exist.

## Notes

- `config.py` can point to a different local data directory with `NFL_BDB_DATA_DIR`.
- On Kaggle, mount the competition data and verify the input path before running notebook code.
- Do not commit raw CSVs, processed Parquet/CSV outputs, or player-level derived tables.
