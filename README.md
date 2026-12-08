# Natality preterm birth prediction

Reproducible Python code for developing and evaluating preterm birth prediction
models with the US Centers for Disease Control and Prevention (CDC) National
Center for Health Statistics natality public-use files.

[![CI](https://github.com/TPathak19/natality-preterm-birth-prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/TPathak19/natality-preterm-birth-prediction/actions/workflows/ci.yml)

This repository contains the analysis code, prespecified configuration, and
frozen aggregate results. It does **not** contain individual-level data, fitted
models, or thesis and proposal documents.

Latest thesis snapshot: [`thesis-final-v1.0.1`](https://github.com/TPathak19/natality-preterm-birth-prediction/releases/tag/thesis-final-v1.0.1)

## Study overview

The study evaluates preterm birth (PTB) and low birthweight (LBW) prediction
using singleton US-resident births in the CDC/NCHS natality public-use files.
It compares logistic regression, histogram gradient boosting (HGB),
explainable boosting machines, spline logistic regression, and a separate
exploratory FT-Transformer extension across prenatal, extended-pregnancy, and
retrospective predictor sets.

| Data year | Prespecified role |
|---|---|
| 2022 | Model development |
| 2023 | Selection, calibration, and threshold setting |
| 2024 | One-time locked temporal evaluation |

## Results at a glance

The principal prenatal HGB results from the locked 2024 evaluation were:

| Outcome | AUROC | Average precision | Brier score |
|---|---:|---:|---:|
| Preterm birth | 0.649 | 0.180 | 0.0769 |
| Low birthweight | 0.653 | 0.136 | 0.0634 |

Retrospective models are methodological benchmarks, not antenatal prediction
systems. See the [complete frozen-results summary](results/frozen_2024/confirmatory/RESULTS_SUMMARY.md)
for confidence intervals, model comparisons, thresholds, and subgroup audits.

## Repository contents

- `src/data`: fixed-width record parsing and harmonisation
- `src/analysis`: descriptive and interpretability analyses
- `src/modeling`: preprocessing, baseline models, confirmatory evaluation, and
  an exploratory FT-Transformer extension
- `src/reporting`: reproducible table and figure builders
- `config`: variable registry and analysis protocols
- `scripts`: data download and research workflow utilities
- `tests`: automated tests for core processing and modeling behavior

## Requirements

- Python 3.12
- [`uv`](https://docs.astral.sh/uv/) for the locked environment (recommended)

Create the environment and run the tests:

```bash
uv sync --locked --dev
uv run pytest
uv run python scripts/verify_frozen_results.py
```

Alternatively, install the project with a compatible Python package manager
using `pyproject.toml`.

## Reproducibility

- **Verify the published snapshot without data:** run
  `uv run python scripts/verify_frozen_results.py`.
- **Test the public code without data:** run `uv run pytest`.
- **Reproduce data processing and model training:** download the official CDC
  files and follow the commands below. This requires substantially more time,
  storage, and computation than snapshot verification.

Exact reevaluation also requires the frozen fitted artifacts, which are
identified by hash but are not distributed in this repository.

## Data

The input files are the CDC/NCHS natality public-use files for 2022–2024. The
data are intentionally excluded from Git. Download them from the official CDC
source with:

```bash
uv run python scripts/download_cdc_natality.py
```

The complete download is large. Select individual years by repeating `--year`
and choose a different directory with `--destination`:

```bash
uv run python scripts/download_cdc_natality.py --year 2022 --year 2023
```

The script validates every file against the versioned registry in
[`config/cdc_natality_checksums.json`](config/cdc_natality_checksums.json),
checks ZIP integrity, and writes a local manifest under
`data/raw/cdc_natality/`.

Create development-year harmonised extracts with:

```bash
uv run python -m src.data.harmonise_natality --year 2022 --year 2023
```

The 2024 final-test year is deliberately gated by the analysis protocol. Review
the files in `config/` and the command help before running locked or confirmatory
evaluation commands.

## Example development workflow

After harmonising the development years:

```bash
uv run python -m src.modeling.fit_preprocessors
uv run python -m src.modeling.train_logistic_baseline
uv run python -m src.modeling.train_gradient_boosting
uv run python -m src.modeling.train_spline_logistic
```

Use `--help` on an individual module to inspect its paths, limits, and safety
controls. Generated datasets, reports, and model artifacts remain local and are
ignored by Git.

## Frozen results

The repository includes the compact, aggregate outputs from the locked 2024
temporal evaluation under [`results/frozen_2024/`](results/frozen_2024/). The
confirmatory results and the post-hoc exploratory FT-Transformer extension are
kept separate, with manifests, integrity hashes, provenance notes, and subgroup
suppression information. No record-level data or individual predictions are
included.

## Scope and responsible use

This is research software, not a clinical decision-support system. It has not
been validated for patient care, and its outputs must not be used to make
clinical decisions.

Important limitations include validation in a single temporal test year,
reliance on US natality public-use records, and the lack of external validation
in other populations. Retrospective predictors are unavailable for antenatal
decision-making, and subgroup audit results should not be interpreted as proof
of equal performance or fairness. Users are responsible for following the CDC
data terms and evaluating applicability in their own setting.

## License and citation

The code is available under the [MIT License](LICENSE). Citation metadata is
provided in [`CITATION.cff`](CITATION.cff).

