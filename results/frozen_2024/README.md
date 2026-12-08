# Frozen 2024 results

This directory contains the aggregate, frozen outputs used to report the final
2024 temporal evaluation. It contains no row-level natality records, individual
predictions, or fitted model files.

## Confirmatory evaluation

The files in [`confirmatory/`](confirmatory/) are the canonical outputs from the
one-time locked evaluation completed on 18 November 2026:

- models were developed with 2022 data;
- selection, calibration, and threshold setting used 2023 data;
- final temporal evaluation used 2024 data; and
- no post-test refitting was performed.

The bundle covers preterm birth and low birthweight, prenatal, extended, and
retrospective predictor sets, model-family comparisons, calibration, frozen
thresholds, confidence intervals, and subgroup audits. Two subgroup rows were
suppressed under the prespecified minimum-cell rule.

`completion_audit.json` records the SHA-256 hashes of the canonical outputs and
frozen inputs. The files have retained their original names and contents so
those hashes remain verifiable.

## Exploratory FT-Transformer evaluation

The files in [`exploratory_ft_transformer/`](exploratory_ft_transformer/) are a
separate post-hoc exploratory extension completed on 25 November 2026. They
must not be interpreted as part of the confirmatory model comparison. The audit
records that the model, calibration, and threshold were unchanged and that no
post-test refitting occurred.

## Provenance

The analysis workspace was not a Git repository when the evaluations ran, so
there is no contemporaneous run commit to report. The initial public code
snapshot is commit
`85e06cb1b2d07dff014e69390750a4522300c72f`. Its evaluation scripts are
byte-identical to the scripts recorded by the frozen outputs:

| Evaluation | Script | SHA-256 |
|---|---|---|
| Confirmatory | `src/modeling/locked_confirmatory_evaluation.py` | `23542f78f726e0aa357ed46ed4d7262a897cb1a192b2c8b4c2f3958abf2b3766` |
| Exploratory FT-Transformer | `src/modeling/run_ft_transformer_exploratory_2024.py` | `e76fca2cb60aee5a2b16f27c7fe820869e0872d29f5af2c864978a6a1010680a` |

The classical model-training modules use the fixed random state `2026`. The
FT-Transformer freeze records primary seed `20261125`; its additional stability
seeds are specified in `config/deep_learning_seed_stability.json`.

## Reproduction notes

The raw CDC natality files and trained model artifacts are intentionally not
published. The repository provides the public-data download script, dependency
lock, preprocessing and training code, frozen protocols, and artifact hashes.
See the root [`README.md`](../../README.md) for environment and execution
instructions.

These outputs support research verification and are not evidence that the
models are suitable for clinical use.
