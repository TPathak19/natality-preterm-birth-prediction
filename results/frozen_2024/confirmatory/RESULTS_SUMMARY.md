# Locked 2024 temporal-validation summary

The one-time temporal evaluation was completed on 18 November 2026 using models trained on 2022 and selected, calibrated and thresholded on 2023. No post-test refitting was performed.

| Analysis | Eligible births | Events | HGB AUROC (95% CI) | Average precision | Brier score | Calibration slope |
|---|---:|---:|---:|---:|---:|---:|
| PTB, prenatal | 3,512,780 | 307,612 | 0.649 (0.647–0.650) | 0.180 | 0.0769 | 0.995 |
| PTB, extended pregnancy | 3,512,780 | 307,612 | 0.693 (0.692–0.694) | 0.213 | 0.0753 | 0.989 |
| PTB, retrospective | 3,512,780 | 307,612 | 0.816 (0.815–0.816) | 0.377 | 0.0664 | 1.005 |
| LBW, prenatal | 3,514,422 | 245,967 | 0.653 (0.652–0.654) | 0.136 | 0.0634 | 0.993 |
| LBW, extended pregnancy | 3,514,422 | 245,967 | 0.691 (0.689–0.692) | 0.163 | 0.0624 | 0.992 |
| LBW, retrospective | 3,514,422 | 245,967 | 0.797 (0.796–0.798) | 0.319 | 0.0560 | 1.003 |
| Term-birth LBW, prenatal sensitivity | 3,204,251 | 89,268 | 0.639 (0.637–0.640) | 0.049 | 0.0269 | 1.013 |

The temporal results closely matched 2023 development performance. Across the seven primary HGB models, AUROC changed by approximately -0.0014 to +0.0030. The extended-pregnancy sets improved AUROC over the prenatal sets by 0.044 for PTB and 0.038 for LBW. Retrospective information produced larger improvements, reaching AUROC gains of 0.167 for PTB and 0.144 for LBW relative to prenatal prediction. These retrospective models are benchmarks and must not be presented as antenatal prediction systems.

At the frozen thresholds, approximately 10% of births were selected as high risk. Sensitivity was 25.7% for prenatal PTB and 23.7% for prenatal LBW, increasing to 42.0% for both retrospective models. This supports risk stratification but does not justify describing the models as clinically ready screening tools.

All seven prespecified success checks passed. Of 308 subgroup rows, 306 met the minimum reporting rule and two were suppressed because of small cell sizes. Detailed estimates remain in the CSV outputs; subgroup findings require structured interpretation before inclusion in the dissertation.
