# FT-Transformer exploratory 2024 decision

**Run completed:** 26 November 2026  
**Audit:** PASS  
**Decision:** retain as a negative post-hoc exploratory result  
**Practical added value over frozen prenatal HGB:** not demonstrated  
**Post-test model, calibration or threshold changes:** none

The frozen candidate C FT-Transformer was applied once to the harmonised 2024 prenatal PTB cohort (3,512,780 records; 307,612 PTB events). Its AUROC was 0.647290 (95% CI 0.646231--0.648348), average precision was 0.177901 and Brier score was 0.077003. Calibration remained close to ideal on the aggregate scale (intercept -0.0122; slope 0.9938).

| 2024 metric | FT-Transformer | Frozen HGB | FT minus HGB |
|---|---:|---:|---:|
| AUROC | 0.647290 | 0.648511 | -0.001221 (95% CI -0.001429 to -0.001013) |
| Average precision | 0.177901 | 0.180344 | -0.002443 |
| Brier score | 0.077003 | 0.076903 | +0.000099 (95% CI +0.000089 to +0.000109) |

The predeclared added-value rule required improvements of at least 0.005 in both AUROC and average precision, with no Brier-score deterioration greater than 0.0002. Although the Brier deterioration remained within its tolerance, both discrimination differences favoured HGB. The rule was therefore not met. The result does not support claiming that the FT-Transformer improved prenatal PTB prediction in this study.

At the frozen 2023-derived threshold of 0.138007, the FT-Transformer selected 10.26% of records and achieved 25.53% sensitivity, 91.20% specificity, 21.78% PPV and 92.73% NPV. These values describe the frozen exploratory operating point and will not be retuned using 2024 outcomes.

The aggregate audit verified the result and freeze hashes, the frozen cohort counts and data hash, the absence of post-test refitting, and exact reproduction of every stored prenatal PTB HGB comparator metric. The completed output directory also activates the evaluation command's refusal rule against a repeated run.

No LBW FT-Transformer replication will be added at this stage. The primary PTB experiment answered the bounded extension question without showing added predictive value, so another outcome would add computational and reporting scope without a strong methodological justification. The thesis should report this negative result briefly and preserve the original confirmatory conclusions.

*This extension was specified after completion of the locked primary evaluation; its 2024 results are exploratory and do not alter the confirmatory findings.*
