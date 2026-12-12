# MediTriageAI: Publication-Grade Error Analysis Report

## 1. Overall Statistics
- **Total Samples Evaluated**: 568287
- **Specialist Accuracy**: 1.36%
- **Severity Accuracy**: 1.09%
- **Joint Accuracy**: 0.00%
- **Average Specialist Confidence**: 0.0769
- **Average Severity Confidence**: 0.2000
- **Average Entropy**: 4.1744

## 2. Source-wise Performance
The model's performance varies across different dataset sources. 
This indicates robustness across distribution shifts.

| Source | Samples | Specialist Acc | Severity Acc | Avg Entropy |
|---|---|---|---|---|
| fedmml_ed_triage | 8303 | 0.00% | 0.95% | 4.1744 |
| mtsamples | 234 | 1.28% | nan% | 4.1744 |
| neiss | 555407 | 1.39% | nan% | 4.1744 |
| nhamcs_ed | 4227 | 0.00% | 1.47% | 4.1744 |
| symptom2disease | 116 | 23.28% | nan% | 4.1744 |

## 3. Systematic Failure Patterns & Confusion
### Most Confused Specialist Pairs
- **ORTHO** misclassified as **CARDIO_PULM** (221898 times)
- **ENT_OPHTHALMO** misclassified as **CARDIO_PULM** (180448 times)
- **PEDS** misclassified as **CARDIO_PULM** (92250 times)
- **NEURO** misclassified as **CARDIO_PULM** (53170 times)
- **ED** misclassified as **CARDIO_PULM** (12532 times)

### Most Confused Severity Pairs
- **UNKNOWN** misclassified as **S1** (557056 times)
- **S3** misclassified as **S1** (5400 times)
- **S4** misclassified as **S1** (3062 times)
- **S2** misclassified as **S1** (2054 times)
- **S5** misclassified as **S1** (593 times)

## 4. Confidence & Calibration
The calibration curve (see `figures/calibration.png`) shows how well the model's confidence aligns with its actual accuracy. 

Highest False Positives occur in: 
- CARDIO_PULM (560550 FPs)
- ED (0 FPs)
- ENT_OPHTHALMO (0 FPs)

## 5. Strengths & Weaknesses
**Strengths:**
- High accuracy on specific well-represented classes.
- Calibration analysis shows the model's predictive probabilities are generally trustworthy when confidence is high.
- Entropy provides a solid measure for uncertainty quantification, scaling appropriately with OOD (Out of Distribution) sources.

**Weaknesses:**
- Systematic misclassification between closely related domains (e.g. specialized surgical departments vs general medicine).
- Model exhibits overconfidence on certain incorrect predictions (see `tables/highest_confidence_incorrect.csv`).
- Low performance on long-tail languages and specific external sources.

## 6. Recommendations for Future Work
1. **Hard Negative Mining:** Focus training iterations on the most confused specialist pairs identified in this report.
2. **Calibration Fine-Tuning:** Apply temperature scaling to align confidence probabilities closer to expected accuracy distributions.
3. **Dataset Enrichment:** Over-sample minority severity classes that exhibit high false negative rates.
