# Random Forest diagnostics V1

Protocol fixed before results in [issue #16](https://github.com/Yusyer174/house-prices-prediction-portfolio/issues/16). Reuses the selected Random Forest configuration and the exact five geographic development folds from the [comparison](MODEL_COMPARISON.md). No new model selection or tuning.

## Run

```sh
python diagnose_forest.py
python -m unittest discover -s tests -v
```

## Measures

- Out-of-fold MAE, RMSE and signed error (prediction minus actual). Positive signed error means overprediction, negative means underprediction.
- Counts and errors by actual target bands: below 150,000; 150,000–under 300,000; 300,000–under 500,000; at least 500,000 USD. Empty bands report null metrics. These bands are descriptive, not decision thresholds.
- Raw-feature permutation importance: shuffle one feature within each validation fold, after training, and measure the increase in MAE over unpermuted predictions. Three repeats per feature with a fixed RNG seed. Average fold scores weighted by validation-row count, retaining negative values. Report repeat spread and minimum/maximum fold means.
- No individual prediction records, no scoring on reserved cells, no changes to the original model or training procedure.

## Interpretation

Permutation importance measures dependence on a feature for this fitted model and distribution, not a causal effect on prices. Correlated features can substitute for each other; shuffling can generate unrealistic combinations. Repeat spread is descriptive and not a confidence interval. Error differences by observed price band are not evidence of fairness or discrimination, nor estimates for current individual properties. The top price band may include capped historical labels. All results are exploratory development diagnostics after candidate selection, not independent final-test evidence.

## Questions for learning

1. Why does the signed mean error reveal something that MAE cannot?
2. Why do we permute validation features only after fitting?
3. Why can a feature have negative importance?
4. How could correlated variables make the ranking misleading?

## Recorded results

Source: [commit `c8edec5`](https://github.com/Yusyer174/house-prices-prediction-portfolio/commit/c8edec5deafd98ea9febf0e810dc64d8b0303bdb); [CI run 46149145194](https://github.com/Yusyer174/house-prices-prediction-portfolio/actions/runs/46149145194). All 22 unit tests passed. Dataset SHA-256: `8a3727f4cf54ac1a327f69b1d5b4db54c5834ea81c6e4efc0d163300022a685e`. No reserved-row predictions were produced by this diagnostic script. The earlier baseline scripts were run separately in the same workflow.

Pooled development R² = 0.648948, MAE = 47,578.25 USD, RMSE = 66,782.07 USD, signed error = -1,392.42 USD. The error metrics match the previous grouped CV of the same fixed candidate.

### Error by actual price band (USD)

| Band | Rows | MAE | RMSE | Signed error |
| --- | ---: | ---: | ---: | ---: |
| Below 150k | 4,809 | 37,609.78 | 50,626.73 | 30,717.38 |
| 150k–under 300k | 6,833 | 39,487.97 | 50,887.39 | 4,391.83 |
| 300k–under 500k | 2,117 | 78,301.81 | 99,398.89 | -60,766.72 |
| 500k or more | 651 | 106,222.72 | 143,095.58 | -106,222.72 |

The small pooled signed error conceals substantial opposite-direction errors across bands. High-value underprediction is especially pronounced; this is conditional on observed historical labels and may be affected by the dataset's upper censoring. It does not imply a correction rule for future predictions.

### Permutation importance (increase in MAE, USD)

| Raw feature | Weighted mean | Repeat SD | Min fold mean | Max fold mean |
| --- | ---: | ---: | ---: | ---: |
| `median_income` | 47,378.79 | 484.94 | 30,600.42 | 62,859.13 |
| `ocean_proximity` | 11,251.12 | 131.01 | 5,794.94 | 15,278.91 |
| `population` | 10,565.61 | 203.80 | 6,117.36 | 14,445.65 |
| `total_bedrooms` | 8,568.11 | 205.44 | 2,408.86 | 12,253.79 |
| `housing_median_age` | 3,056.17 | 123.88 | 2,299.79 | 4,509.52 |
| `households` | 2,483.75 | 84.56 | 1,328.42 | 4,501.70 |
| `total_rooms` | 1,390.58 | 93.53 | 1,052.85 | 2,307.31 |

Median income has the largest observed increase. These magnitudes depend on model, feature correlations and validation distribution; they are not causal effects, and repeat SD is not a confidence interval.

[Exact JSON report](FOREST_DIAGNOSTICS_RESULTS.json) contains all fold and repeat values, including the dataset hash.
