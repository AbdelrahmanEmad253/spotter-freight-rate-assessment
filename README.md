# Spotter Freight Rate Prediction

Predicts the posted dollar rate for a freight load. The submitted model is robust ridge regression with a shallow gradient-boosted residual correction. It uses distance, weight, equipment, weekday, city, and coordinates.

## Results

| Backtest | Model MAE | Distance baseline MAE |
| --- | ---: | ---: |
| July 2025 | $117.94 | $241.65 |
| August 2025 | $93.98 | $260.52 |
| September 2025 | $95.74 | $260.83 |
| October 2025 | $99.17 | $253.85 |

Each backtest trains on dates before the test month. July through September select the model by mean monthly MAE. October provides a later backtest with 4.66% MAPE and $646.80 RMSE. A separate October test withheld eight cities from training and returned $116.96 MAE on 1,159 loads touching those cities.

Distance is the strongest simple predictor. Missing and nonpositive weights are handled with a training median in the ridge model and native missing-value handling in the tree. Unknown cities use the supplied coordinates and zero city-dummy contributions. The quote signal changed direction across months and was excluded. Market index was evaluated and did not improve the selection score. The boosted variant narrowly improved mean monthly MAE over unboosted ridge ($102.55 vs. $102.84).

## Reproduce

Use Python 3.13 with the supplied assessment inputs. Put the four CSVs below in a folder and pass its path via `--data-dir`. The original inputs are excluded from this repo.

- `train-test.csv`
- `validation.csv`
- `validation-predictions-template.csv`
- `december-chart-inputs.csv`

```bash
python -m pip install -r requirements.txt
python solution.py --data-dir /path/to/assessment-inputs --output-dir rerun
python Score.py --predictions rerun/validation_predictions.csv --december-predictions rerun/december_predictions.csv --output-dir rerun/scorer_results
```

If you are running from the original folder on Windows, use `--data-dir .`.

## Submission files

- [validation_predictions.csv](validation_predictions.csv) contains the 12,000 rates keyed by load ID.
- [december_predictions.csv](december_predictions.csv) contains the filled fixed-scenario inputs.
- [freight_rate_report.pdf](freight_rate_report.pdf) explains the split, model, and official December chart.
- [evaluation.json](evaluation.json) gives the model comparisons, fold counts, metrics, and cold-start check.
- [candidate_december.png](scorer_results/candidate_december.png) was produced by the supplied scorer.

The December scenario repeats by weekday because every other input is fixed. Final November and December accuracy requires Spotter's withheld labels.
