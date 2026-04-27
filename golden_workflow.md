## What “volatility spike” means (domain grounding)

- This is not a flood threshold task.
- You are predicting when the **next 7–14 days** will have unusually high **variability** in log flow:
  - rain-on-dry catchments
  - localized storms
  - operational releases (for regulated rivers)

## Data checks (hydrology-specific)

- **Seasonality**
  - Volatility is seasonal; check base rates by `season_bin` and `woy_bin`.
- **Station heterogeneity**
  - Different gauges have very different regimes (regulated vs flashy); always inspect base rates by `station_token`.
- **Missingness**
  - `q_missing_30d_bin` and `missing_count` affect both features and label stability. Treat `-1` as missing categories.
- **Slice sanity**
  - `slice_summer_lowflow` focuses on dry-season low baseline conditions; verify its size and base rate (it is upweighted).

## Validation strategy (avoid leakage)

Random CV overstates performance because the split is time-based and stations have persistent structure.

Recommended:

- **Blocked time validation** using `event_era`
  - Train on older eras; validate on the newest era present in training.
- **Group sanity** by `station_token`
  - Ensure performance is not dominated by a few gauges.
- **Horizon-aware reporting**
  - Report metrics separately for `horizon_d=7` and `horizon_d=14`.
- **Slice-aware reporting**
  - Report metrics on:
    - all rows
    - `slice_summer_lowflow == 1`

## Baselines and tradeoffs

- **Regularized logistic regression**
  - One-hot encode `*_bin` features and treat `-1` as its own category.
  - Often provides strong calibration (important for LogLoss-heavy metrics).
- **GBDT**
  - Captures interactions like `station_token × season_bin × q_mean_30d_bin`.
  - Needs calibration; tree models can be overconfident on tail events.

High-signal interactions to try:

- `station_token × season_bin × horizon_d`
- `q_mean_30d_bin × q_std_7d_bin × abs_slope_mean7_bin`
- `slice_summer_lowflow × q_missing_30d_bin` (artifact risk)

## Non-obvious failure modes

- **Regulated rivers**
  - Operational releases can create volatility that does not follow rainfall-like patterns; station-specific effects matter.
- **Lowflow relative changes**
  - At low baseline, small absolute changes look large in log space; calibration tends to drift here (slice focuses on this).
- **Bridge/test skew**
  - The bridge assignment overrepresents slice conditions in test; models tuned on older eras can become miscalibrated.

## Calibration plan

- Evaluate reliability by `event_era` and on the slice.
- Calibrate on the newest training-era block (temperature scaling / Platt).
- If slice is systematically miscalibrated, use slice-conditional calibration or conservative probability caps.

## Submission checklist

- `submission.csv` has exactly `row_id` and `pred_vol_spike_next`
- ids match `test.csv`
- predictions are finite and in [0,1]
- run:

`python score_submission.py --submission-path submission.csv --solution-path solution.csv`

