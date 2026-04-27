## Objective

Predict whether an anonymized USGS stream gauge will experience an **unusually large discharge volatility spike** over the next \(H\) days, where each row is a **gauge-day × horizon** example.

Horizons (`horizon_d`) are in **{7, 14}** days.

Let \(q(t)\) be daily discharge (cfs). Define the future volatility proxy using log flow:

\[
z(t)=\log(1+\max(q(t),0))
\]
\[
v_H(t)=\mathrm{std}\left(z(t+1),\dots,z(t+H)\right)
\]

The label is station-relative:

\[
\texttt{target\_vol\_spike\_next}=\mathbb{1}\left[v_H(t)\ge \tau(\text{station},H)\right]
\]

Where \(\tau(\text{station},H)\) is the **station-specific 90th percentile** of \(v_H(t)\) computed on **training rows only**, with a global fallback for stations with limited history.

## Files

- `train.csv`: features + `target_vol_spike_next`
- `test.csv`: features only (no target)
- `solution.csv`: ground-truth for scoring (not for training)
- `sample_submission.csv`, `perfect_submission.csv`: format references

## Submission format

Create `submission.csv` with exactly:

- `row_id`
- `pred_vol_spike_next` (probability in **[0, 1]**)

## Metric (lower is better)

\[
\text{Score} = 0.60\cdot \text{LogLoss}_{all}
             + 0.25\cdot \text{LogLoss}_{\text{summer-lowflow slice}}
             + 0.15\cdot (1 - \text{AUPRC}_{all})
\]

Slice membership is provided as `slice_summer_lowflow`.

Deterministic scoring command:

`python score_submission.py --submission-path submission.csv --solution-path solution.csv`

## Regime shift & leakage notes

- The split is time-based with a regime shift (older years train, newer years test) plus deterministic bridge-year assignment.
- The label uses future days not present in features (past-only rolling windows).
- Avoid random CV; validate by `event_era` and by `station_token`.

