## USGS Streamflow Volatility Spike Risk (Next 7–14 Days)

Kaggle-style competition package built from **USGS NWIS Daily Values** discharge time series.

- **Task**: binary classification — predict `pred_vol_spike_next`
- **Target**: whether the next-window streamflow volatility (log-flow std) will spike (panelized by horizon)
- **Split**: time-based regime shift (see `dataset_card.md`)
- **Metric**: composite LogLoss + slice LogLoss + (1 - AUPRC) (see `instruction.md`)

### Quickstart

```bash
python build_dataset.py
python score_submission.py --submission-path sample_submission.csv --solution-path solution.csv
```

