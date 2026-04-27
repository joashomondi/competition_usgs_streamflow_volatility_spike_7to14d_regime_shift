## Overview

This competition is derived from USGS NWIS daily discharge time series. The task is to forecast **tail volatility spikes** (future 7–14 day standard deviation of log flow) under a time-based regime shift.

## Source

USGS NWIS Water Services (Daily Values / DV): `https://waterservices.usgs.gov/nwis/dv/`

This competition reads cached DV `.rdb` files already present in this workspace.

## License

Public-Domain-US-Gov

USGS data products are generally in the U.S. public domain.

## Features

All numeric signals are released as **train-fitted quantile bins**; `-1` means missing.

- **Panel identifiers**: `row_id`, `station_token`, `horizon_d`
- **Coarsened time**: `event_era`, `season_bin`, `woy_bin`, plus `month`, `dow`, `is_weekend`
- **Slice**: `slice_summer_lowflow` (summer months where the station is in its train-era low-flow regime)
- **Binned discharge history** (past-only):
  - `q_*_bin` and `logq_*_bin` rolling mean/std/min/max features
  - slope proxy: `abs_slope_mean7_bin`
  - missingness proxy: `q_missing_30d_bin`
- **Missingness**: `missing_count`

## Splitting & Leakage

- **Split policy (deterministic, time-based)**:
  - Train: years \(\le 2020\)
  - Bridge: 2021–2022 (deterministic hashed assignment to test; slice is overrepresented in test)
  - Test: years \(\ge 2023\)
- **Leakage mitigations**:
  - gauge identifiers are anonymized (`station_token`)
  - bin edges are learned from training rows only
  - the label depends on future days not available to features

