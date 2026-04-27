from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


COMP_DIR = Path(__file__).resolve().parent
ROOT = COMP_DIR.parent

UPSTREAM_CACHE_DIR = ROOT / "competition_usgs_streamflow_floodwatch_3day_regime_shift" / "_cache"

ID_COLUMN = "row_id"
STATION_COLUMN = "station_token"
HORIZON_COLUMN = "horizon_d"
ERA_COLUMN = "event_era"
TARGET_COLUMN = "target_vol_spike_next"
PRED_COLUMN = "pred_vol_spike_next"
SLICE_COLUMN = "slice_summer_lowflow"
MISSING_COLUMN = "missing_count"

N_BINS = 12
MIN_TRAIN_ROWS = 12_000
EPS = 1e-9


@dataclass(frozen=True)
class Config:
    # Volatility horizons (days).
    horizons_d: Tuple[int, ...] = (7, 14)

    # Regime shift split.
    train_max_year: int = 2020
    test_min_year: int = 2023
    bridge_years: Tuple[int, ...] = (2021, 2022)
    bridge_test_rate_summer_low: int = 75
    bridge_test_rate_other: int = 30

    # Tail threshold for volatility (train only).
    vol_quantile: float = 0.90
    min_train_days_per_station: int = 600

    # Feature windows (past-only).
    lb_short: int = 7
    lb_long: int = 30
    lb_season: int = 90

    # Deterministic sampling.
    keep_percent_train: int = 55
    keep_percent_test: int = 80

    # Cap sites to bound runtime.
    max_sites: int = 50


def _hash_percent(s: str) -> int:
    return int(hashlib.md5(s.encode("utf-8")).hexdigest()[:8], 16) % 100


def _station_token(site_no: str) -> str:
    return hashlib.sha256(site_no.encode("utf-8")).hexdigest()[:12]


def _row_id(station_token: str, horizon_d: int, date: pd.Timestamp) -> int:
    s = f"usgs_vol::{station_token}::{horizon_d}::{date:%Y-%m-%d}"
    return int(hashlib.md5(s.encode("utf-8")).hexdigest()[:15], 16)


def _nanquantile_edges(x: np.ndarray, n_bins: int) -> np.ndarray:
    x = x.astype(float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return np.array([-1.0, 1.0], dtype=float)
    qs = np.linspace(0, 1, n_bins + 1)
    edges = np.nanquantile(x, qs)
    edges = np.unique(edges.astype(float))
    if edges.size < 2:
        v = float(edges[0]) if edges.size else 0.0
        return np.array([v - 1.0, v + 1.0], dtype=float)
    return edges


def _bin_with_edges(series: pd.Series, edges: np.ndarray) -> pd.Series:
    arr = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    out = np.full(arr.shape[0], -1, dtype=np.int16)
    mask = np.isfinite(arr)
    if mask.any():
        idx = np.digitize(arr[mask], edges, right=False) - 1
        idx = np.clip(idx, 0, max(0, edges.size - 2))
        out[mask] = idx.astype(np.int16)
    return pd.Series(out, index=series.index, dtype="Int16")


def _read_dv_rdb(path: Path, parameter_cd: str = "00060") -> pd.DataFrame:
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = [ln for ln in text.splitlines() if ln and not ln.startswith("#")]
    if len(lines) < 3:
        return pd.DataFrame(columns=["date", "q_cfs", "site_no"])
    header = lines[0].split("\t")
    rows = [ln.split("\t") for ln in lines[2:]]  # skip types row
    df = pd.DataFrame(rows, columns=header)
    if "datetime" not in df.columns or "site_no" not in df.columns:
        return pd.DataFrame(columns=["date", "q_cfs", "site_no"])

    matches = [c for c in df.columns if f"_{parameter_cd}_" in c]
    if not matches:
        return pd.DataFrame(columns=["date", "q_cfs", "site_no"])
    value_col = matches[0]

    out = pd.DataFrame(
        {
            "site_no": df["site_no"].astype(str),
            "date": pd.to_datetime(df["datetime"], errors="coerce"),
            "q_cfs": pd.to_numeric(df[value_col], errors="coerce"),
        }
    )
    out = out[out["date"].notna()].copy()
    out = out.drop_duplicates(subset=["site_no", "date"]).sort_values("date").reset_index(drop=True)
    out["date"] = out["date"].dt.floor("D")
    return out


def _engineer_site(site_no: str, dv: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    df = dv[dv["site_no"].astype(str) == str(site_no)].copy()
    if df.empty:
        return pd.DataFrame()
    df = df.sort_values("date").reset_index(drop=True)

    # Reindex to complete daily calendar.
    start = df["date"].min()
    end = df["date"].max()
    if pd.isna(start) or pd.isna(end) or start >= end:
        return pd.DataFrame()
    full = pd.date_range(start=start, end=end, freq="D")
    df = df.set_index("date").reindex(full)
    df.index.name = "date"
    df = df.reset_index()
    df["q_cfs"] = pd.to_numeric(df["q_cfs"], errors="coerce")

    # Calendar covariates.
    df["year"] = df["date"].dt.year.astype(int)
    df["month"] = df["date"].dt.month.astype(int)
    df["dayofyear"] = df["date"].dt.dayofyear.astype(int)
    df["dow"] = df["date"].dt.dayofweek.astype(int)
    df["is_weekend"] = (df["dow"] >= 5).astype(int)
    df[ERA_COLUMN] = pd.cut(
        df["year"],
        bins=[2013, 2016, 2019, 2022, 2025],
        labels=[0, 1, 2, 3],
        right=True,
    ).astype(int)
    df["season_bin"] = pd.cut(
        df["month"],
        bins=[0, 3, 6, 9, 12],
        labels=["Q1", "Q2", "Q3", "Q4"],
        include_lowest=True,
    ).astype(str)
    df["woy_bin"] = pd.cut(
        df["date"].dt.isocalendar().week.astype(int),
        bins=[0, 13, 26, 39, 53],
        labels=["W01-13", "W14-26", "W27-39", "W40-53"],
        include_lowest=True,
    ).astype(str)

    # Past-only discharge features.
    lb_s = int(cfg.lb_short)
    lb_l = int(cfg.lb_long)
    lb_sea = int(cfg.lb_season)

    q = df["q_cfs"]
    q_lag1 = q.shift(1)
    df["q_1d"] = q_lag1
    df["q_mean_7d"] = q_lag1.rolling(lb_s).mean()
    df["q_std_7d"] = q_lag1.rolling(lb_s).std()
    df["q_mean_30d"] = q_lag1.rolling(lb_l).mean()
    df["q_std_30d"] = q_lag1.rolling(lb_l).std()
    df["q_min_30d"] = q_lag1.rolling(lb_l).min()
    df["q_max_30d"] = q_lag1.rolling(lb_l).max()
    df["q_mean_90d"] = q_lag1.rolling(lb_sea).mean()
    df["q_missing_30d"] = q_lag1.rolling(lb_l).apply(lambda x: float(np.isnan(np.asarray(x, dtype=float)).sum()), raw=False)

    logq = np.log1p(np.maximum(q.to_numpy(dtype=float), 0.0))
    logq_s = pd.Series(logq, index=df.index)
    logq_lag1 = logq_s.shift(1)
    df["logq_1d"] = logq_lag1
    df["logq_mean_7d"] = logq_lag1.rolling(lb_s).mean()
    df["logq_std_7d"] = logq_lag1.rolling(lb_s).std()
    df["logq_mean_30d"] = logq_lag1.rolling(lb_l).mean()
    df["logq_std_30d"] = logq_lag1.rolling(lb_l).std()

    slope = logq_lag1 - logq_s.shift(2)
    df["abs_slope_mean7"] = slope.abs().rolling(lb_s).mean()

    # Station identity.
    token = _station_token(str(site_no))
    df[STATION_COLUMN] = token

    # Keep rows with sufficient past history.
    req = [
        "q_mean_30d",
        "q_std_30d",
        "logq_mean_30d",
        "logq_std_30d",
        "q_missing_30d",
    ]
    df["missing_count_raw"] = df[req].isna().sum(axis=1).astype(int)
    df = df[df["q_missing_30d"].fillna(9999) <= 5].copy()
    df = df[df["q_mean_30d"].notna()].copy()
    if df.empty:
        return pd.DataFrame()

    return df


def main() -> None:
    cfg = Config()
    if not UPSTREAM_CACHE_DIR.exists():
        raise FileNotFoundError(f"Missing upstream cache dir: {UPSTREAM_CACHE_DIR}")

    rdb_files = sorted(UPSTREAM_CACHE_DIR.glob("dv_*_00060_*.rdb"))
    if not rdb_files:
        raise RuntimeError("No cached USGS DV .rdb files found.")

    keyed = [(int(hashlib.md5(p.name.encode("utf-8")).hexdigest()[:8], 16), p) for p in rdb_files]
    keyed.sort(key=lambda t: t[0])
    rdb_files = [p for _, p in keyed[: int(cfg.max_sites)]]

    site_frames = []
    for p in rdb_files:
        dv = _read_dv_rdb(p, parameter_cd="00060")
        if dv.empty:
            continue
        site_no = str(dv["site_no"].iloc[0])
        ex = _engineer_site(site_no, dv, cfg)
        if not ex.empty:
            site_frames.append(ex)

    if not site_frames:
        raise RuntimeError("No examples engineered from cache files.")

    base = pd.concat(site_frames, axis=0, ignore_index=True)
    base = base.sort_values([STATION_COLUMN, "date"]).reset_index(drop=True)

    # Split assignment (time-based + bridge skew toward slice).
    years = base["date"].dt.year.astype(int)
    is_test = years >= cfg.test_min_year
    is_bridge = years.isin(cfg.bridge_years)

    # Slice thresholds are station-specific and train-only:
    # summer (Jun-Sep) AND station is in its own low-flow regime (q_mean_30d <= station q25).
    train_mask = years <= cfg.train_max_year
    q25_by_station: Dict[str, float] = {}
    for st, sub in base.loc[train_mask].groupby(STATION_COLUMN):
        v = pd.to_numeric(sub["q_mean_30d"], errors="coerce").to_numpy(dtype=float)
        v = v[np.isfinite(v)]
        if v.size >= 200:
            q25_by_station[str(st)] = float(np.quantile(v, 0.25))

    base["_q25"] = base[STATION_COLUMN].map(lambda s: q25_by_station.get(str(s), float("nan"))).astype(float)
    base[SLICE_COLUMN] = (
        base["month"].isin([6, 7, 8, 9])
        & (pd.to_numeric(base["q_mean_30d"], errors="coerce").to_numpy(dtype=float) <= base["_q25"].to_numpy(dtype=float))
    ).astype(int)

    key = base[STATION_COLUMN].astype(str) + "_" + base["dayofyear"].astype(int).astype(str)
    key_pct = key.map(_hash_percent).astype(int)
    is_slice = base[SLICE_COLUMN].astype(int) > 0
    is_test |= is_bridge & is_slice & (key_pct < cfg.bridge_test_rate_summer_low)
    is_test |= is_bridge & (~is_slice) & (key_pct < cfg.bridge_test_rate_other)
    is_test &= years > cfg.train_max_year

    # Deterministic sampling.
    keep_key = base[STATION_COLUMN].astype(str) + "|" + base["date"].dt.strftime("%Y-%m-%d")
    keep_pct = keep_key.map(_hash_percent).astype(int)
    keep = (~is_test & (keep_pct < cfg.keep_percent_train)) | (is_test & (keep_pct < cfg.keep_percent_test))
    base = base[keep].reset_index(drop=True)
    is_test = is_test[keep].reset_index(drop=True)
    if base.empty:
        raise RuntimeError("No rows after sampling.")

    # Panelize across horizons: future std of logq over next H days.
    panel_rows = []
    taus: Dict[str, Dict[str, float]] = {}

    for h in cfg.horizons_d:
        frames = []
        for st, sub in base.groupby(STATION_COLUMN, sort=False):
            sub = sub.sort_values("date").reset_index(drop=True)
            q = pd.to_numeric(sub["q_cfs"], errors="coerce").astype(float)
            logq = np.log1p(np.maximum(q.to_numpy(dtype=float), 0.0))
            logq_s = pd.Series(logq)
            fut_std = logq_s.shift(-1).rolling(int(h), min_periods=max(3, int(h) // 2)).std().shift(-(int(h) - 1))
            sub["fut_std_h"] = fut_std.to_numpy(dtype=float)
            frames.append(sub)
        sub_all = pd.concat(frames, axis=0, ignore_index=True)
        sub_all[HORIZON_COLUMN] = int(h)
        sub_all = sub_all[np.isfinite(sub_all["fut_std_h"].to_numpy(dtype=float))].copy()
        if sub_all.empty:
            continue

        # Thresholds per station for this horizon (train only).
        years2 = sub_all["date"].dt.year.astype(int)
        train_mask2 = years2 <= cfg.train_max_year
        train_sub = sub_all[train_mask2].copy()
        if train_sub.empty:
            continue

        global_tau = float(np.nanquantile(train_sub["fut_std_h"].to_numpy(dtype=float), cfg.vol_quantile))
        thr_by_station: Dict[str, float] = {}
        counts = train_sub.groupby(STATION_COLUMN)["fut_std_h"].count().to_dict()
        for st, gg in train_sub.groupby(STATION_COLUMN):
            if int(counts.get(str(st), 0)) >= cfg.min_train_days_per_station:
                v = gg["fut_std_h"].to_numpy(dtype=float)
                v = v[np.isfinite(v)]
                if v.size:
                    thr_by_station[str(st)] = float(np.quantile(v, cfg.vol_quantile))

        sub_all["tau_station"] = sub_all[STATION_COLUMN].map(lambda s: float(thr_by_station.get(str(s), global_tau))).astype(float)
        sub_all[TARGET_COLUMN] = (sub_all["fut_std_h"].to_numpy(dtype=float) >= sub_all["tau_station"].to_numpy(dtype=float)).astype(int)

        taus[f"h{h}"] = {"global_tau_p90": global_tau, "n_station_specific": int(len(thr_by_station))}
        panel_rows.append(sub_all)

    if not panel_rows:
        raise RuntimeError("No panel rows produced.")

    panel = pd.concat(panel_rows, axis=0, ignore_index=True)

    # Recompute is_test for panel.
    years_p = panel["date"].dt.year.astype(int)
    is_test_p = years_p >= cfg.test_min_year
    is_bridge_p = years_p.isin(cfg.bridge_years)
    key_p = panel[STATION_COLUMN].astype(str) + "_" + panel["dayofyear"].astype(int).astype(str)
    key_pct_p = key_p.map(_hash_percent).astype(int)
    is_slice_p = panel[SLICE_COLUMN].astype(int) > 0
    is_test_p |= is_bridge_p & is_slice_p & (key_pct_p < cfg.bridge_test_rate_summer_low)
    is_test_p |= is_bridge_p & (~is_slice_p) & (key_pct_p < cfg.bridge_test_rate_other)
    is_test_p &= years_p > cfg.train_max_year

    train_panel = panel[~is_test_p].copy()
    if train_panel.empty:
        raise RuntimeError("Empty panel train split.")

    # Train-only bin edges.
    to_bin = [
        "q_1d",
        "q_mean_7d",
        "q_std_7d",
        "q_mean_30d",
        "q_std_30d",
        "q_min_30d",
        "q_max_30d",
        "q_mean_90d",
        "q_missing_30d",
        "logq_1d",
        "logq_mean_7d",
        "logq_std_7d",
        "logq_mean_30d",
        "logq_std_30d",
        "abs_slope_mean7",
    ]

    edges: Dict[str, list] = {}
    for c in to_bin:
        e = _nanquantile_edges(train_panel[c].to_numpy(dtype=float), N_BINS)
        edges[c] = e.tolist()
        panel[f"{c}_bin"] = _bin_with_edges(panel[c], e)

    panel[MISSING_COLUMN] = panel[to_bin].isna().sum(axis=1).astype(int)

    panel[ID_COLUMN] = panel.apply(
        lambda r: _row_id(str(r[STATION_COLUMN]), int(r[HORIZON_COLUMN]), pd.Timestamp(r["date"])),
        axis=1,
    ).astype("int64")

    perm_key = (
        panel[STATION_COLUMN].astype(str)
        + "|"
        + panel["date"].dt.strftime("%Y-%m-%d")
        + "|"
        + panel[HORIZON_COLUMN].astype(str)
    ).map(lambda s: int(hashlib.md5(("perm:" + s).encode("utf-8")).hexdigest()[:8], 16))
    order = np.argsort(perm_key.to_numpy(dtype=np.int64), kind="mergesort")
    panel = panel.iloc[order].reset_index(drop=True)
    is_test_p = is_test_p.iloc[order].reset_index(drop=True)

    out_cols = [
        ID_COLUMN,
        STATION_COLUMN,
        HORIZON_COLUMN,
        ERA_COLUMN,
        "season_bin",
        "woy_bin",
        "month",
        "dow",
        "is_weekend",
        SLICE_COLUMN,
        MISSING_COLUMN,
    ] + [f"{c}_bin" for c in to_bin]

    out = panel[out_cols + [TARGET_COLUMN]].copy()
    train_out = out[~is_test_p].copy()
    test_out = out[is_test_p].copy()
    if train_out.empty or test_out.empty:
        raise RuntimeError("Build produced empty train or test split.")
    if len(train_out) < MIN_TRAIN_ROWS:
        raise RuntimeError(f"Train set too small ({len(train_out)} rows). Need >= {MIN_TRAIN_ROWS}.")

    train_out.to_csv(COMP_DIR / "train.csv", index=False)
    test_out[out_cols].to_csv(COMP_DIR / "test.csv", index=False)
    test_out[[ID_COLUMN, TARGET_COLUMN, SLICE_COLUMN]].to_csv(COMP_DIR / "solution.csv", index=False)

    sample = pd.DataFrame({ID_COLUMN: test_out[ID_COLUMN].to_numpy(), PRED_COLUMN: 0.5})
    sample.to_csv(COMP_DIR / "sample_submission.csv", index=False)

    y = test_out[TARGET_COLUMN].astype(int).to_numpy()
    perf_p = np.where(y == 1, 0.999, 0.001)
    perfect = pd.DataFrame({ID_COLUMN: test_out[ID_COLUMN].to_numpy(), PRED_COLUMN: perf_p})
    perfect.to_csv(COMP_DIR / "perfect_submission.csv", index=False)

    meta = {
        "source_cache_dir": str(UPSTREAM_CACHE_DIR),
        "horizons_d": list(cfg.horizons_d),
        "vol_quantile": float(cfg.vol_quantile),
        "min_train_days_per_station": int(cfg.min_train_days_per_station),
        "thresholds_summary": taus,
        "split": {
            "train_max_year": int(cfg.train_max_year),
            "bridge_years": list(cfg.bridge_years),
            "test_min_year": int(cfg.test_min_year),
            "bridge_test_rate_summer_low": int(cfg.bridge_test_rate_summer_low),
            "bridge_test_rate_other": int(cfg.bridge_test_rate_other),
            "keep_percent_train": int(cfg.keep_percent_train),
            "keep_percent_test": int(cfg.keep_percent_test),
        },
        "slice_definition": {
            "slice_column": SLICE_COLUMN,
            "rule": "slice_summer_lowflow = 1 if month in {6,7,8,9} and q_mean_30d <= station-specific train-era q25(q_mean_30d).",
        },
        "n_bins": int(N_BINS),
        "bin_edges": edges,
        "row_counts": {"train": int(len(train_out)), "test": int(len(test_out))},
        "positive_rate": {"train": float(train_out[TARGET_COLUMN].mean()), "test": float(test_out[TARGET_COLUMN].mean())},
        "sites_used": int(panel[STATION_COLUMN].nunique()),
    }
    (COMP_DIR / "build_meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")

    print("Wrote competition files to", COMP_DIR)
    print("train rows:", int(len(train_out)), "test rows:", int(len(test_out)))
    print("train positive rate:", float(train_out[TARGET_COLUMN].mean()))
    print("test positive rate:", float(test_out[TARGET_COLUMN].mean()))


if __name__ == "__main__":
    main()

