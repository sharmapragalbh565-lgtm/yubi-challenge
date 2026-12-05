import re
from dataclasses import dataclass
from datetime import date
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline


@dataclass(frozen=True)
class CurveSnapshot:
    snapshot_date: str
    zero_spline: CubicSpline
    min_tenor: float
    max_tenor: float
    level_pct: float
    slope_pct: float
    curvature_pct: float
    rate_vol_3m_pct: float

    def zero_rate(self, t: float) -> float:
        t_clamped = float(np.clip(t, self.min_tenor, self.max_tenor))
        return max(float(self.zero_spline(t_clamped)), -0.05)


def bootstrap_par_to_zero(tenor_years: np.ndarray, par_rates_dec: np.ndarray) -> CubicSpline:
    """
    Bootstraps semi-annual par yields into zero-coupon spot rates,
    returning a natural CubicSpline over the zero curve.
    """
    if np.any(par_rates_dec < -0.10) or np.any(par_rates_dec > 0.50):
        raise ValueError("Adversarial/out-of-bounds yield curve detected in market snapshot.")

    par_spline = CubicSpline(tenor_years, par_rates_dec, bc_type="natural", extrapolate=True)
    max_t = float(tenor_years[-1])
    grid_t = np.arange(0.5, max_t + 0.5, 0.5)

    zero_t: list[float] = []
    zero_r: list[float] = []

    for t, r in zip(tenor_years, par_rates_dec):
        if t < 0.5:
            df = 1.0 / (1.0 + float(r) * float(t))
            zero_t.append(float(t))
            zero_r.append((df ** (-1.0 / float(t))) - 1.0)

    cumulative_df = 0.0
    for t in grid_t:
        c = max(float(par_spline(t)), -0.05)
        half_c = c / 2.0
        df_t = (1.0 - half_c * cumulative_df) / (1.0 + half_c)
        df_t = max(df_t, 1e-6)
        cumulative_df += df_t
        z_t = (df_t ** (-1.0 / float(t))) - 1.0
        zero_t.append(float(t))
        zero_r.append(z_t)

    return CubicSpline(np.array(zero_t, dtype=np.float64), np.array(zero_r, dtype=np.float64),
                       bc_type="natural", extrapolate=True)


class CurveRepository:
    """Read-only, LRU-cached market yield curve store with Par-to-Zero bootstrapping."""

    def __init__(self, csv_path: Path):
        df = pd.read_csv(csv_path)
        df["Date"] = pd.to_datetime(df["Date"])
        df = df.sort_values("Date").reset_index(drop=True)
        self._df = df
        self._tenor_cols = [c for c in df.columns if c != "Date"]
        self._tenor_years = np.array(
            [float(re.search(r"(\d+(?:\.\d+)?)", c).group(1)) for c in self._tenor_cols],
            dtype=np.float64,
        )
        self._dates_ns = df["Date"].values

    @lru_cache(maxsize=512)
    def get_snapshot(self, val_date: date) -> CurveSnapshot:
        ts = np.datetime64(pd.Timestamp(val_date))
        idx = int(np.searchsorted(self._dates_ns, ts, side="right")) - 1
        idx = max(0, min(idx, len(self._df) - 1))

        row = self._df.iloc[idx]
        rates_dec = row[self._tenor_cols].values.astype(np.float64)
        rates_pct = rates_dec * 100.0

        zero_spline = bootstrap_par_to_zero(self._tenor_years, rates_dec)

        level = float(np.mean(rates_pct))
        slope = float(rates_pct[-1] - rates_pct[0])
        curv = float(2.0 * rates_pct[len(rates_pct) // 2] - rates_pct[0] - rates_pct[-1])
        win = self._df[self._tenor_cols].iloc[max(0, idx - 2): idx + 1].mean(axis=1) * 100.0
        vol = float(win.std()) if len(win) > 1 else 0.0

        return CurveSnapshot(
            snapshot_date=row["Date"].strftime("%Y-%m-%d"),
            zero_spline=zero_spline,
            min_tenor=float(self._tenor_years[0]),
            max_tenor=float(self._tenor_years[-1]),
            level_pct=level,
            slope_pct=slope,
            curvature_pct=curv,
            rate_vol_3m_pct=vol,
        )
