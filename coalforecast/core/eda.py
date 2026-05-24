"""
Exploratory data analysis — metrics and consistency checks.
All functions return plain Python dicts or DataFrames; no Dash/Plotly here.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data_loader import load_eia, load_wdi_ukraine
from .data_cleaning import clean_ts, clean_dani, build_panel


# ---------------------------------------------------------------------------
# Basic panel statistics
# ---------------------------------------------------------------------------

def panel_summary() -> dict:
    """
    Return key facts about Дані_TS panel.
    Control values (from CLAUDE.md):
      - 151 unique mines
      - years 2010-2022
      - 1115 rows
      - 75 rows without coordinates (TS-level rows)
    """
    ts    = clean_ts()
    panel = build_panel()

    n_mines      = ts["mine_key"].nunique()
    years        = sorted(ts["year"].unique().tolist())
    n_rows       = len(ts)
    # Unique mines that never have a lat value across all their rows
    no_coords_mines = int(
        ts.groupby("mine_key")["lat"]
        .apply(lambda x: x.notna().any())
        .eq(False)
        .sum()
    )
    occ_counts   = panel.drop_duplicates("mine_key")["occupied"].value_counts().to_dict()

    return {
        "n_mines":        n_mines,
        "years":          years,
        "n_rows":         n_rows,
        "no_coords":      no_coords_mines,   # unique mines without any coordinates
        "occupation":     occ_counts,
    }


# ---------------------------------------------------------------------------
# Cross-sheet consistency: Дані vs Дані_TS annual totals
# ---------------------------------------------------------------------------

def cross_sheet_consistency() -> pd.DataFrame:
    """
    Compare annual totals from Дані (monthly plan/actual) and Дані_TS.

    Returns DataFrame with columns:
      year, total_dani_t, total_ts_t, discrepancy_t

    Expected finding: max |discrepancy| = 1 tonne in year 2014.
    """
    dani = clean_dani()
    ts   = clean_ts()

    # Дані: sum actual_t per year (only complete years; 2022 has only Jan)
    dani_annual = (
        dani.dropna(subset=["actual_t"])
        .groupby("year")["actual_t"]
        .sum()
        .rename("total_dani_t")
    )

    # Дані_TS: sum production_t per year
    ts_annual = (
        ts.dropna(subset=["production_t"])
        .groupby("year")["production_t"]
        .sum()
        .rename("total_ts_t")
    )

    merged = pd.concat([dani_annual, ts_annual], axis=1).dropna()
    merged["discrepancy_t"] = (merged["total_dani_t"] - merged["total_ts_t"]).round(0)
    return merged.reset_index().sort_values("year")


def max_discrepancy() -> dict:
    """Return year and magnitude of maximum cross-sheet discrepancy."""
    df  = cross_sheet_consistency()
    idx = df["discrepancy_t"].abs().idxmax()
    row = df.loc[idx]
    return {
        "year":          int(row["year"]),
        "discrepancy_t": float(row["discrepancy_t"]),
        "max_abs_t":     float(df["discrepancy_t"].abs().max()),
    }


# ---------------------------------------------------------------------------
# EIA join validation (Step 6A)
# ---------------------------------------------------------------------------
# Conversion: 1 short ton = 0.907185 metric tonnes
# Panel production is in metric tonnes.
_SHORT_TON_TO_METRIC = 0.907185
_MT_PER_MST           = _SHORT_TON_TO_METRIC * 1e6  # million short tons → metric tonnes

def eia_join_validation() -> pd.DataFrame:
    """
    Validate compatibility of EIA series with Дані_TS panel.

    Returns per-year comparison for years 2010-2021:
      year, panel_t, eia_t (converted to metric tonnes), rel_diff_pct

    Expected: mean |rel_diff| ≈ 20.8% → sources are incompatible.
    This is a VALID NEGATIVE RESULT; top-down using EIA is disallowed.
    """
    ts   = clean_ts()
    eia  = load_eia()

    panel_annual = (
        ts.dropna(subset=["production_t"])
        .groupby("year")["production_t"]
        .sum()
        .rename("panel_t")
        .reset_index()
        .set_index("year")
    )

    # EIA: million short tons → metric tonnes
    eia_clean = eia.drop_duplicates("year").set_index("year")
    eia_annual = (eia_clean["production_mst"] * _MT_PER_MST).rename("eia_t")

    merged = panel_annual.join(eia_annual, how="inner")
    merged = merged.loc[(merged.index >= 2010) & (merged.index <= 2021)].dropna()
    merged["rel_diff_pct"] = (
        (merged["panel_t"] - merged["eia_t"]) / merged["eia_t"] * 100
    ).round(2)
    merged["abs_rel_diff_pct"] = merged["rel_diff_pct"].abs()
    return merged.reset_index().rename(columns={"index": "year"})


def eia_compatibility_verdict() -> dict:
    """Return summary verdict on EIA/panel compatibility."""
    df = eia_join_validation()
    mean_abs = float(df["abs_rel_diff_pct"].mean())
    return {
        "mean_abs_rel_diff_pct": round(mean_abs, 1),
        "compatible": mean_abs < 5.0,   # threshold: <5% → compatible
        "verdict": (
            "Compatible — top-down using EIA is valid."
            if mean_abs < 5.0
            else f"Incompatible (mean |Δ| = {mean_abs:.1f}%) — EIA must not be used for top-down forecasting."
        ),
    }


# ---------------------------------------------------------------------------
# Mine-level history length
# ---------------------------------------------------------------------------

def mine_history_lengths() -> pd.DataFrame:
    """Return number of observed years per mine."""
    ts = clean_ts()
    lengths = (
        ts.dropna(subset=["production_t"])
        .groupby("mine_key")["year"]
        .nunique()
        .rename("n_years")
        .reset_index()
    )
    return lengths.sort_values("n_years", ascending=False)


def history_summary() -> dict:
    h = mine_history_lengths()
    return {
        "median_years":  float(h["n_years"].median()),
        "n_ge_10_years": int((h["n_years"] >= 10).sum()),
        "n_mines":       len(h),
    }


# ---------------------------------------------------------------------------
# Aggregate annual totals for EDA chart
# ---------------------------------------------------------------------------

def annual_totals() -> pd.DataFrame:
    """Return aggregate production by year (from Дані_TS)."""
    ts = clean_ts()
    return (
        ts.dropna(subset=["production_t"])
        .groupby("year")["production_t"]
        .sum()
        .reset_index()
        .rename(columns={"production_t": "total_t"})
        .sort_values("year")
    )


def annual_totals_with_eia() -> pd.DataFrame:
    """Return merged panel totals + EIA (in metric tonnes) for EDA overlay."""
    panel = annual_totals().set_index("year")
    eia   = load_eia()
    eia_t = (eia.set_index("year")["production_mst"] * _MT_PER_MST).rename("eia_t")
    return pd.concat([panel, eia_t], axis=1).reset_index().rename(columns={"index": "year"})


# ---------------------------------------------------------------------------
# Map data: mines with coordinates + occupation
# ---------------------------------------------------------------------------

def map_data() -> pd.DataFrame:
    """
    Return one row per mine with lat, lon, occupation, and latest production.
    Source of truth: Дані_TS (build_panel). Mines without coordinates are
    excluded from the map but counted separately via panel_summary().
    """
    panel = build_panel()

    # Latest year record per mine — carries lat/lon/occupied from Дані_TS
    latest = (
        panel.sort_values("year")
        .groupby("mine_key")
        .last()
        .reset_index()[["mine_key", "mine", "lat", "lon", "occupied", "production_t", "year"]]
    )

    map_df = latest[latest["lat"].notna() & latest["lon"].notna()].copy()
    return map_df.reset_index(drop=True)


def map_forecast_data(min_years: int = 10) -> pd.DataFrame:
    """
    Merge map_data() with mine_forecast() results.

    Returns all map-visible mines with extra columns for eligible ones:
      forecast_t, forecast_year, trend, trend_pct
    Mines not eligible for forecast get trend='не прогнозується'.
    """
    from .forecasting import mine_forecast

    base = map_data()
    fc   = mine_forecast(min_years=min_years)

    if fc.empty:
        base["forecast_t"]    = np.nan
        base["forecast_year"] = np.nan
        base["trend"]         = "не прогнозується"
        base["trend_pct"]     = np.nan
        return base

    fc_cols = fc[["mine_key", "forecast_t", "forecast_year", "trend", "trend_pct"]].copy()
    merged = base.merge(fc_cols, on="mine_key", how="left")
    merged["trend"] = merged["trend"].fillna("не прогнозується")
    return merged.reset_index(drop=True)
