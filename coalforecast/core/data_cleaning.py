"""
Cleaning and normalisation layer.
Operates on raw DataFrames from data_loader; returns analysis-ready frames.
No Dash/Plotly imports.
"""
from __future__ import annotations

import re
import numpy as np
import pandas as pd

from .data_loader import load_ts, load_dani, load_coords

# ---------------------------------------------------------------------------
# Occupation flag normalisation
# ---------------------------------------------------------------------------
# Canonical values: "occupied" / "free" / "unknown"
# Raw Cyrillic values observed: так, ні, невпевнений, NaN
_OCC_MAP: dict[str, str] = {}

def _build_occ_map() -> None:
    """
    Populate _OCC_MAP from known Cyrillic patterns.
    Keys are lower-cased stripped strings as they appear after openpyxl reads them.
    Actual raw values from the sheet (decoded from bytes):
      "так"         → occupied
      "ні"          → free
      "частково"    → unknown  (partially — treated as uncertain)
      "невпевнений" → unknown
    """
    for pat in [
        "так",           # так
        "yes", "1", "true",
    ]:
        _OCC_MAP[pat] = "occupied"
    for pat in [
        "ні",                 # ні
        "ни",                 # ни (Russian variant)
        "no", "0", "false",
    ]:
        _OCC_MAP[pat] = "free"
    for pat in [
        "невпевнений",  # невпевнений
        "частково",                     # частково
        "?", "unsure", "unknown",
    ]:
        _OCC_MAP[pat] = "unknown"

_build_occ_map()


def normalise_occupation(raw: pd.Series) -> pd.Series:
    """
    Map raw occupation strings to canonical 'occupied'/'free'/'unknown'.
    NaN stays as 'unknown' — not collapsed into 'free'.
    """
    def _map(v) -> str:
        if pd.isna(v):
            return "unknown"
        s = str(v).strip().lower()
        return _OCC_MAP.get(s, "unknown")

    return raw.map(_map)


# ---------------------------------------------------------------------------
# Mine name normalisation (light — preserve original for display)
# ---------------------------------------------------------------------------
def normalise_mine_name(s: str) -> str:
    """Lower-case, strip extra spaces, drop common title prefixes for matching."""
    if pd.isna(s):
        return ""
    s = str(s).strip()
    # Collapse multiple whitespace
    s = re.sub(r"\s+", " ", s)
    return s


# ---------------------------------------------------------------------------
# Cleaned Дані_TS
# ---------------------------------------------------------------------------
def clean_ts() -> pd.DataFrame:
    """
    Return cleaned annual panel.
    - Drop rows with missing year or mine.
    - Cast types.
    - Add mine_key (normalised name for joining).
    """
    df = load_ts()
    df = df.dropna(subset=["year", "mine"]).copy()
    df["year"] = df["year"].astype(int)
    df["mine_key"] = df["mine"].map(normalise_mine_name)
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Cleaned шахти + координати
# ---------------------------------------------------------------------------
def clean_coords() -> pd.DataFrame:
    """
    Return cleaned mine metadata:
    - occupied column normalised.
    - mine_key added.
    - has_coords flag.
    """
    df = load_coords()
    df["occupied"] = normalise_occupation(df["occupied_raw"])
    df["mine_key"] = df["mine"].map(normalise_mine_name)
    df["has_coords"] = df["lat"].notna() & df["lon"].notna()
    return df


# ---------------------------------------------------------------------------
# Cleaned Дані (monthly plan/actual)
# ---------------------------------------------------------------------------
def clean_dani() -> pd.DataFrame:
    """Return cleaned monthly plan/actual data."""
    df = load_dani()
    df = df.dropna(subset=["year", "mine"]).copy()
    df["year"]  = df["year"].astype(int)
    df["month"] = pd.to_numeric(df["month"], errors="coerce")
    df["mine_key"] = df["mine"].map(normalise_mine_name)
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Panel: merge occupation status into TS
# ---------------------------------------------------------------------------
def build_panel() -> pd.DataFrame:
    """
    Full analysis panel: Дані_TS + occupation status from координати sheet.

    Join strategy: exact mine_key match; unmatched get occupation='unknown'.
    has_coords is derived from TS's own lat column (75 rows without coords).
    """
    ts     = clean_ts()
    coords = clean_coords()[["mine_key", "occupied"]].drop_duplicates("mine_key")

    panel = ts.merge(coords, on="mine_key", how="left")
    panel["occupied"]   = panel["occupied"].fillna("unknown")
    # has_coords from TS's own lat (row-level, 74-75 rows missing)
    panel["has_coords"] = panel["lat"].notna()

    # Encode occupation for model use: occupied=1, free=0, unknown=-1
    _enc = {"occupied": 1, "free": 0, "unknown": -1}
    panel["occupied_code"] = panel["occupied"].map(_enc)

    return panel.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Plan data: annual plan per mine from Дані sheet
# ---------------------------------------------------------------------------
def annual_plan() -> pd.DataFrame:
    """
    Aggregate monthly plan_t → annual plan per mine.
    Only uses rows where plan_t is present.
    Returns: mine_key × year → plan_t_annual.
    """
    df = clean_dani()
    agg = (
        df.dropna(subset=["plan_t"])
        .groupby(["mine_key", "year"], as_index=False)["plan_t"]
        .sum()
        .rename(columns={"plan_t": "plan_t_annual"})
    )
    return agg
