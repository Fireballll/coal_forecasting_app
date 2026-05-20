"""
Load raw data from Excel sources.
No cleaning or normalisation here — just structured DataFrames with canonical column names.
"""
from __future__ import annotations

import pathlib
import pandas as pd

DATA_DIR = pathlib.Path(__file__).parent.parent.parent / "data"

MAIN_FILE = DATA_DIR / "2022_01_31_uk_vydobutok_vuhillia_za_shakhtamy координати.xlsx"
EIA_FILE  = DATA_DIR / "t1.xlsx"
WDI_FILE  = DATA_DIR / "data_2_0.xlsx"

# Positional sheet indices in MAIN_FILE (names are Cyrillic, may appear garbled)
_SHEET_COORDS = 1   # шахти + координати
_SHEET_DANI   = 2   # Дані  (plan/actual monthly)
_SHEET_TS     = 3   # Дані_TS (annual panel)


# ---------------------------------------------------------------------------
# Дані_TS — annual mine×year panel
# ---------------------------------------------------------------------------
_TS_COLS = {
    0: "year",
    1: "mine",
    2: "company",
    3: "region",
    4: "basin",
    5: "production_t",  # actual annual, tonnes
    6: "lat",
    7: "lon",
}

def load_ts() -> pd.DataFrame:
    """Return Дані_TS sheet as a clean-column DataFrame (raw values, no cleaning)."""
    df = pd.read_excel(MAIN_FILE, sheet_name=_SHEET_TS, engine="openpyxl", header=0)
    # Keep only the first 8 columns (columns 8-10 are empty trailing cols)
    df = df.iloc[:, :8].copy()
    df.columns = [_TS_COLS[i] for i in range(8)]
    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    df["production_t"] = pd.to_numeric(df["production_t"], errors="coerce")
    df["lat"] = pd.to_numeric(df["lat"], errors="coerce")
    df["lon"] = pd.to_numeric(df["lon"], errors="coerce")
    return df


# ---------------------------------------------------------------------------
# Дані — monthly plan/actual
# ---------------------------------------------------------------------------
_DANI_COLS = {
    0: "date_plan",
    1: "date_actual",
    2: "year",
    3: "month",
    4: "mine",
    5: "company",
    6: "region",
    7: "basin",
    8: "plan_name",
    9: "plan_t",     # plan tonnes
    10: "actual_t",  # actual tonnes
    11: "plan_pct",
    12: "actual_pct",
}

def load_dani() -> pd.DataFrame:
    """Return Дані sheet (monthly plan/actual)."""
    df = pd.read_excel(MAIN_FILE, sheet_name=_SHEET_DANI, engine="openpyxl", header=0)
    df = df.iloc[:, :13].copy()
    df.columns = [_DANI_COLS[i] for i in range(13)]
    df["year"]     = pd.to_numeric(df["year"],     errors="coerce")
    df["month"]    = pd.to_numeric(df["month"],    errors="coerce")
    df["plan_t"]   = pd.to_numeric(df["plan_t"],   errors="coerce")
    df["actual_t"] = pd.to_numeric(df["actual_t"], errors="coerce")
    return df


# ---------------------------------------------------------------------------
# шахти + координати — mine metadata with occupation flag
# ---------------------------------------------------------------------------
_COORD_COLS = {
    0: "mine",
    1: "coords_raw",   # "lat, lon" string
    2: "occupied_raw", # так / ні / невпевнений / NaN
    3: "notes",
    4: "lat",
    5: "lon",
}

def load_coords() -> pd.DataFrame:
    """Return шахти+координати sheet."""
    df = pd.read_excel(MAIN_FILE, sheet_name=_SHEET_COORDS, engine="openpyxl", header=0)
    # Sheet has 7 columns; we use first 6 (col 6 is a notes overflow)
    df = df.iloc[:, :6].copy()
    df.columns = [_COORD_COLS[i] for i in range(6)]
    df["lat"] = pd.to_numeric(df["lat"], errors="coerce")
    df["lon"] = pd.to_numeric(df["lon"], errors="coerce")
    return df


# ---------------------------------------------------------------------------
# EIA — Ukraine coal production 1999-2023 (million short tons)
# ---------------------------------------------------------------------------
def load_eia() -> pd.DataFrame:
    """
    Return EIA Ukraine production series as year/production_mst DataFrame.
    production_mst = million short tons.
    """
    raw = pd.read_excel(EIA_FILE, sheet_name=0, engine="openpyxl", header=None)
    # Row 0: title; Row 1: years (cols 1..25); Row 2: production values
    years_row = raw.iloc[1, 1:].values   # years as floats
    prod_row  = raw.iloc[2, 1:].values   # production (million short tons)

    years = pd.to_numeric(years_row, errors="coerce")
    prod  = pd.to_numeric(prod_row,  errors="coerce")

    years_s = pd.Series(pd.to_numeric(years, errors="coerce"))
    prod_s  = pd.Series(pd.to_numeric(prod,  errors="coerce"))
    mask = years_s.notna() & prod_s.notna()
    df = pd.DataFrame({
        "year":           years_s[mask].astype(int).values,
        "production_mst": prod_s[mask].values,
    })
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# WDI / data_2_0 — World Development Indicators (Ukraine slice)
# ---------------------------------------------------------------------------
def load_wdi_ukraine() -> pd.DataFrame:
    """Return Ukraine rows from data_2_0.xlsx."""
    df = pd.read_excel(WDI_FILE, sheet_name=0, engine="openpyxl", header=0)
    ukr = df[df["country"].str.lower().str.contains("ukrain", na=False)].copy()
    ukr = ukr.rename(columns={"Production hard coal": "production_kt_wdi"})
    return ukr.reset_index(drop=True)
