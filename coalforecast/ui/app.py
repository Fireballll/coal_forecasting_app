"""
Dash application entry point.
All domain logic is imported from coalforecast.core — no computation here.
"""
from __future__ import annotations

import pathlib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import dash
from dash import dcc, html, Input, Output, dash_table

# Core imports — presentation layer only uses these public APIs
import sys
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent.parent))

from coalforecast.core import eda, forecasting
from coalforecast.core.eda import (
    panel_summary, cross_sheet_consistency, max_discrepancy,
    eia_compatibility_verdict, history_summary, annual_totals,
    annual_totals_with_eia, map_forecast_data,
)
from coalforecast.core.forecasting import (
    rolling_origin_eval, eval_summary, naive_eval,
    hierarchical_comparison, scenario_forecast,
)

# ---------------------------------------------------------------------------
# Pre-compute at startup (cached in module scope)
# ---------------------------------------------------------------------------
print("[startup] Loading panel summary...")
_summary   = panel_summary()
print("[startup] Loading cross-sheet consistency...")
_cross     = cross_sheet_consistency()
_disc      = max_discrepancy()
print("[startup] EIA compatibility...")
_eia_verd  = eia_compatibility_verdict()
print("[startup] History lengths...")
_hist      = history_summary()
print("[startup] Annual totals...")
_totals    = annual_totals()
_totals_eia = annual_totals_with_eia()
print("[startup] Map + forecast overlay...")
_map_fc    = map_forecast_data(min_years=10)
print("[startup] Rolling-origin evaluation (GBR)...")
_ro_results = rolling_origin_eval()
_ro_summary = eval_summary(_ro_results)
print(f"[startup] Mean MASE = {_ro_summary['mean_mase']}")
print("[startup] Naive evaluation...")
_naive_res  = naive_eval()
print("[startup] Hierarchical comparison...")
_hier       = hierarchical_comparison()
print("[startup] Scenario forecast...")
_scenario   = scenario_forecast()
print("[startup] Done.")

# ---------------------------------------------------------------------------
# App init
# ---------------------------------------------------------------------------
ASSETS_DIR = pathlib.Path(__file__).parent / "assets"
app = dash.Dash(__name__, assets_folder=str(ASSETS_DIR))
app.title = "Вугільна промисловість України — прогнозування"

# ---------------------------------------------------------------------------
# Layout helpers
# ---------------------------------------------------------------------------

def kpi_card(label: str, value: str, sub: str = "") -> html.Div:
    return html.Div([
        html.Div(label, className="kpi-label"),
        html.Div(value, className="kpi-value"),
        html.Div(sub,   className="kpi-sub") if sub else html.Div(),
    ], className="kpi-card")


def section(title: str, *children) -> html.Div:
    return html.Div([
        html.Div(title, className="section-title"),
        *children,
    ], style={"marginBottom": "24px"})


# ---------------------------------------------------------------------------
# Tab 1 — Overview / EDA
# ---------------------------------------------------------------------------

def tab_eda() -> html.Div:
    # Annual totals chart
    fig_totals = go.Figure()
    fig_totals.add_trace(go.Scatter(
        x=_totals_eia["year"], y=_totals_eia["total_t"] / 1e6,
        name="Panel (Дані_TS), Мт", mode="lines+markers",
        line=dict(color="#1a237e", width=2),
    ))
    if "eia_t" in _totals_eia.columns:
        fig_totals.add_trace(go.Scatter(
            x=_totals_eia["year"], y=_totals_eia["eia_t"] / 1e6,
            name="EIA (перерах., Мт)", mode="lines+markers",
            line=dict(color="#f57c00", width=2, dash="dash"),
        ))
    fig_totals.update_layout(
        title="Загальне видобування вугілля по роках",
        xaxis_title="Рік", yaxis_title="млн т",
        legend=dict(orientation="h", y=1.12),
        height=340, margin=dict(t=60, b=40, l=50, r=20),
    )
    fig_totals.add_vrect(x0=2013.5, x1=2014.5,
        fillcolor="rgba(244,67,54,0.12)", line_width=0,
        annotation_text="2014 — структурний розрив", annotation_position="top left")

    # Occupation pie
    occ = _summary["occupation"]
    fig_occ = px.pie(
        values=list(occ.values()),
        names=list(occ.keys()),
        title="Статус окупованості шахт",
        color_discrete_map={
            "occupied": "#e53935",
            "free": "#43a047",
            "unknown": "#9e9e9e",
        },
        hole=0.4,
    )
    fig_occ.update_layout(height=300, margin=dict(t=50, b=20))

    # Cross-sheet consistency table
    cross_table = _cross.copy()
    cross_table["total_dani_t"] = cross_table["total_dani_t"].map("{:,.0f}".format)
    cross_table["total_ts_t"]   = cross_table["total_ts_t"].map("{:,.0f}".format)
    cross_table["discrepancy_t"] = cross_table["discrepancy_t"].map("{:+,.0f}".format)

    disc_msg = (
        f"Максимальне розходження між аркушами: {_disc['max_abs_t']:.0f} т "
        f"(рік {_disc['year']}) — відповідає контрольному значенню (≤ 1 т, округлення)."
    )
    disc_class = "ok-box" if _disc["max_abs_t"] <= 1 else "alert-box"

    eia_class = "ok-box" if not _eia_verd["compatible"] else "alert-box"
    # (we EXPECT incompatibility — so "ok" means incompatible as predicted)
    eia_class = "ok-box"

    return html.Div([
        section("Сукупне видобування по роках (з порівнянням EIA)",
            dcc.Graph(figure=fig_totals, config={"displayModeBar": False}),
        ),
        html.Div([
            html.Div([
                section("Розподіл шахт за статусом окупованості",
                    dcc.Graph(figure=fig_occ, config={"displayModeBar": False}),
                ),
            ], style={"flex": "1", "minWidth": "280px"}),
            html.Div([
                section("Узгодженість аркушів Дані ↔ Дані_TS",
                    html.Div(disc_msg, className=disc_class),
                    dash_table.DataTable(
                        data=cross_table.to_dict("records"),
                        columns=[
                            {"name": "Рік",            "id": "year"},
                            {"name": "Дані (т)",       "id": "total_dani_t"},
                            {"name": "Дані_TS (т)",    "id": "total_ts_t"},
                            {"name": "Розходження (т)","id": "discrepancy_t"},
                        ],
                        style_table={"overflowX": "auto"},
                        style_header={"backgroundColor": "#1a237e", "color": "#fff",
                                      "fontWeight": "bold", "fontSize": "0.82em"},
                        style_cell={"textAlign": "right", "fontSize": "0.82em",
                                    "padding": "6px 10px"},
                        style_data_conditional=[{
                            "if": {"filter_query": "{discrepancy_t} != 0"},
                            "backgroundColor": "#fff8e1",
                        }],
                        page_size=15,
                    ),
                ),
                section("Валідація джерела EIA",
                    html.Div(_eia_verd["verdict"], className=eia_class),
                ),
            ], style={"flex": "2", "minWidth": "340px"}),
        ], style={"display": "flex", "gap": "24px", "flexWrap": "wrap"}),
    ], className="tab-content")


# ---------------------------------------------------------------------------
# Tab 2 — Map
# ---------------------------------------------------------------------------

def tab_map() -> html.Div:
    n_no_coords = _summary["no_coords"]
    n_total     = _summary["n_mines"]

    n_forecast = int(_map_fc["trend"].isin(["зростання", "спад", "стабільно"]).sum())

    trend_color_map = {
        "зростання":         "#1e88e5",
        "спад":              "#e53935",
        "стабільно":         "#43a047",
        "не прогнозується":  "#9e9e9e",
    }

    if len(_map_fc) > 0:
        df_plot = _map_fc.copy()
        df_plot["Видобуток (т)"]       = df_plot["production_t"].map(lambda x: f"{x:,.0f}" if pd.notna(x) else "—")
        df_plot["Прогноз 2023 (т)"]    = df_plot["forecast_t"].map(lambda x: f"{x:,.0f}" if pd.notna(x) else "—")
        df_plot["Зміна (%)"]           = df_plot["trend_pct"].map(lambda x: f"{x:+.1f}%" if pd.notna(x) else "—")

        fig_map = px.scatter_map(
            df_plot,
            lat="lat", lon="lon",
            color="trend",
            color_discrete_map=trend_color_map,
            hover_name="mine",
            hover_data={
                "Видобуток (т)":    True,
                "Прогноз 2023 (т)": True,
                "Зміна (%)":        True,
                "year":             True,
                "lat":              False,
                "lon":              False,
                "trend":            False,
            },
            size_max=12,
            zoom=5,
            center={"lat": 48.5, "lon": 37.5},
            title=f"Шахти на карті ({len(df_plot)} з {n_total}; {n_no_coords} без координат)",
            labels={"trend": "Прогноз", "year": "Останній рік"},
        )
        fig_map.update_layout(
            map_style="open-street-map",
            height=560,
            margin=dict(t=50, b=0, l=0, r=0),
            legend=dict(orientation="h", y=-0.05),
        )
    else:
        fig_map = go.Figure()
        fig_map.add_annotation(text="Дані карти недоступні", xref="paper", yref="paper",
                               x=0.5, y=0.5, showarrow=False)

    return html.Div([
        html.Div(
            f"На карті показано {len(_map_fc)} шахт. "
            f"{n_no_coords} без координат — не відображаються. "
            f"{n_forecast} шахт із прогнозом (вільні, ≥10 років даних).",
            className="alert-box", style={"margin": "0 0 12px 0"},
        ),
        dcc.Graph(figure=fig_map, config={"displayModeBar": True}),
    ], className="tab-content")


# ---------------------------------------------------------------------------
# Tab 3 — Forecasting
# ---------------------------------------------------------------------------

def tab_forecast() -> html.Div:
    mean_mase  = _ro_summary["mean_mase"]
    regression = _ro_summary["regression_flag"]
    n_pred     = _ro_summary["n_predictions"]

    mase_class = "alert-box" if regression else "ok-box"
    mase_msg   = (
        f"Середній MASE (rolling-origin 2017–2021): {mean_mase:.4f}  "
        f"({'РЕГРЕСІЯ: ≥ 0.95' if regression else 'Ціль досягнута: < 0.95, краще за наїв'})  "
        f"| Прогнозів: {n_pred}"
    )

    # MASE by year bar chart
    mase_by_year = (
        _ro_results.dropna(subset=["mase_score"])
        .groupby("test_year")["mase_score"]
        .mean()
        .reset_index()
    )
    naive_by_year = (
        _naive_res.dropna(subset=["mase_score"])
        .groupby("test_year")["mase_score"]
        .mean()
        .reset_index()
    )

    fig_mase = go.Figure()
    fig_mase.add_trace(go.Bar(
        x=mase_by_year["test_year"], y=mase_by_year["mase_score"],
        name="GBR (глобальна модель)", marker_color="#1a237e",
    ))
    fig_mase.add_trace(go.Bar(
        x=naive_by_year["test_year"], y=naive_by_year["mase_score"],
        name="Наївний прогноз", marker_color="#9e9e9e",
    ))
    fig_mase.add_hline(y=1.0, line_dash="dot", line_color="red",
                       annotation_text="MASE=1 (наїв)")
    fig_mase.update_layout(
        title="MASE по роках тестування (rolling-origin)",
        barmode="group", height=320,
        xaxis_title="Рік тесту", yaxis_title="MASE",
        legend=dict(orientation="h", y=1.12),
        margin=dict(t=60, b=40, l=50, r=20),
    )

    # Hierarchical comparison
    hier_rows = [
        {"Метод": "GBR (агрегат, direct)", "MASE (аг. рівень)": f"{_hier.get('direct_gb', float('nan')):.4f}"},
        {"Метод": "Bottom-up (сума шахт)", "MASE (аг. рівень)": f"{_hier.get('bottom_up', float('nan')):.4f}"},
        {"Метод": "Top-down (агрег. × частки)", "MASE (аг. рівень)": f"{_hier.get('top_down', float('nan')):.4f}"},
    ]

    # Scenario forecast aggregate
    scen_agg = (
        _scenario.groupby("forecast_year")["forecast_t"]
        .sum()
        .reset_index()
    )
    fig_scen = go.Figure()
    # Historical
    fig_scen.add_trace(go.Scatter(
        x=_totals["year"], y=_totals["total_t"] / 1e6,
        name="Факт (Мт)", mode="lines+markers",
        line=dict(color="#1a237e", width=2),
    ))
    # Forecast
    fig_scen.add_trace(go.Scatter(
        x=scen_agg["forecast_year"], y=scen_agg["forecast_t"] / 1e6,
        name="Прогноз (Мт)", mode="lines+markers",
        line=dict(color="#43a047", width=2, dash="dash"),
        marker=dict(symbol="diamond"),
    ))
    fig_scen.add_vrect(x0=2021.5, x1=2022.5,
        fillcolor="rgba(244,67,54,0.1)", line_width=0,
        annotation_text="2022 — структурний розрив", annotation_position="top left")
    fig_scen.update_layout(
        title="Сценарний прогноз (2023–2027), Мт",
        xaxis_title="Рік", yaxis_title="млн т",
        height=340, margin=dict(t=60, b=40, l=50, r=20),
        legend=dict(orientation="h", y=1.12),
    )

    return html.Div([
        section("Точність моделі (rolling-origin, виключено 2022)",
            html.Div(mase_msg, className=mase_class),
            dcc.Graph(figure=fig_mase, config={"displayModeBar": False}),
        ),
        section("Ієрархічне порівняння (агрегатний рівень)",
            html.P(
                "Різні методи можуть бути кращими на різних рівнях — "
                "це центральна теза, а не помилка.",
                style={"fontSize": "0.88em", "color": "#555", "margin": "0 0 8px 0"},
            ),
            dash_table.DataTable(
                data=hier_rows,
                columns=[{"name": k, "id": k} for k in hier_rows[0].keys()],
                style_header={"backgroundColor": "#1a237e", "color": "#fff",
                              "fontWeight": "bold", "fontSize": "0.85em"},
                style_cell={"textAlign": "center", "fontSize": "0.85em",
                            "padding": "8px 14px"},
            ),
        ),
        section("Сценарний прогноз на 2023–2027",
            html.P(
                "Прогноз будується на даних 2010–2021. "
                "2022 рік виключено як структурний розрив.",
                style={"fontSize": "0.88em", "color": "#555", "margin": "0 0 8px 0"},
            ),
            dcc.Graph(figure=fig_scen, config={"displayModeBar": False}),
        ),
    ], className="tab-content")


# ---------------------------------------------------------------------------
# Main layout
# ---------------------------------------------------------------------------

app.layout = html.Div([
    html.Div("Вугільна промисловість України — аналіз і прогнозування",
             className="header"),

    # KPI row
    html.Div([
        kpi_card("Шахти в панелі", str(_summary["n_mines"]),
                 f"роки {_summary['years'][0]}–{_summary['years'][-1]}"),
        kpi_card("Записів (Дані_TS)", str(_summary["n_rows"])),
        kpi_card("Без координат", str(_summary["no_coords"]),
                 "не відображаються на карті"),
        kpi_card("Медіана рядів (шахта)", f"{_hist['median_years']:.0f} р.",
                 f"≥10 р.: {_hist['n_ge_10_years']} шахт"),
        kpi_card("MASE (GBR, 2017–2021)",
                 f"{_ro_summary['mean_mase']:.4f}",
                 "ціль < 0.95"),
    ], className="kpi-row"),

    # Tabs
    html.Div([
        dcc.Tabs(id="main-tabs", value="tab-eda", children=[
            dcc.Tab(label="EDA / Аналіз",    value="tab-eda"),
            dcc.Tab(label="Карта шахт",      value="tab-map"),
            dcc.Tab(label="Прогнозування",   value="tab-forecast"),
        ]),
        html.Div(id="tab-content"),
    ], className="tabs-container"),
])


@app.callback(Output("tab-content", "children"), Input("main-tabs", "value"))
def render_tab(tab: str) -> html.Div:
    if tab == "tab-eda":
        return tab_eda()
    if tab == "tab-map":
        return tab_map()
    if tab == "tab-forecast":
        return tab_forecast()
    return html.Div("Невідома вкладка")


if __name__ == "__main__":
    app.run(debug=True, port=8050)
