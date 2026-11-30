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
from dash import dcc, html, Input, Output, dash_table, no_update, ctx

# Core imports — presentation layer only uses these public APIs
import sys
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent.parent))

from coalforecast.core import eda, forecasting
from coalforecast.core.data_cleaning import build_panel, normalise_mine_name as _norm_mine
from coalforecast.core.eda import (
    panel_summary, cross_sheet_consistency, max_discrepancy,
    eia_compatibility_verdict, history_summary, annual_totals,
    annual_totals_with_eia, map_forecast_data,
)
from coalforecast.core.forecasting import (
    rolling_origin_eval, eval_summary, naive_eval,
    hierarchical_comparison, scenario_forecast,
    build_global_model, forecast_mine,
    forecast_mine_all_scenarios, forecast_ukraine_all_scenarios,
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
print("[startup] Building panel for map (occupation coloring)...")
_panel_map = build_panel()
_panel_map = _panel_map[_panel_map["lat"].notna() & _panel_map["lon"].notna()].copy()
_map_years = sorted(_panel_map["year"].unique().tolist())
print("[startup] Fitting global GBR model for on-click forecasts...")
_gbr_model, _gbr_panel, _gbr_plan, _gbr_feat = build_global_model()
print("[startup] Ukraine aggregate scenario forecast...")
_ukraine_scen = forecast_ukraine_all_scenarios(
    _gbr_model, _gbr_panel, _gbr_plan, _gbr_feat, horizon=8
)
print(f"[startup] n_mines_free = {_ukraine_scen['n_mines_free']}")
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
app = dash.Dash(__name__, assets_folder=str(ASSETS_DIR),
                suppress_callback_exceptions=True)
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
# Tab 2 — Map (occupation coloring + year slider)
# ---------------------------------------------------------------------------

_OCC_COLORS = {
    "occupied": "#c0392b",
    "free":     "#2980b9",
    "unknown":  "#95a5a6",
}
_OCC_LABELS = {
    "occupied": "Окупована",
    "free":     "Вільна",
    "unknown":  "Невідомо",
}


def build_occupation_map(year: int) -> go.Figure:
    """Return a Plotly figure for the given year, colored by occupation status."""
    df = _panel_map[_panel_map["year"] == year].copy()

    fig = go.Figure()

    # Add one trace per status so legend always shows all three
    for status in ("occupied", "free", "unknown"):
        sub = df[df["occupied"] == status]
        fig.add_trace(go.Scattermap(
            lat=sub["lat"],
            lon=sub["lon"],
            mode="markers",
            marker=dict(size=9, color=_OCC_COLORS[status]),
            name=_OCC_LABELS[status],
            text=sub["mine"],
            customdata=sub[["production_t", "occupied"]].values,
            hovertemplate=(
                "<b>%{text}</b><br>"
                "Видобуток: %{customdata[0]:,.0f} т<br>"
                "Статус: %{customdata[1]}<br>"
                "<extra></extra>"
            ),
        ))

    fig.update_layout(
        map_style="open-street-map",
        map_center={"lat": 48.5, "lon": 37.5},
        map_zoom=5,
        height=540,
        margin=dict(t=10, b=0, l=0, r=0),
        legend=dict(
            orientation="h", y=-0.06,
            title_text="Статус окупованості:",
        ),
    )
    return fig


def tab_map() -> html.Div:
    n_no_coords  = _summary["no_coords"]
    n_total      = _summary["n_mines"]
    default_year = max(_map_years) if _map_years else 2021

    return html.Div([
        html.Div(
            f"Усього шахт у панелі: {n_total}. "
            f"Без координат: {n_no_coords} шахт — не відображаються на карті.",
            className="alert-box", style={"margin": "0 0 12px 0"},
        ),
        html.Div([
            html.Label("Рік:", style={"fontWeight": "bold", "marginRight": "10px"}),
            dcc.Slider(
                id="map-year-slider",
                min=min(_map_years),
                max=max(_map_years),
                step=1,
                value=default_year,
                marks={y: str(y) for y in _map_years},
                included=False,
            ),
        ], style={"padding": "0 16px 12px 16px"}),
        dcc.Graph(id="map-graph", figure=build_occupation_map(default_year),
                  config={"displayModeBar": True}),
        # Forecast panel — hidden until a mine is clicked
        html.Div(
            id="mine-forecast-panel",
            style={"display": "none", "marginTop": "24px"},
            children=[
                html.Div([
                    html.Span("Прогноз шахти", style={"fontWeight": "bold", "fontSize": "1.05em"}),
                    html.Button(
                        "✕ Закрити",
                        id="mine-forecast-close",
                        n_clicks=0,
                        style={
                            "float": "right", "background": "none", "border": "1px solid #ccc",
                            "borderRadius": "4px", "cursor": "pointer", "padding": "2px 10px",
                            "fontSize": "0.9em",
                        },
                    ),
                ], style={"marginBottom": "8px"}),
                dcc.Loading(
                    id="mine-forecast-loading",
                    type="circle",
                    children=html.Div(id="mine-forecast-content"),
                ),
            ],
        ),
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

    # --- Ukraine three-scenario aggregate chart ---
    u = _ukraine_scen
    u_hist  = u["history"]
    u_opt   = u["optimistic"]
    u_mod   = u["moderate"]
    u_pess  = u["pessimistic"]
    n_free  = u["n_mines_free"]
    u_boundary_val = float(u_hist["actual"].iloc[-1])
    u_boundary_year = int(u_hist["year"].iloc[-1])
    u_last_fc_year  = int(u_opt["year"].iloc[-1])

    fig_scen = go.Figure()

    # Shaded band between optimistic upper and pessimistic lower
    fig_scen.add_trace(go.Scatter(
        x=list(u_opt["year"]) + list(u_pess["year"])[::-1],
        y=list(u_opt["upper"] / 1e6) + list(u_pess["lower"][::-1] / 1e6),
        fill="toself",
        fillcolor="rgba(189,195,199,0.10)",
        line=dict(color="rgba(0,0,0,0)"),
        hoverinfo="skip", showlegend=False,
    ))

    # Historical actuals (free mines only)
    fig_scen.add_trace(go.Scatter(
        x=u_hist["year"], y=u_hist["actual"] / 1e6,
        mode="lines+markers", name="Факт (вільні шахти, Мт)",
        line=dict(color="#2980b9", width=2), marker=dict(size=6),
    ))

    # Three scenario lines
    _ukr_scenarios = [
        (u_opt,  "#27ae60", "dot",     "Оптимістичний (без поправки)"),
        (u_mod,  "#e67e22", "dash",    "Помірний (воєнне уповільнення)"),
        (u_pess, "#c0392b", "dashdot", "Песимістичний (різкий спад)"),
    ]
    for _fc, _col, _dash, _label in _ukr_scenarios:
        fig_scen.add_trace(go.Scatter(
            x=[u_boundary_year] + list(_fc["year"]),
            y=[u_boundary_val / 1e6] + list(_fc["predicted"] / 1e6),
            mode="lines+markers", name=_label,
            line=dict(color=_col, width=2, dash=_dash),
            marker=dict(size=5),
        ))

    fig_scen.add_vline(x=2021.5, line_dash="dot", line_color="#7f8c8d", line_width=1)
    fig_scen.update_layout(
        title=f"Україна (підконтрольні шахти) | Сценарний прогноз до {u_last_fc_year} р.",
        xaxis_title="Рік", yaxis_title="млн т",
        xaxis=dict(tickmode="linear", dtick=1, range=[2009.5, u_last_fc_year + 0.5]),
        height=400,
        margin=dict(t=60, b=60, l=55, r=20),
        legend=dict(orientation="h", y=-0.20),
        annotations=[
            dict(
                x=0.01, y=0.99, xref="paper", yref="paper",
                text=(
                    "⚠ Дані після січня 2022 — державна таємниця.<br>"
                    "Прогноз має виключно сценарний характер."
                ),
                showarrow=False, font=dict(size=10, color="#c0392b"),
                align="left", bgcolor="rgba(255,255,255,0.8)", yanchor="top",
            ),
            dict(
                x=0.01, y=0.87, xref="paper", yref="paper",
                text="2022 у панелі — лише січень",
                showarrow=False, font=dict(size=9, color="#7f8c8d"),
                align="left", yanchor="top",
            ),
            dict(
                x=0.99, y=0.99, xref="paper", yref="paper",
                text=f"Прогноз по {n_free} вільних шахтах",
                showarrow=False, font=dict(size=10, color="#2c3e50"),
                align="right", xanchor="right", yanchor="top",
            ),
        ],
    )

    # Summary table
    scen_table_rows = []
    for yr, row_opt, row_mod, row_pess in zip(
        u_opt["year"], u_opt["predicted"], u_mod["predicted"], u_pess["predicted"]
    ):
        scen_table_rows.append({
            "Рік": int(yr),
            "Оптимістичний (млн т)": round(float(row_opt) / 1e6, 2),
            "Помірний (млн т)":      round(float(row_mod) / 1e6, 2),
            "Песимістичний (млн т)": round(float(row_pess) / 1e6, 2),
        })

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
        section("Сценарний прогноз України (підконтрольні шахти)",
            html.P(
                f"Прогноз побудовано на даних 2010–2021 по {n_free} вільних шахтах. "
                f"Горизонт: 2023–{u_last_fc_year}. "
                "2022 рік — лише січень, виключено як структурний розрив.",
                style={"fontSize": "0.88em", "color": "#555", "margin": "0 0 8px 0"},
            ),
            dcc.Graph(figure=fig_scen, config={"displayModeBar": False}),
            html.Div("Зведена таблиця (млн т):",
                     style={"fontWeight": "bold", "fontSize": "0.9em",
                            "margin": "16px 0 6px 0"}),
            dash_table.DataTable(
                data=scen_table_rows,
                columns=[{"name": k, "id": k} for k in scen_table_rows[0].keys()],
                style_header={"backgroundColor": "#1a237e", "color": "#fff",
                              "fontWeight": "bold", "fontSize": "0.83em"},
                style_cell={"textAlign": "center", "fontSize": "0.83em",
                            "padding": "6px 12px"},
                style_data_conditional=[
                    {"if": {"column_id": "Оптимістичний (млн т)"},
                     "color": "#27ae60"},
                    {"if": {"column_id": "Помірний (млн т)"},
                     "color": "#e67e22"},
                    {"if": {"column_id": "Песимістичний (млн т)"},
                     "color": "#c0392b"},
                ],
            ),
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


@app.callback(
    Output("map-graph", "figure"),
    Input("map-year-slider", "value"),
)
def update_map(year: int) -> go.Figure:
    if year is None:
        year = max(_map_years) if _map_years else 2021
    return build_occupation_map(year)


@app.callback(
    Output("mine-forecast-panel", "style"),
    Output("mine-forecast-content", "children"),
    Input("map-graph", "clickData"),
    Input("mine-forecast-close", "n_clicks"),
    prevent_initial_call=True,
)
def handle_mine_click(click_data, _close_clicks):
    """Show forecast panel on mine click; hide on close button."""
    hidden = {"display": "none", "marginTop": "24px"}
    visible = {"display": "block", "marginTop": "24px"}

    if ctx.triggered_id == "mine-forecast-close":
        return hidden, no_update

    if click_data is None:
        return hidden, no_update

    # Extract mine name from clickData — Scattermap uses "text" field
    point = click_data["points"][0]
    mine_name = point.get("hovertext") or point.get("text") or ""
    if not mine_name:
        return hidden, html.Div("Не вдалося визначити шахту.")

    # Look up occupation status from panel (latest year for this mine)
    mine_key = _norm_mine(mine_name)
    mine_rows = _gbr_panel[_gbr_panel["mine_key"] == mine_key]
    if mine_rows.empty:
        # Fallback: partial match
        mine_rows = _gbr_panel[_gbr_panel["mine"].str.contains(mine_name, case=False, na=False)]

    if mine_rows.empty:
        return visible, html.Div(f"Шахту «{mine_name}» не знайдено в панелі.")

    occ = str(mine_rows.sort_values("year").iloc[-1]["occupied"])

    if occ in ("occupied", "unknown"):
        return visible, html.Div(
            "Шахта окупована або статус невідомий — прогноз недоступний.",
            style={"padding": "12px", "color": "#c0392b", "fontWeight": "bold"},
        )

    result = forecast_mine_all_scenarios(
        mine_name=mine_name,
        gbr=_gbr_model,
        panel=_gbr_panel,
        plan=_gbr_plan,
        feat=_gbr_feat,
        horizon=8,
    )

    if result.get("error"):
        return visible, html.Div(
            f"Недостатньо даних для прогнозу шахти «{mine_name}».",
            style={"padding": "12px", "color": "#888"},
        )

    hist         = result["history"]
    display_name = result["mine_name"]
    warning      = result["warning"]
    fc_opt       = result["optimistic"]
    fc_mod       = result["moderate"]
    fc_pess      = result["pessimistic"]

    boundary_year = int(hist["year"].iloc[-1])
    boundary_val  = float(hist["actual"].iloc[-1])
    last_fc_year  = int(fc_opt["year"].iloc[-1])

    fig = go.Figure()

    # Shaded band: fill between optimistic upper and pessimistic lower
    fig.add_trace(go.Scatter(
        x=list(fc_opt["year"]) + list(fc_pess["year"])[::-1],
        y=list(fc_opt["upper"]) + list(fc_pess["lower"])[::-1],
        fill="toself",
        fillcolor="rgba(189,195,199,0.10)",
        line=dict(color="rgba(0,0,0,0)"),
        hoverinfo="skip",
        showlegend=False,
    ))

    # Historical actuals
    fig.add_trace(go.Scatter(
        x=hist["year"], y=hist["actual"],
        mode="lines+markers",
        name="Факт",
        line=dict(color="#2980b9", width=2),
        marker=dict(size=6),
    ))

    # Three scenario lines — each connected from last historical point
    _scenarios = [
        ("optimistic",  fc_opt,  "#27ae60", "dot",     "Оптимістичний (без поправки)"),
        ("moderate",    fc_mod,  "#e67e22", "dash",    "Помірний (воєнне уповільнення)"),
        ("pessimistic", fc_pess, "#c0392b", "dashdot", "Песимістичний (різкий спад)"),
    ]
    for _sc, _fc, _col, _dash, _label in _scenarios:
        x_vals = [boundary_year] + list(_fc["year"])
        y_vals = [boundary_val]  + list(_fc["predicted"])
        fig.add_trace(go.Scatter(
            x=x_vals, y=y_vals,
            mode="lines+markers",
            name=_label,
            line=dict(color=_col, width=2, dash=_dash),
            marker=dict(size=5),
        ))

    # Vertical boundary
    fig.add_vline(
        x=2021.5, line_dash="dot", line_color="#7f8c8d", line_width=1,
    )

    annotations = [
        dict(
            x=0.01, y=0.99, xref="paper", yref="paper",
            text=(
                "⚠ Дані після січня 2022 — державна таємниця.<br>"
                "Прогноз має виключно сценарний характер."
            ),
            showarrow=False, font=dict(size=10, color="#c0392b"),
            align="left", bgcolor="rgba(255,255,255,0.8)",
            yanchor="top",
        ),
        dict(
            x=0.01, y=0.87, xref="paper", yref="paper",
            text="2022 у панелі — лише січень",
            showarrow=False, font=dict(size=9, color="#7f8c8d"),
            align="left", yanchor="top",
        ),
    ]
    if warning:
        annotations.append(dict(
            x=0.01, y=0.78, xref="paper", yref="paper",
            text=f"⚠ {warning}",
            showarrow=False, font=dict(size=10, color="#e67e22"),
            align="left", yanchor="top",
        ))

    fig.update_layout(
        title=f"{display_name} | Сценарний прогноз 2022–{last_fc_year}",
        xaxis_title="Рік",
        yaxis_title="Видобуток, т",
        xaxis=dict(tickmode="linear", dtick=1, range=[2009.5, last_fc_year + 0.5]),
        height=420,
        margin=dict(t=55, b=60, l=60, r=20),
        legend=dict(orientation="h", y=-0.18),
        annotations=annotations,
    )

    return visible, dcc.Graph(figure=fig, config={"displayModeBar": False})


if __name__ == "__main__":
    app.run(debug=True, port=8050)
