"""Take 4 screenshots of the coal forecasting app."""
from playwright.sync_api import sync_playwright
import time

OUT = r"c:\diploma_project\coal_forecasting_app"
URL = "http://localhost:8050"

with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)
    page = browser.new_page(viewport={"width": 1280, "height": 900})

    # ------------------------------------------------------------------ #
    # 1. EDA tab (default)
    # ------------------------------------------------------------------ #
    print("Loading EDA tab...")
    page.goto(URL, wait_until="networkidle", timeout=30000)
    page.wait_for_selector(".kpi-card", timeout=15000)
    # Make sure EDA tab is active
    page.click('text="EDA / Аналіз"')
    page.wait_for_load_state("networkidle")
    time.sleep(2)
    page.screenshot(path=f"{OUT}/screenshot_1_eda.png", full_page=True)
    print("  saved screenshot_1_eda.png")

    # ------------------------------------------------------------------ #
    # 2. Map tab — slider at 2021
    # ------------------------------------------------------------------ #
    print("Loading Map tab...")
    page.click('text="Карта шахт"')
    page.wait_for_selector("#map-graph", timeout=15000)
    time.sleep(3)  # wait for map tiles
    page.screenshot(path=f"{OUT}/screenshot_2_map.png", full_page=True)
    print("  saved screenshot_2_map.png")

    # ------------------------------------------------------------------ #
    # 3. Map tab — click a free mine
    # ------------------------------------------------------------------ #
    print("Clicking a free mine on the map...")
    # The map is a Plotly Scattermap — click roughly in the Donbas area
    # Free mines (blue) are in eastern Ukraine around lat~48, lon~37-38
    map_el = page.locator("#map-graph")
    box = map_el.bounding_box()
    # Try clicking near center-right of map (Donetsk region)
    page.mouse.click(box["x"] + box["width"] * 0.62, box["y"] + box["height"] * 0.48)
    time.sleep(3)
    # Check if panel appeared
    panel = page.locator("#mine-forecast-panel")
    panel_visible = panel.is_visible()
    print(f"  forecast panel visible: {panel_visible}")
    if not panel_visible:
        # Try a few more spots
        for fx, fy in [(0.55, 0.45), (0.65, 0.52), (0.58, 0.40), (0.70, 0.48)]:
            page.mouse.click(box["x"] + box["width"] * fx, box["y"] + box["height"] * fy)
            time.sleep(2)
            if panel.is_visible():
                print(f"  found mine at ({fx}, {fy})")
                break
    time.sleep(2)
    page.screenshot(path=f"{OUT}/screenshot_3_mine_forecast.png", full_page=True)
    print("  saved screenshot_3_mine_forecast.png")

    # ------------------------------------------------------------------ #
    # 4. Forecasting tab
    # ------------------------------------------------------------------ #
    print("Loading Forecasting tab...")
    page.click('text="Прогнозування"')
    page.wait_for_load_state("networkidle")
    time.sleep(3)
    page.screenshot(path=f"{OUT}/screenshot_4_forecasting.png", full_page=True)
    print("  saved screenshot_4_forecasting.png")

    browser.close()
    print("Done.")
