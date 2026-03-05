"""Automated screenshot capture for the Streamlit dashboard.

Assumes Streamlit app is already running (default: http://localhost:8501).
"""

from pathlib import Path
import time

from playwright.sync_api import sync_playwright

OUT_DIR = Path("assets/screenshots")
URL = "http://localhost:8501"

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Saving screenshots to:", OUT_DIR.resolve())
    print("Opening:", URL)

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": 900})

        page.goto(URL, wait_until="domcontentloaded", timeout=60_000)
        # Streamlit can take time to render components
        time.sleep(5)

        # wait for something that usually exists in your app
        # adjust the text to your app title if needed
        try:
            page.wait_for_timeout(2000)
        except Exception:
            pass

        # 1) Results (default tab)
        page.screenshot(path=str(OUT_DIR / "dashboard_results.png"), full_page=True)
        print("Wrote dashboard_results.png")

        # 2) Insights tab
        # try clicking tab by text
        try:
            page.get_by_role("tab", name="Insights").click(timeout=10_000)
            time.sleep(3)
            page.screenshot(path=str(OUT_DIR / "dashboard_insights.png"), full_page=True)
            print("Wrote dashboard_insights.png")
        except Exception as e:
            print("Could not click Insights tab:", e)

        # 3) Export tab
        try:
            page.get_by_role("tab", name="Export").click(timeout=10_000)
            time.sleep(3)
            page.screenshot(path=str(OUT_DIR / "export_bundle.png"), full_page=True)
            print("Wrote export_bundle.png")
        except Exception as e:
            print("Could not click Export tab:", e)

        browser.close()

if __name__ == "__main__":
    main()