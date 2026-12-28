"""Drives the guided demo in a real browser and fails on any page error or HTTP error.

    pip install playwright && playwright install chromium
    python e2e/walkthrough.py http://localhost:8000
"""

import re
import sys

from playwright.sync_api import sync_playwright

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000"
problems: list[str] = []

with sync_playwright() as p:
    browser = p.chromium.launch()
    page = browser.new_page(viewport={"width": 1440, "height": 900})
    page.set_default_timeout(20_000)
    page.on("pageerror", lambda e: problems.append(f"page error: {e}"))
    page.on("console", lambda m: problems.append(f"console: {m.text}") if m.type == "error" else None)
    page.on("response", lambda r: problems.append(f"{r.status} {r.url}") if r.status >= 400 else None)

    def click(name: str, timeout: int = 20_000) -> None:
        page.get_by_role("button", name=name).click(timeout=timeout)

    page.goto(BASE)
    page.get_by_text("held up after correction").wait_for()
    for step in ("Take the guided demo", "Load it", "Apply the fixes", "Show the patterns", "Start training"):
        click(step)
    click("Open the results", 120_000)
    page.get_by_text("Choose a cut-off").wait_for()
    page.get_by_role("tab", name="What it learned").click()
    page.get_by_text("Which columns it relies on").wait_for()
    click("Open the predictor")
    page.get_by_text("Describe one row").wait_for()
    click("Ask it to explain")
    page.get_by_text("Evidence:").wait_for()
    click("Go to the overview")

    page.get_by_role("link", name="Visualize").click()
    for kind in ("scatter", "box", "bar", "line", "histogram"):
        page.locator("main select").first.select_option(kind)
        page.wait_for_timeout(500)
        page.locator("main figure").first.wait_for()
    page.get_by_role("tab", name="Correlation matrix").click()
    page.get_by_text("Pick a cell").wait_for()
    page.get_by_role("link", name="ML Studio").click()
    page.get_by_role("tab", name="Find groups").click()
    click("Find groups")
    page.get_by_text(re.compile(r"\d groups found")).wait_for(timeout=60_000)
    browser.close()

print("\n".join(problems) or "Walkthrough passed")
sys.exit(bool(problems))
