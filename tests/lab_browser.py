import os
from pathlib import Path

from playwright.sync_api import sync_playwright

with sync_playwright() as pw:
    browser = pw.chromium.launch(
        executable_path=os.getenv("CHROMIUM_PATH"), args=["--no-sandbox"]
    )
    page = browser.new_page(viewport={"width": 1340, "height": 980}, offline=True)
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(Path("app/watch.html").resolve().as_uri())
    assert page.inner_text("#old") == "100.00%" and page.inner_text("#new") == "0.30%"
    if os.getenv("CAPTURE"):
        page.screenshot(path="docs/observatory.png", full_page=True)
    for k in range(8):
        page.select_option("#scenario", index=k)
        assert page.locator(".entry").count() == 4
        page.click("#restart")
        assert page.locator("circle").count() == 5
        page.locator("#slider").press("End")
        assert page.locator("circle").count() == 27
    page.set_viewport_size({"width": 360, "height": 820})
    assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
    assert not errors, errors
    browser.close()
    print("PASS: 8 scenarios, both slider endpoints, 360 px viewport")
