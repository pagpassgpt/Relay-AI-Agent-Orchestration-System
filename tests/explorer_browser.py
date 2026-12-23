import os
from pathlib import Path

from playwright.sync_api import sync_playwright

with sync_playwright() as p:
    browser = p.chromium.launch(
        executable_path=os.getenv("CHROMIUM_PATH"), args=["--no-sandbox"]
    )
    page = browser.new_page(offline=True, viewport={"width": 360, "height": 780})
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(Path("results/explorer.html").resolve().as_uri())
    for k, expected in [
        ("iid", "79.86%"),
        ("known_shift", "70.54%"),
        ("reverse", "27.29%"),
    ]:
        page.select_option("#domain", k)
        for t in ["0.5", "0.7", "0.8", "0.9", "0.95"]:
            page.select_option("#t", t)
            assert expected in page.inner_text("#bars"), (
                k,
                page.inner_text("#bars"),
                errors,
            )
            assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
    assert not errors and "51 text" in page.inner_text("#bgl")
    print("PASS: 15 domain and review settings, 360px offline")
    browser.close()
