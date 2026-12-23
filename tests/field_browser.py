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
    page.goto(Path("results/field.html").resolve().as_uri())
    for group in ["all", "ob", "tt", "ss", "RE1", "RE2", "RE3"]:
        page.select_option("#app", group)
        for metric in ("top1", "top3", "mrr"):
            page.select_option("#metric", metric)
            assert page.locator("#real strong").count() == 3
            assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
    for group in ["stable", "abrupt", "recurring", "fast", "contaminated"]:
        page.select_option("#kind", group)
        for metric in ("early", "cost", "accuracy"):
            page.select_option("#measure", metric)
            assert page.locator("#sim strong").count() == 5
            assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
    for rule in [
        "all",
        "agreement",
        "triple",
        "margin_0.1",
        "margin_0.25",
        "margin_0.5",
    ]:
        page.select_option("#rule", rule)
        assert "mistakes" in page.inner_text("#reviews")
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
    assert page.locator("#checks strong").count() == 6
    assert not errors and "62.20%" in page.inner_text("#sim")
    browser.close()
    print("PASS: 21 RCA 6 review and 15 streaming views at 360 px offline")
