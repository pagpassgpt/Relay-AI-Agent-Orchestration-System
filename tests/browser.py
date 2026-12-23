"""Run with Playwright and Chromium against a disposable, running rules stack."""

import os
import shutil
from pathlib import Path

from playwright.sync_api import sync_playwright

with sync_playwright() as pw:
    browser = pw.chromium.launch(
        executable_path=os.getenv("CHROMIUM_PATH") or shutil.which("chromium"),
        args=["--no-sandbox"],
    )
    page = browser.new_page(viewport={"width": 1400, "height": 1050})
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.set_default_timeout(90000)
    page.goto(os.environ["STACK_URL"])
    page.fill("#token", os.environ["RELAY_TOKEN"])
    page.click("#start button")
    page.wait_for_selector("#human:visible")
    assert "rollback review" in page.inner_text("#result")
    assert page.locator(".card").count() == 3
    if os.getenv("CAPTURE"):
        page.evaluate("document.querySelector('#token').value=''")
        page.screenshot(path=str(Path("docs") / "desk.png"), full_page=True)
        page.fill("#token", os.environ["RELAY_TOKEN"])
    page.fill("[name=note]", "Check the canary against the last stable version.")
    page.fill("#reviewer", os.environ["REVIEW_TOKEN"])
    page.click("#resolve button")
    page.get_by_text("Human decision", exact=True).wait_for()
    page.wait_for_function("document.querySelector('#human').hidden")
    page.set_viewport_size({"width": 390, "height": 850})
    page.select_option("#example", index=1)
    page.click("#start button")
    page.get_by_text("monitor", exact=True).first.wait_for()
    if os.getenv("RELAY_PROBE_BUDGET"):
        page.locator("#result h3").filter(has_text="Evidence budget").wait_for()
    assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
    assert not page.inner_text("#err") and not errors, errors
    print(
        "PASS: desktop review, decision persistence, mobile monitor and overflow checks"
    )
    page.select_option("#example", index=3)
    page.click("#start button")
    page.wait_for_selector("#human:visible")
    assert page.locator(".card").count() == (
        3 if os.getenv("RELAY_PROBE_BUDGET") else 4
    )
    assert "20.00%" in page.inner_text("#result")
    assert not errors
    print("PASS: interactive canary investigation")
    browser.close()
