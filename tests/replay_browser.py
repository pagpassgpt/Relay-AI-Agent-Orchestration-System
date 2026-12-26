"""Exercise every archived graph output in an offline Chromium context."""

import json
import os
from pathlib import Path

from playwright.sync_api import sync_playwright

with sync_playwright() as pw:
    browser = pw.chromium.launch(
        executable_path=os.getenv("CHROMIUM_PATH"), args=["--no-sandbox"]
    )
    page = browser.new_page(viewport={"width": 1380, "height": 980}, offline=True)
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(Path("app/replay.html").resolve().as_uri())
    assert page.inner_text("#decision") == "Review rollback"
    assert page.inner_text("#rate") == "1.50%"
    if os.getenv("CAPTURE"):
        page.screenshot(path="docs/lab.png", full_page=True)
    for case in range(4):
        page.select_option("#case", index=case)
        for fault in [False, True]:
            if fault:
                page.click("#fault")
            for cohorts in [False, True]:
                page.click("#full" if cohorts else "#base")
                row = json.loads(page.text_content("#raw"))
                assert len(row["report"]["results"]) == 3 + int(cohorts)
                assert ("canary_errors" in row["input"]) == cohorts
                assert (
                    any("lookup failed" in m for m in row["report"]["reasons"]) == fault
                )
                if fault:
                    assert row["report"]["status"] == "review"
        page.click("#fault")
    page.set_viewport_size({"width": 375, "height": 812})
    assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
    assert not errors, errors
    browser.close()
    print("PASS: 16 offline replays and 375px viewport")
