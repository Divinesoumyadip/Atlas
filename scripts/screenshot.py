"""Drive the running app in a real browser and save screenshots. Needs Chromium.

usage: screenshot.py <base url> <out dir> <chromium path> <teacher token>
"""

import sys

from playwright.sync_api import sync_playwright


def main() -> None:
    url, out, chrome, token = sys.argv[1:5]
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=chrome)
        for name, width in (("phone", 360), ("desktop", 1100)):
            page = browser.new_page(viewport={"width": width, "height": 800})
            errors: list[str] = []
            page.on("pageerror", lambda e: errors.append(str(e)))  # noqa: B023
            page.goto(url)
            page.fill("#student", f"demo{width}")
            page.click("#next")
            page.wait_for_function("document.querySelector('#question').textContent.includes('=')")
            question = page.inner_text("#question").removeprefix("Solve ")
            page.fill("#lines", f"{question}\nx=99")
            page.click("#check")
            page.wait_for_selector("#marks li.wrong")
            page.fill("#q", "why does the inequality sign turn around")
            page.click("#ask button")
            page.wait_for_selector("#source details")
            page.fill("#token", token)
            page.click("#token-form button")
            page.wait_for_selector("#class tbody tr")
            overflow = page.evaluate("document.documentElement.scrollWidth - innerWidth")
            page.screenshot(path=f"{out}/{name}.png", full_page=True)
            print(name, "horizontal overflow:", overflow, "errors:", errors)
        browser.close()


if __name__ == "__main__":
    main()
