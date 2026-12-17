"""Photograph every finding view for the Markdown report, and check the page against findings_stats.json.

The page recounts everything in the browser from the embedded data. Each finding's view must give the same numbers as
findings_stats.py, which counts directly from the corpus; otherwise this script stops.
Usage: python captions/src/pm/page/shots.py   (needs playwright with chromium)
"""
import json
import os
import sys

from playwright.sync_api import sync_playwright

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from content import FINDINGS

S = json.load(open("captions/data/pm/findings_stats.json"))
PAGE = "file://" + os.path.abspath("docs/prediction-markets/index.html")
OUT = "captions/report/prediction_markets/img"
COUNT = """(o) => {const R = count({...BASE, ...o}, o.terms, o.mode || 'trend');
  return {hits: R.hits, matches: R.matches, H: [...R.H], M: [...R.M]}}"""


def check(page):
    def get(**o):
        return page.evaluate(COUNT, o)
    both, every, post = [0, 1], [0, 1, 2, 3, 4], {"from": "2025-12-02"}
    tot = S["totals"]
    for i, k in enumerate(["kalshi", "misheard", "polymarket", "prediction_market"]):
        r = get(terms=[i])
        assert (r["matches"], r["hits"]) == (tot[k]["matches"], tot[k]["minutes"]), (k, r["matches"], r["hits"], tot[k])
    near = lambda a, b, what: (print(f"  {what}: page {a:.4g}, stats {b:.4g}"), abs(a - b) <= 1e-9 * max(b, 1) or sys.exit(
        f"MISMATCH {what}"))
    year = {"from": "2025-12-01", "to": "2026-11-30"}
    prev = {"from": "2024-12-01", "to": "2025-11-30"}
    rate = lambda r: r["hits"] / sum(r["M"]) * 6e4
    near(rate(get(terms=every, **year)), S["any"]["after"], "any term, year after")
    near(rate(get(terms=every, **prev)), S["any"]["before"], "any term, year before")
    near(rate(get(terms=every, kal="0", **year)), S["no_kalshi"]["after"], "without Kalshi, year after")
    near(rate(get(terms=every, kal="0", **prev)), S["no_kalshi"]["before"], "without Kalshi, year before")
    r = get(terms=both, mode="day", **post)
    near(r["hits"], S["slot"]["kalshi_minutes"], "Kalshi minutes since the announcement")
    near(r["H"][11], S["slot"]["in_0930"], "of these at 09:30-10:00")
    near(get(terms=both, kind="1", **post)["hits"], S["templated"]["kalshi"]["templated"], "templated Kalshi minutes")
    near(get(terms=[2], kind="1", **post)["hits"], S["templated"]["polymarket"]["templated"], "templated Polymarket minutes")
    dec = {"from": "2026-12-01"}
    days = S["december"]["dec"]["days"]
    near(get(terms=both, **dec)["hits"], S["december"]["dec"]["per_day"] * days, "Kalshi minutes in December")
    near(sum(get(terms=both, part=p, **dec)["hits"] for p in ("mis", "ins")), S["december"]["dec"]["ads_per_day"] * days,
         "of these with one of the two ads")
    print("page and statistics agree")


def main():
    os.makedirs(OUT, exist_ok=True)
    with sync_playwright() as p:
        b = p.chromium.launch(args=["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
        page = b.new_page(viewport=dict(width=1500, height=720), device_scale_factor=1.5)
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(PAGE)
        page.wait_for_function("window.READY > 0")
        check(page)
        page.click("#slim")
        for i, f in enumerate(FINDINGS, 1):
            for j, s in enumerate(f["steps"], 1):
                page.evaluate("([i, j]) => {window.READY = 0; go(i, j)}", [i - 1, j - 1])
                page.wait_for_function("window.READY > 0")
                page.add_style_tag(content=".modebar{display:none!important}")
                page.wait_for_timeout(900 if s["view"] == "3d" else 250)
                page.locator("#plot").screenshot(path=f"{OUT}/finding-{i}-{j}.png")
        assert not errors, errors
        b.close()


if __name__ == "__main__":
    main()
