"""Build the findings page and the Markdown report from one source (content.py + findings_stats.json).

Outputs
  docs/prediction-markets/{index.html,data.js}, docs/assets/plotly.min.js   the website
  captions/data/pm/page/prediction_markets.html                            the same page as one self-contained file
  captions/report/prediction_markets/README.md and img/*.png               static version (images: shots.py)
Usage: python captions/src/pm/page/build.py && python captions/src/pm/page/shots.py
"""
import json
import os
import sys

import pandas as pd
from markdown_it import MarkdownIt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import content

PM, REPORT, DOCS = "captions/data/pm", "captions/report/prediction_markets", "docs"
PAGE_URL = "https://alanloeng.github.io/nlp4css/prediction-markets/"
TERMS = ["Kalshi", "Kalshi, misheard spellings", "Polymarket", "“prediction market”",
         "PredictIt / Iowa Electronic Markets", "Robinhood (all mentions)"]
DAY_START_H = 4  # the broadcast day starts at 04:00 US Eastern, so late-night shows are not split


def values(S, H, M):
    w, sl, nk = S["words"], S["slot"], S["no_kalshi"]
    pm_min = H.groupby("cue").pm_context.first()
    return dict(
        any_ratio=S["any"]["ratio"], h_after=S["any"]["hours_per_minute_after"],
        h_before=S["any"]["hours_per_minute_before"], weeks_before=S["timing"]["days_before"] / 7,
        nov_level=S["timing"]["nov_vs_after"], slot_share=sl["share"], slot_in=sl["in_0930"],
        slot_all=sl["kalshi_minutes"], late_days=sl["weekdays_1330_late"][0], late_of=sl["weekdays_1330_late"][1],
        early_days=sl["weekdays_1330_early"][0], early_of=sl["weekdays_1330_early"][1],
        templated_kalshi=S["templated"]["kalshi"]["share"], templated_poly=S["templated"]["polymarket"]["share"],
        nk_ratio=nk["ratio"], nk_before=nk["before"], nk_after=nk["after"], nk_min_before=nk["minutes_before"],
        nk_free=nk["untemplated_share"], rh_share=nk["robinhood_ad_share"],
        bet_poly=w["polymarket"]["share"]["Betting, gambling"], bet_kalshi=w["kalshi"]["share"]["Betting, gambling"],
        odds_poly=w["polymarket"]["share"]["Odds, chance"], odds_kalshi=w["kalshi"]["share"]["Odds, chance"],
        dec_x=S["december"]["vs_after"], dec_templ=S["december"]["templated_share"],
        dec_vs_nov=S["december"]["vs_nov"], dec_ads=S["december"]["ads_share_of_gain"], dec_last=int(S["december"]["last_day"][-2:]),
        dec_n=S["december"]["dec"]["days"], dec_day=S["december"]["dec"]["per_day"], nov_day=S["december"]["nov"]["per_day"],
        dec_mis=S["december"]["dec"]["misheard_per_day"], nov_mis=S["december"]["nov"]["misheard_per_day"],
        dec_ins=S["december"]["dec"]["insider_ad_per_day"], nov_ins=S["december"]["nov"]["insider_ad_per_day"],
        legal_poly=w["polymarket"]["share"]["Regulation, legal action"],
        legal_kalshi=w["kalshi"]["share"]["Regulation, legal action"],
        bet_poly_nt=w["polymarket"]["nontemplated"]["Betting, gambling"],
        bet_kalshi_nt=w["kalshi"]["nontemplated"]["Betting, gambling"],
        n_poly=w["polymarket"]["contexts"], ins_ad=w["kalshi_insider_own_ad"], ins_all=w["kalshi_insider"],
        first=S["corpus"]["first"], last=S["corpus"]["last"], minutes=S["corpus"]["minutes"],
        programmes=S["corpus"]["programmes"], rh_all=len(pm_min), rh_pm=int(pm_min.sum()),
        wrong=int(((M.tier == "exact_filtered") & (M.rule != "K4_unidentified_ad")).sum()), k4=int((M.rule == "K4_unidentified_ad").sum()))


def page_data(M, H):
    C = pd.read_parquet("captions/data/corpus/cnn_union.parquet", columns=["id", "show", "wall", "norm"])
    ins = C.index[C.norm.str.contains("doesn't stand for insider", regex=False)]  # Kalshi's ad from 2026-11-24
    C["show"] = C["show"].fillna("(untitled)")
    C["words"] = C.pop("norm").str.count(" ") + 1
    et = C.wall.dt.tz_convert("America/New_York").dt.tz_localize(None)
    C["slot"] = ((et.dt.hour * 60 + et.dt.minute - DAY_START_H * 60) % 1440) // 15
    date = (et - pd.Timedelta(hours=DAY_START_H)).dt.normalize()
    C["day"] = (date - date.min()).dt.days
    C["prog"], C["show_i"] = pd.factorize(C.id)[0], pd.factorize(C.show)[0]
    g = C.groupby(["prog", "day", "slot", "show_i"], sort=True)
    C["row"] = g.ngroup()
    rows = g.agg(minutes=("words", "size"), words=("words", "sum")).reset_index()

    var = (M.seed == "kalshi") & (M.tier == "variant_confirmed") & M.rule.str.startswith("slot:")
    ev = [pd.DataFrame(dict(cue=M[var].cue, k=1, t=1))]  # fixed ad phrases, hence templated by construction
    for seed, k in [("kalshi", 0), ("polymarket", 2), ("prediction_market", 3), ("predictit", 4),
                    ("iowa_electronic_markets", 4)]:
        X = pd.read_parquet(f"{PM}/colloc/contexts_{seed}.parquet", columns=["id", "cue", "n_hits", "templated"])
        m = M[(M.seed == seed) & (M.tier == "exact")].sort_values(["id", "cue", "char_start"])
        ctx = X.loc[X.index.repeat(X.n_hits)]  # contexts are stored in programme and text order, like the mentions
        assert len(ctx) == len(m) and (ctx.id.to_numpy() == m.id.to_numpy()).all()
        assert (ctx.cue.to_numpy() <= m.cue.to_numpy()).all()
        ev.append(pd.DataFrame(dict(cue=m.cue.to_numpy(), k=k, t=ctx.templated.to_numpy().astype(int))))
    ev.append(pd.DataFrame(dict(cue=H.cue, k=5, t=H.templated.astype(int))))
    ev = pd.concat(ev).groupby(["cue", "k", "t"]).size()  # matches per minute, term and text type
    events = [[int(C.row[c]), int(c), int(k), int(t), int(n)] for (c, k, t), n in ev.items()]
    order = pd.Series([int(C.show_i[e[1]]) for e in events]).value_counts().index
    hm = H.groupby("cue").pm_context.first()
    note = (f"Robinhood is mainly a broker, and every mention is counted here. Only {hm.sum():,} of its {len(hm):,} minutes "
            f"({hm.mean():.0%}) also say prediction market, Kalshi, Polymarket or event contract. {H.templated.mean():.0%} of "
            "its mentions are templated text, mostly ads. A few mean Robin Hood the outlaw.")
    return dict(day0=str(date.min().date()), dow0=int(date.min().day_of_week), announced="2025-12-02", terms=TERMS,
                robinhoodNote=note, shows=[x.replace("_", " ") for x in C.show.drop_duplicates()],
                showOrder=[int(i) for i in order],
                insiderAd=[int(c) for c in ins],
                rows=[rows[c].tolist() for c in ["day", "slot", "show_i", "minutes", "words", "prog"]], events=events)


def markdown(v, fill):
    out = [f"# {content.HEADLINE}", "", fill(content.SUBLINE), "",
           f"**[Open the interactive version]({PAGE_URL})** to turn the charts, change every option and read exact values. "
           "This page is its static copy.", ""]
    for i, f in enumerate(content.FINDINGS, 1):
        out += [f"## {i}. {f['title']}", "", f"**{fill(f['number'])}.** {fill(f['body'])}", ""]
        for j, s in enumerate(f["steps"], 1):
            out += [f"![{s['alt']}](img/finding-{i}-{j}.png)", ""]
        out += [f"*Limit: {fill(f['limit'])}*", ""]
    out += ["## How we counted", ""] + [f"- **{k}.** {fill(t)}" for k, t in content.METHOD]
    out += ["", "## Files", "",
            "- [`tables/`](tables/): every count behind this page, plus the full collocation results. "
            "Monthly tables use UTC months, so they can differ from this page by a few minutes.",
            "- [`src/pm/`](../../src/pm/): code. Matching rules are in [`seeds.py`](../../src/pm/seeds.py); the text of this "
            "page is in [`page/content.py`](../../src/pm/page/content.py).", "",
            "Generated by `captions/src/pm/page/build.py`. Do not edit by hand.", ""]
    return "\n".join(out)


def main():
    S = json.load(open(f"{PM}/findings_stats.json"))
    M = pd.read_parquet(f"{PM}/mentions.parquet")
    H = pd.read_parquet(f"{PM}/robinhood_mentions.parquet")
    v = values(S, H, M)
    fill, md = (lambda s: s.format(**v)), MarkdownIt()
    html = lambda s: md.renderInline(fill(s))
    D = page_data(M, H)
    D["findings"] = [dict(number=fill(f["number"]), short=f["short"], title=f["title"], body=html(f["body"]),
                          limit=html(f["limit"]), steps=f["steps"]) for f in content.FINDINGS]
    D["words"] = {s: S["words"][s]["share"] for s in ("kalshi", "polymarket")}
    D["words"]["n"] = {s: S["words"][s]["contexts"] for s in ("kalshi", "polymarket")}
    data = "const DATA=" + json.dumps(D, separators=(",", ":"), ensure_ascii=False).replace("</", "<\\/") + ";"

    page = open(f"{HERE}/template.html", encoding="utf-8").read()
    for k, t in {"__HEADLINE__": content.HEADLINE, "__SUBLINE__": html(content.SUBLINE),
                 "__SPAN__": f"{v['first']} to {v['last']}",
                 "__METHOD__": "<dl>" + "".join(f"<dt>{k}</dt><dd>{html(t)}</dd>" for k, t in content.METHOD) + "</dl>"}.items():
        page = page.replace(k, t)
    from plotly.offline import get_plotlyjs
    os.makedirs(f"{DOCS}/prediction-markets", exist_ok=True); os.makedirs(f"{DOCS}/assets", exist_ok=True)
    os.makedirs(f"{PM}/page", exist_ok=True); os.makedirs(f"{REPORT}/img", exist_ok=True)

    def write(p, t):
        open(p, "w", encoding="utf-8").write(t)
    write(f"{DOCS}/assets/plotly.min.js", get_plotlyjs())
    write(f"{DOCS}/prediction-markets/data.js", data)
    write(f"{DOCS}/prediction-markets/index.html", page.replace(
        "__SCRIPTS__", '<script src="../assets/plotly.min.js"></script>\n<script src="data.js"></script>'))
    write(f"{PM}/page/prediction_markets.html", page.replace(
        "__SCRIPTS__", f"<script>{get_plotlyjs()}</script>\n<script>{data}</script>"))
    write(f"{REPORT}/README.md", markdown(v, fill))
    print(markdown(v, fill))


if __name__ == "__main__":
    main()
