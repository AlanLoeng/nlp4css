"""Every number quoted on the findings page, computed from the corpus and the mention tables.

Definitions used on the whole page
  Kalshi      exact hits plus misheard spellings confirmed by a fixed ad phrase (tier variant_confirmed, rule slot:*)
  any term    Kalshi as above, Polymarket, "prediction market", PredictIt, Iowa Electronic Markets (exact hits)
  before      2024-12 to 2025-11; after = 2025-12 to 2026-11 (12 calendar months each)
  days        broadcast days: 04:00 to 04:00 US Eastern, as on the page
  rate        minutes with a match per 1,000 captioned hours
Output: captions/data/pm/findings_stats.json
Usage: python captions/src/pm/findings_stats.py
"""
import json

import pandas as pd

PM = "captions/data/pm"
BEFORE, AFTER = ("2024-12", "2025-11"), ("2025-12", "2026-11")
ANNOUNCED = "2025-12-02"
SECOND_SLOT = "2026-11-24"
# Word groups for finding 6, searched in the +-30-token context of each mention (the term itself is masked).
WORDS = {"Odds, chance": r"\bodds\b|\bchances?\b", "“Brought to you by”": r"\bbrought to you by\b",
         "Betting, gambling": r"\bbet(?:s|ting|tors?)?\b|\bgambl\w+|\bwager\w*", "Insider (trading)": r"\binsiders?\b",
         "Regulation, legal action": r"\bcftc\b|\bregulat\w+|\blawsuits?\b|\bindict\w*|\bcharged\b"}


def main():
    C = pd.read_parquet("captions/data/corpus/cnn_union.parquet", columns=["id", "show", "wall", "norm"])
    M = pd.read_parquet(f"{PM}/mentions.parquet")
    M["kind"] = None
    M.loc[M.tier == "exact", "kind"] = M.seed
    M.loc[(M.seed == "kalshi") & (M.tier == "variant_confirmed") & M.rule.str.startswith("slot:"), "kind"] = "misheard"
    M = M[M.kind.notna()]
    K = set(M[M.kind.isin(["kalshi", "misheard"])].cue)
    A = set(M.cue)
    et = C.wall.dt.tz_convert("America/New_York").dt.tz_localize(None)
    bday = (et - pd.Timedelta(hours=4)).dt.normalize()
    C["month"] = bday.dt.strftime("%Y-%m")
    hours = C.groupby("month").size() / 60
    S = {}

    def minutes(cues, p):
        m = C.month.loc[sorted(cues)]
        return int(m.between(*p).sum())

    def rate(cues, p):
        return minutes(cues, p) / hours.loc[p[0]:p[1]].sum() * 1000

    S["corpus"] = dict(minutes=len(C), programmes=int(C.id.nunique()), first=str(C.wall.min().date()),
                       last=str(C.wall.max().date()))
    S["totals"] = {k: dict(matches=int(len(g)), minutes=int(g.cue.nunique())) for k, g in M.groupby("kind")}
    # 1, 5: level before and after
    for name, cues in dict(any=A, kalshi=K, no_kalshi=A - K).items():
        b, a = rate(cues, BEFORE), rate(cues, AFTER)
        S[name] = dict(before=b, after=a, ratio=a / b, minutes_before=minutes(cues, BEFORE),
                       minutes_after=minutes(cues, AFTER), hours_per_minute_before=1000 / b, hours_per_minute_after=1000 / a)
    S["any"]["rate_2023_01_2025_08"] = rate(A, ("2023-01", "2025-08"))
    # 2: timing
    first = et.loc[sorted(K)].min()
    S["timing"] = dict(first_kalshi=str(first), days_before=(pd.Timestamp(ANNOUNCED) - first.normalize()).days,
                       kalshi_by_month={m: round(rate(K, (m, m)), 1) for m in hours.loc["2025-08":].index},
                       any_by_month={m: round(rate(A, (m, m)), 1) for m in hours.loc["2025-08":].index})
    S["timing"]["nov_vs_after"] = S["timing"]["kalshi_by_month"]["2025-11"] / S["kalshi"]["after"]
    # 3: time of day, from the announcement to the end of the data
    k = pd.DataFrame(dict(et=et.loc[sorted(K)], day=bday.loc[sorted(K)], show=C.show.loc[sorted(K)]))
    hm, after = k.et.dt.strftime("%H:%M"), k.day >= ANNOUNCED
    s1, s2 = (hm >= "09:30") & (hm < "10:00"), (hm >= "13:30") & (hm < "14:00")
    S["slot"] = dict(kalshi_minutes=int(after.sum()), in_0930=int((after & s1).sum()), days_0930=int(
        k.day[after & s1].nunique()), news_central=int((k.show[after & s1] == "CNN_News_Central").sum()))
    S["slot"]["share"] = S["slot"]["in_0930"] / S["slot"]["kalshi_minutes"]
    end, wkday = bday.max(), k.day.dt.day_of_week < 5
    for nm, sl in (("0930", s1), ("1330", s2)):
        for per, lo, hi in (("early", ANNOUNCED, "2026-11-23"), ("late", SECOND_SLOT, str(end.date()))):
            d = k.day[sl & wkday & (k.day >= lo) & (k.day <= hi)].nunique()
            S["slot"][f"weekdays_{nm}_{per}"] = [int(d), len(pd.bdate_range(lo, hi))]
    # 4: templated text. A minute is templated if any of its matches is.
    ctx = {s: pd.read_parquet(f"{PM}/colloc/contexts_{s}.parquet") for s in ("kalshi", "polymarket", "prediction_market")}
    T = {}
    for s, x in ctx.items():
        m = M[(M.seed == s) & (M.tier == "exact")].sort_values(["id", "cue", "char_start"])
        assert x.n_hits.sum() == len(m)
        T[s] = m.assign(t=x.templated.repeat(x.n_hits).to_numpy()).groupby("cue").t.any()
    T["kalshi"] = pd.concat([T["kalshi"], pd.Series(True, index=M[M.kind == "misheard"].cue)]).groupby(level=0).any()
    S["templated"] = {s: dict(minutes=int((w := t[bday.loc[t.index].to_numpy() >= pd.Timestamp(ANNOUNCED)]).size),
                              templated=int(w.sum()), share=float(w.mean())) for s, t in T.items()}
    dec = T["kalshi"][C.month.loc[T["kalshi"].index].to_numpy() == "2026-12"]
    S["december"] = dict(kalshi_rate=rate(K, ("2026-12", "2026-12")), templated_share=float(dec.mean()))
    S["december"]["vs_after"] = S["december"]["kalshi_rate"] / S["kalshi"]["after"]
    # 7: December 2026, per broadcast day, and which ads carry it
    mis, last = set(M[M.kind == "misheard"].cue), bday.max()
    ins = set(C.index[C.norm.str.contains("doesn't stand for insider", regex=False)]) & K
    for nm, lo, hi in (("nov", "2026-11-01", "2026-11-30"), ("dec", "2026-12-01", last)):
        d = [c for c in K if pd.Timestamp(lo) <= bday[c] <= pd.Timestamp(hi)]
        n = (pd.Timestamp(hi) - pd.Timestamp(lo)).days + 1
        S["december"][nm] = dict(days=n, per_day=len(d) / n, misheard_per_day=len(mis & set(d)) / n,
                                 insider_ad_per_day=len(ins & set(d)) / n, ads_per_day=len((mis | ins) & set(d)) / n, rate=rate(K, (lo[:7], lo[:7])))
    S["december"]["last_day"] = str(last.date())
    S["december"]["vs_nov"] = S["december"]["dec"]["rate"] / S["december"]["nov"]["rate"]
    g = S["december"]["dec"]["per_day"] - S["december"]["nov"]["per_day"]
    S["december"]["ads_share_of_gain"] = (S["december"]["dec"]["ads_per_day"] - S["december"]["nov"]["ads_per_day"]) / g
    # 5: how much of the non-Kalshi rise is one Robinhood ad
    nk = [c for c in sorted(A - K) if AFTER[0] <= C.month[c] <= AFTER[1]]
    ad = C.norm.loc[nk].str.contains(r"\brobin ?hood prediction markets?\b|\bchance to adjust your position\b")
    S["no_kalshi"]["robinhood_ad_after"] = int(ad.sum())
    S["no_kalshi"]["robinhood_ad_share"] = float(ad.mean())
    templated_any = pd.concat(list(T.values())).groupby(level=0).any()
    S["no_kalshi"]["untemplated_share"] = float(1 - templated_any.reindex(nk).fillna(False).mean())
    # 6: words around Kalshi and Polymarket after the announcement (exact mentions, whole contexts)
    S["words"] = {}
    for s in ("kalshi", "polymarket"):
        x = ctx[s][bday.loc[ctx[s].cue].to_numpy() >= pd.Timestamp(ANNOUNCED)]
        other = x.text.str.contains(r"\bpoly ?market" if s == "kalshi" else r"\bkalshi")
        S["words"][s] = dict(contexts=len(x), share={w: float(x.text.str.contains(r).mean()) for w, r in WORDS.items()},
                             nontemplated={w: float(x[~x.templated].text.str.contains(r).mean()) for w, r in WORDS.items()},
                             other_absent={w: float(x[~other].text.str.contains(r).mean()) for w, r in WORDS.items()},
                             by_month=x.groupby("month").size().to_dict())
    x = ctx["kalshi"][bday.loc[ctx["kalshi"].cue].to_numpy() >= pd.Timestamp(ANNOUNCED)]
    ins = x.text.str.contains(WORDS["Insider (trading)"])
    S["words"]["kalshi_insider"] = int(ins.sum())
    S["words"]["kalshi_insider_own_ad"] = int((ins & x.text.str.contains("stand for insider")).sum())
    json.dump(S, open(f"{PM}/findings_stats.json", "w"), indent=1, ensure_ascii=False)
    print(json.dumps(S, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
