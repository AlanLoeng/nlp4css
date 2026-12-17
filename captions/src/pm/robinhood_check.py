"""Check whether Robinhood should be a top-down seed (it surfaced bottom-up as an advertiser in the
"prediction market" collocates).

Counts caption minutes mentioning Robinhood per year, how many also carry prediction-market context in the same
minute (prediction market(s) / kalshi / polymarket / event contract(s)), and how many of those are the Robinhood
prediction-market ad line.
Outputs: captions/report/prediction_markets/tables/robinhood_check.csv
         captions/data/pm/robinhood_mentions.parquet  one row per mention, with prediction-market context in the same
         minute and templated text (same rule as the seeds); used only by the options of the findings page (page/build.py)
Usage: python captions/src/pm/robinhood_check.py
"""
import os
import re
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))

ROBINHOOD = r"\brobin ?hood(?:'s)?\b"
PM_CONTEXT = r"\bprediction markets?\b|\bkalshi\b|\bpoly ?markets?\b|\bevent contracts?\b"
AD_LINE = r"\brobin ?hood prediction markets?\b|\bchance to adjust your position\b"

if __name__ == "__main__":
    C = pd.read_parquet("captions/data/corpus/cnn_union.parquet", columns=["wall", "norm"])
    R = C[C.norm.str.contains(ROBINHOOD)].copy()
    R["year"] = R.wall.dt.year.astype(str)
    R["pm_context"] = R.norm.str.contains(PM_CONTEXT)
    R["ad_line"] = R.norm.str.contains(AD_LINE)
    R["pm_context_not_ad"] = R.pm_context & ~R.ad_line
    T = R.groupby("year")[["pm_context", "ad_line", "pm_context_not_ad"]].sum()
    T.insert(0, "robinhood_minutes", R.groupby("year").size())
    T.loc["total"] = T.sum()
    T["share_without_pm_context"] = (1 - T.pm_context / T.robinhood_minutes).round(3)
    T.to_csv("captions/report/prediction_markets/tables/robinhood_check.csv")
    print(T.to_string())
    print("ad line months:", R[R.ad_line].wall.dt.strftime("%Y-%m").value_counts().sort_index().to_dict())

    import collocates
    C = pd.read_parquet("captions/data/corpus/cnn_union.parquet",
                        columns=["id", "show", "start", "wall", "month", "date", "norm"])
    M = pd.DataFrame([dict(seed="robinhood", tier="exact", cue=i, id=pid, char_start=m.start(), char_end=m.end())
                      for i, pid, t in zip(R.index, C.id[R.index], R.norm)
                      for m in re.finditer(ROBINHOOD, t)]).sort_values(["id", "cue", "char_start"], ignore_index=True)
    collocates.EXACT["robinhood"] = ROBINHOOD  # reuse the context and template code; Robinhood stays out of the seeds
    X = collocates.build_contexts(C, M, "robinhood")
    X["templated"] = collocates.templates(X)[1] >= collocates.TEMPLATE_MIN
    assert X.n_hits.sum() == len(M)
    M["templated"] = X.templated.repeat(X.n_hits).to_numpy()
    M["pm_context"] = R.pm_context.reindex(M.cue).to_numpy()
    M.to_parquet("captions/data/pm/robinhood_mentions.parquet", index=False)
    print(len(M), "mentions;", M.groupby(["pm_context", "templated"]).size().to_dict())
