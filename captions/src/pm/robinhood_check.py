"""Check whether Robinhood should be a top-down seed (it surfaced bottom-up as an advertiser in the
"prediction market" collocates).

Counts caption minutes mentioning Robinhood per year, how many also carry prediction-market context in the same
minute (prediction market(s) / kalshi / polymarket / event contract(s)), and how many of those are the Robinhood
prediction-market ad line.
Output: captions/report/prediction_markets/tables/robinhood_check.csv
Usage: python captions/src/pm/robinhood_check.py
"""
import pandas as pd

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
