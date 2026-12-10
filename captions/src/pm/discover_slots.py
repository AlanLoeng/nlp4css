"""Tabulate what fills the brand slot of Kalshi's recurring ad / sponsor phrases (false-negative discovery).

The phrases are collocates of exact Kalshi hits that sit in near-duplicate templates (captions/data/pm/colloc).
For each slot pattern, count every filler word across the whole corpus, including ones later rejected, so the
choice of slots and of the filler constraint in seeds.py can be audited.
Output: captions/report/prediction_markets/tables/kalshi_slot_fillers.csv
Usage: python captions/src/pm/discover_slots.py
"""
import collections
import re

import pandas as pd

SLOT_PATTERNS = {
    "S1_with_you_can_trade": r"\bwith ([a-z']+),? (?:you can|lets you|let's you) trade on\b",
    "S2_heard_of_yes": r"\bheard of ([a-z']+)\?? yes\b",
    "S3_trade_on_anything": r"\b([a-z']+),? trade on anything\b",
    "rejected_available_in_all_50": r"\b([a-z']+) is available in all 50\b",
    "rejected_traders_on": r"\btraders? on ([a-z']+)\b",
}

if __name__ == "__main__":
    C = pd.read_parquet("captions/data/corpus/cnn_union.parquet", columns=["month", "norm"])
    rows = []
    for sid, p in SLOT_PATTERNS.items():
        rx = re.compile(p)
        c, first, last = collections.Counter(), {}, {}
        for t, mo in zip(C.norm, C.month):
            for m in rx.finditer(t):
                w = m.group(1); c[w] += 1
                first[w] = min(first.get(w, mo), mo); last[w] = max(last.get(w, mo), mo)
        rows += [dict(slot=sid, filler=w, count=n, first=first[w], last=last[w]) for w, n in c.most_common()]
    out = "captions/report/prediction_markets/tables/kalshi_slot_fillers.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(pd.DataFrame(rows).groupby("slot").head(10).to_string(index=False))
