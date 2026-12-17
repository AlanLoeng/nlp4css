"""Build the deduplicated CNN caption corpus: union of aatman and hazem, 2023-01-01 → 2026-12-15.

Rules (see captions/report/coverage/README.md for why):
1. Union by programme: all aatman programmes, plus hazem programmes absent from aatman. hazem comes in two releases:
   2026-12-05 (used in the coverage report) and 2026-12-17 (2024-01-01 → 2026-12-15). Where programmes exist in more
   than one source, the rows are identical (checked row by row for every pair), so which copy is used does not matter.
2. One cue per wall-clock UTC minute. Consecutive IA programmes overlap by about 1 minute, so the same broadcast
   minute appears twice with shifted, mostly identical text. Keep the cue with the smallest offset into its
   programme, i.e. the new programme's own first minute; drop the previous programme's tail slice.
3. Text is kept as delivered (IA captions are lower-case). `norm` = text with ">>" speaker markers removed and
   whitespace collapsed; all matching and n-gram counting uses `norm`.

Output: captions/data/corpus/cnn_union.parquet with columns
  id, show, prog_start (UTC), start (s), wall (UTC minute), date, month, source, text, norm
Usage: python captions/src/build_corpus.py
"""
import argparse
import os
import re

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cues", default="captions/data/cues")
    ap.add_argument("--hazem-new", default="captions/data/raw/hazem_v20261217/captions.parquet")
    ap.add_argument("--out", default="captions/data/corpus/cnn_union.parquet")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)

    A = pd.read_parquet(f"{a.cues}/aatman_cnn.parquet", columns=["id", "start", "text"]).assign(source="aatman")
    H = pd.read_parquet(f"{a.cues}/hazem_cnn.parquet", columns=["id", "start", "text"]).assign(source="hazem")
    N = pd.read_parquet(a.hazem_new, columns=["id", "start", "text"]).assign(source="hazem")
    N["start"] = N.start.astype(int)
    U = pd.concat([A, H[~H.id.isin(set(A.id))]], ignore_index=True)
    U = pd.concat([U, N[~N.id.isin(set(U.id))]], ignore_index=True)
    p = U.id.str.split("_", n=3, expand=True)
    U["show"] = p[3]
    U["prog_start"] = pd.to_datetime(p[1] + p[2], format="%Y%m%d%H%M%S", utc=True)
    U["wall"] = (U.prog_start + pd.to_timedelta(U.start, unit="s")).dt.floor("min")
    n0 = len(U)
    U = U.sort_values(["wall", "start", "id"]).drop_duplicates("wall", keep="first")
    U = U[(U.wall >= "2023-01-01") & (U.wall < "2026-12-16")]
    U["date"] = U.wall.dt.date.astype(str)
    U["month"] = U.wall.dt.strftime("%Y-%m")
    U["norm"] = U.text.str.replace(">>", " ", regex=False).str.replace(r"\s+", " ", regex=True).str.strip()
    U = U.sort_values("wall").reset_index(drop=True)
    U.to_parquet(a.out, index=False)
    print(f"{n0} union cues -> {len(U)} after one-cue-per-wall-minute; {U.id.nunique()} programmes; "
          f"{U.source.value_counts().to_dict()}; {U.wall.min()} → {U.wall.max()}")


if __name__ == "__main__":
    main()
