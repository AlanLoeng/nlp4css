"""Seed-driven collocation discovery: what on-screen text co-occurs with "Kalshi"?

1. Seed hits: chunks whose text matches the seed exactly or fuzzily (OCR typos).
2. Foreground = seed chunks (+ other chunks in the same frames); background = all other chunks.
3. Rank 1-3-grams by weighted log-odds with an informative Dirichlet prior
   (Monroe et al. 2008, "Fightin' Words"), keeping n-grams seen in >= --min-frames distinct frames
   (adjacent frames repeat the same graphic, so frame counts, not chunk counts, gate candidates).

Outputs in --out: seed_hits.csv, collocates_chunk.csv, collocates_frame.csv
Usage: python discover.py --chunks chunks.parquet --out <dir> [--seed kalshi]
"""
import argparse
import collections
import math
import os
import re

import pandas as pd
from rapidfuzz import fuzz

STOP = set("the a an of to in on and for is are at by with from as be it this that or".split())


def seed_match(text, seed, fuzzy_min):
    # OCR often glues words ("KalShiPREDICTION") or splits them, so match on the de-spaced
    # alphanumeric string; fuzzy = best window of len(seed)±1 to tolerate typos/truncation.
    s = re.sub(r"[^a-z0-9]", "", text.lower())
    if seed in s:
        return 100.0
    # Fuzzy windows must start at a token start: mid-word windows ("...kesonc...", "kashi")
    # produced only false positives in January at every score level (calibrated 2026-11-25).
    starts, pos = [], 0
    for tok in re.findall(r"[a-z0-9]+", text.lower()):
        starts.append(pos)
        pos += len(tok)
    best = 0.0
    for L in (len(seed) - 1, len(seed), len(seed) + 1):
        for i in starts:
            if i + L <= len(s):
                best = max(best, fuzz.ratio(s[i:i + L], seed))
    return best if best >= fuzzy_min else 0.0


def ngrams(text, nmax=3):
    toks = [t for t in re.findall(r"[a-z][a-z0-9'%]*|\d+%?", text.lower())]
    out = set()
    for n in range(1, nmax + 1):
        for i in range(len(toks) - n + 1):
            g = toks[i:i + n]
            if g[0] in STOP or g[-1] in STOP:
                continue
            out.add(" ".join(g))
    return out


def log_odds(fg_docs, bg_docs, fg_frames, min_frames):
    fc, bc = collections.Counter(), collections.Counter()
    for d in fg_docs:
        fc.update(d)
    for d in bg_docs:
        bc.update(d)
    prior = fc + bc
    a0 = sum(prior.values())
    n_f, n_b = sum(fc.values()), sum(bc.values())
    rows = []
    for w, a in prior.items():
        if fc[w] == 0 or fg_frames[w] < min_frames:
            continue
        lf = math.log((fc[w] + a) / (n_f + a0 - fc[w] - a))
        lb = math.log((bc[w] + a) / (n_b + a0 - bc[w] - a))
        var = 1 / (fc[w] + a) + 1 / (bc[w] + a)
        rows.append((w, (lf - lb) / math.sqrt(var), fc[w], bc[w], fg_frames[w]))
    return pd.DataFrame(rows, columns=["ngram", "z", "fg_count", "bg_count", "fg_frames"]).sort_values("z", ascending=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", default="kalshi")
    ap.add_argument("--fuzzy-min", type=float, default=85)
    ap.add_argument("--min-frames", type=int, default=2)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    ch = pd.read_parquet(a.chunks)
    ch["seed_score"] = ch.text.apply(lambda t: seed_match(t, a.seed, a.fuzzy_min))
    seed = ch[ch.seed_score > 0]
    seed[["chunk_uid", "image_path", "show", "frame_utc", "seed_score", "text"]].sort_values("frame_utc") \
        .to_csv(f"{a.out}/seed_hits.csv", index=False)
    print(f"seed '{a.seed}': {len(seed)} chunks ({(seed.seed_score == 100).sum()} exact) in "
          f"{seed.image_path.nunique()} frames, {seed.show.nunique()} shows, {seed.program_dir.nunique()} programs")
    if seed.empty:
        return
    grams = ch.text.apply(ngrams)
    seed_frames = set(seed.image_path)
    for level, fg_mask in (("chunk", ch.seed_score > 0), ("frame", ch.image_path.isin(seed_frames))):
        frame_cnt = collections.Counter()
        per_frame = collections.defaultdict(set)
        for path, gs in zip(ch.image_path[fg_mask], grams[fg_mask]):
            per_frame[path] |= gs
        for gs in per_frame.values():
            frame_cnt.update(gs)
        res = log_odds(grams[fg_mask], grams[~fg_mask], frame_cnt, a.min_frames)
        res = res.head(300).copy()
        add_proximity(res, ch, grams, seed_frames)
        res.to_csv(f"{a.out}/collocates_{level}.csv", index=False)
        print(f"\n[{level}-level] top collocates:\n", res.head(40).to_string(index=False))


def add_proximity(res, ch, grams, seed_frames):
    """How close is each n-gram to the seed?
    p_seed_given_term: share of frames containing the term that also contain the seed (proxy strength)
    p_term_given_seed: share of seed frames containing the term (coverage)
    same_chunk_share:  among seed frames with the term, share where it sits in the seed chunk itself
    """
    term_frames = collections.defaultdict(set)
    same_chunk = collections.defaultdict(set)
    targets = set(res.ngram)
    for path, gs, is_seed in zip(ch.image_path, grams, ch.seed_score > 0):
        for g in gs & targets:
            term_frames[g].add(path)
            if is_seed:
                same_chunk[g].add(path)
    n_seed = len(seed_frames)
    p_s, p_t, sc = [], [], []
    for g in res.ngram:
        tf = term_frames[g]
        inter = tf & seed_frames
        p_s.append(len(inter) / len(tf) if tf else 0.0)
        p_t.append(len(inter) / n_seed)
        sc.append(len(same_chunk[g]) / len(inter) if inter else 0.0)
    res["p_seed_given_term"] = p_s
    res["p_term_given_seed"] = p_t
    res["same_chunk_share"] = sc
    # No fixed cut-offs here: tier boundaries are derived from the observed distribution and a
    # permutation null (see plan), after the data are in.


if __name__ == "__main__":
    main()
