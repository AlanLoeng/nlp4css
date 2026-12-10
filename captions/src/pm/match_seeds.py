"""Find seed mentions in the caption corpus, in tiers (see seeds.py).

Outputs (captions/data/pm/):
  unigram_counts.parquet  corpus token counts (rare-token gate for fuzzy matching)
  mentions.parquet        one row per seed mention: seed, tier, rule, form, score, cue (row in corpus), id, show,
                          wall, month, char_start, char_end, context
Usage: python captions/src/pm/match_seeds.py
"""
import argparse
import collections
import os
import re
import sys
from multiprocessing import Pool

import pandas as pd
from rapidfuzz import fuzz

sys.path.insert(0, os.path.dirname(__file__))
from seeds import (AMBIGUOUS, CONFIRM_WINDOW_MIN, EXACT, FILTERS, FUZZY_MIN, FUZZY_TARGET, RARE_MAX, SEED_NTOK,
                   SEEDS, SLOT_FILLER, SLOTS, TOKEN)
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

EX = {s: re.compile(p) for s, p in EXACT.items()}
AMB = {s: re.compile(p) for s, p in AMBIGUOUS.items()}
FIL = {s: [(rid, re.compile(rx), scope) for rid, _, rx, scope in rules] for s, rules in FILTERS.items()}
SLT = {s: [(sid, re.compile(rx)) for sid, rx in rules] for s, rules in SLOTS.items()}
FILLER = re.compile(SLOT_FILLER)
G = {}


def count_tokens(texts):
    c = collections.Counter()
    for t in texts:
        c.update(TOKEN.findall(t))
    return c


def window(text, a, b, k=8):
    left = TOKEN.findall(text[:a])[-k:]
    right = TOKEN.findall(text[b:])[:k]
    return " ".join(left + ["<SEED>"] + right)


def ctx(text, a, b, n=150):
    return text[max(0, a - n):a] + "[[" + text[a:b] + "]]" + text[b:b + n]


def scan(args):
    idx, texts = args
    rare = G["rare"]
    rows = []
    for i, t in zip(idx, texts):
        taken = []  # char spans already claimed by exact / ambiguous matches
        for s in SEEDS:
            for m in EX[s].finditer(t):
                a, b = m.span()
                taken.append((a, b))
                rule = ""
                if s in FIL:
                    w = window(t, a, b)
                    hit = [rid for rid, rx, scope in FIL[s] if rx.search(w if scope == "window" else t)]
                    rule = hit[0] if hit else ""
                rows.append((s, "exact_filtered" if rule else "exact", rule, m.group(0), 100.0, i, a, b, ctx(t, a, b)))
            if s in AMB:
                for m in AMB[s].finditer(t):
                    a, b = m.span()
                    taken.append((a, b))
                    rows.append((s, "ambiguous", "", m.group(0), 100.0, i, a, b, ctx(t, a, b)))
        # slot fillers (false-negative spellings of a brand inside its fixed ad / sponsor phrases)
        for s, rules in SLT.items():
            for sid, rx in rules:
                for m in rx.finditer(t):
                    a, b = m.span(1)
                    w = m.group(1)
                    if (w in ENGLISH_STOP_WORDS or not FILLER.match(w) or EX[s].fullmatch(w)
                            or any(a < y and x < b for x, y in taken)):
                        continue
                    taken.append((a, b))
                    rows.append((s, "slot", sid, w, 100.0, i, a, b, ctx(t, a, b)))
        # fuzzy: spans touching a rare token
        toks = [(m.group(0), m.start(), m.end()) for m in TOKEN.finditer(t)]
        rare_pos = [j for j, (w, _, _) in enumerate(toks) if w in rare]
        if not rare_pos:
            continue
        for s in SEEDS:
            tgt, nt = FUZZY_TARGET[s], SEED_NTOK[s]
            best = {}
            for j in rare_pos:
                for n in range(max(1, nt - 1), nt + 2):
                    for st in range(j - n + 1, j + 1):
                        if st < 0 or st + n > len(toks):
                            continue
                        a, b = toks[st][1], toks[st + n - 1][2]
                        if any(a < y and x < b for x, y in taken):
                            continue
                        sc = fuzz.ratio("".join(w for w, _, _ in toks[st:st + n]).replace("'", ""), tgt)
                        if sc >= FUZZY_MIN and sc > best.get(j, (0,))[0]:
                            best[j] = (sc, a, b)
            kept = []  # greedy: highest score first, no overlapping spans
            for sc, a, b in sorted(set(best.values()), key=lambda v: (-v[0], v[1])):
                if any(a < y and x < b for x, y in kept):
                    continue
                kept.append((a, b))
                rows.append((s, "fuzzy", "", t[a:b], sc, i, a, b, ctx(t, a, b)))
    return rows


def init(rare):
    G["rare"] = rare


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="captions/data/corpus/cnn_union.parquet")
    ap.add_argument("--out", default="captions/data/pm")
    ap.add_argument("--procs", type=int, default=14)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    C = pd.read_parquet(a.corpus, columns=["id", "show", "start", "wall", "month", "norm"])
    texts = C.norm.tolist()
    parts = [(list(range(k, len(texts), 64)), texts[k::64]) for k in range(64)]

    with Pool(a.procs) as p:
        uni = collections.Counter()
        for c in p.imap_unordered(count_tokens, [x[1] for x in parts]):
            uni.update(c)
    pd.DataFrame(uni.items(), columns=["token", "count"]).to_parquet(f"{a.out}/unigram_counts.parquet", index=False)
    rare = {w for w, n in uni.items() if n <= RARE_MAX}
    print(f"{len(uni)} token types, {len(rare)} rare (<= {RARE_MAX})", flush=True)

    rows = []
    with Pool(a.procs, initializer=init, initargs=(rare,)) as p:
        for r in p.imap_unordered(scan, parts):
            rows += r
    M = pd.DataFrame(rows, columns=["seed", "tier", "rule", "form", "score", "cue", "char_start", "char_end", "context"])
    M = M.join(C[["id", "show", "start", "wall", "month"]], on="cue")

    # Confirmation of non-canonical forms (C1 same seed +-1 min in same programme; C2 other seed in same minute).
    ex = M[M.tier == "exact"]
    same = set(zip(ex.seed, ex.id, ex.start // 60))
    by_cue = ex.groupby("cue").seed.agg(set).to_dict()
    tiers, rules = [], []
    for r in M.itertuples():
        if r.tier in ("exact", "exact_filtered"):
            tiers.append(r.tier); rules.append(r.rule); continue
        if r.tier == "slot":
            tiers.append("variant_confirmed"); rules.append(f"slot:{r.rule}"); continue
        mi = r.start // 60
        c1 = any((r.seed, r.id, mi + d) in same for d in range(-CONFIRM_WINDOW_MIN, CONFIRM_WINDOW_MIN + 1))
        c2 = bool(by_cue.get(r.cue, set()) - {r.seed})
        kind = "ambiguous" if r.tier == "ambiguous" else "fuzzy"
        if c1 or c2:
            tiers.append("variant_confirmed"); rules.append(f"{kind}:" + ("C1_same_seed" if c1 else "C2_other_seed"))
        else:
            tiers.append("candidate"); rules.append(f"{kind}:unconfirmed")
    M["tier"], M["rule"] = tiers, rules
    M = M.sort_values(["seed", "wall", "char_start"]).reset_index(drop=True)
    M.to_parquet(f"{a.out}/mentions.parquet", index=False)
    print(M.groupby(["seed", "tier"]).size().unstack(fill_value=0).to_string())
    print(M[M.tier == "exact_filtered"].groupby("rule").size().to_string())


if __name__ == "__main__":
    main()
