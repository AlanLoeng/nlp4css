"""Bottom-up collocation discovery per seed (and per period), with association, temporal stability and the corpus
time profile of every candidate term.

Method (parameters at the top; see captions/report/prediction_markets/README.md):
1. Foreground contexts: each `exact` mention of the seed -> +-WINDOW tokens around it in the programme's token
   stream (crossing minute boundaries within the programme). Overlapping windows in a programme are merged into one
   context. Tokens of the seed's own canonical form are masked, so the seed does not collocate with itself.
2. Candidates: 1-3-grams in the foreground whose first and last tokens are not stopwords or bare numbers, seen in
   >= MIN_CTX contexts on >= MIN_DAYS distinct days. Contexts are also grouped into near-duplicate templates (see
   templates()); fg_clusters / repeat_ratio / templated_ctx_share / seed_month_entropy_clusters describe how much a
   term rests on recurring text. Templated terms are kept (not filtered), and a separate "nontemplated" run uses only
   contexts outside templates.
3. Background: every occurrence of the candidate in the whole corpus, minus the foreground occurrences.
   Totals are counted per n-gram order (same edge rules), so unigrams and trigrams are compared to their own base.
4. Association: log-likelihood G2 (Dunning 1993), log2 ratio (Hardie 2014; +0.5 smoothing), weighted log-odds z with
   an informative Dirichlet prior (Monroe et al. 2008; prior = corpus counts, as in the OCR pilot), and
   share_in_seed_ctx = foreground count / corpus count. Collocate set: G2 >= G2_MIN, log2 ratio >= LR_MIN.
   Background = the corpus in the same period as the foreground (all / pre / post).
   Caveat: foreground windows cross minute boundaries, the background is counted per minute, so a few bi/trigrams
   spanning a boundary have fewer background occurrences than foreground ones (share_in_seed_ctx is capped at 1).
5. Temporal stability (within the seed's own contexts, over the seed's active months, i.e. months with >= ACTIVE_MIN
   contexts): month coverage, normalised entropy of the per-month co-occurrence rate, peak-month share.
   Corpus profile (independent of the seed): monthly corpus rate per 1,000 captioned hours, its coefficient of
   variation, and its Spearman correlation with the seed's own monthly rate.

Outputs (captions/data/pm/colloc/): <seed>[__<period>].csv per run, contexts_<seed>.parquet, term_month_rates.parquet
Usage: python captions/src/pm/collocates.py
"""
import argparse
import collections
import math
import os
import re
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

sys.path.insert(0, os.path.dirname(__file__))
from seeds import EXACT, PARTNERSHIP, SEEDS, TOKEN

WINDOW = 30          # tokens each side (~12 s of speech at ~150 words/min)
MIN_CTX = 5          # contexts containing the n-gram
MIN_DAYS = 3
MIN_CONTEXTS = 20    # seeds/periods with fewer foreground contexts are not analysed (reported as insufficient)
G2_MIN = 15.13       # p < 0.0001, 1 df
LR_MIN = 1.0         # at least 2x the background rate
ACTIVE_MIN = 5
# Near-duplicate templates. Live captions of the same ad / bumper differ slightly at every airing, so exact-string
# dedup finds no repeats. Instead: word-3-shingles of the core (+-CORE tokens around the first seed mention),
# Jaccard >= TEMPLATE_J links two contexts (single linkage); a component with >= TEMPLATE_MIN members is a
# recurring template. TEMPLATE_J = 0.3 sits at the valley of the max-similarity distribution (kalshi, polymarket,
# prediction market; see README). A template is recurring text (ads, sponsor bumpers, show promos), not a label.
CORE = 10
TEMPLATE_J = 0.3
TEMPLATE_MIN = 3
# caption fillers / transcription artefacts added to sklearn's English stop list
STOP = set(ENGLISH_STOP_WORDS) | {"uh", "um", "yeah", "oh", "okay", "ok", "gonna", "s", "t", "it's", "that's",
                                  "i'm", "don't", "you're", "we're", "they're", "there's", "he's", "she's", "let's",
                                  "i've", "we've", "you've", "can't", "won't", "didn't", "doesn't", "isn't", "i'll",
                                  "we'll", "you'll", "what's", "here's", "just", "like", "know", "think", "going",
                                  "really", "right", "got", "get", "say", "said", "want"}
NUM = re.compile(r"^\d+(?:%|st|nd|rd|th)?$")
G = {}


def edge_ok(t):
    return t not in STOP and not NUM.match(t)


def ngrams_with_pos(toks, mask):
    """All valid 1-3-grams (start index, n, string); n-grams touching a masked (seed) token are skipped."""
    out = []
    for i in range(len(toks)):
        if mask[i] or not edge_ok(toks[i]):
            continue
        for n in (1, 2, 3):
            j = i + n - 1
            if j >= len(toks) or mask[j]:
                break
            if any(mask[i:j + 1]):
                break
            if edge_ok(toks[j]):
                out.append((i, n, " ".join(toks[i:j + 1])))
    return out


def build_contexts(C, M, seed):
    """Merged +-WINDOW token contexts around exact mentions of `seed`."""
    ex = M[(M.seed == seed) & (M.tier == "exact")]
    own = re.compile(EXACT[seed])
    rows = []
    Cs = C[C.id.isin(set(ex.id))].sort_values(["id", "start"])
    by_id = {pid: grp for pid, grp in Cs.groupby("id", sort=False)}
    for pid, g in ex.groupby("id"):
        cues = by_id[pid]
        toks, starts, owner, mask = [], [], [], []
        hit_tok = []
        for cue, txt in zip(cues.index, cues.norm):
            seed_spans = [m.span() for m in own.finditer(txt)]
            cue_hits = set(map(tuple, g[g.cue == cue][["char_start", "char_end"]].values))
            for m in TOKEN.finditer(txt):
                a, b = m.span()
                inside = any(x <= a < y for x, y in seed_spans)
                if any(a == x for x, _ in cue_hits):  # first token of each mention
                    hit_tok.append(len(toks))
                toks.append(m.group(0)); owner.append(cue); mask.append(inside)
        ranges = sorted((max(0, h - WINDOW), min(len(toks), h + WINDOW + 1)) for h in hit_tok)
        merged = []
        for a, b in ranges:
            if merged and a <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])
        for a, b in merged:
            first_cue = owner[next(k for k in hit_tok if a <= k < b)]
            rows.append(dict(seed=seed, id=pid, cue=first_cue, tokens=toks[a:b], mask=mask[a:b],
                             n_hits=sum(a <= k < b for k in hit_tok)))
    X = pd.DataFrame(rows)
    if len(X):
        X = X.join(C[["wall", "month", "date", "show"]], on="cue")
        X["text"] = X.apply(lambda r: " ".join(t if not m else "<SEED>" for t, m in zip(r.tokens, r["mask"])), axis=1)
    return X


def templates(X):
    """Assign near-duplicate cluster ids; returns (cluster id array, cluster size array)."""
    def core(t):
        w = t.split()
        i = w.index("<SEED>") if "<SEED>" in w else len(w) // 2
        w = w[max(0, i - CORE):i + CORE + 1]
        return {" ".join(w[k:k + 3]) for k in range(len(w) - 2)}
    S = [core(t) for t in X.text]
    parent = list(range(len(S)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    seen = collections.defaultdict(list)  # shingle -> earlier contexts; only pairs sharing one can reach the threshold
    for j, sj in enumerate(S):
        shared = collections.Counter(i for g in sj for i in seen[g])
        for i, n in shared.items():
            if n / (len(S[i]) + len(sj) - n) >= TEMPLATE_J:
                parent[find(i)] = find(j)
        for g in sj:
            seen[g].append(j)
    cid = np.array([find(i) for i in range(len(S))])
    size = pd.Series(cid).map(pd.Series(cid).value_counts()).values
    return cid, size


def fg_counts(X):
    cnt, ctxs, distinct, days, months = (collections.Counter(), collections.Counter(), collections.defaultdict(set),
                                         collections.defaultdict(set), collections.defaultdict(collections.Counter))
    mdist = collections.defaultdict(lambda: collections.defaultdict(set))  # term -> month -> distinct clusters
    tmpl = collections.Counter()  # contexts in a recurring template containing the term
    for r in X.itertuples():
        grams = ngrams_with_pos(r.tokens, r.mask)
        cnt.update(g for _, _, g in grams)
        for g in set(g for _, _, g in grams):
            ctxs[g] += 1; distinct[g].add(r.cluster); days[g].add(r.date); months[g][r.month] += 1
            mdist[g][r.month].add(r.cluster); tmpl[g] += bool(r.templated)
    return (cnt, ctxs, {g: len(v) for g, v in distinct.items()}, {g: len(v) for g, v in days.items()}, months,
            {g: {m: len(v) for m, v in d.items()} for g, d in mdist.items()}, tmpl)


def corpus_pass(args):
    texts, months = args
    cand, first = G["cand"], G["first"]
    occ = collections.Counter()           # (ngram, month) -> occurrences
    tot = collections.Counter()           # (n, month) -> valid n-gram positions
    for t, mo in zip(texts, months):
        toks = TOKEN.findall(t)
        L = len(toks)
        ok = [edge_ok(x) for x in toks]
        for i in range(L):
            if not ok[i]:
                continue
            for n in (1, 2, 3):
                j = i + n - 1
                if j >= L:
                    break
                if ok[j]:
                    tot[(n, mo)] += 1
            if toks[i] not in first:
                continue
            for n in (1, 2, 3):
                j = i + n - 1
                if j >= L:
                    break
                g = " ".join(toks[i:j + 1])
                if g in cand:
                    occ[(g, mo)] += 1
    return occ, tot


def init(cand):
    G["cand"] = cand
    G["first"] = {g.split(" ")[0] for g in cand}


def entropy_stats(counts, act):
    """Coverage, normalised entropy and peak share of a per-month rate (count / contexts) over active months."""
    r_m = np.array([counts.get(m, 0) / act[m] for m in act.index])
    if not len(r_m) or not r_m.sum():
        return np.nan if not len(r_m) else 0.0, 0.0, 0.0, ""
    p = r_m / r_m.sum()
    H = float(-(p[p > 0] * np.log(p[p > 0])).sum() / math.log(len(p))) if len(p) > 1 and (p > 0).sum() > 1 else 0.0
    return float((r_m > 0).mean()), H, float(p.max()), act.index[int(r_m.argmax())]


def associate(seed, period, X, corpus_occ, corpus_tot, occ_m, hours, seed_rate):
    """corpus_occ / corpus_tot are restricted to the period's months (background matches the foreground period);
    occ_m holds full monthly counts for the corpus time profile."""
    cnt, ctxs, distinct, days, months, mdist, tmpl = fg_counts(X)
    keep = [g for g in cnt if ctxs.get(g, 0) >= MIN_CTX and days.get(g, 0) >= MIN_DAYS]
    fg_tot = collections.Counter()
    for r in X.itertuples():
        for _, n, _ in ngrams_with_pos(r.tokens, r.mask):
            fg_tot[n] += 1
    act = X.groupby("month").size()
    act = act[act >= ACTIVE_MIN]
    act_d = X.groupby("month").cluster.nunique().reindex(act.index)
    rows = []
    for g in keep:
        n = g.count(" ") + 1
        f = cnt[g]
        fc = corpus_occ.get(g, 0)
        fb = max(fc - f, 0)
        Nf, Nb = fg_tot[n], corpus_tot[n] - fg_tot[n]
        # Dunning G2 over the full 2x2 table: (term, other) x (foreground, background)
        N = Nf + Nb
        cells = [(f, Nf * (f + fb) / N), (fb, Nb * (f + fb) / N),
                 (Nf - f, Nf * (N - f - fb) / N), (Nb - fb, Nb * (N - f - fb) / N)]
        g2 = 2 * sum(o * math.log(o / e) for o, e in cells if o > 0)
        lr = math.log2(((f + 0.5) / Nf) / ((fb + 0.5) / Nb))
        a0, aw = corpus_tot[n], fc  # Monroe et al. informative prior: corpus counts of this n-gram order
        lf = math.log((f + aw) / (Nf + a0 - f - aw)); lb = math.log((fb + aw) / (Nb + a0 - fb - aw))
        z = (lf - lb) / math.sqrt(1 / (f + aw) + 1 / (fb + aw))
        # stability inside the seed's contexts: all contexts, and distinct contexts only (repeated ad copy once)
        cov, H, peak, peak_m = entropy_stats(months[g], act) if len(act) else (np.nan, np.nan, np.nan, "")
        _, Hd, _, _ = entropy_stats(mdist[g], act_d) if len(act) else (np.nan, np.nan, np.nan, "")
        mm = sorted(months[g])
        rows.append(dict(seed=seed, period=period, ngram=g, n=n, fg_count=f, fg_contexts=ctxs[g],
                         fg_clusters=distinct[g], fg_days=days[g], corpus_count=fc, bg_count=fb, g2=g2,
                         log2_ratio=lr, logodds_z=z, share_in_seed_ctx=min(f / fc, 1.0) if fc else np.nan,
                         coverage=ctxs[g] / len(X), repeat_ratio=ctxs[g] / distinct[g],
                         templated_ctx_share=tmpl[g] / ctxs[g],
                         seed_month_coverage=cov, seed_month_entropy=H, seed_month_entropy_clusters=Hd,
                         seed_peak_share=peak, seed_peak_month=peak_m,
                         first_month=mm[0], last_month=mm[-1]))
    R = pd.DataFrame(rows)
    if R.empty:
        return R
    R["collocate"] = (R.g2 >= G2_MIN) & (R.log2_ratio >= LR_MIN)
    # corpus time profile of the term (not seed-dependent)
    prof = []
    full = hours[hours.index <= "2026-11"]  # 2026-12 has only 3 days
    pre_m, post_m = full.index[full.index < "2025-12"], full.index[full.index >= "2025-12"]
    for g in R.ngram:
        c = pd.Series({m: occ_m.get((g, m), 0) for m in full.index})
        r = c / full * 1000
        cv = float(r.std() / r.mean()) if r.mean() else np.nan
        rho = spearmanr(r.values, seed_rate.reindex(full.index).fillna(0).values).statistic if r.std() else np.nan
        pre = c[pre_m].sum() / full[pre_m].sum() * 1000; post = c[post_m].sum() / full[post_m].sum() * 1000
        prof.append((cv, rho, pre, post))
    R[["corpus_rate_cv", "rho_with_seed_rate", "corpus_rate_pre", "corpus_rate_post"]] = prof
    return R.sort_values("g2", ascending=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="captions/data/corpus/cnn_union.parquet")
    ap.add_argument("--pm", default="captions/data/pm")
    ap.add_argument("--procs", type=int, default=14)
    a = ap.parse_args()
    out = f"{a.pm}/colloc"
    os.makedirs(out, exist_ok=True)
    C = pd.read_parquet(a.corpus, columns=["id", "show", "start", "wall", "month", "date", "norm"])
    M = pd.read_parquet(f"{a.pm}/mentions.parquet")
    hours = C.groupby("month").size() / 60  # captioned wall-clock hours per month

    runs = []  # (seed, period, contexts)
    for s in SEEDS:
        X = build_contexts(C, M, s)
        n = len(X)
        print(f"{s}: {n} contexts", flush=True)
        if n:
            X["cluster"], X["cluster_size"] = templates(X)
            X["templated"] = X.cluster_size >= TEMPLATE_MIN
            X.drop(columns=["tokens", "mask"]).to_parquet(f"{out}/contexts_{s}.parquet", index=False)
            print(f"  templated contexts: {int(X.templated.sum())} in {X[X.templated].cluster.nunique()} templates",
                  flush=True)
        if n < MIN_CONTEXTS:
            continue
        runs.append((s, "all", X))
        nt = X[~X.templated]
        if len(nt) >= MIN_CONTEXTS:
            runs.append((s, "nontemplated", nt))
        pre, post = X[X.wall < PARTNERSHIP], X[X.wall >= PARTNERSHIP]
        if len(pre) >= MIN_CONTEXTS and len(post) >= MIN_CONTEXTS:
            runs += [(s, "pre", pre), (s, "post", post)]
        else:
            print(f"  {s}: pre/post split skipped (pre={len(pre)}, post={len(post)})")

    cand = set()
    for s, p, X in runs:
        _, ctxs, _, days, _, _, _ = fg_counts(X)
        cand |= {g for g in ctxs if ctxs[g] >= MIN_CTX and days.get(g, 0) >= MIN_DAYS}
    print(f"{len(cand)} candidate n-grams; corpus pass ...", flush=True)
    texts, months = C.norm.tolist(), C.month.tolist()
    parts = [(texts[k::56], months[k::56]) for k in range(56)]
    occ_m, tot = collections.Counter(), collections.Counter()
    with Pool(a.procs, initializer=init, initargs=(cand,)) as p:
        for o, t in p.imap_unordered(corpus_pass, parts):
            occ_m.update(o); tot.update(t)
    pd.DataFrame([(g, m, v) for (g, m), v in occ_m.items()], columns=["ngram", "month", "count"]) \
        .to_parquet(f"{out}/term_month_counts.parquet", index=False)

    # Background per period. Foreground pre/post is split at the partnership date (2025-12-02); the background at
    # month level (pre = months < 2025-12, post = 2025-12 onward), so 2025-12-01 sits in the post background.
    in_period = {"all": lambda m: True, "nontemplated": lambda m: True,
                 "pre": lambda m: m < "2025-12", "post": lambda m: m >= "2025-12"}
    ex = M[M.tier == "exact"]
    for s, p, X in runs:
        occ_p, tot_p = collections.Counter(), collections.Counter()
        for (g, m), v in occ_m.items():
            if in_period[p](m):
                occ_p[g] += v
        for (n, m), v in tot.items():
            if in_period[p](m):
                tot_p[n] += v
        seed_rate = ex[ex.seed == s].groupby("month").size() / hours * 1000
        R = associate(s, p, X, occ_p, tot_p, occ_m, hours, seed_rate)
        R.to_csv(f"{out}/{s}__{p}.csv", index=False)
        print(f"{s} [{p}] contexts={len(X)} candidates={len(R)} collocates={int(R.collocate.sum()) if len(R) else 0}",
              flush=True)


if __name__ == "__main__":
    main()
