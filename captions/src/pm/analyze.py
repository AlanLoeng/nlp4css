"""Tables and figures for the prediction-market caption analysis.

Reads captions/data/pm/{mentions.parquet, colloc/*} and the corpus; writes captions/report/prediction_markets/
tables/*.csv and working figures to captions/data/pm/figs. All rates are per 1,000 captioned wall-clock hours (unique caption minutes / 60), so
months with IA outages are normalised by what was actually captioned.
Usage: python captions/src/pm/analyze.py
"""
import argparse
import collections
import glob
import itertools
import os
import sys
from multiprocessing import Pool

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from seeds import AD_GAP, BRANDS, CONCEPT, LABEL, PARTNERSHIP, SEEDS, TOKEN

COL = {"kalshi": "#257de0", "polymarket": "#f47230", "predictit": "#00b894", "iowa_electronic_markets": "#f2a600",
       "forecastex": "#ee7fac", "prediction_market": "#6a4ce2"}
GROUP_COL = {"strict_kalshi": "#257de0", "non_kalshi_pm": "#f47230", "any_pm": "#00b894"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
PRE12, POST12 = ("2024-12", "2025-11"), ("2025-12", "2026-11")
G = {}


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def mark_periods(ax, monthly=True):
    a, b = pd.Timestamp(AD_GAP[0]), pd.Timestamp(AD_GAP[1])
    ax.axvspan(a, b, color="#000000", alpha=0.06, lw=0)
    ax.axvline(pd.Timestamp(PARTNERSHIP), color=INK2, ls="--", lw=1)


def month_ts(s):
    return pd.to_datetime(s.index + "-15")


# ---------------------------------------------------------------- associated-term pass
def assoc_pass(args):
    texts, months, has_seed = args
    sets, first = G["sets"], G["first"]
    out = collections.Counter()
    for t, mo, hs in zip(texts, months, has_seed):
        toks = TOKEN.findall(t)
        found = set()
        for i, w in enumerate(toks):
            if w not in first:
                continue
            for n in (1, 2, 3):
                g = " ".join(toks[i:i + n])
                for s, S in sets.items():
                    if g in S:
                        found.add(s)
        for s in found:
            out[(s, mo, hs.get(s, False) if isinstance(hs, dict) else False)] += 1
    return out


def init(sets):
    G["sets"] = sets
    G["first"] = {g.split(" ")[0] for S in sets.values() for g in S}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="captions/data/corpus/cnn_union.parquet")
    ap.add_argument("--pm", default="captions/data/pm")
    ap.add_argument("--out", default="captions/report/prediction_markets")
    ap.add_argument("--figs", default="captions/data/pm/figs", help="working figures (local, not published)")
    ap.add_argument("--procs", type=int, default=14)
    a = ap.parse_args()
    os.makedirs(a.figs, exist_ok=True)
    T = f"{a.out}/tables"
    os.makedirs(T, exist_ok=True)
    C = pd.read_parquet(a.corpus, columns=["id", "month", "date", "norm"])
    M = pd.read_parquet(f"{a.pm}/mentions.parquet")
    hours = C.groupby("month").size() / 60
    months = hours.index

    # ---- 1. hits by seed and tier
    tiers = ["exact", "exact_filtered", "variant_confirmed", "candidate"]
    H = M.groupby(["seed", "tier"]).agg(mentions=("cue", "size"), minutes=("cue", "nunique"),
                                         programmes=("id", "nunique"), first=("month", "min"),
                                         last=("month", "max")).reset_index()
    H["seed"] = pd.Categorical(H.seed, SEEDS); H["tier"] = pd.Categorical(H.tier, tiers)
    H.sort_values(["seed", "tier"]).to_csv(f"{T}/hits_by_seed_tier.csv", index=False)
    M[M.tier == "exact_filtered"].groupby(["seed", "rule"]).agg(mentions=("cue", "size"), first=("month", "min"),
                                                                last=("month", "max")).to_csv(f"{T}/filter_rules.csv")
    nonc = M[M.tier.isin(["variant_confirmed", "candidate"])]
    nonc.groupby(["seed", "tier", "rule", "form"]).size().rename("mentions").reset_index() \
        .sort_values(["seed", "tier", "mentions"], ascending=[True, True, False]).to_csv(f"{T}/variant_forms.csv",
                                                                                         index=False)
    # Tables with caption text snippets stay out of the public repo (captions/data is git-ignored).
    AUD = f"{a.pm}/audit"
    os.makedirs(AUD, exist_ok=True)
    nonc[["seed", "tier", "rule", "form", "score", "id", "wall", "context"]].to_csv(
        f"{AUD}/variant_and_candidate_mentions.csv", index=False)
    M[M.tier == "exact_filtered"][["seed", "rule", "form", "id", "wall", "context"]].to_csv(
        f"{AUD}/filtered_mentions.csv", index=False)

    # ---- 2. monthly rates (exact tier) per seed and per group, minutes as the unit
    ex = M[M.tier == "exact"]
    cue_seeds = ex.groupby("cue").seed.agg(set)
    R = pd.DataFrame(index=months)
    R["captioned_hours"] = hours  # unrounded; rates below use it directly
    for s in SEEDS:
        R[f"{s}_mentions"] = ex[ex.seed == s].groupby("month").size().reindex(months, fill_value=0)
        R[f"{s}_minutes"] = ex[ex.seed == s].groupby("month").cue.nunique().reindex(months, fill_value=0)
    cm = C.month.reindex(cue_seeds.index)
    grp = {"strict_kalshi": cue_seeds.apply(lambda x: "kalshi" in x),
           "non_kalshi_pm": cue_seeds.apply(lambda x: "kalshi" not in x),
           "any_pm": cue_seeds.apply(lambda x: True),
           "brand_any": cue_seeds.apply(lambda x: bool(x & set(BRANDS))),
           "concept_only": cue_seeds.apply(lambda x: x == {CONCEPT})}
    for gname, mask in grp.items():
        R[f"{gname}_minutes"] = cm[mask].value_counts().reindex(months, fill_value=0)
    for tier in ["variant_confirmed", "candidate"]:
        for s in SEEDS:
            R[f"{s}_{tier}"] = M[(M.seed == s) & (M.tier == tier)].groupby("month").size().reindex(months,
                                                                                                fill_value=0)
    # Kalshi sensitivity series (minutes): exact + slot variants; exact + K4-filtered (unidentified ad)
    kv = M[(M.seed == "kalshi") & ((M.tier == "exact") | M.rule.str.startswith("slot:"))]
    R["kalshi_exact_plus_slot_minutes"] = kv.groupby("month").cue.nunique().reindex(months, fill_value=0)
    k4 = M[(M.seed == "kalshi") & ((M.tier == "exact") | (M.rule == "K4_unidentified_ad"))]
    R["kalshi_exact_plus_K4_minutes"] = k4.groupby("month").cue.nunique().reindex(months, fill_value=0)
    rate_cols = [c for c in R.columns if c.endswith("_minutes")]
    for c in rate_cols:
        R[c.replace("_minutes", "_rate_per_1000h")] = (R[c] / R.captioned_hours * 1000).round(3)
    R.index.name = "month"
    R.to_csv(f"{T}/monthly_rates.csv")

    # ---- 3. pre/post descriptive comparison (no causal claim)
    def mean_rate(col, lo, hi):
        sub = R.loc[(R.index >= lo) & (R.index <= hi)]
        return sub[col.replace("_rate_per_1000h", "_minutes")].sum() / sub.captioned_hours.sum() * 1000

    pp = []
    for col in [c for c in R.columns if c.endswith("_rate_per_1000h")]:
        name = col.replace("_rate_per_1000h", "")
        full_pre = mean_rate(col, "2023-01", "2025-11")
        pre, post = mean_rate(col, *PRE12), mean_rate(col, *POST12)
        pp.append(dict(measure=name, rate_2023_01_to_2025_11=round(full_pre, 3), rate_pre12=round(pre, 3),
                       rate_post12=round(post, 3), post12_over_pre12=round(post / pre, 2) if pre else np.nan,
                       minutes_pre12=int(R.loc[PRE12[0]:PRE12[1], f"{name}_minutes"].sum()),
                       minutes_post12=int(R.loc[POST12[0]:POST12[1], f"{name}_minutes"].sum())))
    PP = pd.DataFrame(pp)
    PP.to_csv(f"{T}/pre_post.csv", index=False)

    # ---- 4. seed co-occurrence (minute and programme level, exact tier)
    co = []
    by_prog = ex.groupby("id").seed.agg(set)
    for x, y in itertools.combinations(SEEDS, 2):
        co.append(dict(seed_a=x, seed_b=y,
                       same_minute=int(cue_seeds.apply(lambda s: x in s and y in s).sum()),
                       same_programme=int(by_prog.apply(lambda s: x in s and y in s).sum())))
    tot = [dict(seed_a=s, seed_b=s, same_minute=int(cue_seeds.apply(lambda z: s in z).sum()),
                same_programme=int(by_prog.apply(lambda z: s in z).sum())) for s in SEEDS]
    CO = pd.DataFrame(tot + co)
    CO.to_csv(f"{T}/seed_cooccurrence.csv", index=False)

    # ---- 5. collocates: combine, overlap, pre/post change
    files = sorted(glob.glob(f"{a.pm}/colloc/*__*.csv"))
    K = pd.concat([pd.read_csv(f) for f in files], ignore_index=True) if files else pd.DataFrame()
    K.to_csv(f"{T}/collocates_all_candidates.csv", index=False)
    KC = K[K.collocate]
    KC.to_csv(f"{T}/collocates.csv", index=False)
    sets = {s: set(KC[(KC.seed == s) & (KC.period == "all")].ngram) for s in KC.seed.unique()}
    ov = []
    for x, y in itertools.combinations_with_replacement(sorted(sets), 2):
        A_, B_ = sets[x], sets[y]
        inter = A_ & B_
        ov.append(dict(seed_a=x, seed_b=y, n_a=len(A_), n_b=len(B_), intersection=len(inter),
                       jaccard=round(len(inter) / len(A_ | B_), 3) if A_ | B_ else np.nan,
                       overlap_coef=round(len(inter) / min(len(A_), len(B_)), 3) if min(len(A_), len(B_)) else np.nan,
                       only_a=len(A_ - B_), only_b=len(B_ - A_),
                       shared_terms="; ".join(sorted(inter, key=lambda g: -KC[(KC.seed == x) & (KC.ngram == g) &
                                                                             (KC.period == "all")].g2.max())[:40])))
    pd.DataFrame(ov).to_csv(f"{T}/collocate_overlap.csv", index=False)
    # membership matrix: which seeds each collocate belongs to
    allterms = sorted(set().union(*sets.values())) if sets else []
    mem = pd.DataFrame({s: [g in sets[s] for g in allterms] for s in sorted(sets)}, index=allterms)
    mem["n_seeds"] = mem.sum(axis=1)
    mem.index.name = "ngram"
    mem.sort_values("n_seeds", ascending=False).to_csv(f"{T}/collocate_membership.csv")
    # pre vs post collocate sets per seed
    ppc = []
    for s in KC.seed.unique():
        pre = set(KC[(KC.seed == s) & (KC.period == "pre")].ngram)
        post = set(KC[(KC.seed == s) & (KC.period == "post")].ngram)
        if not pre and not post:
            continue
        ppc.append(dict(seed=s, n_pre=len(pre), n_post=len(post), both=len(pre & post),
                        jaccard=round(len(pre & post) / len(pre | post), 3) if pre | post else np.nan,
                        only_pre="; ".join(sorted(pre - post)[:60]), only_post="; ".join(sorted(post - pre)[:60])))
    pd.DataFrame(ppc).to_csv(f"{T}/collocates_pre_vs_post.csv", index=False)

    # ---- 6. stability metrics: how do they relate to each other?
    st = []
    for s in sets:
        k = KC[(KC.seed == s) & (KC.period == "all")]
        if len(k) < 5:
            continue
        cols = ["log2_ratio", "g2", "share_in_seed_ctx", "seed_month_coverage", "seed_month_entropy",
                "seed_month_entropy_clusters", "templated_ctx_share", "seed_peak_share", "corpus_rate_cv", "rho_with_seed_rate",
                "repeat_ratio"]
        cr = k[cols].corr(method="spearman").round(2)
        cr.insert(0, "seed", s)
        st.append(cr)
    if st:
        pd.concat(st).to_csv(f"{T}/stability_metric_correlations.csv")

    # ---- 7. associated-term minutes WITHOUT any seed hit (not counted as seed content)
    seed_cues = set(cue_seeds.index)
    texts, mos = C.norm.tolist(), C.month.tolist()
    flags = [{s: True for s in SEEDS} if i in seed_cues else {} for i in range(len(C))]
    parts = [(texts[k::56], mos[k::56], flags[k::56]) for k in range(56)]
    out = collections.Counter()
    if sets:
        with Pool(a.procs, initializer=init, initargs=(sets,)) as p:
            for o in p.imap_unordered(assoc_pass, parts):
                out.update(o)
    AT = pd.DataFrame(index=months)
    for s in sets:
        AT[f"{s}_assoc_minutes_no_seed"] = pd.Series({m: out.get((s, m, False), 0) for m in months})
        AT[f"{s}_assoc_rate_per_1000h"] = (AT[f"{s}_assoc_minutes_no_seed"] / hours * 1000).round(2)
    AT.index.name = "month"
    AT.to_csv(f"{T}/associated_term_minutes.csv")

    # ---- figures
    figs(R, PP, CO, KC, K, AT, sets, a.figs, a.pm, M)


def figs(R, PP, CO, KC, K, AT, sets, out, pm, M):
    # Line charts stop at 2026-11: 2026-12 is a partial month (values stay in the tables).
    R = R[R.index <= "2026-11"]
    AT = AT[AT.index <= "2026-11"]
    x = month_ts(R)

    def end_labels(ax, items, xpos):
        """Direct labels at line ends, nudged apart vertically so they do not collide."""
        items = sorted(items, key=lambda t: t[1])
        lo, hi = ax.get_ylim()
        gap = (hi - lo) * 0.06
        placed = []
        for lab, yv in items:
            y = yv if not placed else max(yv, placed[-1] + gap)
            placed.append(y)
            ax.annotate(lab, (xpos, yv), xytext=(xpos + pd.Timedelta(days=12), y), fontsize=8, color=INK,
                        va="center", arrowprops=dict(arrowstyle="-", color=GRID, lw=0.6))

    # F1: groups, full range + zoom on the pre-partnership period (separate panel, own y-scale)
    fig, (ax, az) = plt.subplots(2, 1, figsize=(11, 6.6), gridspec_kw=dict(height_ratios=[1.6, 1]))
    groups = [("any_pm", "any prediction-market seed"), ("non_kalshi_pm", "non-Kalshi seeds only"),
              ("strict_kalshi", "Kalshi (strict)")]
    for g, lab in groups:
        ax.plot(x, R[f"{g}_rate_per_1000h"], color=GROUP_COL[g], lw=2)
    mark_periods(ax); style(ax)
    end_labels(ax, [(lab, R[f"{g}_rate_per_1000h"].iloc[-1]) for g, lab in groups], x[-1])
    ax.set_xlim(x[0], x[-1] + pd.Timedelta(days=200))
    ax.set_ylabel("minutes with a hit\nper 1,000 captioned hours", color=INK, fontsize=9)
    ax.set_title("Minutes mentioning a prediction-market seed (exact tier), CNN captions 2023-01 → 2026-11",
                 loc="left", fontsize=10, color=INK)
    ax.text(pd.Timestamp(PARTNERSHIP), ax.get_ylim()[1] * 0.97, " CNN–Kalshi partnership (2025-12-02)", fontsize=8,
            color=INK2, va="top")
    ax.text(pd.Timestamp(AD_GAP[0]), ax.get_ylim()[1] * 0.97, " ad captions missing", fontsize=7, color=INK2,
            va="top")
    pre = R[R.index <= "2025-11"]
    xp = month_ts(pre)
    for g, lab in groups:
        az.plot(xp, pre[f"{g}_rate_per_1000h"], color=GROUP_COL[g], lw=2)
    mark_periods(az); style(az)
    end_labels(az, [(lab, pre[f"{g}_rate_per_1000h"].iloc[-1]) for g, lab in groups], xp[-1])
    az.set_xlim(xp[0], xp[-1] + pd.Timedelta(days=170))
    az.set_title("Zoom: 2023-01 → 2025-11 (own y-scale)", loc="left", fontsize=9, color=INK)
    az.set_ylabel("per 1,000 h", color=INK, fontsize=9)
    fig.text(0.01, 0.01, "Grey band: IA captions largely lack ad minutes (2023-09-26 → 2024-02-12). Rates use captioned "
             "hours as denominator (IA outage days lower it). 2026-12 (partial) omitted from the lines.", fontsize=7,
             color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(f"{out}/fig1_groups_monthly.png", dpi=150); plt.close(fig)

    # F2: small multiples per seed, exact vs non-canonical tiers
    fig, axs = plt.subplots(2, 3, figsize=(13, 6), sharex=True)
    for ax, s in zip(axs.flat, SEEDS):
        ax.bar(x, R[f"{s}_minutes"], width=20, color=COL[s], label="exact")
        nc = R[f"{s}_variant_confirmed"] + R[f"{s}_candidate"]
        if nc.sum():
            ax.plot(x, nc, color=INK2, lw=1, ls=":", label="variant + candidate (not hits)")
        mark_periods(ax); style(ax)
        tot = int(R[f"{s}_minutes"].sum())
        ax.set_title(f"{LABEL[s]}  (exact: {tot} minute{'s' if tot != 1 else ''})", loc="left", fontsize=9, color=INK)
        ax.xaxis.set_major_locator(matplotlib.dates.YearLocator())
        ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%Y"))
    axs[0, 0].legend(frameon=False, fontsize=7)
    fig.supylabel("caption minutes per month (raw count)", fontsize=9, color=INK)
    fig.text(0.01, 0.005, "2023-01 → 2026-11 (2026-12, partial, omitted). Grey band: ad captions missing at IA. "
             "Dashed line: 2025-12-02.", fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.02, 1, 1)); fig.savefig(f"{out}/fig2_seeds_monthly.png", dpi=150); plt.close(fig)

    # F2b: Kalshi strict vs with slot variants (false negatives) vs with K4
    fig, ax = plt.subplots(figsize=(11, 3.8))
    for col, lab, c, ls in [("kalshi_exact_plus_slot_minutes", "exact + slot variants (kelce, corsi, ...)", INK2, "-"),
                            ("kalshi_minutes", "exact (strict)", COL["kalshi"], "-")]:
        y = R[col.replace("_minutes", "_rate_per_1000h")]
        ax.plot(x, y, color=c, lw=2, ls=ls)
    mark_periods(ax); style(ax)
    end_labels(ax, [("exact + slot variants (kelce, corsi, ...)", R.kalshi_exact_plus_slot_rate_per_1000h.iloc[-1]),
                    ("exact (strict)", R.kalshi_rate_per_1000h.iloc[-1])], x[-1])
    ax.set_xlim(pd.Timestamp("2025-01-01"), x[-1] + pd.Timedelta(days=150))
    ax.set_ylabel("minutes per 1,000 captioned hours", fontsize=9, color=INK)
    ax.set_title("Kalshi: strict hits vs. adding slot-confirmed transcription variants (2025-01 →)", loc="left",
                 fontsize=10, color=INK)
    fig.tight_layout(); fig.savefig(f"{out}/fig2b_kalshi_variants.png", dpi=150); plt.close(fig)

    # F3: tier composition per seed (100% bars on a linear axis; totals as labels)
    H = M.groupby(["seed", "tier"]).size().unstack(fill_value=0).reindex(SEEDS).fillna(0)
    tiers_order = ["exact", "exact_filtered", "variant_confirmed", "candidate"]
    H = H.reindex(columns=tiers_order, fill_value=0)
    tot = H.sum(axis=1)
    share = H.div(tot.replace(0, np.nan), axis=0).fillna(0)
    fig, ax = plt.subplots(figsize=(9, 3.4))
    left = np.zeros(len(H))
    tcol = {"exact": INK, "exact_filtered": "#ec4647", "variant_confirmed": "#8a8a8a", "candidate": "#c8c8c8"}
    names = [LABEL[s] for s in H.index]
    for t in tiers_order:
        v = share[t].values
        ax.barh(names, v, left=left, color=tcol[t], label=t, edgecolor="white", lw=1)
        left += v
    for i, s in enumerate(H.index):
        parts = ", ".join(f"{t.split('_')[0] if t != 'exact_filtered' else 'filtered'} {int(H.loc[s, t])}"
                          for t in tiers_order if H.loc[s, t])
        ax.text(1.01, i, f"n={int(tot[s])}  ({parts})" if tot[s] else "n=0", va="center", fontsize=7, color=INK)
    ax.set_xlim(0, 1); ax.invert_yaxis(); style(ax); ax.grid(axis="x", color=GRID)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.legend(frameon=False, fontsize=7, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    ax.set_title("Seed mentions by tier, share of all matched mentions (only 'exact' counts as a hit)", loc="left",
                 fontsize=10, color=INK)
    fig.tight_layout(); fig.savefig(f"{out}/fig3_tiers.png", dpi=150, bbox_inches="tight"); plt.close(fig)

    # F4: association vs temporal stability, per seed with collocates
    ss = [s for s in SEEDS if s in sets and len(sets[s]) >= 5]
    if ss:
        fig, axs = plt.subplots(1, len(ss), figsize=(5 * len(ss), 4.6), squeeze=False)
        for ax, s in zip(axs[0], ss):
            k = KC[(KC.seed == s) & (KC.period == "all")]
            ax.scatter(k.seed_month_entropy, k.log2_ratio, s=8 + 60 * k.coverage / k.coverage.max(), color=COL[s],
                       alpha=0.55, edgecolor="white", lw=0.5)
            lab = pd.concat([k.nlargest(8, "g2"), k.nsmallest(4, "seed_month_entropy"),
                             k.nlargest(4, "seed_month_entropy")]).drop_duplicates("ngram")
            lab = lab.assign(px=lab.seed_month_entropy.round(2), py=lab.log2_ratio.round(1)).drop_duplicates(["px", "py"])
            for r in lab.itertuples():
                ax.annotate(r.ngram, (r.seed_month_entropy, r.log2_ratio), fontsize=6.5, color=INK,
                            xytext=(3, 2), textcoords="offset points")
            style(ax)
            ax.set_xlabel("temporal stability: normalised entropy over seed-active months", fontsize=8, color=INK)
            ax.set_ylabel("association: log2 ratio vs background", fontsize=8, color=INK)
            ax.set_title(f"{LABEL[s]}: {len(k)} collocates (size = share of seed contexts)", loc="left",
                         fontsize=9, color=INK)
        fig.tight_layout(); fig.savefig(f"{out}/fig4_association_vs_stability.png", dpi=150); plt.close(fig)

    # F5: cross-seed overlap (Jaccard)
    if len(sets) >= 2:
        ks = [s for s in SEEDS if s in sets]
        Jm = np.array([[len(sets[p] & sets[q]) / len(sets[p] | sets[q]) if sets[p] | sets[q] else 0 for q in ks]
                       for p in ks])
        Im = np.array([[len(sets[p] & sets[q]) for q in ks] for p in ks])
        fig, ax = plt.subplots(figsize=(1.6 * len(ks) + 2, 1.4 * len(ks) + 1))
        ax.imshow(Jm, cmap="Blues", vmin=0, vmax=1)
        for i in range(len(ks)):
            for j in range(len(ks)):
                ax.text(j, i, f"J={Jm[i, j]:.2f}\nn={Im[i, j]}", ha="center", va="center", fontsize=8,
                        color="white" if Jm[i, j] > 0.5 else INK)
        ax.set_xticks(range(len(ks)), [LABEL[s] for s in ks], fontsize=8)
        ax.set_yticks(range(len(ks)), [LABEL[s] for s in ks], fontsize=8)
        ax.set_title("Collocate-set overlap (Jaccard; n = shared terms)", loc="left", fontsize=10, color=INK)
        fig.tight_layout(); fig.savefig(f"{out}/fig5_collocate_overlap.png", dpi=150); plt.close(fig)

    # F6: monthly corpus rate of top collocates per seed (row-normalised heatmap)
    tm = pd.read_parquet(f"{pm}/colloc/term_month_counts.parquet")
    hours = R.captioned_hours
    for s in ss:
        k = KC[(KC.seed == s) & (KC.period == "all")].nlargest(30, "g2")
        piv = tm[tm.ngram.isin(k.ngram)].pivot_table(index="ngram", columns="month", values="count",
                                                     aggfunc="sum").reindex(columns=R.index).fillna(0)
        rate = piv.div(hours, axis=1) * 1000
        rate = rate.reindex(k.ngram)
        norm = rate.div(rate.max(axis=1), axis=0).fillna(0)
        fig, ax = plt.subplots(figsize=(12, 0.22 * len(norm) + 1.6))
        ax.imshow(norm.values, aspect="auto", cmap="Blues", vmin=0, vmax=1, interpolation="nearest")
        ax.set_yticks(range(len(norm)), [f"{g}  (H={e:.2f})" for g, e in zip(norm.index, k.seed_month_entropy)],
                      fontsize=7)
        ticks = [i for i, m in enumerate(R.index) if m.endswith("-01") or m.endswith("-07")]
        ax.set_xticks(ticks, [R.index[i] for i in ticks], fontsize=7)
        pi = list(R.index).index("2025-12")
        ax.axvline(pi - 0.5, color="#ec4647", lw=1)
        g0, g1 = list(R.index).index("2023-09"), list(R.index).index("2024-02")
        ax.axvspan(g0 - 0.5, g1 + 0.5, color="#000000", alpha=0.08, lw=0)
        ax.set_title(f"{LABEL[s]}: corpus-wide monthly rate of its top-30 collocates (each row scaled to its own max; "
                     f"red = 2025-12; grey = ad captions missing; H = stability in seed contexts)", loc="left", fontsize=9, color=INK)
        fig.tight_layout(); fig.savefig(f"{out}/fig6_collocate_heatmap_{s}.png", dpi=150); plt.close(fig)

    # F7: seed minutes vs associated-term minutes without seed (separate panels, no dual axis)
    if ss:
        fig, axs = plt.subplots(2, len(ss), figsize=(4.2 * len(ss), 5), sharex=True, squeeze=False)
        for j, s in enumerate(ss):
            axs[0, j].plot(x, R[f"{s}_minutes"] / R.captioned_hours * 1000, color=COL[s], lw=2)
            axs[0, j].set_title(f"{LABEL[s]}: seed minutes", loc="left", fontsize=9, color=INK)
            axs[1, j].plot(x, AT[f"{s}_assoc_rate_per_1000h"], color=INK2, lw=2)
            axs[1, j].set_title("minutes with ≥1 of its collocates, no seed", loc="left", fontsize=9, color=INK)
            for ax in axs[:, j]:
                mark_periods(ax); style(ax)
        fig.supylabel("per 1,000 captioned hours", fontsize=9, color=INK)
        fig.tight_layout(); fig.savefig(f"{out}/fig7_seed_vs_associated_terms.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
