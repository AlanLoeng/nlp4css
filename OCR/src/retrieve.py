"""Hybrid chunk retrieval (fuzzy keyword + EmbeddingGemma-2 dense) and time-series of hits.

Outputs (in --out):
  embeddings.npy / embedding_meta.json   dense chunk vectors (reused across runs)
  hits_<concept>.parquet                 per-chunk evidence: keyword score, dense score, RRF, source
  timeseries.csv                         daily share of frames whose chunks hit each concept
  timeseries.png                         chart

Prevalence = frames with >=1 hit / all OCR'd frames on that day. Frames are on a 30 s grid
(see build_manifest.py), so this is sampled-frame prevalence, not exposure time.

Usage: python retrieve.py --chunks chunks.parquet --frames-dir <ocr_raw_dir> --out <dir>
"""
import argparse
import glob
import json
import os
import re

import numpy as np
import pandas as pd
from rapidfuzz import fuzz

# Concepts come from a JSON file built from discover.py output (seed "kalshi" + collocates
# chosen by inspection). Format: {name: {"tier": "T0|T1|T2|T3", "regex": [...], "fuzzy": [...],
# "query": str|null, "why": "provenance note incl. p_seed_given_term / same_chunk_share"}}
# Tier = proximity to the seed (T0 seed, T1 same-chunk, T2 same-frame, T3 semantic-only);
# match strictness (exact / +fuzzy / +dense) is a separate, nested dimension.
CONCEPTS = {}
TIERS = {}
FUZZY_MIN = 85      # token-level ratio for typo-tolerant brand matching
RRF_K = 60
DENSE_TOP = 200     # dense candidates per query fed into fusion
DENSE_MIN = 0.45    # cosine floor for a dense-only hit (tuned by inspecting examples)


def keyword_score(text, regexes, fuzzy_tokens):
    t = text.lower()
    if any(re.search(r, t) for r in regexes):
        return 100.0, "exact"
    best = 0.0
    for tok in re.findall(r"[a-z0-9]+", t):
        for f in fuzzy_tokens:
            if abs(len(tok) - len(f)) <= 2:
                best = max(best, fuzz.ratio(tok, f))
    return (best, "fuzzy") if best >= FUZZY_MIN else (0.0, None)


def embed(texts, out_dir, model_id="google/embeddinggemma-2"):
    path = f"{out_dir}/embeddings.npy"
    meta_path = f"{out_dir}/embedding_meta.json"
    if os.path.exists(path) and json.load(open(meta_path))["n"] == len(texts):
        return np.load(path), None
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(model_id, device="cuda")
    E = m.encode_document(texts, batch_size=256, normalize_embeddings=True, show_progress_bar=False)
    np.save(path, E.astype(np.float16))
    json.dump({"n": len(texts), "model": model_id}, open(meta_path, "w"))
    return E, m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", required=True)
    ap.add_argument("--frames-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--concepts", required=True, help="concepts JSON (see header)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for k, v in json.load(open(a.concepts)).items():
        CONCEPTS[k] = (v.get("regex", []), v.get("fuzzy", []), v.get("query"))
        TIERS[k] = v.get("tier", "T?")
    ch = pd.read_parquet(a.chunks).reset_index(drop=True)
    frames = pd.concat([pd.read_parquet(f) for f in glob.glob(f"{a.frames_dir}/frames_*.parquet")])
    frames["day"] = pd.to_datetime(frames.frame_utc, utc=True).dt.date

    E, model = embed(ch.text.tolist(), a.out)
    E = E.astype(np.float32)
    if model is None:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer("google/embeddinggemma-2", device="cuda")

    daily = frames.groupby("day").size().rename("n_frames").to_frame()
    frames["week"] = pd.to_datetime(frames.frame_utc, utc=True).dt.tz_localize(None).dt.to_period("W").astype(str)
    by_show = frames.groupby(["show", "week"]).size().rename("n_frames").to_frame()
    for name, (rx, fz, query) in CONCEPTS.items():
        kw = ch.text.apply(lambda t: keyword_score(t, rx, fz))
        ch["kw_score"] = [s for s, _ in kw]
        ch["kw_kind"] = [k for _, k in kw]
        if query:
            q = model.encode_query([query], normalize_embeddings=True)[0].astype(np.float32)
            ch["dense"] = E @ q
        else:
            ch["dense"] = 0.0
        kw_rank = ch.kw_score.rank(ascending=False, method="min").where(ch.kw_score > 0)
        top = ch.dense.nlargest(DENSE_TOP).index if query else []
        dn_rank = ch.dense.rank(ascending=False, method="min").where(ch.index.isin(top) & (ch.dense >= DENSE_MIN))
        ch["rrf"] = (1 / (RRF_K + kw_rank)).fillna(0) + (1 / (RRF_K + dn_rank)).fillna(0)
        ch["source"] = np.select([kw_rank.notna() & dn_rank.notna(), kw_rank.notna(), dn_rank.notna()],
                                 ["both", "keyword", "dense"], None)
        hits = ch[ch.source.notna()].sort_values("rrf", ascending=False)
        hits[["chunk_uid", "image_path", "show", "frame_utc", "text", "x0", "y0", "x1", "y1",
              "kw_score", "kw_kind", "dense", "rrf", "source"]].to_parquet(f"{a.out}/hits_{name}.parquet", index=False)
        # nested strictness tiers: exact ⊂ +fuzzy ⊂ +dense (hybrid)
        tiers = {
            "exact": hits[hits.kw_kind == "exact"],
            "fuzzy": hits[hits.kw_kind.isin(["exact", "fuzzy"])],
            "hybrid": hits,
        }
        for src, sel in tiers.items():
            fr = sel.drop_duplicates("image_path").merge(frames[["image_path", "day"]], on="image_path")
            daily[f"{name}_{src}"] = fr.groupby("day").size().reindex(daily.index).fillna(0) / daily.n_frames
            fs = sel.drop_duplicates("image_path").merge(frames[["image_path", "show", "week"]], on=["image_path", "show"])
            by_show[f"{name}_{src}"] = fs.groupby(["show", "week"]).size().reindex(by_show.index).fillna(0) / by_show.n_frames
        print(f"{name}: frames exact {tiers['exact'].image_path.nunique()}, +fuzzy {tiers['fuzzy'].image_path.nunique()}, "
              f"+dense {tiers['hybrid'].image_path.nunique()}", flush=True)
    daily.to_csv(f"{a.out}/timeseries.csv")
    by_show.to_csv(f"{a.out}/timeseries_by_show_week.csv")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    order = sorted(CONCEPTS, key=lambda k: (TIERS[k], k))  # panels grouped by proximity tier
    fig, axes = plt.subplots(len(order), 1, figsize=(11, 2.2 * len(order)), sharex=True, squeeze=False)
    axes = axes[:, 0]
    tier_bg = {"T0": "#fdf2e9", "T1": "#eaf2f8", "T2": "#f4f6f6", "T3": "#ffffff"}
    for ax, name in zip(axes, order):
        ax.set_facecolor(tier_bg.get(TIERS[name], "#ffffff"))
        for tier, style, lab in (("exact", dict(lw=1.8, color="#1f4e79"), "exact keyword"),
                                 ("fuzzy", dict(lw=1.2, color="#2e86c1", ls="-."), "+ fuzzy (OCR typos)"),
                                 ("hybrid", dict(lw=1.0, color="#e67e22", ls="--"), "+ dense (hybrid)")):
            ax.plot(daily.index, 100 * daily[f"{name}_{tier}"], label=lab, **style)
        ax.set_ylabel("% frames"); ax.set_title(f"[{TIERS[name]}] {name}", loc="left", fontsize=10)
        ax.grid(alpha=0.3)
    axes[0].legend(loc="upper right", fontsize=8)
    fig.suptitle("Share of sampled CNN frames (30 s grid) with matching on-screen text — nested match tiers")
    fig.tight_layout()
    fig.savefig(f"{a.out}/timeseries.png", dpi=130)


if __name__ == "__main__":
    main()
