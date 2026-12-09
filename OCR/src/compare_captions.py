"""Compare Kalshi mentions in captions (spoken) vs OCR screen text (visible), on the same programmes.

Inputs: caption cue table (collect_subs.py), OCR chunk table (chunk.py), manifest (30 s grid frames).
Mention detection reuses discover.seed_match (de-spaced substring + token-start fuzzy), so spoken
and on-screen use the same matcher; exact vs fuzzy are kept apart.

Outputs (--out):
  caption_mentions.csv     every caption cue mentioning the seed (program, offset, text, score)
  program_compare.csv      per programme: caption mentions, OCR hit frames, OCR frames, airtime
  alignment.csv            per OCR hit frame: nearest caption mention (s); per caption mention in an
                           imaged programme: nearest OCR hit frame (s)
  by_month.csv / by_show.csv  rates on the common programme set
"""
import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from discover import seed_match  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cues", required=True)
    ap.add_argument("--chunks", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", default="kalshi")
    ap.add_argument("--fuzzy-min", type=float, default=85)
    ap.add_argument("--months", default="", help="comma list like 2026-01 to restrict")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    cues = pd.read_parquet(a.cues)
    cues = cues[cues.error.isna()].copy()
    man = pd.read_csv(a.manifest)
    ch = pd.read_parquet(a.chunks)
    if a.months:
        ms = a.months.split(",")
        man = man[man.frame_utc.str[:7].isin(ms)]
        cues = cues[cues.program_dir.str[5:9].str.cat(cues.program_dir.str[9:11], sep="-").isin(ms)]
        ch = ch[ch.frame_utc.str[:7].isin(ms)]

    # spoken mentions
    cues["score"] = cues.text.apply(lambda t: seed_match(t, a.seed, a.fuzzy_min))
    cm = cues[cues.score > 0].copy()
    cm["kind"] = cm.score.eq(100).map({True: "exact", False: "fuzzy"})
    cm.sort_values(["program_dir", "start_s"]).to_csv(f"{a.out}/caption_mentions.csv", index=False)

    # visible mentions (frame level)
    ch["score"] = ch.text.apply(lambda t: seed_match(t, a.seed, a.fuzzy_min))
    hits = ch[ch.score > 0].groupby("image_path").agg(score=("score", "max"), program_dir=("program_dir", "first"),
                                                       offset_s=("offset_s", "first")).reset_index()

    # common programme set: programmes that have both OCR frames and captions
    ocr_progs = man.groupby("program_dir").agg(ocr_frames=("image_path", "size"),
                                               airtime_s=("offset_s", lambda s: s.max() - s.min() + 30))
    cap_progs = cues.groupby("program_dir").agg(cap_cues=("text", "size"))
    pc = ocr_progs.join(cap_progs, how="outer")
    pc["cap_mentions_exact"] = cm[cm.kind == "exact"].groupby("program_dir").size()
    pc["cap_mentions_all"] = cm.groupby("program_dir").size()
    pc["ocr_hit_frames_exact"] = hits[hits.score == 100].groupby("program_dir").size()
    pc["ocr_hit_frames_all"] = hits.groupby("program_dir").size()
    pc = pc.fillna(0)
    pc["has_both"] = (pc.ocr_frames > 0) & (pc.cap_cues > 0)
    pc["month"] = pc.index.str[5:9] + "-" + pc.index.str[9:11]
    pc["show"] = pc.index.str.replace(r"^CNNW_\d{8}_\d{6}_", "", regex=True)
    pc.to_csv(f"{a.out}/program_compare.csv")

    both = pc[pc.has_both]
    ct = pd.crosstab(both.cap_mentions_exact > 0, both.ocr_hit_frames_exact > 0,
                     rownames=["spoken (caption exact)"], colnames=["visible (OCR exact)"])
    print("common programmes:", len(both))
    print(ct)

    # temporal alignment
    rows = []
    for _, h in hits.iterrows():
        c = cm[cm.program_dir == h.program_dir]
        d = (c.start_s - h.offset_s).abs().min() if len(c) else None
        rows.append({"type": "ocr_hit_frame", "program_dir": h.program_dir, "offset_s": h.offset_s,
                     "score": h.score, "nearest_other_s": d})
    for _, c in cm[cm.program_dir.isin(both.index)].iterrows():
        hh = hits[hits.program_dir == c.program_dir]
        d = (hh.offset_s - c.start_s).abs().min() if len(hh) else None
        rows.append({"type": "caption_mention", "program_dir": c.program_dir, "offset_s": c.start_s,
                     "score": c.score, "nearest_other_s": d, "text": c.text})
    pd.DataFrame(rows).to_csv(f"{a.out}/alignment.csv", index=False)

    for key in ("month", "show"):
        g = both.groupby(key).agg(programmes=("ocr_frames", "size"), airtime_h=("airtime_s", lambda s: s.sum() / 3600),
                                  ocr_frames=("ocr_frames", "sum"),
                                  cap_mentions=("cap_mentions_exact", "sum"),
                                  progs_spoken=("cap_mentions_exact", lambda s: (s > 0).sum()),
                                  ocr_hit_frames=("ocr_hit_frames_exact", "sum"),
                                  progs_visible=("ocr_hit_frames_exact", lambda s: (s > 0).sum()))
        g["spoken_per_hour"] = g.cap_mentions / g.airtime_h
        g["visible_frame_share"] = g.ocr_hit_frames / g.ocr_frames
        g.sort_values("programmes", ascending=False).to_csv(f"{a.out}/by_{key}.csv")
        if key == "month":
            print(g.round(4).to_string())


if __name__ == "__main__":
    main()
