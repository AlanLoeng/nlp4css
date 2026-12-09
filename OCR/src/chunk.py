"""Spatial text chunking: merge raw OCR lines into spatially contiguous text regions.

Two lines are linked (union-find) when they look like the same on-screen text block:
  * stacked: small vertical gap, overlapping horizontally, similar glyph height
  * same row: overlapping vertically, small horizontal gap, similar glyph height
Unrelated regions (lower third vs. ticker vs. corner bug) differ in height or are separated
by gaps, so they stay apart. Raw lines are untouched; chunks keep their member line_ids,
so thresholds can be re-tuned without re-running OCR.

Usage: python chunk.py --raw <ocr_raw_dir> --out <chunks.parquet>
"""
import argparse
import glob
import json

import pandas as pd

P = dict(
    min_score=0.5,      # drop very low-confidence lines before grouping
    h_ratio=1.5,        # max glyph-height ratio inside a chunk
    v_gap=0.6,          # stacked: max vertical gap / min height
    x_overlap=0.2,      # stacked: min horizontal overlap / narrower width
    row_gap=1.2,        # same row: max horizontal gap / min height
    y_overlap=0.5,      # same row: min vertical overlap / min height
)


def linked(a, b):
    ha, hb = a.y1 - a.y0, b.y1 - b.y0
    hmin, hmax = min(ha, hb), max(ha, hb)
    if hmin <= 0 or hmax / hmin > P["h_ratio"]:
        return False
    # stacked lines
    vgap = max(a.y0, b.y0) - min(a.y1, b.y1)
    xov = min(a.x1, b.x1) - max(a.x0, b.x0)
    wmin = min(a.x1 - a.x0, b.x1 - b.x0)
    if 0 <= vgap <= P["v_gap"] * hmin or (vgap < 0 and xov > 0):
        if wmin > 0 and xov / wmin >= P["x_overlap"]:
            return True
    # same row
    yov = min(a.y1, b.y1) - max(a.y0, b.y0)
    hgap = max(a.x0, b.x0) - min(a.x1, b.x1)
    return yov / hmin >= P["y_overlap"] and hgap <= P["row_gap"] * hmin


def chunk_frame(df):
    rows = list(df.itertuples(index=False))
    parent = list(range(len(rows)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(rows)):
        for j in range(i + 1, len(rows)):
            if linked(rows[i], rows[j]):
                parent[find(i)] = find(j)
    groups = {}
    for i, r in enumerate(rows):
        groups.setdefault(find(i), []).append(r)
    out = []
    for k, members in enumerate(groups.values()):
        members.sort(key=lambda r: (round(r.y0 / max(1.0, (r.y1 - r.y0) * 0.6)), r.x0))  # reading order
        out.append({
            "chunk_id": k,
            "text": " ".join(m.text for m in members),
            "line_ids": json.dumps([int(m.line_id) for m in members]),
            "n_lines": len(members),
            "x0": min(m.x0 for m in members), "y0": min(m.y0 for m in members),
            "x1": max(m.x1 for m in members), "y1": max(m.y1 for m in members),
            "mean_score": sum(m.score for m in members) / len(members),
            "glyph_h": sum(m.y1 - m.y0 for m in members) / len(members),
        })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    lines = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{a.raw}/lines_*.parquet"))])
    frames = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{a.raw}/frames_*.parquet"))])
    lines = lines[lines.score >= P["min_score"]]
    out = []
    for path, g in lines.groupby("image_path", sort=False):
        for c in chunk_frame(g):
            c["image_path"] = path
            out.append(c)
    ch = pd.DataFrame(out).merge(
        frames[["image_path", "program_dir", "show", "show_start_utc", "offset_s", "frame_utc"]],
        on="image_path", how="left")
    ch["chunk_uid"] = ch.image_path.str.rsplit("/", n=1).str[-1] + "#" + ch.chunk_id.astype(str)
    ch.to_parquet(a.out, index=False)
    print(f"{len(lines)} lines -> {len(ch)} chunks over {ch.image_path.nunique()} frames; params {P}")


if __name__ == "__main__":
    main()
