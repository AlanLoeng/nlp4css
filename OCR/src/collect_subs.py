"""Collect 60 s caption slices (subtitles/SSSSSS-EEEEEE.srt) into one cue table.

Top-level <program>.srt files in this Drive copy are 0-byte placeholders (verified 2026-11-25),
so slices are the only caption source; they exist for exactly the 828 programs with screenshots.
Cue times are converted to seconds from programme start (same clock as screenshot offsets).

Usage (Colab VM): python collect_subs.py --out /content/drive/MyDrive/nlp4css/ocr_kalshi/captions/cues.parquet
"""
import argparse
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

BASE = "/content/drive/MyDrive/nlp4css/old_cnn_tv_collection"
SLICE_RE = re.compile(r"^(\d{6})-(\d{6})\.srt$")
TS = r"(\d{2}):(\d{2}):(\d{2})[,.](\d{3})"
CUE_RE = re.compile(rf"{TS}\s*-->\s*{TS}\s*\n(.*?)(?:\n\s*\n|\Z)", re.S)


def secs(h, m, s, ms):
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000


def read_slice(args):
    prog, fname = args
    m = SLICE_RE.match(fname)
    base_s = int(m[1])
    try:
        txt = open(f"{BASE}/{prog}/subtitles/{fname}", encoding="utf-8", errors="replace").read()
    except Exception as e:  # noqa: BLE001
        return [{"program_dir": prog, "slice": fname, "error": f"{type(e).__name__}"}]
    rows = []
    for c in CUE_RE.finditer(txt):
        rows.append({"program_dir": prog, "slice": fname,
                     "start_s": base_s + secs(*c.groups()[0:4]), "end_s": base_s + secs(*c.groups()[4:8]),
                     "text": " ".join(c.group(9).split()), "error": None})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--prefix", default="CNNW_")
    a = ap.parse_args()
    t0 = time.time()
    progs = sorted(p for p in os.listdir(BASE) if p.startswith(a.prefix))

    def list_slices(p):
        try:
            return [(p, f) for f in os.listdir(f"{BASE}/{p}/subtitles") if SLICE_RE.match(f)]
        except FileNotFoundError:
            return []

    with ThreadPoolExecutor(a.threads) as ex:
        jobs = [j for js in ex.map(list_slices, progs) for j in js]
    print(f"{len(jobs)} slices in {len({p for p, _ in jobs})} programs, listed in {time.time() - t0:.0f}s", flush=True)
    rows, done = [], 0
    with ThreadPoolExecutor(a.threads) as ex:
        for r in ex.map(read_slice, jobs, chunksize=16):
            rows.extend(r)
            done += 1
            if done % 5000 == 0:
                print(f"{done}/{len(jobs)} slices {done / (time.time() - t0):.1f}/s", flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_parquet(a.out, index=False)
    print(f"SUMMARY cues {int(df.error.isna().sum())} errors {int(df.error.notna().sum())} "
          f"programs {df.program_dir.nunique()} secs {time.time() - t0:.0f}", flush=True)


if __name__ == "__main__":
    main()
