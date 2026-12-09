"""Flatten raw caption downloads into one cue table per source (minute-level slices).

aatman: captions/<channel>/<channel>_<YYYY-MM>[.partN].tar  ->  <ID>/subtitles/SSSSSS-EEEEEE.srt (one cue each)
hazem:  captions.jsonl  ->  {"id", "start", "end", "text"} per line

Output columns: channel, id, start, end, text, src_file. Duplicate (id, start) rows are kept here and flagged
later, so that overlap between a month tar and its .partN tars stays visible.

Usage:
  python captions/src/build_cues.py --raw captions/data/raw --out captions/data/cues
"""
import argparse, glob, json, os, re, tarfile

import pandas as pd

SRT_TIME = re.compile(r"^\d\d:\d\d:\d\d,\d{3} --> ")
NAME = re.compile(r"^([^/]+)/subtitles/(\d{6})-(\d{6})\.srt$")


def srt_text(b):
    # Each file is one cue: "<index>\n<time> --> <time>\n<text...>". Drop only the index and time lines,
    # so caption text that is itself just a number (e.g. "99") is kept.
    lines = b.decode("utf-8", "replace").splitlines()
    for i, l in enumerate(lines):
        if SRT_TIME.match(l):
            lines = lines[i + 1:]
            break
    return " ".join(l.strip() for l in lines if l.strip())


def aatman(raw, out, channels=None):
    for chdir in sorted(glob.glob(f"{raw}/aatman/captions/*")):
        if channels and os.path.basename(chdir) not in channels:
            continue
        ch = os.path.basename(chdir)
        rows = []
        for tp in sorted(glob.glob(f"{chdir}/*.tar")):
            with tarfile.open(tp) as tar:
                for m in tar:
                    g = NAME.match(m.name) if m.isfile() else None
                    if not g:
                        continue
                    rows.append((ch, g[1], int(g[2]), int(g[3]), srt_text(tar.extractfile(m).read()),
                                 os.path.basename(tp)))
        df = pd.DataFrame(rows, columns=["channel", "id", "start", "end", "text", "src_file"])
        df.to_parquet(f"{out}/aatman_{ch}.parquet", index=False)
        print(ch, len(df), "cues", df.id.nunique(), "programmes", flush=True)


def hazem(raw, out):
    rows = []
    with open(f"{raw}/hazem/captions.jsonl") as f:
        for line in f:
            d = json.loads(line)
            rows.append(("cnn", d["id"], int(d["start"]), int(d["end"]), d.get("text") or "", "captions.jsonl"))
    df = pd.DataFrame(rows, columns=["channel", "id", "start", "end", "text", "src_file"])
    df.to_parquet(f"{out}/hazem_cnn.parquet", index=False)
    print("hazem", len(df), "cues", df.id.nunique(), "programmes", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="captions/data/raw")
    ap.add_argument("--out", default="captions/data/cues")
    ap.add_argument("--only", choices=["aatman", "hazem"])
    ap.add_argument("--channels", nargs="*", help="aatman channels to parse (default: all)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.only != "hazem":
        aatman(a.raw, a.out, a.channels)
    if a.only != "aatman":
        hazem(a.raw, a.out)
