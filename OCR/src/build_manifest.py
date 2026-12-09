"""Build an image manifest from the Drive inventory (metadata only, no image I/O).

Time-weight normalisation: every show is resampled to a ~30 s grid (5 s dirs from
2026-05-13 onward keep one frame per 30 s), so each kept frame represents ~30 s of
airtime regardless of the original sampling interval.

Usage:
  python OCR/src/build_manifest.py --inventory OCR/data/inventory.json \
      --start 2026-01-05 --end 2026-01-11 --out OCR/data/manifest_week.csv
"""
import argparse
import csv
import datetime as dt
import json
import re

DIR_RE = re.compile(r"CNNW_(\d{8})_(\d{6})_(.+)$")
IMG_RE = re.compile(r"_(\d{6})\.jpg$")
GRID_S = 30
TOL_S = 3  # tolerate 28/29/31/32 s jitter seen in the inventory


def resample(offsets, grid=GRID_S, tol=TOL_S):
    kept, last = [], None
    for o in sorted(offsets):
        if last is None or o - last >= grid - tol:
            kept.append(o)
            last = o
    return kept


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inventory", required=True)
    ap.add_argument("--start", required=True, help="UTC show-start date, inclusive (YYYY-MM-DD)")
    ap.add_argument("--end", required=True, help="UTC show-start date, inclusive")
    ap.add_argument("--root", default="/content/drive/MyDrive/nlp4css/old_cnn_tv_collection")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d0, d1 = dt.date.fromisoformat(a.start), dt.date.fromisoformat(a.end)

    rows, n_raw = [], 0
    for r in json.load(open(a.inventory)):
        m = DIR_RE.match(r["dir"])
        start = dt.datetime.strptime(m[1] + m[2], "%Y%m%d%H%M%S").replace(tzinfo=dt.timezone.utc)
        if not (d0 <= start.date() <= d1):
            continue
        offs = {int(mm[1]): f for f in r["thumbs"] if (mm := IMG_RE.search(f))}
        n_raw += len(offs)
        for o in resample(offs):
            rows.append({
                "image_path": f"{a.root}/{r['dir']}/thumbnails/{offs[o]}",
                "program_dir": r["dir"],
                "show": m[3],
                "show_start_utc": start.isoformat(),
                "offset_s": o,
                "frame_utc": (start + dt.timedelta(seconds=o)).isoformat(),
            })
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} frames kept of {n_raw} raw, {len({r['program_dir'] for r in rows})} programs -> {a.out}")


if __name__ == "__main__":
    main()
