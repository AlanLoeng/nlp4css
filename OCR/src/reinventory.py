"""Re-list thumbnails for every programme (DriveFS under-listed on the first pass) and diff
against the existing manifest. Writes inventory_v2.json and the list of programmes whose jpg
count differs. Usage (VM): python reinventory.py --manifest manifest_all.csv --out /content/inv2"""
import argparse, json, os, re, time, collections
from concurrent.futures import ThreadPoolExecutor
import pandas as pd

BASE = "/content/drive/MyDrive/nlp4css/old_cnn_tv_collection"


def scan(d):
    r = {"dir": d, "thumbs": [], "subs": []}
    for sub in ("thumbnails", "subtitles"):
        for attempt in range(3):  # DriveFS can return a partial listing on a cold directory
            try:
                fs = os.listdir(f"{BASE}/{d}/{sub}")
            except FileNotFoundError:
                fs = []
                break
            if fs or attempt == 2:
                break
            time.sleep(2)
        r["thumbs" if sub == "thumbnails" else "subs"] = fs
    return r


ap = argparse.ArgumentParser()
ap.add_argument("--manifest", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
t = time.time()
with ThreadPoolExecutor(16) as ex:
    res = list(ex.map(scan, sorted(os.listdir(BASE))))
json.dump(res, open(f"{a.out}/inventory_v2.json", "w"))
man = pd.read_csv(a.manifest)
old = man.groupby("program_dir").size()
rows = []
for r in res:
    n = sum(f.endswith(".jpg") for f in r["thumbs"])
    if n and n != old.get(r["dir"], 0):
        rows.append((r["dir"], old.get(r["dir"], 0), n))
diff = pd.DataFrame(rows, columns=["program_dir", "old_kept_frames", "new_raw_jpgs"])
diff.to_csv(f"{a.out}/diff.csv", index=False)
c = collections.Counter()
for r in res:
    c["dirs_with_jpg"] += any(f.endswith(".jpg") for f in r["thumbs"])
    c["jpgs"] += sum(f.endswith(".jpg") for f in r["thumbs"])
    c["dirs_with_subs"] += any(f.endswith(".srt") for f in r["subs"])
print("SUMMARY", dict(c), "programmes with new/changed jpgs:", len(diff),
      "new-only programmes:", int((diff.old_kept_frames == 0).sum()), f"secs {time.time() - t:.0f}", flush=True)
