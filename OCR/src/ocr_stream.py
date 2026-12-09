"""Streaming OCR over a manifest: threaded Drive reads -> bounded queue -> batched PaddleOCR.

Images are never persisted; only raw OCR lines (text, polygon, bbox, score) are written as
Parquet shards. Resumable: frames already present in existing shards are skipped.

Usage (on Colab VM):
  python ocr_stream.py --manifest manifest_week.csv --out /content/drive/MyDrive/nlp4css/ocr_kalshi/ocr_raw/week \
      --threads 24 --batch 16 --shard 500
"""
import argparse
import glob
import json
import os
import queue
import threading
import time

import cv2
import numpy as np
import pandas as pd

STOP = object()


def reader(paths, q, stats, n_threads):
    from concurrent.futures import ThreadPoolExecutor

    def load(p):
        t = time.time()
        try:
            buf = np.frombuffer(open(p, "rb").read(), np.uint8)
            img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            err = None if img is not None else "decode_failed"
        except Exception as e:  # noqa: BLE001
            img, err = None, f"{type(e).__name__}: {e}"
        stats["read_s"] += time.time() - t
        return p, img, err

    # Bounded window: never more than ~2x threads decoded images in flight (ex.map would submit
    # everything up front and buffer decoded frames faster than the GPU drains them -> OOM).
    from concurrent.futures import FIRST_COMPLETED, wait
    window = 2 * n_threads
    it = iter(paths)
    with ThreadPoolExecutor(n_threads) as ex:
        pending = {ex.submit(load, p) for _, p in zip(range(window), it)}
        while pending:
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for f in done:
                q.put(f.result())  # blocks when the queue is full -> backpressure
                nxt = next(it, None)
                if nxt is not None:
                    pending.add(ex.submit(load, nxt))
    q.put(STOP)


def parse_result(r):
    j = r.json["res"] if hasattr(r, "json") else r["res"]
    texts, scores = j.get("rec_texts", []), j.get("rec_scores", [])
    polys, boxes = j.get("rec_polys", []), j.get("rec_boxes", [])
    out = []
    for i, t in enumerate(texts):
        poly = np.asarray(polys[i]).reshape(-1, 2).tolist() if len(polys) > i else None
        box = np.asarray(boxes[i]).tolist() if len(boxes) > i else None
        if box is None and poly is not None:
            xs, ys = [p[0] for p in poly], [p[1] for p in poly]
            box = [min(xs), min(ys), max(xs), max(ys)]
        out.append({"line_id": i, "text": t, "score": float(scores[i]),
                    "x0": box[0], "y0": box[1], "x1": box[2], "y1": box[3],
                    "poly": json.dumps(poly)})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--shard", type=int, default=500)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--det", default="PP-OCRv5_server_det")
    ap.add_argument("--rec", default="en_PP-OCRv5_mobile_rec")
    a = ap.parse_args()

    import torch  # noqa: F401  load torch's NCCL before paddle's (shared libnccl path on Colab)
    from paddleocr import PaddleOCR

    os.makedirs(a.out, exist_ok=True)
    man = pd.read_csv(a.manifest)
    done = set()
    for f in glob.glob(f"{a.out}/frames_*.parquet"):
        done |= set(pd.read_parquet(f, columns=["image_path"]).image_path)
    todo = man[~man.image_path.isin(done)]
    if a.limit:
        todo = todo.head(a.limit)
    shard_id = len(glob.glob(f"{a.out}/frames_*.parquet"))
    print(f"manifest {len(man)}, done {len(done)}, todo {len(todo)}", flush=True)
    if todo.empty:
        return

    ocr = PaddleOCR(text_detection_model_name=a.det, text_recognition_model_name=a.rec,
                    use_doc_orientation_classify=False, use_doc_unwarping=False,
                    use_textline_orientation=False, device="gpu:0")

    meta = todo.set_index("image_path")
    stats = {"read_s": 0.0, "ocr_s": 0.0, "wait_s": 0.0}
    q = queue.Queue(maxsize=128)
    threading.Thread(target=reader, args=(todo.image_path.tolist(), q, stats, a.threads), daemon=True).start()

    lines, frames, n, t0 = [], [], 0, time.time()

    def flush():
        nonlocal lines, frames, shard_id
        if not frames:
            return
        pd.DataFrame(lines).to_parquet(f"{a.out}/lines_{shard_id:05d}.parquet", index=False)
        pd.DataFrame(frames).to_parquet(f"{a.out}/frames_{shard_id:05d}.parquet", index=False)  # written last = commit marker
        shard_id += 1
        lines, frames = [], []

    finished = False
    while not finished:
        batch = []
        tw = time.time()
        while len(batch) < a.batch:
            item = q.get()
            if item is STOP:
                finished = True
                break
            batch.append(item)
        stats["wait_s"] += time.time() - tw
        ok = [(p, img) for p, img, err in batch if err is None]
        for p, _, err in batch:
            if err is not None:
                frames.append({"image_path": p, "n_lines": 0, "error": err, **meta.loc[p].to_dict()})
        if ok:
            to = time.time()
            results = ocr.predict([img for _, img in ok])
            stats["ocr_s"] += time.time() - to
            for (p, img), r in zip(ok, results):
                ls = parse_result(r)
                for l in ls:
                    l.update(image_path=p, img_w=img.shape[1], img_h=img.shape[0])
                lines.extend(ls)
                frames.append({"image_path": p, "n_lines": len(ls), "error": None, **meta.loc[p].to_dict()})
        n += len(batch)
        if len(frames) >= a.shard:
            flush()
            el = time.time() - t0
            print(f"{n}/{len(todo)} frames  {n / el:.2f} fps  wall {el:.0f}s  "
                  f"ocr {stats['ocr_s']:.0f}s  wait-for-io {stats['wait_s']:.0f}s", flush=True)
    flush()
    el = time.time() - t0
    summary = {"frames": n, "wall_s": round(el, 1), "fps": round(n / el, 3),
               "ocr_gpu_s": round(stats["ocr_s"], 1), "io_wait_s": round(stats["wait_s"], 1),
               "threads": a.threads, "batch": a.batch, "det": a.det, "rec": a.rec}
    print("SUMMARY", json.dumps(summary), flush=True)
    with open(f"{a.out}/run_{int(time.time())}.json", "w") as fh:
        json.dump(summary, fh)


if __name__ == "__main__":
    main()
