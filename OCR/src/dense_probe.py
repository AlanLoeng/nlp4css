"""Dense probe on unique OCR chunk texts with EmbeddingGemma-2 (VM, GPU).
Writes top-K neighbours per query with cosine scores; dedup keeps cost low.
Usage: python dense_probe.py --texts unique_texts.parquet --out dense_top.parquet --k 300"""
import argparse, time
import numpy as np, pandas as pd
from sentence_transformers import SentenceTransformer

QUERIES = {
    "kalshi_odds": "Kalshi prediction market odds shown on screen",
    "prediction_market": "prediction market probabilities used to explain political events",
    "betting_odds": "betting odds or chance that an event will happen, traders and payouts",
    "platforms": "Polymarket or other prediction markets and event contracts",
}
ap = argparse.ArgumentParser()
ap.add_argument("--texts", required=True); ap.add_argument("--out", required=True); ap.add_argument("--k", type=int, default=300)
a = ap.parse_args()
t = time.time()
texts = pd.read_parquet(a.texts).text.tolist()
m = SentenceTransformer("google/embeddinggemma-2", device="cuda")
m.max_seq_length = 128  # OCR chunks are short; long ad disclaimers truncated
E = m.encode_document(texts, batch_size=64, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False).astype(np.float16)
np.save("/content/unique_emb.npy", E)
print(f"embedded {len(texts)} in {time.time()-t:.0f}s", flush=True)
rows = []
for name, q in QUERIES.items():
    qv = m.encode_query([q], normalize_embeddings=True, convert_to_numpy=True)[0].astype(np.float32)
    s = E.astype(np.float32) @ qv
    idx = np.argsort(-s)[: a.k]
    rows += [{"query": name, "rank": r, "score": float(s[i]), "text": texts[i]} for r, i in enumerate(idx)]
    qs = np.quantile(s, [0.5, 0.99, 0.999])
    print(name, "score quantiles p50/p99/p99.9", np.round(qs, 3), "top", round(float(s[idx[0]]), 3), flush=True)
pd.DataFrame(rows).to_parquet(a.out, index=False)
print(f"SUMMARY done {time.time()-t:.0f}s", flush=True)
