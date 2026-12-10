# captions

Caption (closed-caption) analysis of CNN broadcasts.

## Data

Two full caption datasets on Hugging Face. Both are Internet Archive closed captions, one slice per broadcast minute:

- [`aatman/us-cable-news`](https://huggingface.co/datasets/aatman/us-cable-news): `captions/` and `metadata/` only. CNN,
  Fox News, MSNBC and CNBC; 2023-01-01 → 2026-11-15.
- [`alabiad-hazem/cnn-captions`](https://huggingface.co/datasets/alabiad-hazem/cnn-captions): CNN only; 2023-12-03 → 2026-12-03.

Raw downloads and parsed cue tables go in `captions/data/`, which git ignores. To reproduce:

```bash
captions/data/raw/dl.sh            # resumable; downloads captions + metadata only, no frames (list in urls.tsv)
python captions/src/build_cues.py --channels cnn
python captions/src/compare_coverage.py
```

`dl.sh` and `urls.tsv` live in the ignored data folder. Rebuild the list from the Hugging Face file tree:
everything under `captions/` and `metadata/`, plus hazem's `captions.jsonl`.

## Results

- [`report/coverage/`](report/coverage/): CNN coverage comparison of the two datasets. In short, they are the same source and are
  identical where they overlap. They differ in time window. There are shared IA outages, and ad-minute captions are
  missing from 2023-09-26 to 2024-02-12.
- [`report/prediction_markets/`](report/prediction_markets/): seed matching (Kalshi, Polymarket, PredictIt, Iowa
  Electronic Markets, ForecastEx, "prediction market"), bottom-up collocation discovery, and a descriptive comparison
  before / after the 2025-12-02 CNN–Kalshi partnership. Code in [`src/pm/`](src/pm/); the corpus is built by
  [`src/build_corpus.py`](src/build_corpus.py).
