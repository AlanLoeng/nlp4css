# captions

Caption (closed-caption) analysis of CNN broadcasts.

## Data

Two full caption datasets on Hugging Face. Both are Internet Archive closed captions, one slice per broadcast minute:

- [`aatman/us-cable-news`](https://huggingface.co/datasets/aatman/us-cable-news): `captions/` and `metadata/` only. CNN,
  Fox News, MSNBC and CNBC; 2023-01-01 → 2026-11-15.
- [`alabiad-hazem/cnn-captions`](https://huggingface.co/datasets/alabiad-hazem/cnn-captions): CNN only. First release 2023-12-03 → 2026-12-03 (`captions.jsonl`, used in the coverage report); release of
  2026-12-17 covers 2024-01-01 → 2026-12-15 (`captions.parquet`). The two are identical where they overlap.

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
- [`report/prediction_markets/`](report/prediction_markets/): what CNN said about prediction markets, when, and how much of
  it is repeated text. This is the static version of the
  [interactive page](https://alanloeng.github.io/nlp4css/prediction-markets/). To rebuild both:

```bash
python captions/src/build_corpus.py          # needs both hazem releases, see its docstring
python captions/src/pm/match_seeds.py
python captions/src/pm/collocates.py
python captions/src/pm/robinhood_check.py
python captions/src/pm/analyze.py            # tables
python captions/src/pm/discover_slots.py     # table of misheard spellings
python captions/src/pm/findings_stats.py     # every number quoted on the page
python captions/src/pm/page/build.py         # page and Markdown, from page/content.py
python captions/src/pm/page/shots.py         # images; also checks the page against the statistics
```
