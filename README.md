# nlp4css: CNN × Kalshi

How did CNN's news coverage change around its partnership with the prediction market Kalshi, announced on
2 December 2025? The project separates commercial exposure (ads, sponsorship) from editorial reporting and from
broader prediction-market trends. It uses NLP as a measurement tool for social-science questions. The study is
descriptive, not causal.

**Start here:** [`RESEARCH_PLAN.md`](RESEARCH_PLAN.md), the plan for the next phase. It is a proposal for team
discussion; modules, owners and technical choices are not yet decided.

## Data

All material comes from the Internet Archive TV News Archive. Raw data is not stored in this repository.

| Dataset | Contents | Used so far |
|---|---|---|
| [`aatman/us-cable-news`](https://huggingface.co/datasets/aatman/us-cable-news) | Captions (one file per broadcast minute), frames and metadata for CNN, Fox News, MSNBC and CNBC, from 2023-01 | CNN captions |
| [`alabiad-hazem/cnn-captions`](https://huggingface.co/datasets/alabiad-hazem/cnn-captions) | CNN captions, 2024-01 → 2026-12 (the first release began in 2023-12) | CNN captions |
| Shared team Google Drive (`old_cnn_tv_collection`) | CNN screenshots, 2026-01 → 2026-05 | OCR pilot |

The two caption datasets are identical where they overlap. Their union is the CNN caption corpus: 33,985 programmes and
1,983,839 caption minutes, 2023-01-01 → 2026-12-15. For known gaps, see the
[coverage report](captions/report/coverage/README.md).

## Research architecture

**Research dimension × dataset = research module.** The candidate dimensions are prediction-market coverage,
commercial integration, topic coverage, predictive framing and source attribution. Datasets are channel × modality
(captions or frames); selecting a channel's captions and frames together allows an
optional multimodal analysis. All
modules would share one data interface and one measurement methodology under the proposed plan. Details and the candidate module matrix are in the
[research plan](RESEARCH_PLAN.md#2-research-architecture).

## Completed analyses

| Analysis | Main result | Report |
|---|---|---|
| OCR pilot on on-screen text (CNN, Jan–May 2026, 129k frames) | Kalshi appears on screen mainly as a recurring "THE ODDS · KALSHI PREDICTION TRACKER" segment in *CNN News Central*, about 9:40 AM ET on weekdays | [`OCR/report/REPORT.md`](OCR/report/REPORT.md) ([PDF](OCR/report/REPORT.pdf)) |
| Caption coverage (aatman vs hazem) | Same source, identical where they overlap; the datasets differ mainly in time window. Commercial-break captions are missing from 2023-09-26 to 2024-02-12. | [`captions/report/coverage/`](captions/report/coverage/README.md) |
| Prediction markets in CNN captions | Minutes mentioning a prediction market rose 12-fold (12 months before vs after the announcement). The rise began about 10 weeks before the announcement, and 68% of Kalshi's minutes since then are repeated text such as ads and sponsor lines. | [Interactive page](https://alanloeng.github.io/nlp4css/prediction-markets/) ([static version](captions/report/prediction_markets/README.md)) |

These analyses use keyword and corpus statistics only. Semantic measurement is the next phase.

## Repository layout

| Path | What |
|---|---|
| [`RESEARCH_PLAN.md`](RESEARCH_PLAN.md) | Research plan and shared methodology (team discussion draft) |
| [`OCR/`](OCR/) | OCR pilot: code (`src/`), report, figures and tables (`report/`), job watchers (`tools/`) |
| [`docs/`](docs/) | Website (GitHub Pages): interactive results, generated from `captions/src/pm/page/` |
| [`captions/`](captions/) | Caption analyses: code (`src/`, `src/pm/`) and reports (`report/coverage/`, `report/prediction_markets/`) |

`OCR/data/` and `captions/data/` hold local raw and intermediate data and are git-ignored. Each folder's README documents
its data sources, layout and pipeline.
