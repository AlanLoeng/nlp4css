# CNN × Kalshi: OCR pilot on on-screen text (Jan–May 2026)

*NLP4CSS. Generated 2026-11-25. Data snapshot: Drive `old_cnn_tv_collection`, re-inventoried 2026-11-25 05:00 UTC.*

## TL;DR

1. **Kalshi content does appear on CNN's screen, and its main form is a recurring CNN segment.** "THE ODDS · KALSHI PREDICTION TRACKER" runs in **CNN News Central at about 9:40 AM ET on weekdays**. It is a lower-third label plus a crawl ("THE ODDS: 48% CHANCE …"), and it often comes with a full-screen chart marked "PREDICTION MARKET ODDS … SOURCE: KALSHI".
2. **The segment shows up almost every time its slot is sampled.** We sampled the weekday News Central 9:20–10:00 ET window in 34 programmes, and **30 of them (88%)** show Kalshi odds graphics. The share was 100% in Feb, Apr and May. In the 4 programmes without it, neither the captions nor the OCR mention odds, so the segment probably did not air that day.
3. **Other on-screen forms are rare but present.** We found Kalshi **advertisements** (16 frames, from March on) and **news about Kalshi** as a topic (5 frames: insider-trading guardrails, Nevada ban, Kalshi head-of-product interview). Outside News Central, `SOURCE: KALSHI` odds graphics appear only occasionally, in OutFront, Newsroom and Inside Politics.
4. **What is said and what is shown measure different things.** Spoken "Kalshi" in captions (n = 209 cues) is mostly **ads** (45%) and **odds citations** (29%). **11% are ASR errors**, such as "KALSHI FILTER" (really *LeafFilter*) and "INTELLIGENCE KALSHI GABBARD". The two channels overlap at programme level (47 programmes have both), but neither can stand in for the other.
5. **The OCR + spatial chunking + matching pipeline works.** OCR reads the wordmark "KalShi". The 1/2026 calibration rules, frozen and applied to Feb–May, held up: `prediction tracker` had 219 frames and 0 false positives, `the odds` 3 FP out of 207, and the fuzzy seed was right in 6 of 8 hits.

## Data and coverage (verified, not taken from earlier summaries)

| | Count |
|---|---|
| Programme folders | 3,595 (2026-01-01 → 2026-05-31, UTC start times) |
| Programmes with screenshots | **1,049** (≈29%, spread evenly across days, hours and shows) |
| Raw screenshots | 214,226 (720×402 JPG) |
| Frames analysed (30 s grid) | **129,277**; 8 unreadable, 7,496 without any text |
| Caption source | 60 s slice SRTs for 1,014 programmes (≈2.0 M cues). Every top-level `<programme>.srt` in this Drive copy is a **0-byte placeholder**. |

- Screenshot filename suffix = seconds from programme start; programme start is in UTC. We checked this against on-screen clocks (±1–2 min).
- Sampling interval is 30 s, except 5 s in 108 programmes from 2026-05-13 on. Those were **down-sampled to 30 s** so that every frame carries equal airtime weight.
- The **first inventory (2026-11-24) under-listed** the folders (828 programmes / 170 k JPGs), because Google Drive FUSE returned partial directory listings. The re-inventory retried each listing. Do not rely on counts from a single cold listing.
- **All data are after the CNN–Kalshi partnership** (announced 2025-12-02). This pilot shows *existence and form*; it cannot say anything about change caused by the partnership.

## Method

```
JPG (Drive) → threaded streaming reader → PP-OCRv5 (server det + en mobile rec, Colab T4)
           → raw lines (text, polygon, bbox, score) → spatial chunking (union-find on geometry)
           → seed matching + collocate discovery → labelled hits → rates per sampled frame
captions (60 s SRT slices) → same matcher → LLM labelling (DeepSeek-v4.1-flash) → rates per programme-hour
```

- **OCR**: 129 k frames in about 5.7 GPU-hours at 6.3 fps. The run was GPU-bound; Drive I/O wait was negligible with 32 reader threads. Total Colab use for the whole pilot was **11.2 CU** (T4 at 1.24 CU/h), covering inventory, OCR, caption collection and embeddings.
- **Spatial chunks**: lines are linked when they are stacked (small vertical gap, horizontal overlap, similar glyph height) or on the same row (vertical overlap, small gap). Headline, lower-third label, crawl, corner bug and clock come out as separate chunks. Known merges: the CNN bug is attached to the headline, and the show bug to the crawl. Raw lines are kept, so chunking can be re-tuned without re-running OCR.
- **Seed matching (`kalshi`)**: substring match on de-spaced text, because OCR glues words, e.g. `KalShiPREDICTION`. The first, token-based matcher missed a whole segment; collocates found it. Fuzzy matching is used only for windows that start at a token start; mid-word windows produced only false positives. **Exact and fuzzy hits are reported separately.**
- **Collocates**: weighted log-odds with an informative Dirichlet prior (Monroe et al. 2008), plus P(seed | term) and P(term | seed) as continuous proximity measures. **Co-occurrence only proposes candidates; it does not decide relevance.** Most frame-level collocates are the stories of the day (Greenland, Hegseth, Orbán).
- **Calibration vs hold-out**: we built the rules on January (matcher, token-start fuzzy, proxies `the odds` / `prediction tracker` / `N% chance`), froze them, and evaluated on Feb–May (table below).
- **Labels**:
  - **Screen**: 260 seed frames. We labelled them with rules (`THE ODDS|PREDICTION TRACKER|SOURCE: KALSHI` → odds graphic; promo or disclaimer text → ad), then reviewed the 23 ambiguous ones by hand from the full frame text.
  - **Captions**: 209 mentions, each with ±3 cues of context, labelled by DeepSeek-v4.1-flash via opencode. In a 20-item stratified spot check we agreed on 19; the disputed item is a joke ("wouldn't put any money on that, on Kalshi") labelled as odds citation.

### Frozen January rules evaluated on Feb–May

| Rule | Frames hit (Feb–May) | Outside Kalshi frames | What the outsiders are |
|---|---:|---:|---|
| `prediction tracker` | 219 | **0** | — |
| `the odds` | 207 | 3 | Obama tweet ("the odds…"), "the odds are good there's life…" |
| `N% chance` | 105 | 8 | recession odds (economists), NASA weather, AI risk; **1 prediction-market app screenshot** ("7% chance · 13.4x payout") |
| seed fuzzy (non-exact) | 8 | 2 FP | "KASH I" (Kash Patel), "Kashinsky" |

The proxies add almost no frames beyond the seed, because the Kalshi label sits in the same lower third. They are useful as **confirmation**, not for **expansion**.

## Results

![monthly](fig1_monthly.png)

*Fig. 1: Left, on-screen Kalshi frames per 1,000 sampled frames. Right, spoken mentions per 100 programme-hours. Both cover the same 1,014 programmes; ASR errors are removed. Tables: `tables/visible_by_month.csv`, `tables/spoken_by_month.csv`.*

![time of day](fig2_time_of_day.png)

*Fig. 2: Odds graphics by Eastern time. The 9:40–9:49 ET bin holds 175 of 237 frames. The cluster stays at the same ET time across the DST switch on 2026-03-08, when it moves from 14:4x to 13:4x UTC, so it is a scheduled segment. Smaller groups: a 7:21 ET repeat on 03-06, and single graphics in OutFront, Newsroom and Inside Politics.*

![shows](fig3_shows.png)

*Fig. 3: By show. News Central: 231 frames in 33 of 197 sampled programmes. Table: `tables/visible_by_show.csv`.*

**Segment presence when its slot is sampled** (`tables/news_central_940_slot.csv`):

| Month | Sampled weekday 9:20–10:00 ET News Central programmes | With Kalshi odds graphic |
|---|---:|---:|
| 2026-01 | 6 | 4 |
| 2026-02 | 7 | 7 |
| 2026-03 | 8 | 6 |
| 2026-04 | 7 | 7 |
| 2026-05 | 6 | 6 |

Earliest occurrence in the data: 2026-01-07. Weekdays seen: Mon–Fri.

**Spoken vs visible (programme level, 1,014 programmes)**: 47 programmes have both, 69 spoken only, 5 visible only, 893 neither. "Spoken only" is mostly Kalshi TV ads. The 30 s screenshot grid rarely lands on the ad's brand card; we checked frames next to ad timestamps, and they show other ads or text-free shots. The rest of "spoken only" is ASR errors.

## Caveats (read before using any number)

- **Sampled-frame prevalence, not exposure.** About 29% of programmes have screenshots, with one frame per 30 s. Short graphics and ads are under-captured, so the counts are lower bounds. Month-to-month changes in frames per 1,000 depend on which programmes were sampled. Prefer the **slot-presence** table for "is the segment there".
- **No pre-partnership data.** Nothing here supports before/after or causal claims.
- **Logos without readable text** are outside OCR's reach. Kalshi's wordmark is text, so it is mostly covered. Aatman's multimodal track should treat purely graphical marks.
- **Captions** in this Drive copy exist only for the 1,014 programmes with slices. Aatman's 3,595-programme caption counts must come from another source. They are probably inflated by ASR errors ("KALSHI FILTER" and others), so it is worth applying the same error filter.
- **Labels**: screen labels are rule-based plus 23 manual decisions. Caption labels come from an LLM with a 20-item spot check, not a formal annotation study.

## Dense retrieval (EmbeddingGemma-2)

- **Setup**: 254,054 unique chunk texts (len ≥ 8), `google/embeddinggemma-2` (Apache-2.0, not gated). `encode_document` on the chunks, `encode_query` on 4 queries: Kalshi odds, prediction-market probabilities, betting odds/payouts, Polymarket/event contracts. On the T4 this took 25 min with max_seq_len 128.
- **Candidate volume was capped by rank, not by a preset cosine cut-off**: top-300 per query. Cosine is poorly separated (p50 ≈ 0.59, p99.9 ≈ 0.73, top ≈ 0.85), so a fixed threshold would be arbitrary. The union gave 467 texts that appear in 981 frames outside the seed frames. DeepSeek labelled all 467 with the frame's other text as context.
- **Result**: *kalshi_specific* 2 texts / 2 frames; *prediction_market* 105 texts / 145 frames; *contextual* 264 / 696; *unrelated* 96 / 138. So dense precision for prediction-market content is ≈15% of candidate frames. The LLM step is necessary, not optional.
- **What dense adds that keywords cannot**: coverage of **prediction markets other than Kalshi**, e.g. "REMARKABLY ACCURATE IRAN BETS ON POLYMARKET", "TRADER'S NEARLY $1M WIN OFF IRAN BETS RAISES INSIDER TRADING QUESTIONS", "'LEGAL LOOPHOLE' OPENS PREDICTION MARKETS TO 18-YEAR-OLDS", "POLICING PREDICTION MARKETS", and the Senate bill to ban sports prediction markets. It concentrates in **March–April** (Smerconish 21 frames, Inside Politics 16, News Central 15, The Story Is 13, Newsroom 13). It adds almost nothing for Kalshi itself: "PREDICTION MARKET ODDS" charts already sit in frames that carry the Kalshi label.

![tiers](fig4_strictness.png)

*Fig. 4: Nested strictness tiers. The tiers are exact `kalshi`, then + fuzzy, then + dense prediction-market text confirmed by the LLM. Fuzzy adds ~1%. Dense roughly doubles March–April, driven by Polymarket and insider-trading coverage. Table: `tables/strictness_tiers_by_month.csv`.*

## Files (Drive `nlp4css/ocr_kalshi/`)

| Path | Content |
|---|---|
| `ocr_raw/all/lines_*.parquet`, `frames_*.parquet` | raw OCR lines (text, poly, bbox, score) + per-frame metadata (programme, offset, UTC time) |
| `analysis/chunks_all.parquet` | spatial chunks with member line ids and bboxes |
| `analysis/seed_hits.csv`, `seed_frames_labeled.csv` | every Kalshi screen hit + frame label |
| `analysis/collocates_*.csv` | collocate tables (log-odds z, P(seed\|term), P(term\|seed), same-chunk share) |
| `analysis/caption_labels.csv`, `caption_mentions.csv`, `program_compare.csv` | caption side + programme-level comparison |
| `analysis/manifest_v2.csv`, `inventory_v2.json` | frame manifest (30 s grid) and verified inventory |
| `captions/cues.parquet` | all caption cues with absolute offsets |
| `report/` | this report, figures, tables |
| `code/` | all scripts (plain Python; run on Colab via `colab` CLI, portable to UniCluster) |
