# Prediction markets in CNN captions, 2023-01 → 2026-12: seeds, collocations, before / after the Kalshi partnership

*Generated 2026-12-10. Code: [`captions/src/build_corpus.py`](../../src/build_corpus.py) and
[`captions/src/pm/`](../../src/pm/). Keyword and corpus statistics only: no dense retrieval, no LLM labels, no
classifier, no causal inference. A second model (Gemini) reviewed the code and the claims.*

## TL;DR

1. **Before November 2025, prediction markets were almost absent from CNN's captions.**
   - Rate of minutes with any exact seed hit, per 1,000 captioned hours:
     - 2023-01 → 2025-11: 4.5
     - the 12 months before the partnership (2024-12 → 2025-11): 10.2
     - the 12 months after (2025-12 → 2026-11): 249.3 (24×)
   - The rise starts in **November 2025, before the partnership was announced on 2025-12-02**. CNN News Central's
     sponsored segment "the odds, brought to you by Kalshi prediction market" first appears on 2025-11-17.
   - These figures are descriptive only. Nothing here separates the partnership from other things that changed at
     the same time.
2. **Strict Kalshi.**
   - 1,662 exact mentions in 1,287 caption minutes.
   - The first genuine exact mention is in 2025-11. The only earlier exact hits (2024-10 and 2025-05) are
     transcription false positives, removed by rules.
   - The strict count misses Kalshi ads that the captioner spelled differently. Inside Kalshi's fixed ad phrases,
     the brand slot holds "kelce" 118 times, "corsi" 78, "corky", "callshe", "calcium", "kalsi" and others.
   - Counting these slot-confirmed variants (211 mentions) adds 208 minutes that have no exact hit. It also moves
     Kalshi's first on-air presence back to **2025-09**: the first slot variant is "callshe trade on anything",
     2025-09-22. The "you swing first" ad itself first appears on 2025-09-15, with the name heard as "karki". That
     form is outside the slots and is not counted.
   - The post/pre ratio over 12 months drops from 24.5× (strict) to 9.4× (with the variants).
3. **The broader prediction-market space.**
   - The concept seed "prediction market" (1,931 mentions) and Polymarket (361) both rise sharply after 2025-11.
   - In about half of the post-partnership "prediction market" contexts, the phrase sits inside recurring scripted
     text:
     - Robinhood's prediction-market ad ("every second is a chance to adjust your position", 297 contexts);
     - Kalshi ads;
     - the Kalshi sponsor line.
   - PredictIt (5 minutes, all 2023-02), Iowa Electronic Markets (1) and ForecastEx (0) are too rare to analyse.
4. **Collocations.**
   - Discovered bottom-up, they fall into three recognisable kinds:
     - scripted promotional and disclosure text, such as ad copy, "brought to you by" and "CNN has a partnership
       with Kalshi" (first 2026-03-21) and "for full disclosure …" (first 2026-05-22);
     - stable industry vocabulary: betting, gambling, trading, odds, chance, insider trading;
     - episodic news topics: Maduro, the Van Dyke insider-trading case, deposit limits, CFTC.
   - **Temporal stability alone does not separate these kinds.** Combined with how much a term rests on recurring
     near-duplicate text (templated share), it largely does (§5). This is exploratory: no labels validate it.
5. **Cross-seed overlap is partial.** Jaccard between collocate sets is 0.08–0.21, and the overlap coefficient
   0.38–0.44. Kalshi and "prediction market" share the most, mainly the sponsor and odds vocabulary. Polymarket's
   distinctive collocates are news-driven: insider trading, Maduro, betting, international site.

## Data

- **Corpus:** the union of aatman and hazem CNN captions, 2023-01-01 → 2026-12-03 (programme start, UTC),
  deduplicated to one caption slice per wall-clock minute: 1,966,881 minutes in 33,698 programmes. For the reason,
  see [`../coverage/`](../coverage/): the two datasets are identical where they overlap, and consecutive IA
  programmes overlap by about 1 minute.
- **Rates** are per 1,000 captioned hours, where captioned hours = unique caption minutes / 60, so that IA outage
  days lower the denominator rather than the rate.
- **Known coverage problems.** These are not corrected; they are flagged in figures (grey band) and here:
  - IA captions largely lack ad minutes from 2023-09-26 to 2024-02-12. Any ad-based mention in this period is
    undercounted. It lies far before the partnership and before any seed hit except PredictIt (2023-02).
  - There are 11 IA outage days (under 15 captioned hours); 2024-10-11 has none.
  - 2026-12 covers only 3 days. It is left out of the line charts and kept in the tables.

## Method

### 1. Seeds and matching tiers ([`seeds.py`](../../src/pm/seeds.py), [`match_seeds.py`](../../src/pm/match_seeds.py))

The six top-down seeds: Kalshi, Polymarket, PredictIt, Iowa Electronic Markets, ForecastEx, and the concept seed
"prediction market". Each mention gets one tier. **Only `exact` counts as a hit** and feeds the collocation analysis.

| Tier | Rule | Counted as hit? |
|---|---|---|
| `exact` | canonical regex (e.g. `\bkalshi(?:'s\|s)?\b`, `\bpoly ?markets?\b`, `\bprediction markets?\b`) | yes |
| `exact_filtered` | canonical spelling removed by a documented false-positive rule | no |
| `variant_confirmed` | non-canonical form confirmed by a documented rule | no, reported separately |
| `candidate` | non-canonical form without confirmation | no, reported separately |

**False-positive rules** (Kalshi only; derived from neighbour-token counts and contexts of exact hits):

| Rule | What it removes | Mentions |
|---|---|---|
| K1 | LeafFilter gutter ad, "kalshi filter" | 21 |
| K2 | Kayla Tausche, "kayla kalshi" | 1 |
| K3 | Tulsi Gabbard, "kalshi gabbard" | 1 |
| K4 | an unidentified ad repeating "coffee? kasie kalshi. kalshi" (2026-07..10). No Kalshi ad language in the same or next minute, so it is unconfirmed rather than proven false. **Sensitivity:** adding it back changes the 12-month post rate from 138.3 to 143.7 (`kalshi_exact_plus_K4`). | 125 (47 minutes) |
| K5 | a person's name ("her brother kalshi … advisor to rfk") | 1 |

**Non-canonical forms**, three sources:

1. **Ambiguous spellings.**
   - "predict it" (104 candidates, mostly the verb phrase: "can't predict it", "experts predict it will …").
   - "predictions market(s)".
   - "forecast ex".
2. **Fuzzy matches.**
   - Matching: a span of 1–3 tokens whose de-spaced string has a rapidfuzz ratio ≥ 85 with the seed.
   - The span must not overlap an exact or ambiguous match, and it must contain at least one rare token (corpus
     count ≤ 20).
   - Why the rare-token gate: IA captions are stenographer output, so errors are phonetic rather than character
     typos. Fuzzy matching over common words returned only ordinary English ("kash" = Kash Patel, 4,776 times;
     "forecast", "predicted it").
3. **Slot fillers (false-negative discovery, Kalshi).**
   - Several bottom-up Kalshi collocates are fixed ad phrases. Where the brand slot of such a phrase holds another
     word, that word is how the captioner heard "Kalshi".
   - Slots used:
     - "with ___ you can / lets you trade on"
     - "heard of ___? yes"
     - "___ trade on anything"
   - A filler counts if it is one token, not a stopword, not the canonical form, and starts with c/k (the /k/ onset).
   - Every filler, including rejected slots, is listed in `tables/kalshi_slot_fillers.csv`. "___ is available in all
     50 states" was rejected because it is mostly DraftKings, and "traders on ___" because it is mostly "wall".

**Confirmation** of ambiguous and fuzzy forms (C1 or C2):
- C1: an exact hit of the same seed in the same programme within ±1 minute.
- C2: an exact hit of another seed in the same minute.

Slot fillers are confirmed by the slot itself.

**Why Robinhood is not a seed.** Robinhood surfaced bottom-up, as an advertiser among the "prediction market"
collocates. It was checked as a candidate top-down seed and not added, for three reasons
([`robinhood_check.py`](../../src/pm/robinhood_check.py), [`tables/robinhood_check.csv`](tables/robinhood_check.csv)):

| Year | Minutes mentioning Robinhood | … with prediction-market context in the same minute | … of which the Robinhood prediction-market ad line |
|---|---|---|---|
| 2023 | 8 | 0 | 0 |
| 2024 | 629 | 0 | 0 |
| 2025 | 1,288 | 2 | 0 |
| 2026 | 858 | 297 | 292 |
| Total | 2,783 | 299 | 292 |

*Prediction-market context = "prediction market(s)", Kalshi, Polymarket or "event contract(s)" in the same minute.*

1. **Most mentions are unrelated.** 89% of Robinhood minutes (2,484) have no prediction-market context. They are the
   brokerage's own brand ads and stock / crypto news. Unlike Kalshi, Polymarket or PredictIt, which only run
   prediction markets, the name Robinhood does not by itself indicate prediction-market content.
2. **The related part is already covered.** 292 of the 299 related minutes are one ad ("with Robinhood prediction
   markets, every second is a chance to adjust your position", 2026-03 and 2026-09 → 11). It contains the phrase
   "prediction market", so the concept seed already captures it, and the template and collocation analysis report it
   (§2, Findings §4).
3. **Editorial coverage linking Robinhood to prediction markets is negligible:** 8 minutes in the whole corpus.

A Robinhood seed would therefore add mostly noise, or, with a same-minute context rule, duplicate the concept seed.
Robinhood is better handled in the next phase as an advertiser entity, alongside Kalshi's ads and sponsorship.

### 2. Contexts and templates ([`collocates.py`](../../src/pm/collocates.py))

- **Context** = ±30 tokens around each exact mention, about 12 s of speech each side. It may cross minute
  boundaries within the programme. Overlapping windows are merged, and the seed's own tokens are masked.
- **Near-duplicate templates.** Ads and sponsor lines are re-captioned live at every airing, so they are never
  string-identical, and exact deduplication finds nothing.
  - Contexts are linked when the Jaccard similarity of word-3-shingles over the core (±10 tokens around the mention)
    is ≥ 0.3, with single linkage. A cluster of ≥ 3 contexts counts as a *template*.
  - The 0.3 threshold sits in the valley of the bimodal max-similarity distribution.
  - "Templated" means recurring text: ads, sponsor bumpers, disclosure lines, and re-aired news packages. It is a
    statistical property, not a semantic label.
  - **Single linkage chains.** The largest Kalshi cluster (216 contexts, 213 on CNN News Central) is held together
    by the anchor bumper "lot of news … the odds, brought to you by Kalshi". It therefore also contains the
    editorial segments (e.g. Harry Enten's odds segment) that end with that bumper; its minimum pairwise Jaccard is
    0.15. "Non-templated" thus also drops those editorial segments. The Robinhood ad cluster (297) and the
    Polymarket clusters (up to 4, min Jaccard 0.81) are tight.
  - Templated share of contexts:

    | Seed | All | Pre-partnership | Post-partnership |
    |---|---|---|---|
    | Kalshi | 59% | 82% of 51 | 58% |
    | prediction market | 51% | 16% | 52% |
    | Polymarket | 17% | 0% | 19% |

### 3. Collocation discovery

- **Candidates:** 1–3-grams whose first and last tokens are not stopwords or bare numbers (sklearn English list plus
  caption fillers), seen in ≥ 5 contexts on ≥ 3 days.
- **Background:** all occurrences in the corpus during the same period as the foreground (all / pre / post), minus
  the foreground. Totals are counted per n-gram order.
- **Association measures:**
  - Dunning G² over the full 2×2 table;
  - log2 ratio (+0.5 smoothing);
  - Monroe et al. weighted log-odds z with an informative corpus prior, as in the OCR pilot;
  - share of the term's corpus occurrences that fall inside seed contexts.
- **Collocate set:** G² ≥ 15.13 (p < 10⁻⁴) and log2 ratio ≥ 1.
- **Runs:** each seed is analysed for all contexts, pre (< 2025-12-02) and post, and *non-templated contexts only*.
  Templated terms are kept, not filtered.
- **Temporal stability**, computed inside the seed's own contexts over its active months (≥ 5 contexts):
  - month coverage;
  - normalised entropy of the monthly co-occurrence rate;
  - peak-month share;
  - an entropy variant that counts each template cluster once.
- **Corpus profile** of each term, independent of the seed: monthly corpus rate, its coefficient of variation, and
  its Spearman correlation with the seed's monthly rate.
- **Cross-seed overlap:** Jaccard, overlap coefficient, intersections and differences between seed collocate sets.

## Findings

### 1. Direct hits ([`tables/hits_by_seed_tier.csv`](tables/hits_by_seed_tier.csv), fig 3)

| Seed | Exact mentions | Minutes | Programmes | First → last | Non-hit tiers |
|---|---|---|---|---|---|
| Kalshi | 1,662 | 1,287 | 906 | 2025-11 → 2026-12 | 149 filtered, 216 confirmed variants (211 slot + 5 fuzzy), 8 candidates |
| prediction market | 1,931 | 1,492 | 943 | 2024-07 → 2026-12 | 7 confirmed, 6 candidates |
| Polymarket | 361 | 279 | 161 | 2024-06 → 2026-12 | none |
| PredictIt | 7 | 5 | 2 | 2023-02 only | 4 confirmed, 110 candidates |
| Iowa Electronic Markets | 1 | 1 | 1 | 2026-04 | none |
| ForecastEx | 0 | 0 | 0 | none | 1 candidate ("forecastle") |

Before 2025-11 the space is close to empty. The scattered hits are:
- PredictIt in a 2023-02 *Smerconish* segment on the government's attempt to shut PredictIt down;
- Polymarket and "prediction markets" around the 2024 election debates (2024-06 → 2024-11, 1–4 minutes a month);
- a small spring-2025 bump in non-Kalshi mentions.

![Fig 3. Seed mentions by tier (share; totals at right)](fig3_tiers.png)

![Fig 2. Monthly exact-hit minutes per seed](fig2_seeds_monthly.png)


### 2. Co-occurrence ([`tables/seed_cooccurrence.csv`](tables/seed_cooccurrence.csv))

| Pair | Shared minutes | Shared programmes |
|---|---|---|
| Kalshi & "prediction market" | 576 | 483 |
| Kalshi & Polymarket | 120 | 98 |
| Polymarket & "prediction market" | 118 | 103 |

About 45% of Kalshi minutes also say "prediction market", much of it the sponsor line "brought to you by Kalshi
prediction market". The rare seeds hardly co-occur with anything.

### 3. Over time; before and after 2025-12-02 ([`tables/monthly_rates.csv`](tables/monthly_rates.csv), [`tables/pre_post.csv`](tables/pre_post.csv), figs 1, 2, 2b)

Minutes per 1,000 captioned hours, 12 months each side:

| Measure | 2023-01 → 2025-11 | Pre 12 (2024-12 → 2025-11) | Post 12 (2025-12 → 2026-11) | Post / pre |
|---|---|---|---|---|
| Kalshi, strict | 2.0 | 5.6 | 138.3 | 24.5 |
| Kalshi, exact + slot variants | 5.7 | 16.1 | 151.8 | 9.4 |
| Polymarket | 1.0 | 1.5 | 29.4 | 19.3 |
| "prediction market" | 2.0 | 4.6 | 165.1 | 36.1 |
| any seed | 4.5 | 10.2 | 249.3 | 24.4 |
| non-Kalshi seeds only (minute has no Kalshi) | 2.5 | 4.6 | 111.1 | 24.3 |

Notes:
- All of strict Kalshi's pre-12 minutes (48) are in 2025-11, and pre-12 rates rest on small counts
  (Polymarket 13 minutes, "prediction market" 39).
- The step happens in 2025-11, two weeks before the announcement. Kalshi ads, as slot variants, appear from 2025-09.
- "Non-Kalshi" rises as steeply as Kalshi. Part of it is other brands' ads, mainly Robinhood's prediction-market ad
  (template, 2026-03 → 11). Part is news coverage of prediction markets: insider trading, the Maduro bet case,
  regulation.
- These are descriptive before/after comparisons. They do not identify the partnership's effect.

![Fig 1. Minutes with a seed hit per 1,000 captioned hours](fig1_groups_monthly.png)

![Fig 2b. Kalshi strict vs. with slot variants](fig2b_kalshi_variants.png)


### 4. Collocations ([`tables/collocates.csv`](tables/collocates.csv), [`tables/collocates_pre_vs_post.csv`](tables/collocates_pre_vs_post.csv), figs 4, 6)

| Seed | Collocates (all) | Non-templated run | Pre | Post |
|---|---|---|---|---|
| Kalshi | 767 | 239 | 51 | 671 |
| Polymarket | 197 | 139 | 7 | 193 |
| prediction market | 641 | 345 | 25 | 527 |

- **Strongest by G², Kalshi:** prediction, prediction market, trade, odds brought, markets, odds, lot of news (the
  News Central bumper), polymarket, then ad copy ("joel stephanie nicholas … trader on kalshi", "passionate about
  culture", "trade daily temperatures").
- **Non-templated contexts only, Kalshi:** prediction market(s), chance, polymarket, trading, betting, odds, insider
  trading, gambling, Marshall Cohen (a CNN reporter), CFTC, "chance that democrats", "partnership".
- **Polymarket:** kalshi, prediction markets, bets, betting, insider trading, Maduro, trading volume, international
  site, Van Dyke (in the captions, a soldier accused of betting on Polymarket on the Maduro operation).
- **"prediction market":** Kalshi, chance, Robinhood ad copy, "sports to culture", "odds brought", "data to cover
  major events" (CNN's disclosure line), gambling, insider trading, and "offer a live view of who might win unlike
  polls … reflect people's expectations" (a recurring line in 43 contexts on 14 shows, 2026-10 → 11; whether ad or
  promo is not identified here).
- **Pre vs post:** the collocate sets barely overlap (Jaccard 0.02–0.03). The pre sets are small (51 / 7 / 25), so
  this is mostly sample size.
  - Pre-partnership Kalshi collocates are the 2025-11 ad and promo copy ("underdog against impossible odds", "swing",
    "thanksgiving in america").
  - Pre-partnership Polymarket collocates are election words (harris, trump, betting, chance).

![Fig 4. Association vs. temporal stability](fig4_association_vs_stability.png)

![Fig 5. Collocate-set overlap](fig5_collocate_overlap.png)

![Fig 6a. Kalshi top collocates over time](fig6_collocate_heatmap_kalshi.png)

![Fig 6b. Polymarket top collocates over time](fig6_collocate_heatmap_polymarket.png)

![Fig 6c. "prediction market" top collocates over time](fig6_collocate_heatmap_prediction_market.png)


### 5. Can the statistics separate stable brand / industry expressions from episodic topics? ([`tables/stability_metric_correlations.csv`](tables/stability_metric_correlations.csv), fig 4)

- **Redundant measures.**
  - log2 ratio and share-in-seed-contexts are rank-identical (ρ = 1.00); either one is enough.
  - The three stability measures (coverage, entropy, peak share) are one dimension (|ρ| ≥ 0.88).
  - The cluster-deduplicated entropy is almost the same as the raw one (ρ ≥ 0.97), so repetition does not drive the
    stability ranking.
- **Association and stability are negatively related** (ρ = −0.41 Kalshi, −0.30 prediction market, −0.12
  Polymarket). The most specific terms are short-lived, because ad flights and news episodes both last weeks to a few
  months. The most stable terms are generic: prediction, market, odds, chance.
- **Stability alone therefore cannot tell brand copy from news topics.** Both are bursty.
- **Adding templated share** (the fraction of a term's contexts that lie in recurring near-duplicate text) gives a
  more readable picture. Templated share ≥ 0.5 vs < 0.5, stability split at the seed's median entropy:

  | | Bursty | Stable |
  |---|---|---|
  | **Templated** | single ad flights and promos ("natural gas prices", "movie scores", "music charts", "win unlike polls") | long-running sponsor and ad copy ("odds brought", "lot of news", "adjust your position", "lets you trade") |
  | **Varied** | news episodes (Maduro, Van Dyke, teleprompter operator, deposit limits, Santos) | industry vocabulary (betting, gambling, trading, insider trading, odds, chance, polymarket) |

  The quadrant cut-offs are arbitrary illustrations: the median is relative, and 0.5 is a round number. The
  continuous measures are in the tables.
- **The corpus-wide profile adds little.** A term's Spearman correlation between its corpus-wide monthly rate and
  the seed's monthly rate is moderate at best (median ρ 0.35 Kalshi, 0.19 Polymarket, 0.37 "prediction market"). It
  is only weakly related to the other metrics (|ρ| ≤ 0.38), because many collocates are common words with their own
  dynamics.

### 6. Associated terms are not seed hits (fig 7, [`tables/associated_term_minutes.csv`](tables/associated_term_minutes.csv))

Minutes containing at least one of a seed's collocates *without* any seed hit are counted separately. They are
dominated by generic collocates (chance, market, odds, trade), so their level says little about prediction-market
content. They must not be read as seed occurrences.

![Fig 7. Seed minutes vs. minutes with collocates but no seed](fig7_seed_vs_associated_terms.png)

## Implications for the next phase

1. **Measure Kalshi with two series.** Use strict exact hits plus slot-confirmed variants, and report both. Strict
   matching misses Kalshi's own ads whenever the captioner mishears the name, as in the "kelce" ad (2026-08 → 12) and
   the "corsi" ad (2025-09 → 11).
2. **The pre-period baseline is close to zero for every seed.** Any ITS or before/after design rests on very few
   pre-period events, and the step starts in 2025-09 (ads) and 2025-11 (sponsored segment), before 2025-12-02. The
   intervention date and the anticipation window need deliberate choices.
3. **Separate scripted from editorial text before interpreting volume.** Half or more of post-period mentions are
   templated: ads, sponsor lines, CNN's disclosure line, and recurring editorial segment bumpers. The near-duplicate template step is cheap and label-free. The
   semantic classifier planned for the next phase should still decide ad / sponsor / editorial explicitly.
4. **For the broader space, "prediction market" plus Polymarket carries the signal.** PredictIt, Iowa Electronic
   Markets and ForecastEx are too rare for statistics on CNN.
5. **Topic-specific collocates (Maduro, Van Dyke, insider trading, CFTC) mark the news stories** through which
   prediction markets entered editorial coverage. They are good probes for the next phase. They are not markers of
   prediction-market content by themselves.

## Files

| Path | What |
|---|---|
| `tables/hits_by_seed_tier.csv`, `filter_rules.csv`, `variant_forms.csv`, `kalshi_slot_fillers.csv` | Matching tiers, rules and forms |
| `tables/monthly_rates.csv`, `pre_post.csv` | Monthly counts and rates per seed, group, tier and sensitivity series; pre/post comparison |
| `tables/seed_cooccurrence.csv` | Seed pairs at minute and programme level |
| `tables/collocates.csv` / `collocates_all_candidates.csv` | Collocates / all candidates with every metric, by seed × run (all, nontemplated, pre, post) |
| `tables/collocate_overlap.csv`, `collocate_membership.csv`, `collocates_pre_vs_post.csv` | Cross-seed and cross-period set relations |
| `tables/stability_metric_correlations.csv` | Spearman correlations between all collocate metrics |
| `tables/associated_term_minutes.csv` | Minutes with collocates but no seed |
| `tables/robinhood_check.csv` | Robinhood as a candidate seed: mentions per year and their prediction-market context |
| `fig1` … `fig7` | See captions in the figures |

Not in the repo (git-ignored, under `captions/data/pm/`): the corpus, the mention table, contexts with caption text,
and audit tables with caption snippets (`audit/filtered_mentions.csv`, `audit/variant_and_candidate_mentions.csv`).

Reproduce:

```bash
python captions/src/build_corpus.py
python captions/src/pm/match_seeds.py
python captions/src/pm/discover_slots.py
python captions/src/pm/collocates.py
python captions/src/pm/analyze.py
python captions/src/pm/robinhood_check.py
```
