# CNN caption coverage: aatman vs hazem

*Generated 2026-12-09. CNN (CNNW) only. Code: [`../src/build_cues.py`](../src/build_cues.py),
[`../src/compare_coverage.py`](../src/compare_coverage.py). Reviewed by a second model (Gemini) for code
correctness and overclaims.*

Sources:
- **aatman**: [`aatman/us-cable-news`](https://huggingface.co/datasets/aatman/us-cable-news), `captions/cnn/*.tar`
  (frames not downloaded) and `metadata/cnn/*.json`, which is the Internet Archive (IA) item list.
- **hazem**: [`alabiad-hazem/cnn-captions`](https://huggingface.co/datasets/alabiad-hazem/cnn-captions), `captions.jsonl`.

Both are one caption slice per broadcast minute, with no finer timing. The IA identifier is
`CNNW_<YYYYMMDD>_<HHMMSS>_<Show>`, with start times in UTC.

## Findings

1. **Same source, same content.** In the 25,338 programmes present in both datasets, all 1,522,913 parsed cue rows
   `(id, start, end, text)` are identical. Neither dataset has a row the other lacks. Both are the IA closed captions.
2. **They differ mainly in time window** (programme start, UTC):
   - aatman: 2023-01-01 → 2026-11-15 (the README target ends 2026-11-15)
   - hazem: 2023-12-03 → 2026-12-03
   - Union: 2023-01-01 → 2026-12-03

   | Programmes | n | Where |
   |---|---|---|
   | in both | 25,338 | 2023-12-03 → 2026-11-15 |
   | aatman only | 7,930 | all before 2023-12-03 |
   | hazem only | 430 | 423 after 2026-11-15, plus 7 inside aatman's window (2025-11 → 2026-10). The 7 are also absent from aatman's IA metadata snapshot, possibly added to IA later. |
   | IA-listed, in neither | 12 | 11 list no captions on IA. 1 (`CNNW_20250607_230000_Good_Night_and_Good_Luck_Live_CNN_Special_Event`) does. |

3. **aatman is essentially complete against the IA item list.** It covers 33,268 of 33,280 listed items.
4. **Outages are shared by both datasets, so they come from IA.** 11 days have under 15 captioned wall-clock hours:
   2024-10-11 has 0 h, and the other 10 have 1.1–14.9 h (2024-09-04, 2024-10-12, 2025-04-26 → 28, 2025-05-18 → 21,
   2025-12-30). See [`days_under_15h.csv`](days_under_15h.csv).
5. **Ad minutes are missing from 2023-09-26 to 2024-02-12.** Daily coverage drops to about 18–19.5 h, against about
   23–24 h at other times. In this period the missing minutes cluster in commercial-break slots, and ad phrases
   ("ask your doctor", "1-800", …) fall from about 3–4 per programme to 0.08. Editorial minutes stay intact. Any
   ad-based measure is therefore not comparable across this period. Caption density after 2024-02-13 is also slightly
   higher than in 2023-01 → 08, so do not compare ad rates naively across 2024-02.

![daily coverage](fig_daily_hours.png)

## Files

| File | What |
|---|---|
| `summary.json` | All headline numbers |
| `programme_coverage.csv` | One row per programme: status (both / aatman_only / hazem_only / neither), minutes, IA caption availability |
| `monthly_coverage.csv` | Programmes per source and month, median slices per programme, captioned wall-clock hours |
| `daily_hours.csv` | Unique captioned wall-clock UTC minutes per day, as hours. NaN outside a source's window. |
| `days_under_15h.csv` | Outage days inside each source's window |

Coverage counts unique wall-clock minutes (programme start + slice offset), so that the about 1 minute of overlap
between consecutive IA programmes is not counted twice. `slice_hours_sum_over_programmes` in `summary.json` is the
naive per-programme sum, given for reference.
