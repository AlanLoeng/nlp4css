# OCR pilot: Kalshi on CNN's screen (Jan–May 2026)

On-screen text OCR over CNNW screenshots from the shared Drive (`old_cnn_tv_collection`), to find where and how
Kalshi shows up visually, compared against what is said in the captions.

**Read the report first:** [`report/REPORT.md`](report/REPORT.md) ([PDF](report/REPORT.pdf)).
Headline finding: a recurring "THE ODDS · KALSHI PREDICTION TRACKER" segment in *CNN News Central* at ~9:40 AM ET on weekdays.

## Layout

| Path | What |
|---|---|
| `report/` | Report (MD + PDF), figures, summary tables, `cnnw_data_availability.csv` (per-programme screenshot / caption availability) |
| `src/` | Pipeline scripts (below) |
| `tools/` | Liveness watchers used while the Colab jobs ran |
| `data/` | Local raw and intermediate data. **Not in git**: CNN frames, caption text, OCR dumps, manifests |

## Pipeline

Heavy steps ran on a Colab GPU VM with the Drive mounted. Paths under `/content/drive/MyDrive/nlp4css/…` refer to that mount.

1. `reinventory.py`: list every programme folder with retries. A single cold DriveFS listing under-counts.
2. `build_manifest.py`: build the frame manifest on a 30 s grid from the inventory.
3. `ocr_stream.py`: streaming PaddleOCR over the manifest.
4. `chunk.py`: merge OCR lines into spatial text chunks.
5. `discover.py`: seed-driven collocation discovery around "Kalshi".
6. `dense_probe.py` / `retrieve.py`: hybrid retrieval (fuzzy keyword + EmbeddingGemma-2 dense).
7. `collect_subs.py`: collect the 60 s caption slice SRTs into one cue table.
8. `compare_captions.py`: compare spoken (captions) with visible (OCR) mentions per programme.
9. `report_figs.py`: build the figures and tables in `report/`.
