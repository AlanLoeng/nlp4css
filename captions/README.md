# captions

Placeholder for the caption (closed-caption / SRT) analysis.

Source captions are the 60 s slice SRTs under `<programme>/subtitles/SSSSSS-EEEEEE.srt` on the shared Drive
(`old_cnn_tv_collection`). The top-level `<programme>.srt` files are 0-byte placeholders. See
[`../OCR/report/cnnw_data_availability.csv`](../OCR/report/cnnw_data_availability.csv) for which programmes have captions
(`has_subtitles == True`, 1,014 of 3,595 as of 2026-11-25).

A parser that turns those slices into one cue table already exists: [`../OCR/src/collect_subs.py`](../OCR/src/collect_subs.py).
Raw data goes in `captions/data/`, which git ignores.
