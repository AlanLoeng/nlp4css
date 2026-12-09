"""Figures + summary tables for the OCR Kalshi report (static PNG, light theme).

Inputs: manifest_v2.csv, ocr_raw/all frames, seed_frames_labeled.csv, compare_all/, llm_label/caption_labels.csv
Outputs (--out): fig1_monthly.png, fig2_time_of_day.png, fig3_shows.png, tables/*.csv
Palette: validated default categorical slots (blue/orange/aqua); aqua < 3:1 contrast -> values are
direct-labelled and every figure has a CSV table.
"""
import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

COL = {"odds_graphic": "#2a78d6", "odds_citation": "#2a78d6", "ad": "#eb6834", "news_about_kalshi": "#1baf7a"}
NAME = {"odds_graphic": "CNN odds segment (graphic / citation)", "odds_citation": "CNN odds segment (graphic / citation)",
        "ad": "Kalshi advertisement", "news_about_kalshi": "News about Kalshi"}
INK, MUTED, GRID, SURF = "#0b0b0b", "#6b6a65", "#e6e5e0", "#fcfcfb"


def style(ax):
    ax.set_facecolor(SURF)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def grouped(ax, df, cats, title, ylabel):
    months = list(df.index)
    w = 0.8 / len(cats)
    for i, c in enumerate(cats):
        xs = [m + (i - (len(cats) - 1) / 2) * w for m in range(len(months))]
        bars = ax.bar(xs, df[c], width=w - 0.03, color=COL[c], label=NAME[c], edgecolor=SURF, linewidth=1)
        for b, v in zip(bars, df[c]):
            if v > 0:
                ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.2g}", ha="center", va="bottom", fontsize=7, color=INK)
    ax.set_xticks(range(len(months)), months)
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.set_ylabel(ylabel, color=MUTED, fontsize=9)
    style(ax)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="OCR/data")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d = a.data
    os.makedirs(f"{a.out}/tables", exist_ok=True)

    frames = pd.concat(pd.read_parquet(f) for f in glob.glob(f"{d}/ocr_raw/all/frames_*.parquet"))
    frames = frames[frames.error.isna()]
    frames["month"] = frames.frame_utc.str[:7]
    lab = pd.read_csv(f"{d}/discovery_all/seed_frames_labeled.csv")
    lab = lab[lab.label != "false_positive"]
    lab["month"] = lab.frame_utc.str[:7]
    lab["program_dir"] = lab.image_path.str.extract(r"(CNNW_\d{8}_\d{6}_[^/]+)/")[0]

    # ---- visible: frames per 1,000 sampled frames, by category and month
    denom = frames.groupby("month").size()
    vis = lab.groupby(["month", "label"]).size().unstack(fill_value=0).reindex(denom.index, fill_value=0)
    vis_rate = vis.div(denom, axis=0) * 1000
    vis_tbl = vis.add_prefix("frames_").join(vis_rate.add_prefix("per1000_")).join(denom.rename("sampled_frames"))
    vis_tbl["programmes_sampled"] = frames.groupby("month").program_dir.nunique()
    vis_tbl["programmes_with_kalshi"] = lab.groupby("month").program_dir.nunique()
    vis_tbl.round(3).to_csv(f"{a.out}/tables/visible_by_month.csv")

    # ---- spoken: mentions per 100 programme-hours (same programmes), LLM-labelled, ASR errors removed
    cl = pd.read_csv(f"{d}/llm_label/caption_labels.csv")
    cm = pd.read_csv(f"{d}/compare_all/caption_mentions.csv")
    cm = cm[cm.kind == "exact"].reset_index(drop=True)
    cl = cl.join(cm[["program_dir"]])
    cl["month"] = cl.program_dir.str[5:9] + "-" + cl.program_dir.str[9:11]
    pc = pd.read_csv(f"{d}/compare_all/program_compare.csv", index_col=0)
    hours = pc[pc.has_both].groupby("month").airtime_s.sum() / 3600
    sp = cl[cl.label.isin(["odds_citation", "ad", "news_about_kalshi"])].groupby(["month", "label"]).size() \
        .unstack(fill_value=0).reindex(hours.index, fill_value=0)
    sp_rate = sp.div(hours, axis=0) * 100
    sp_tbl = sp.add_prefix("mentions_").join(sp_rate.add_prefix("per100h_")).join(hours.rename("programme_hours"))
    sp_tbl["asr_errors_removed"] = cl[cl.label == "asr_error"].groupby("month").size()
    sp_tbl.fillna(0).round(3).to_csv(f"{a.out}/tables/spoken_by_month.csv")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), facecolor=SURF)
    grouped(axes[0], vis_rate, [c for c in ["odds_graphic", "ad", "news_about_kalshi"] if c in vis_rate],
            "On screen (OCR): Kalshi frames per 1,000 sampled frames", "frames / 1,000")
    grouped(axes[1], sp_rate, [c for c in ["odds_citation", "ad", "news_about_kalshi"] if c in sp_rate],
            "Spoken (captions): Kalshi mentions per 100 programme-hours", "mentions / 100 h")
    h1, l1 = axes[0].get_legend_handles_labels()
    h2, l2 = axes[1].get_legend_handles_labels()
    fig.legend(h1 + [h for h, l in zip(h2, l2) if l not in l1], l1 + [l for l in l2 if l not in l1],
               loc="lower center", ncol=4, frameon=False, fontsize=9)
    fig.suptitle("Same 1,014 sampled CNN programmes, Jan–May 2026 (30 s frame grid; ASR errors removed)",
                 fontsize=10, color=MUTED, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    fig.savefig(f"{a.out}/fig1_monthly.png", dpi=150, facecolor=SURF)

    # ---- time of day (ET) of odds graphics
    og = lab[lab.label == "odds_graphic"].copy()
    et = pd.to_datetime(og.frame_utc, utc=True).dt.tz_convert("America/New_York")
    og["et_min"] = et.dt.hour * 60 + et.dt.minute
    og["is_news_central"] = og.show.eq("CNN_News_Central")
    tod = og.groupby((og.et_min // 10) * 10).size()
    tod.rename("frames").to_csv(f"{a.out}/tables/odds_graphic_time_of_day_et.csv")
    fig, ax = plt.subplots(figsize=(10, 3.2), facecolor=SURF)
    ax.bar(tod.index / 60, tod.values, width=10 / 60 * 0.85, color=COL["odds_graphic"], edgecolor=SURF)
    peak = tod.idxmax()
    ax.annotate(f"{int(peak // 60)}:{int(peak % 60):02d}–{int(peak // 60)}:{int(peak % 60) + 9:02d} ET: {tod.max()} frames",
                (peak / 60, tod.max()), xytext=(peak / 60 + 1.2, tod.max() * 0.85), fontsize=9, color=INK,
                arrowprops=dict(arrowstyle="-", color=MUTED))
    ax.set_xlim(0, 24)
    ax.set_xticks(range(0, 25, 3), [f"{h}:00" for h in range(0, 25, 3)])
    ax.set_title("CNN Kalshi odds graphics by time of day (US Eastern, 10-min bins)", loc="left", fontsize=11, color=INK)
    ax.set_ylabel("frames", color=MUTED, fontsize=9)
    style(ax)
    fig.tight_layout()
    fig.savefig(f"{a.out}/fig2_time_of_day.png", dpi=150, facecolor=SURF)

    # ---- per show (visible frames by category) + programme coverage
    show_tot = frames.groupby("show").agg(sampled_frames=("image_path", "size"), programmes=("program_dir", "nunique"))
    sv = lab.groupby(["show", "label"]).size().unstack(fill_value=0)
    st = show_tot.join(sv, how="left").fillna(0)
    st["kalshi_frames"] = st[[c for c in sv.columns]].sum(axis=1)
    st["per1000"] = st.kalshi_frames / st.sampled_frames * 1000
    st["programmes_with_kalshi"] = lab.groupby("show").program_dir.nunique()
    st = st.fillna(0).sort_values("kalshi_frames", ascending=False)
    st.round(3).to_csv(f"{a.out}/tables/visible_by_show.csv")
    top = st[st.kalshi_frames > 0].head(12)[::-1]
    fig, ax = plt.subplots(figsize=(10, 4.6), facecolor=SURF)
    left = 0
    for c in ["odds_graphic", "ad", "news_about_kalshi"]:
        if c in top:
            ax.barh(top.index, top[c], left=left, color=COL[c], label=NAME[c], edgecolor=SURF, linewidth=2)
            left = left + top[c]
    for y, (v, p, n) in enumerate(zip(top.kalshi_frames, top.programmes_with_kalshi, top.programmes)):
        ax.text(v, y, f"  {int(v)} frames · {int(p)} of {int(n)} sampled programmes", va="center", fontsize=8, color=INK)
    ax.set_title("Kalshi on-screen frames by show", loc="left",
                 fontsize=11, color=INK)
    fig.legend(*ax.get_legend_handles_labels(), frameon=False, fontsize=8, loc="lower center", ncol=3)
    style(ax)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.16)
    fig.savefig(f"{a.out}/fig3_shows.png", dpi=150, facecolor=SURF)
    print(vis_tbl.round(2).to_string())
    print(sp_tbl.fillna(0).round(2).to_string())


if __name__ == "__main__":
    main()
