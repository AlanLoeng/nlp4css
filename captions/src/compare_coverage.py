"""Compare CNN caption time coverage: aatman (us-cable-news) vs hazem (cnn-captions),
against the Internet Archive item list in aatman's metadata (what should exist).

Unit of coverage = captioned minute (one slice). Programme = IA identifier
<CHANNEL>_<YYYYMMDD>_<HHMMSS>_<Show>, start time UTC.

Usage:
  python captions/src/compare_coverage.py --cues captions/data/cues --meta captions/data/raw/aatman/metadata/cnn \
      --out captions/report
"""
import argparse, glob, json, os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def parse_id(s):
    p = s.str.split("_", n=3, expand=True)
    ts = pd.to_datetime(p[1] + p[2], format="%Y%m%d%H%M%S", errors="coerce", utc=True)
    return p[0], ts, p[3]


def per_programme(cues, tag):
    dup = cues.duplicated(["id", "start"]).groupby(cues.id).sum()
    g = cues.drop_duplicates(["id", "start"]).groupby("id")
    out = pd.DataFrame({f"{tag}_minutes": g.size(), f"{tag}_last_s": g.end.max(),
                        f"{tag}_dup_slices": dup, f"{tag}_chars": g.text.apply(lambda t: t.str.len().sum())})
    return out


def load_meta(d):
    items = []
    for f in sorted(glob.glob(f"{d}/*.json")):
        for it in json.load(open(f))["items"]:
            fmt = it.get("format") or []
            # IA returns a semicolon-separated string ("Closed Caption Text; SubRip; ...") or a list.
            fmt = [x.strip() for x in fmt.split(";")] if isinstance(fmt, str) else list(fmt)
            has_cc = any(f in ("SubRip", "Closed Caption Text") for f in fmt)
            items.append((it["identifier"], it.get("duration_hms") or it.get("duration_raw"), has_cc))
    m = pd.DataFrame(items, columns=["id", "duration", "ia_has_captions"]).drop_duplicates("id").set_index("id")
    m["ia_listed"] = True
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cues", default="captions/data/cues")
    ap.add_argument("--meta", default="captions/data/raw/aatman/metadata/cnn")
    ap.add_argument("--out", default="captions/report/coverage")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    A = pd.read_parquet(f"{a.cues}/aatman_cnn.parquet", columns=["id", "start", "end", "text"])
    H = pd.read_parquet(f"{a.cues}/hazem_cnn.parquet", columns=["id", "start", "end", "text"])
    P = per_programme(A, "aatman").join(per_programme(H, "hazem"), how="outer").join(load_meta(a.meta), how="outer")
    P["ia_listed"] = P.ia_listed.fillna(False).astype(bool)
    P = P.reset_index().rename(columns={"index": "id"})
    P["network"], P["start_utc"], P["show"] = parse_id(P.id)
    P = P[P.network == "CNNW"].copy()
    P["month"] = P.start_utc.dt.strftime("%Y-%m")
    P["in_aatman"], P["in_hazem"] = P.aatman_minutes.notna(), P.hazem_minutes.notna()
    P["status"] = (P.in_aatman.map({True: "A", False: ""}) + P.in_hazem.map({True: "H", False: ""})).replace(
        {"AH": "both", "A": "aatman_only", "H": "hazem_only", "": "neither (IA-listed only)"})
    P.sort_values("start_utc").to_csv(f"{a.out}/programme_coverage.csv", index=False)

    # Shared programmes: full row-level equality on (id, start, end, text), not just per-programme totals.
    both = set(P[P.status == "both"].id)
    key = ["id", "start", "end", "text"]
    As = A[A.id.isin(both)][key].drop_duplicates()
    Hs = H[H.id.isin(both)][key].drop_duplicates()
    rows = As.merge(Hs, how="outer", indicator=True)._merge.value_counts()
    rows = {{"both": "identical_rows", "left_only": "aatman_only_rows", "right_only": "hazem_only_rows"}[k]: int(v)
            for k, v in rows.items()}

    # Wall-clock coverage: each cue -> absolute UTC minute (programme start + slice start). Unique minutes, so the
    # ~1 min overlap between consecutive IA programmes is not double counted and a day is at most 24 h.
    starts = P.set_index("id").start_utc

    def wall_minutes(C):
        t = C.id.map(starts) + pd.to_timedelta(C.start, unit="s")
        return pd.Series(t.dt.floor("min").unique())

    wa, wh = wall_minutes(A), wall_minutes(H)
    day_idx = pd.date_range(min(wa.min(), wh.min()).normalize(), max(wa.max(), wh.max()).normalize(), freq="D", tz="UTC")
    D = pd.DataFrame({"aatman_hours": wa.dt.normalize().value_counts() / 60,
                      "hazem_hours": wh.dt.normalize().value_counts() / 60}).reindex(day_idx, fill_value=0)
    D.index = D.index.date
    D.index.name = "date"
    # Window = first to last captioned wall-clock day (includes the post-midnight tail of the last programme).
    win = {"aatman": (wa.min().date(), wa.max().date()), "hazem": (wh.min().date(), wh.max().date())}
    for src, (lo, hi) in win.items():  # outside a source's own window -> NaN, not a "gap"
        D.loc[(D.index < lo) | (D.index > hi), f"{src}_hours"] = float("nan")
    D.round(2).to_csv(f"{a.out}/daily_hours.csv")

    M = P.groupby("month").agg(
        ia_programmes=("ia_listed", "sum"),
        aatman_programmes=("in_aatman", "sum"), hazem_programmes=("in_hazem", "sum"),
        both=("status", lambda s: (s == "both").sum()),
        aatman_only=("status", lambda s: (s == "aatman_only").sum()),
        hazem_only=("status", lambda s: (s == "hazem_only").sum()),
        aatman_slices_per_programme=("aatman_minutes", "median"),
        hazem_slices_per_programme=("hazem_minutes", "median"),
    )
    Dm = D.copy(); Dm.index = pd.to_datetime(Dm.index).strftime("%Y-%m")
    M = M.join(Dm.groupby(level=0).sum(min_count=1).rename(columns=lambda c: c.replace("hours", "wallclock_hours")))
    M.round(1).to_csv(f"{a.out}/monthly_coverage.csv")

    # Days with partial coverage inside each source's own window (thresholds in wall-clock hours).
    low = []
    for src in win:
        # Only days on which the source has programme starts; the last wall-clock day is just the tail of the final
        # 23:00 programme and would otherwise show up as a fake outage.
        st = P[P[f"in_{src}"]].start_utc
        d = D[f"{src}_hours"].dropna()
        d = d[(d.index >= st.min().date()) & (d.index <= st.max().date())]
        for date, h in d[d < 15].items():
            low.append((src, date, round(h, 2)))
    L = pd.DataFrame(low, columns=["source", "date", "wallclock_hours"]).sort_values(["date", "source"])
    L.to_csv(f"{a.out}/days_under_15h.csv", index=False)

    fig, ax = plt.subplots(figsize=(12, 4))
    W = D.copy()
    for src in win:  # drop the final post-midnight tail day so it does not drag the last weekly mean down
        st = P[P[f"in_{src}"]].start_utc
        W.loc[(W.index < st.min().date()) | (W.index > st.max().date()), f"{src}_hours"] = float("nan")
    W.index = pd.to_datetime(W.index); W = W.resample("W").mean()
    ax.plot(W.index, W.aatman_hours, label="aatman (us-cable-news)", color="#2a6fdb", lw=2.5)
    ax.plot(W.index, W.hazem_hours, label="hazem (cnn-captions)", color="#d9822b", lw=1.2)
    ax.axvline(pd.Timestamp("2025-12-02"), color="grey", ls="--", lw=1)
    ax.text(pd.Timestamp("2025-12-02"), 3, " CNN–Kalshi partnership\n (2025-12-02)", fontsize=8, color="grey")
    ax.set_ylabel("captioned wall-clock hours / day\n(weekly mean, UTC)"); ax.set_ylim(0, 24.5)
    ax.legend(frameon=False, loc="lower left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(f"{a.out}/fig_daily_hours.png", dpi=150)

    neither = P[P.status.str.startswith("neither")]
    s = {
        "range_aatman_programme_start_utc": [str(P[P.in_aatman].start_utc.min()), str(P[P.in_aatman].start_utc.max())],
        "range_hazem_programme_start_utc": [str(P[P.in_hazem].start_utc.min()), str(P[P.in_hazem].start_utc.max())],
        "programmes": P.status.value_counts().to_dict(),
        "ia_listed": int(P.ia_listed.sum()),
        "ia_listed_missing_in_aatman": int((P.ia_listed & ~P.in_aatman).sum()),
        "ia_listed_missing_in_hazem": int((P.ia_listed & ~P.in_hazem).sum()),
        "neither_with_captions_on_ia": int(neither.ia_has_captions.fillna(False).sum()),
        "wallclock_hours": {"aatman": round(len(wa) / 60), "hazem": round(len(wh) / 60)},
        "slice_hours_sum_over_programmes": {"aatman": round(P.aatman_minutes.sum() / 60),
                                            "hazem": round(P.hazem_minutes.sum() / 60)},
        "dup_slices": {"aatman": int(P.aatman_dup_slices.sum()), "hazem": int(P.hazem_dup_slices.sum())},
        "shared_programmes_row_equality": rows,
        "days_under_15h_in_own_window": L.groupby("source").size().to_dict(),
        "days_under_1h_in_own_window": L[L.wallclock_hours < 1].groupby("source").size().to_dict(),
    }
    json.dump(s, open(f"{a.out}/summary.json", "w"), indent=1, default=str)
    print(json.dumps(s, indent=1, default=str))


if __name__ == "__main__":
    main()
