"""Text of the findings page. The HTML page and the Markdown report are both generated from this file.

Numbers are filled in from findings_stats.json (see fill() in build.py), never typed by hand.
A finding has steps: each step is one preset view of the page (missing options take the page defaults).
"""

KALSHI, ANY = [0, 1], [0, 1, 2, 3, 4]

HEADLINE = "In one year, prediction markets became routine on CNN"
SUBLINE = ("The rise began before the Kalshi partnership was announced, and {templated_kalshi:.0%} of Kalshi's minutes "
           "are repeated text, such as ads and sponsor lines.")

FINDINGS = [
    dict(
        number="{any_ratio:.0f}×", short="Rare to routine",
        title="Prediction markets went from rare to routine",
        body="In the year after the partnership was announced, CNN had a minute mentioning a prediction market about once "
             "every **{h_after:.0f} hours** of airtime. In the year before, it was once every **{h_before:.0f} hours**. "
             "Before September 2025 they were almost absent.",
        limit="This shows when mentions rose, not why.",
        steps=[
            dict(tab="3D", alt="3D surface: almost flat until autumn 2025, then raised across the whole day",
                 view="3d", cam="date", terms=ANY),
            dict(tab="Trend", alt="Monthly line: near zero until autumn 2025, then rising to several hundred",
                 view="trend", step="month", terms=ANY),
        ]),
    dict(
        number="{weeks_before:.0f} weeks", short="Rise came first",
        title="The rise began before the announcement",
        body="Kalshi ads were on air from 22 September 2025, {weeks_before:.0f} weeks before the partnership was announced "
             "on 2 December. November alone already ran at **{nov_level:.0%}** of the next year's average. Kalshi then "
             "dipped in December and climbed again from March.",
        limit="The earliest ads are found only under misheard names such as “corsi”. The first may have aired slightly earlier.",
        steps=[
            dict(tab="Trend", alt="Weekly line of Kalshi minutes: it rises from September 2025, before the announcement",
                 view="trend", terms=KALSHI, **{"from": "2025-08-04", "to": "2026-12-13"}),
        ]),
    dict(
        number="{slot_share:.0%}", short="One daily slot",
        title="One half-hour carries a fifth of Kalshi's minutes",
        body="Since the announcement, {slot_in} of {slot_all:,} Kalshi minutes fall between **9:30 and 10:00 AM** Eastern, "
             "almost all on *CNN News Central*, which airs its odds segment then. Since 24 November 2026 there is a second slot: "
             "**1:30 to 2:00 PM** mentioned Kalshi on {late_days} of {late_of} weekdays, against {early_days} of "
             "{early_of} before.",
        limit="The second slot is only three weeks old in this data.",
        steps=[
            dict(tab="Average day", alt="Bars by time of day: one tall bar at 9:30 AM",
                 view="day", terms=KALSHI, **{"from": "2025-12-02"},
                 notes=[dict(slot="09:30", text="9:30 AM")]),
            dict(tab="3D", alt="3D surface: a continuous ridge at 9:30 AM since late 2025",
                 view="3d", cam="time", terms=KALSHI, **{"from": "2025-09-01"}),
            dict(tab="Last three months", alt="Heatmap by day: a continuous 9:30 AM band, and a 1:30 PM band from 24 November",
                 view="heat", step="day", norm="none", terms=KALSHI, **{"from": "2026-09-14"},
                 notes=[dict(slot="13:30", date="2026-11-24", text="1:30 PM slot starts"),
                        dict(slot="09:30", date="2026-09-16", text="9:30 AM slot")]),
        ]),
    dict(
        number="{templated_kalshi:.0%}", short="Mostly repeated text",
        title="Most Kalshi minutes are repeated text",
        body="That is the share of Kalshi minutes since the announcement that contain **templated** text: near-identical "
             "wording that airs again and again. For Polymarket it is only **{templated_poly:.0%}**.",
        limit="Templated does not mean advertising. It also covers some editorial odds segments, because they end with the "
              "same sponsor line.",
        steps=[
            dict(tab="Kalshi", alt="Monthly lines for Kalshi: templated minutes above non-templated minutes",
                 view="trend", step="month", split="text", terms=KALSHI, scale="fixed", zmax=480, **{"from": "2025-08-01"}),
            dict(tab="Polymarket, same scale", alt="The same chart for Polymarket: much lower and mostly non-templated",
                 view="trend", step="month", split="text", terms=[2], scale="fixed", zmax=480, **{"from": "2025-08-01"}),
        ]),
    dict(
        number="{nk_ratio:.0f}×", short="Not only Kalshi",
        title="The rise is not only Kalshi",
        body="Minutes that mention a prediction market but **not** Kalshi rose from {nk_before:.1f} to {nk_after:.0f} per 1,000 "
             "hours. One Robinhood ad accounts for **{rh_share:.0%}** of them. {nk_free:.0%} contain no templated text at all.",
        limit="The year before has only {nk_min_before} such minutes, so the exact multiple is uncertain.",
        steps=[
            dict(tab="With and without Kalshi", alt="Monthly lines: minutes with and without Kalshi both rise",
                 view="trend", step="month", split="kalshi", terms=ANY, **{"from": "2025-01-01"}),
        ]),
    dict(
        number="{bet_poly:.0%} vs {bet_kalshi:.0%}", short="Betting vs odds",
        title="Polymarket comes with betting and legal news, Kalshi with odds",
        body="Words about betting or gambling appear in **{bet_poly:.0%}** of passages about Polymarket and {bet_kalshi:.0%} of "
             "those about Kalshi; regulation or legal action in **{legal_poly:.0%}** and {legal_kalshi:.0%}. Odds and "
             "chances are the reverse: **{odds_kalshi:.0%}** for Kalshi, {odds_poly:.0%} for Polymarket.",
        limit="Part of the gap comes from Kalshi's ads: without templated text, betting words are at {bet_poly_nt:.0%} and "
              "{bet_kalshi_nt:.0%}. Polymarket has only {n_poly} passages, many about one insider-trading case. We chose the word "
              "groups by hand, and they describe context, not CNN's attitude. A passage is about 30 words on either side of "
              "the name, exact spelling only.",
        steps=[dict(tab="Nearby words", alt="Bars: share of Kalshi and Polymarket passages with each word group",
                    view="words")]),
    dict(
        number="{dec_vs_nov:.0f}×", short="December jump",
        title="In December 2026 Kalshi tripled, mostly in ads",
        body="From 1 to {dec_last} December, Kalshi filled **{dec_day:.1f} minutes a day**, against {nov_day:.1f} in November. "
             "Two ads carry **{dec_ads:.0%}** of the increase: the fixed ad phrases in which the name is misheard "
             "({nov_mis:.1f} → {dec_mis:.1f} minutes a day), and Kalshi's new ad saying its name “doesn't stand for insider "
             "trading” ({nov_ins:.1f} → {dec_ins:.1f}). {dec_templ:.0%} of December's Kalshi minutes are templated.",
        limit="These are only {dec_n} days, so it may be a short campaign. The data cannot say why the ads increased.",
        steps=[
            dict(tab="What was added", alt="Stacked monthly bars of Kalshi since June 2026: December is three times November, mostly the two ads",
                 view="trend", step="month", split="ads", terms=KALSHI, **{"from": "2026-06-01"}),
            dict(tab="By day", alt="Heatmap of the last two months: many more filled cells from 1 December",
                 view="heat", step="day", norm="none", terms=KALSHI, **{"from": "2026-10-16"}),
        ]),
]

METHOD = [
    ("Data", "Closed captions of CNN from the Internet Archive, {first} to {last}: {minutes:,} caption minutes in "
             "{programmes:,} programmes. Captions are typed live, so brand names are often misheard. Between 2023-09-26 and "
             "2024-02-12 most ad breaks have no captions. Times are US Eastern."),
    ("Exact", "The name as normally written: Kalshi, Polymarket, PredictIt, Iowa Electronic Markets, or “prediction "
              "market(s)”. ForecastEx was searched too, without a match. We removed {wrong} “kalshi” matches that mean something else, such as LeafFilter ads and "
              "people's names, and {k4} from one ad that we could not identify."),
    ("Misheard", "Kalshi ads use fixed phrases, such as “heard of ___? yes”. If the gap holds another word starting "
                 "with c or k (“kelce”, “corsi”), we count it as a misheard Kalshi. This is done only inside "
                 "those phrases, so other misspellings are missed. On this page, Kalshi means exact plus misheard."),
    ("Templated", "A mention is templated if at least three mentions have nearly the same surrounding words (at least 30% of "
                  "the three-word sequences in common, linked in chains). Misheard Kalshi always counts as templated, "
                  "because it is found only inside fixed ad phrases. A minute is templated if any mention in it is. This "
                  "finds repetition; it does not decide what is an ad."),
    ("Counting", "By default we count minutes with at least one match and divide by captioned hours, so gaps in the archive "
                 "do not look like drops. “Before” and “after” are the 12 months up to November 2025 and "
                 "the 12 months from December 2025. “Since the announcement” runs from 2 December 2025 to "
                 "the end of the data. A day runs from 4 AM to 4 AM Eastern, so late-night shows stay whole."),
    ("Robinhood", "It is mainly a broker: only {rh_pm} of its {rh_all:,} minutes also mention prediction markets. It is "
                  "therefore not part of any finding, but you can add it in the options."),
    ("What this cannot show", "Whether the partnership caused any change, how many mentions are ads or news, and what CNN's "
                              "attitude is. Those need the labelled classification planned for the next phase."),
]
