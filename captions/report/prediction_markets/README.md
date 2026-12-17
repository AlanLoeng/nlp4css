# In one year, prediction markets became routine on CNN

The rise began before the Kalshi partnership was announced, and 68% of Kalshi's minutes are repeated text, such as ads and sponsor lines.

**[Open the interactive version](https://alanloeng.github.io/nlp4css/prediction-markets/)** to turn the charts, change every option and read exact values. This page is its static copy.

## 1. Prediction markets went from rare to routine

**12×.** In the year after the partnership was announced, CNN had a minute mentioning a prediction market about once every **4 hours** of airtime. In the year before, it was once every **48 hours**. Before September 2025 they were almost absent.

![3D surface: almost flat until autumn 2025, then raised across the whole day](img/finding-1-1.png)

![Monthly line: near zero until autumn 2025, then rising to several hundred](img/finding-1-2.png)

*Limit: This shows when mentions rose, not why.*

## 2. The rise began before the announcement

**10 weeks.** Kalshi ads were on air from 22 September 2025, 10 weeks before the partnership was announced on 2 December. November alone already ran at **87%** of the next year's average. Kalshi then dipped in December and climbed again from March.

![Weekly line of Kalshi minutes: it rises from September 2025, before the announcement](img/finding-2-1.png)

*Limit: The earliest ads are found only under misheard names such as “corsi”. The first may have aired slightly earlier.*

## 3. One half-hour carries a fifth of Kalshi's minutes

**20%.** Since the announcement, 297 of 1,498 Kalshi minutes fall between **9:30 and 10:00 AM** Eastern, almost all on *CNN News Central*, which airs its odds segment then. Since 24 November 2026 there is a second slot: **1:30 to 2:00 PM** mentioned Kalshi on 15 of 16 weekdays, against 11 of 255 before.

![Bars by time of day: one tall bar at 9:30 AM](img/finding-3-1.png)

![3D surface: a continuous ridge at 9:30 AM since late 2025](img/finding-3-2.png)

![Heatmap by day: a continuous 9:30 AM band, and a 1:30 PM band from 24 November](img/finding-3-3.png)

*Limit: The second slot is only three weeks old in this data.*

## 4. Most Kalshi minutes are repeated text

**68%.** That is the share of Kalshi minutes since the announcement that contain **templated** text: near-identical wording that airs again and again. For Polymarket it is only **21%**.

![Monthly lines for Kalshi: templated minutes above non-templated minutes](img/finding-4-1.png)

![The same chart for Polymarket: much lower and mostly non-templated](img/finding-4-2.png)

*Limit: Templated does not mean advertising. It also covers some editorial odds segments, because they end with the same sponsor line.*

## 5. The rise is not only Kalshi

**21×.** Minutes that mention a prediction market but **not** Kalshi rose from 4.6 to 98 per 1,000 hours. One Robinhood ad accounts for **35%** of them. 51% contain no templated text at all.

![Monthly lines: minutes with and without Kalshi both rise](img/finding-5-1.png)

*Limit: The year before has only 39 such minutes, so the exact multiple is uncertain.*

## 6. Polymarket comes with betting and legal news, Kalshi with odds

**55% vs 14%.** Words about betting or gambling appear in **55%** of passages about Polymarket and 14% of those about Kalshi; regulation or legal action in **24%** and 6%. Odds and chances are the reverse: **34%** for Kalshi, 5% for Polymarket.

![Bars: share of Kalshi and Polymarket passages with each word group](img/finding-6-1.png)

*Limit: Part of the gap comes from Kalshi's ads: without templated text, betting words are at 52% and 27%. Polymarket has only 311 passages, many about one insider-trading case. We chose the word groups by hand, and they describe context, not CNN's attitude. A passage is about 30 words on either side of the name, exact spelling only.*

## 7. In December 2026 Kalshi tripled, mostly in ads

**3×.** From 1 to 15 December, Kalshi filled **12.6 minutes a day**, against 4.4 in November. Two ads carry **81%** of the increase: the fixed ad phrases in which the name is misheard (0.4 → 5.1 minutes a day), and Kalshi's new ad saying its name “doesn't stand for insider trading” (0.2 → 2.2). 83% of December's Kalshi minutes are templated.

![Stacked monthly bars of Kalshi since June 2026: December is three times November, mostly the two ads](img/finding-7-1.png)

![Heatmap of the last two months: many more filled cells from 1 December](img/finding-7-2.png)

*Limit: These are only 15 days, so it may be a short campaign. The data cannot say why the ads increased.*

## How we counted

- **Data.** Closed captions of CNN from the Internet Archive, 2023-01-01 to 2026-12-15: 1,983,839 caption minutes in 33,985 programmes. Captions are typed live, so brand names are often misheard. Between 2023-09-26 and 2024-02-12 most ad breaks have no captions. Times are US Eastern.
- **Exact.** The name as normally written: Kalshi, Polymarket, PredictIt, Iowa Electronic Markets, or “prediction market(s)”. ForecastEx was searched too, without a match. We removed 24 “kalshi” matches that mean something else, such as LeafFilter ads and people's names, and 125 from one ad that we could not identify.
- **Misheard.** Kalshi ads use fixed phrases, such as “heard of ___? yes”. If the gap holds another word starting with c or k (“kelce”, “corsi”), we count it as a misheard Kalshi. This is done only inside those phrases, so other misspellings are missed. On this page, Kalshi means exact plus misheard.
- **Templated.** A mention is templated if at least three mentions have nearly the same surrounding words (at least 30% of the three-word sequences in common, linked in chains). Misheard Kalshi always counts as templated, because it is found only inside fixed ad phrases. A minute is templated if any mention in it is. This finds repetition; it does not decide what is an ad.
- **Counting.** By default we count minutes with at least one match and divide by captioned hours, so gaps in the archive do not look like drops. “Before” and “after” are the 12 months up to November 2025 and the 12 months from December 2025. “Since the announcement” runs from 2 December 2025 to the end of the data. A day runs from 4 AM to 4 AM Eastern, so late-night shows stay whole.
- **Robinhood.** It is mainly a broker: only 300 of its 2,789 minutes also mention prediction markets. It is therefore not part of any finding, but you can add it in the options.
- **What this cannot show.** Whether the partnership caused any change, how many mentions are ads or news, and what CNN's attitude is. Those need the labelled classification planned for the next phase.

## Files

- [`tables/`](tables/): every count behind this page, plus the full collocation results. Monthly tables use UTC months, so they can differ from this page by a few minutes.
- [`src/pm/`](../../src/pm/): code. Matching rules are in [`seeds.py`](../../src/pm/seeds.py); the text of this page is in [`page/content.py`](../../src/pm/page/content.py).

Generated by `captions/src/pm/page/build.py`. Do not edit by hand.
