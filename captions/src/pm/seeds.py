"""Seed definitions and matching rules for the prediction-market caption analysis.

Every rule is listed here, with the evidence that motivated it, so that results are reproducible and auditable.
Rules were derived by inspecting the corpus (neighbour-token counts and contexts of each seed), not from outside
keyword lists.

Tiers of a seed mention:
  exact             canonical spelling (regex below), not removed by any filter rule  -> counted as a hit
  exact_filtered    canonical spelling removed by a documented false-positive rule    -> NOT a hit
  variant_confirmed non-canonical form (ambiguous spelling or fuzzy match) confirmed by a documented co-occurrence
                    rule                                                                -> reported separately
  candidate         non-canonical form without confirmation                             -> reported separately
Only `exact` is used for headline counts and as the collocation foreground.
"""
import re

SEEDS = ["kalshi", "polymarket", "predictit", "iowa_electronic_markets", "forecastex", "prediction_market"]
BRANDS = ["kalshi", "polymarket", "predictit", "iowa_electronic_markets", "forecastex"]
CONCEPT = "prediction_market"
LABEL = {"kalshi": "Kalshi", "polymarket": "Polymarket", "predictit": "PredictIt",
         "iowa_electronic_markets": "Iowa Electronic Markets", "forecastex": "ForecastEx",
         "prediction_market": "prediction market"}

# Canonical spellings. Plural / possessive / one-vs-two-word spellings are included only where the two-word form
# has no ordinary English reading ("poly market"). "predict it" does have one, so it is an ambiguous form below.
EXACT = {
    "kalshi": r"\bkalshi(?:'s|s)?\b",
    "polymarket": r"\bpoly ?markets?(?:'s)?\b",
    "predictit": r"\bpredictit(?:'s)?\b",
    "iowa_electronic_markets": r"\biowa electronics? markets?\b",  # the one corpus hit reads "iowa electronics market"
    "forecastex": r"\bforecastex\b",
    "prediction_market": r"\bprediction markets?\b",
}

# Ambiguous non-canonical forms: candidates unless confirmed (see CONFIRM).
AMBIGUOUS = {
    # "predict it" is mostly the verb phrase (left neighbours: can't 17, to 15, can 12, i 10, analysts, experts ...).
    "predictit": r"\bpredict it\b",
    "forecastex": r"\bforecast ex\b",
    # inflected concept variant; 6 corpus hits
    "prediction_market": r"\bpredictions markets?\b",
}

# Slot rules (false negatives). Kalshi's ads and sponsor lines are fixed phrases. Where the brand slot of such a
# phrase holds something other than "kalshi", that filler is how the captioner heard the name. Slots were found
# bottom-up: they are recurring collocates of exact Kalshi hits (see collocates and the template clusters), and the
# fillers were tabulated by captions/src/pm/discover_slots.py. Observed fillers: kelce 118, corsi 78, corky 5,
# callshe 3, calcium 4, kalsi, kelsey, kouchi, ... Filler constraints: one token, not a stopword, not the canonical
# form, and starting with c/k (the /k/ onset of "Kalshi"). This excludes "you", "can", "events", "legally".
# Slots rejected: "___ is available in all 50 states" (mostly draftkings) and "traders on ___" (mostly "wall").
# Slot fillers are tier variant_confirmed (rule "slot:<id>"), reported separately, never merged into exact hits.
SLOTS = {
    "kalshi": [
        ("S1_with_you_can_trade", r"\bwith ([a-z']+),? (?:you can|lets you|let's you) trade on\b"),
        ("S2_heard_of_yes", r"\bheard of ([a-z']+)\?? yes\b"),
        ("S3_trade_on_anything", r"\b([a-z']+),? trade on anything\b"),
    ],
}
SLOT_FILLER = r"^[ck][a-z']+$"

# False-positive rules on exact Kalshi hits: (rule_id, description, regex, scope).
#   scope "window": regex tested on +-8 tokens around the hit (punctuation dropped), hit replaced by "<SEED>"
#   scope "cue":    regex tested on the whole minute's text; if it matches, every Kalshi hit in that minute is removed
FILTERS = {
    "kalshi": [
        ("K1_leaffilter", "LeafFilter gutter ad transcribed as 'kalshi filter' (25 minutes, 2025-11..2026-08)",
         r"<SEED> filter\b|\bgutters?\b", "window"),
        ("K2_kayla_tausche", "CNN correspondent Kayla Tausche transcribed as 'kayla kalshi'", r"\bkayla <SEED>",
         "window"),
        ("K3_tulsi_gabbard", "'kalshi gabbard' = Tulsi Gabbard", r"<SEED> gabbard\b", "window"),
        ("K4_unidentified_ad", "an unidentified ad (2026-07..10) repeating 'coffee? kasie kalshi. kalshi. kalshi'; "
         "kalshi directly next to kasie / coffee / cozy / kelce. Cannot be confirmed as Kalshi. Adjacency is "
         "required so that ordinary mentions near anchor Kasie Hunt are not removed",
         r"\b(?:kasie|coffee|cozy|kelce)\W{0,3}kalshi\b|\bkalshi\W{0,3}(?:kasie|coffee|cozy|kelce)\b", "cue"),
        ("K5_name_confusion", "'her brother kalshi who is a ... advisor to rfk' = a person's name", r"\bbrother <SEED>",
         "window"),
    ],
}

# Confirmation rules for non-canonical forms (ambiguous forms and fuzzy candidates):
#   C1 same-seed: an exact (unfiltered) hit of the same seed in the same programme within +-1 minute
#   C2 other-seed: an exact hit of any OTHER prediction-market seed in the same minute
# Both rules apply to every non-canonical form (ambiguous spellings and fuzzy matches) of every seed.
CONFIRM_WINDOW_MIN = 1

# Fuzzy candidates: token spans whose de-spaced string has rapidfuzz ratio >= FUZZY_MIN with the de-spaced seed,
# that do not contain an exact or ambiguous form, and that contain at least one rare token (corpus count <= RARE_MAX).
# The rare-token gate exists because IA captions are stenographer output: errors are mostly phonetic, and character
# fuzzy matching over common words only returns ordinary English ("forecast next", "predicted it", "kash" = Kash Patel,
# 4,776 times). Rare tokens are where misspellings of a brand name show up ("kalsi", "kalslshi").
FUZZY_MIN = 85
RARE_MAX = 20
FUZZY_TARGET = {
    "kalshi": "kalshi", "polymarket": "polymarket", "predictit": "predictit",
    "iowa_electronic_markets": "iowaelectronicmarkets", "forecastex": "forecastex",
    "prediction_market": "predictionmarket",
}
SEED_NTOK = {"kalshi": 1, "polymarket": 1, "predictit": 1, "iowa_electronic_markets": 3, "forecastex": 1,
             "prediction_market": 2}

TOKEN = re.compile(r"[a-z0-9]+(?:'[a-z]+)?%?")

PARTNERSHIP = "2025-12-02"  # CNN–Kalshi partnership announced
AD_GAP = ("2023-09-26", "2024-02-12")  # ad-minute captions largely missing at IA (coverage report)
