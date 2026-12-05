#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot from MAKEFUN_INPUT_DIR/<id>.in and writes
MAKEFUN_OUTPUT_DIR/<id>.out with {"ranked": [...]}: at most 10 eligible
games (total visits < 25,000) most likely to pass 100,000 visits within
the 30 days after the snapshot, likeliest first.

Method: a logistic-regression forecaster fitted on the 12 public practice
snapshots (9 breakout weeks; the 3 no-breakout weeks were deliberately
left out of training because, as all-negative weeks, they teach the model
to distrust the very features that mark quiet-week breakouts).

Per game the model looks at:
  * robust recent level: median of the last 7 daily visits, last-3 mean,
    and the ratio of the last 3 days to the 4 days before them (momentum);
  * growth: log-linear slope of the last 7 and last 14 daily visits after
    replacing the single biggest day with the second biggest (so a
    one-day spike cannot masquerade as growth); a slope above 0.30/day
    is flagged as "too steep to trust" (in the practice data such games
    reverted instead of breaking out);
  * staying power: favorites/visits ratio and average session length;
  * the gap to 100k: required daily visits over the next 30 days
    relative to the current rate;
  * spike shape: the biggest day's share of the last 7 days, whether
    the peak is recent, how many of the last 7 days are zero, and
    whether the game is a fresh launch (<= 4 days) with its launch level;
  * week-relative level/slope: each game's level and slope minus the
    snapshot median, so a game's standing is judged against its week.

Pick rule (tuned by leave-one-case-out on the practice snapshots):
  * if the single best game's breakout probability is below 0.49, the
    week looks like a no-breakout week, so output an empty list (in a
    no-breakout week any pick scores 0, an empty list scores 1);
  * otherwise list every game with probability >= 0.30, best first,
    at most 10. Listing extra low-probability games only dilutes the
    score, so the list stops at the threshold.
  * plausibility veto: an established game (released more than 4 days
    ago) is dropped from the list when its own trend line cannot reach
    100,000 visits in 30 days -- its current visits plus the integral
    of its median last-7-days rate growing at its despiked 7-day log
    slope. The model's level features overrate slow, already-large
    games (in the practice data the wrong top pick of both quiet weeks
    was such a game, projecting to only ~51k/~86k); the veto removes
    them while leaving the ranking itself untouched. Fresh launches
    (<= 4 days) are exempt: their 7-day median is 0 by construction,
    so no projection exists for them, and the model's new-launch terms
    judge them instead.

Only the Python standard library is used. No network, no randomness:
the output is a deterministic function of the input file.
"""

import json
import math
import os
import sys

# ---------------------------------------------------------------------------
# Fitted logistic-regression parameters (fit on the 9 public breakout-week
# practice snapshots, L2 = 0.3). Features are standardised with MU/SD
# before the weights are applied; BIAS is the intercept.
# ---------------------------------------------------------------------------
WEIGHTS = [
    0.789735, 0.969728, 1.836487, -1.565039, -0.341276, 1.516084,
    0.606862, 0.356178, -0.25356, -0.632739, -0.994242, 1.327564,
    -0.397861, 0.173814, 0.323577, 0.221012, -0.917356, 0.579158,
]
BIAS = -5.848626
MU = [
    1.759791, 2.043002, 0.046187, 0.161159, 0.122804, 0.282545,
    -1.30095, 1.066578, 1.556707, 1.7491, 0.270385, 0.084969,
    3.490329, 0.436522, 0.125797, 0.300353, 0.14176, -0.164516,
]
SD = [
    0.835071, 0.67681, 0.122733, 0.367678, 0.198378, 0.74571,
    0.228933, 0.267184, 0.690563, 0.862952, 0.171327, 0.216114,
    0.57431, 0.495954, 0.331621, 0.810748, 0.390301, 0.834956,
]

EMPTY_TOP_PROB = 0.49   # below this, the week reads as no-breakout: []
PICK_PROB = 0.30        # minimum probability for a game to be listed
MAX_PICKS = 10
ELIGIBLE_VISITS = 25000
BREAKOUT_VISITS = 100000


def median(values):
    ordered = sorted(values)
    n = len(ordered)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return float(ordered[mid])
    return 0.5 * (ordered[mid - 1] + ordered[mid])


def despike(values):
    """Copy of the series with the single largest day replaced by the
    second largest, so one viral day cannot fake a growth trend."""
    out = list(values)
    if not out:
        return out
    top = max(range(len(out)), key=lambda i: out[i])
    rest = [v for i, v in enumerate(out) if i != top]
    out[top] = max(rest) if rest else 0
    return out


def log_slope(values):
    """Per-day slope of a least-squares line through log(value + 1)."""
    n = len(values)
    if n < 2:
        return 0.0
    ys = [math.log(v + 1.0) for v in values]
    xm = (n - 1) / 2.0
    ym = sum(ys) / n
    den = sum((x - xm) ** 2 for x in range(n))
    if den == 0:
        return 0.0
    return sum((x - xm) * (y - ym) for x, y in zip(range(n), ys)) / den


def projected_visits(game):
    """Total visits 30 days out implied by the game's own trend: its
    current visits plus the integral of its median last-7-days daily
    rate growing at its despiked 7-day log slope (capped at 0.25/day,
    floored at 0, as in the capped slope feature). A flat game projects
    to visits + 30 * median rate; a growing game compounds. Used only
    by the plausibility veto in rank_games."""
    daily = game["daily_visits"]
    med7 = median(daily[-7:])
    slope = min(log_slope(despike(daily[-7:])), 0.25)
    if slope <= 0:
        return game["visits"] + med7 * 30.0
    return game["visits"] + med7 * (math.exp(slope * 30.0) - 1.0) / slope


def week_medians(eligible):
    """Snapshot medians the per-game features are judged against:
    median despiked 7-day slope and median log recent level."""
    if not eligible:
        return 0.0, 0.0
    slopes = [log_slope(despike(g["daily_visits"][-7:])) for g in eligible]
    levels = [math.log10(median(g["daily_visits"][-7:]) + 1.0) for g in eligible]
    return median(slopes), median(levels)


def features(game, med_slope, med_level):
    daily = game["daily_visits"]
    n = len(daily)
    last7 = daily[-7:]
    last3 = daily[-3:]
    med7 = median(last7)
    mean3 = sum(last3) / 3.0
    prev4 = daily[-7:-3]
    mean_prev4 = sum(prev4) / 4.0
    slope7 = log_slope(despike(last7))
    slope14 = log_slope(despike(daily))
    visits = game["visits"]
    fav_ratio = game["favorites"] / max(1, visits)
    session = max(0.1, game["avg_session_min"])
    days = game["days_since_release"]
    need = (BREAKOUT_VISITS - visits) / 30.0
    total7 = sum(last7)
    return [
        math.log10(med7 + 1.0),
        math.log10(mean3 + 1.0),
        min(slope7, 0.25),
        1.0 if slope7 > 0.30 else 0.0,
        slope14,
        math.log10((mean3 + 1.0) / (mean_prev4 + 1.0)),
        math.log10(fav_ratio + 0.005),
        math.log10(session),
        math.log10(max(1, days)),
        math.log10(need / max(1.0, med7)),
        max(last7) / max(1, total7),
        sum(1 for v in last7 if v == 0) / 7.0,
        math.log10(visits + 1.0),
        1.0 if daily.index(max(daily)) >= n - 3 else 0.0,
        1.0 if days <= 4 else 0.0,
        math.log10(mean3 + 1.0) if days <= 4 else 0.0,
        slope7 - med_slope,
        math.log10(med7 + 1.0) - med_level,
    ]


def breakout_probability(game, med_slope, med_level):
    feats = features(game, med_slope, med_level)
    z = BIAS
    for w, mu, sd, f in zip(WEIGHTS, MU, SD, feats):
        z += w * (f - mu) / sd
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def rank_games(snapshot):
    games = snapshot.get("games", [])
    eligible = [g for g in games if g["visits"] < ELIGIBLE_VISITS]
    if not eligible:
        return []
    med_slope, med_level = week_medians(eligible)
    by_id = {g["id"]: g for g in eligible}
    scored = [
        (breakout_probability(g, med_slope, med_level), g["id"])
        for g in eligible
    ]
    scored.sort(key=lambda item: (-item[0], item[1]))
    if not scored or scored[0][0] < EMPTY_TOP_PROB:
        return []
    picked = []
    for prob, gid in scored:
        if prob < PICK_PROB:
            break
        game = by_id[gid]
        # Plausibility veto (established games only): a game whose own
        # trend line cannot reach 100k in 30 days cannot break out, no
        # matter how high the model scores its level. Fresh launches
        # are exempt -- their median recent rate is 0 by construction.
        if (game["days_since_release"] > 4
                and projected_visits(game) < BREAKOUT_VISITS):
            continue
        picked.append(gid)
        if len(picked) >= MAX_PICKS:
            break
    return picked


def main():
    input_dir = os.environ.get("MAKEFUN_INPUT_DIR", "")
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "")
    try:
        names = sorted(
            name for name in os.listdir(input_dir) if name.endswith(".in")
        )
    except OSError:
        names = []
    if not names:
        return 1
    case_id = names[0][:-3]
    try:
        with open(os.path.join(input_dir, names[0]), "r", encoding="utf-8") as fh:
            snapshot = json.load(fh)
        ranked = rank_games(snapshot)
    except Exception:
        ranked = []
    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, case_id + ".out")
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": ranked}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
