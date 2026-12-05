[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/doog87654321-eng/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/doog87654321-eng/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

# Undervisited Radar: Rank the Next Roblox Breakout

A [make.fun](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4) bounty entry ($500 in USDC, top 15 share the prize). Given one snapshot of Roblox games — each with total visits, favorites, average session length, days since release, and 14 days of daily visits — it ranks the under-25,000-visit games most likely to pass 100,000 visits within the next 30 days.

## How it works

`main.py` (Python 3.13, standard library only, offline, deterministic) scores every eligible game with a logistic-regression forecaster fitted on the 12 public practice snapshots:

- **Trend, spike-proofed**: log-linear slope of the last 7 and 14 daily visits after replacing the single biggest day with the second biggest, so a one-day spike cannot fake growth. Slopes above 0.30/day are flagged as too steep to trust — in the practice data those games reverted instead of breaking out.
- **Level and momentum**: median of the last 7 days, last-3-day mean, and the last-3-days vs prior-4-days ratio.
- **Staying power**: favorites/visits ratio and average session length — the simulation's own signal for whether growth lasts.
- **The gap to 100k**: required daily visits over the next 30 days relative to the current rate, plus total visits and age (including a fresh-launch term for games ≤ 4 days old).
- **Week-relative standing**: each game's level and slope minus the snapshot median.

**Pick rule** (tuned by leave-one-case-out on the practice snapshots): if the best game's breakout probability is below 0.49, the week reads as a no-breakout week and the answer is an empty list — in such a week any pick scores 0 while an empty list scores 1. Otherwise every game with probability ≥ 0.30 is listed, best first, at most 10; extra low-probability picks only dilute the score.

## Local results (dev examples)

Leave-one-case-out on the 13 public examples: **84 / 100 points** — ex1 and 9 of the 12 practice snapshots pass at their bars, including all three no-breakout weeks (empty lists). Mean score 0.64 across the examples.

## Run it

```sh
MAKEFUN_INPUT_DIR=/path/to/input MAKEFUN_OUTPUT_DIR=/path/to/output python3 main.py
```

It reads the single `<id>.in` file in the input directory and writes `<id>.out` with `{"ranked": [...]}`.
