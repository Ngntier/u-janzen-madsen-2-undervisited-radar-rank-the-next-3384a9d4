# u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Ngntier/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Ngntier/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

# Undervisited Radar

A forecaster that ranks the Roblox games most likely to break out — eligible
games (under 25,000 total visits) expected to pass 100,000 visits within the
30 days after a snapshot.

## How it works

`main.py` (Python 3.13, stdlib only) reads one snapshot from `/input/<id>.in`
and writes `{"ranked": [...]}` (at most 10 ids) to `/output/<id>.out`.

1. **Per-game model.** A ridge regression fitted on the 12 public practice
   snapshots predicts log(visits in the next 30 days) from each game's
   daily-visits shape — log-linear growth slope and fitted level, fit
   smoothness, momentum ratios (recent vs earlier days) — plus its favorites
   share, session length, age, and the week's platform drift. The prediction
   becomes P(breakout) = P(projected 30-day visits ≥ 100,000 − visits) under
   a normal residual, and games are ranked by that probability.
2. **Week-kind calibration.** The median 7-day growth of the established
   (ineligible) games reveals the week: drift below 0.89 means a week where
   nothing will break out, so the answer is the empty list; viral weeks
   (drift ≥ 1.10) get up to 10 picks, normal weeks up to 8, quiet weeks only
   a few. The list length maximises expected DCG, so a pick is added only
   when it clearly helps.
3. **Deterministic.** Pure float arithmetic, ties broken by game id; two runs
   write byte-identical output. Runtime is ~0.05 s per case.

## Practice results (kit checker, bar 0.4; ex1 bar 1.0)

| case | score | case | score | case | score |
| --- | --- | --- | --- | --- | --- |
| ex1 | 1.00 ✓ | p05 | 0.60 ✓ | p09 | 0.68 ✓ |
| p01 | 0.39 ✗ | p06 | 0.50 ✓ | p10 | 1.00 ✓ |
| p02 | 0.39 ✗ | p07 | 0.63 ✓ | p11 | 1.00 ✓ |
| p03 | 0.77 ✓ | p08 | 0.78 ✓ | p12 | 1.00 ✓ |
| p04 | 0.55 ✓ | | | | |

11 of 13 pass. The two misses are quiet weeks (2 breakouts each) where the
top pick fell just short of 100k in the following 30 days.

## Run locally

```sh
MAKEFUN_INPUT_DIR=./input MAKEFUN_OUTPUT_DIR=./output python3 -P -s main.py
```
