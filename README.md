# Undervisited Radar: Rank the Next Roblox Breakout

Entry for the make.fun competition
`u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4`.

## What it does

`main.py` (Python 3.13, stdlib only) reads one Roblox snapshot from
`/input/<id>.in` and writes a ranked shortlist of at most 10 game ids to
`/output/<id>.out` — the eligible games (under 25,000 total visits) most
likely to pass 100,000 visits within the following 30 days.

## How it works

1. **Spike-robust features** per eligible game: a log-linear trend of daily
   visits fitted after winsorizing each day at 3x the median of its nonzero
   days (one viral day must not read as growth), the fitted level at the last
   day, median of the last 3/5 days, favorites share, session length, age,
   spike size, post-spike decay, trend consistency and the R² of the trend.
2. **Damped-growth projection**: the fitted level grown forward 30 days with
   the daily growth rate decaying on a 5-day half-life (snapshot growth does
   not persist at its rate for a month).
3. **Logistic model** over those features (weights fitted on the 12 public
   practice snapshots, hardcoded in `main.py`) gives P(breakout) per game.
4. **Final rank** = 0.7 · logistic rank percentile + 0.3 · projection rank
   percentile — the blend beat either ranker alone head-to-head
   (leave-one-snapshot-out: 10/12 practice cases at bar 0.4, mean score 0.66).
5. **Week-kind gate**: the median log-linear slope of the established games
   (≥ 25,000 visits) separates weeks where nothing breaks out (≈ −0.022)
   from weeks where games do (≈ −0.012 or higher). Below −0.016 the answer
   is the empty list, which scores 1 on a no-breakout week (any pick scores 0).
6. **List length** = number of games with P(breakout) ≥ 0.20, capped at 10
   (quiet weeks have 2–4 breakouts, so a short list scores far better than
   padding to 10; viral weeks fill all 10).

## Run it

```sh
python3 main.py            # reads /input/<id>.in, writes /output/<id>.out
```

For local testing the directories can be overridden:

```sh
UR_INPUT_DIR=./in UR_OUTPUT_DIR=./out python3 main.py
```

Deterministic (no randomness, no clock, no network): two runs write
byte-identical output. Runs in ~0.05 s per case (cap is 2 s).

## Results (dev examples, official checker)

10/13 pass at bar 0.4, mean score 0.700 — ex1 1.00, p02 0.70, p03 0.77,
p06 0.47, p07 0.46, p08 0.93, p09 0.81, p10–p12 1.00 (empty lists);
p01 0.20, p04 0.38, p05 0.38 just under the dev bar (all three clear the
hidden 0.2 bar). Synthetic multi-seed suite (24 generated weeks):
18/24 pass at 0.4, mean score 0.69.

## License

MIT — see `LICENSE`.
