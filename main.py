#!/usr/bin/env python3
"""Undervisited Radar: rank the Roblox games most likely to pass 100,000 visits
within 30 days of the snapshot.

Method (fitted on the 12 public practice snapshots, leave-one-snapshot-out
10/12 passed at bar 0.4, mean checker score 0.66):

1. For every eligible game (visits < 25,000) build spike-robust features from
   its daily visits: a log-linear trend fitted after winsorizing each day at
   3x the median of its nonzero days (a single viral day must not read as
   growth), the fitted level at the last day, the median of the last 3/5 days,
   favorites share, session length, age, spike size, post-spike decay, trend
   consistency and the R^2 of the trend fit.
2. A damped-growth projection: level * sum of daily growth where the daily
   growth rate decays with a 5-day half-life (growth in this simulation does
   not persist at its snapshot rate for 30 days).
3. A logistic model over those features (weights fitted on the practice
   snapshots, hardcoded below) gives P(breakout) per game.
4. Final rank = 0.7 * logistic rank percentile + 0.3 * projection rank
   percentile (the blend beat either ranker alone head-to-head).
5. Week-kind gate: the median log-linear slope of the established games
   (visits >= 25,000) separates weeks where nothing breaks out (about
   -0.022) from weeks where games do (about -0.012 or higher). Below -0.016
   the answer is the empty list, which scores 1 on a no-breakout week and
   any pick scores 0 there.
6. List length = number of games with P(breakout) >= 0.20, capped at 10
   (quiet weeks have 2-4 breakouts, so a short list scores far better than
   padding to 10; viral weeks fill all 10).

Contract: reads the single snapshot /input/<id>.in, writes
{"ranked": [...]} to /output/<id>.out. Pure stdlib, no network, no random
numbers, no clock: two runs write byte-identical output. UR_INPUT_DIR /
UR_OUTPUT_DIR override the directories for local testing only.
"""

import json
import math
import os

# --- fitted logistic model (trained on the 12 public practice snapshots) ---
# Feature order (19): slope, slope7, loglvl, loglvl5, favr, sess, logage,
# spike, decay, cons, nz_days, r2, cv7, lvl_infl, age_nz,
# log_proj5_need, log_proj5med_need, favr_x_sess, log_lvl_med3.
_W = [-5.284218, 0.39999, 0.027963, 0.824124, 0.131413, 0.510394, 0.305214,
      -0.08331, -0.12635, 0.382909, 0.112949, 0.186439, 0.142858, -0.028864,
      0.280373, -0.106349, 0.769198, 0.260681, -0.159503, -0.184024]
_MU = [0.010592, 0.010226, 4.631453, 4.320536, 0.052467, 13.89871, 3.572775,
       114.406921, 0.777681, 0.515392, 11.931613, 0.426418, 0.473953,
       11.914749, 85.787957, -3.325681, -3.972081, 0.867821, 4.537804]
_SD = [0.094136, 0.111804, 1.537193, 1.841173, 0.029847, 7.748136, 1.581743,
       370.616704, 0.175507, 0.363127, 4.02776, 0.345967, 0.528077, 102.253405,
       128.621051, 1.754987, 2.924415, 0.8429, 1.701409]

_GATE_SLOPE = -0.016   # median established-game slope below this: no-breakout week
_PROB_CUT = 0.20       # games at/above this P(breakout) make the list
_MAX_PICKS = 10
_ELIGIBLE_VISITS = 25000
_BREAKOUT_VISITS = 100000


def _median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2.0


def _loglin_slope(xs, ys):
    """Least-squares slope/intercept of ys on xs; (0, mean) when degenerate."""
    n = len(xs)
    if n < 2:
        return 0.0, (sum(ys) / n if n else 0.0)
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0, my
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den
    return slope, my - slope * mx


def _plain_slope(daily):
    """Plain (unwinsorized) log-linear slope of the nonzero days."""
    xs = [i for i, v in enumerate(daily) if v > 0]
    ys = [math.log(daily[i]) for i in xs]
    slope, _ = _loglin_slope(xs, ys)
    return slope


def _features(g):
    d = list(g["daily_visits"])
    n = len(d)
    nz = [v for v in d if v > 0]
    med_nz = _median(nz)
    cap = 3.0 * med_nz if med_nz > 0 else 0.0
    dw = [min(v, cap) if cap > 0 else v for v in d]
    xs = [i for i, v in enumerate(dw) if v > 0]
    ys = [math.log(dw[i]) for i in xs]
    if len(xs) >= 2:
        slope, inter = _loglin_slope(xs, ys)
        lvl = math.exp(inter + slope * (n - 1))
        my = sum(ys) / len(ys)
        ss_tot = sum((y - my) ** 2 for y in ys)
        ss_res = sum((y - (inter + slope * x)) ** 2 for x, y in zip(xs, ys))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    elif len(xs) == 1:
        slope, lvl, r2 = 0.0, float(dw[xs[0]]), 0.0
    else:
        slope, lvl, r2 = 0.0, 0.0, 0.0
    xs7 = [i for i, v in enumerate(dw) if v > 0 and i >= n - 7]
    ys7 = [math.log(dw[i]) for i in xs7]
    slope7, _ = _loglin_slope(xs7, ys7) if len(xs7) >= 2 else (slope, 0.0)
    first_med = _median(d[:7]) if n >= 7 else _median(d)
    cons = sum(1 for v in d[-7:] if v > first_med) / 7.0 if n >= 7 else 0.5
    mxd = max(d) if d else 0
    others = [v for v in d if v != mxd] or d
    spike = mxd / max(1.0, _median(others))
    imax = d.index(mxd) if d else 0
    decay = d[imax + 1] / max(1, mxd) if imax < n - 1 else 1.0
    favr = g["favorites"] / max(1, g["visits"])
    need = _BREAKOUT_VISITS - g["visits"]
    lvl_med3 = _median(d[-3:])
    lvl_med5 = _median(d[-5:])
    last7 = d[-7:]
    m7 = sum(last7) / 7.0 if last7 else 0.0
    cv7 = (sum((v - m7) ** 2 for v in last7) / 7.0) ** 0.5 / max(1.0, m7) if last7 else 0.0
    # Damped 30-day projection from the fitted level and slope (5-day half-life).
    r0 = math.exp(slope)
    tot = 0.0
    lv = lvl
    for t in range(30):
        r = 1.0 + (r0 - 1.0) * (0.5 ** (t / 5.0))
        lv = lv * r
        tot += lv
    proj5 = tot
    tot = 0.0
    lv = lvl_med5
    for t in range(30):
        r = 1.0 + (r0 - 1.0) * (0.5 ** (t / 5.0))
        lv = lv * r
        tot += lv
    proj5_med = tot
    return {
        "slope": slope, "slope7": slope7,
        "loglvl": math.log(max(1.0, lvl)),
        "loglvl5": math.log(max(1.0, lvl_med5)),
        "favr": favr, "sess": float(g["avg_session_min"]),
        "logage": math.log(max(1, g["days_since_release"])),
        "spike": spike, "decay": decay, "cons": cons,
        "nz_days": float(len(nz)), "r2": r2, "cv7": cv7,
        "lvl_infl": lvl / max(1.0, lvl_med3),
        "age_nz": float(g["days_since_release"] - len(nz)),
        "log_proj5_need": math.log(max(1e-6, proj5 / max(1, need))),
        "log_proj5med_need": math.log(max(1e-6, proj5_med / max(1, need))),
        "favr_x_sess": favr * float(g["avg_session_min"]),
        "log_lvl_med3": math.log(max(1.0, lvl_med3)),
        "proj5": proj5, "need": float(need),
    }


def _prob(feat):
    x = [feat["slope"], feat["slope7"], feat["loglvl"], feat["loglvl5"],
         feat["favr"], feat["sess"], feat["logage"], feat["spike"],
         feat["decay"], feat["cons"], feat["nz_days"], feat["r2"],
         feat["cv7"], feat["lvl_infl"], feat["age_nz"],
         feat["log_proj5_need"], feat["log_proj5med_need"],
         feat["favr_x_sess"], feat["log_lvl_med3"]]
    z = _W[0]
    for wi, mu, sd, xi in zip(_W[1:], _MU, _SD, x):
        z += wi * (xi - mu) / sd
    if z > 30.0:
        return 1.0
    if z < -30.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-z))


def _rank_pct(values):
    """Rank percentile (0 = best) of each value, ties broken by input order.
    Input must already be in a deterministic order."""
    order = sorted(range(len(values)), key=lambda i: (-values[i], i))
    r = [0.0] * len(values)
    for pos, i in enumerate(order):
        r[i] = pos / len(values) if len(values) > 1 else 0.0
    return r


def rank_snapshot(snap):
    games = snap.get("games", [])
    # Week-kind signal: median plain slope of established games.
    est = [g for g in games if g["visits"] >= _ELIGIBLE_VISITS]
    pool = est if est else games
    slopes = sorted(_plain_slope(g["daily_visits"]) for g in pool)
    med_slope_est = slopes[len(slopes) // 2] if slopes else 0.0
    if med_slope_est < _GATE_SLOPE:
        return []
    elig = sorted((g for g in games if g["visits"] < _ELIGIBLE_VISITS),
                  key=lambda g: str(g["id"]))
    if not elig:
        return []
    feats = [_features(g) for g in elig]
    probs = [_prob(f) for f in feats]
    phys = [f["proj5"] / f["need"] for f in feats]
    rp = _rank_pct(probs)
    rh = _rank_pct(phys)
    combined = [-(0.7 * a + 0.3 * b) for a, b in zip(rp, rh)]
    order = sorted(range(len(elig)),
                   key=lambda i: (-combined[i], str(elig[i]["id"])))
    count = sum(1 for p in probs if p >= _PROB_CUT)
    count = max(0, min(_MAX_PICKS, count))
    return [str(elig[i]["id"]) for i in order[:count]]


def main():
    in_dir = os.environ.get("UR_INPUT_DIR", "/input")
    out_dir = os.environ.get("UR_OUTPUT_DIR", "/output")
    try:
        names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    except OSError:
        return 0
    if not names:
        return 0
    name = names[0]
    with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
        snap = json.load(fh)
    ranked = rank_snapshot(snap)
    out_name = name[:-3] + ".out" if name.endswith(".in") else name + ".out"
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, out_name), "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": ranked}) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
