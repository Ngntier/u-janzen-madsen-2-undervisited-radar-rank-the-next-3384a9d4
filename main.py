#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot ({"snapshot_date": ..., "games": [...]}) from /input/<id>.in
and writes {"ranked": [...]} (at most 10 eligible game ids) to /output/<id>.out.

Method: a ridge regression fitted on the 12 public practice snapshots predicts
log(visits in the next 30 days) from each game's daily-visits shape (log-linear
growth slope and fitted level, smoothness, momentum ratios), its favorites
share / session length / age, and the platform-wide drift of the week (median
7-day growth of the established games). The prediction is turned into
P(breakout) = P(projected 30-day visits >= 100k - visits) with a normal
residual, games are ranked by that probability, and the list length is chosen
to maximise expected DCG: viral weeks get up to 10 picks, quiet weeks only a
few, and a week whose drift looks like nothing will break out gets an empty
list. Stdlib only, fully deterministic.
"""
import json
import math
import os
import sys

# Fitted on the 12 public practice snapshots (ridge, lam=1.0, target
# log(30-day visits + 1)); features standardised with MU/SD below.
MU = [4.712229, 4.722762, 4.727516, 4.624823, 0.016294, 0.179306, 0.246908,
      3.572775, 0.052467, 13.89871, 8.060291, 1.005453, 80.153499, 11.931613,
      4.549704, 1.071303, 11.446982, 2.882638, -6.72422, 0.109635, 0.163012,
      -6.734753, 0.087406, 0.179464]
SD = [1.546112, 1.532383, 1.571009, 1.50224, 0.101134, 0.414736, 0.214479,
      1.581743, 0.029847, 7.748136, 1.31499, 0.138133, 272.519118, 4.02776,
      1.554526, 0.423574, 0.071477, 2.564792, 1.562693, 0.585287, 0.418145,
      1.578959, 0.399649, 0.326575]
W = [-0.570775, 1.321611, 1.213182, -0.602814, 0.045234, -0.040117, -0.414038,
     -0.008184, 0.056887, 0.070586, -0.011904, 0.098954, -0.084038, 0.079292,
     -0.467076, -0.074679, 0.057121, 0.063839, 1.293364, -0.024482, -0.050731,
     -0.561487, 0.057771, -0.05226]
BIAS = 8.006026
SIGMA = 0.6116  # residual std of log(30-day visits)

LOG2 = [1.0 / math.log2(i + 2) for i in range(10)]


def logfit(xs, ys):
    """Least-squares slope/intercept of ys on xs; returns (slope, mean_y, mean_x)."""
    if not xs:
        return 0.0, 0.0, 0.0
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0, my, mx
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den
    return b, my, mx


def features(g, med):
    """Feature vector in the exact order MU/SD/W expect."""
    d = [float(v) for v in g.get("daily_visits") or []]
    n = len(d)
    visits = g.get("visits", 0)
    nz = [i for i, v in enumerate(d) if v > 0]
    if nz:
        xs = [float(i) for i in nz]
        ys = [math.log(max(1.0, d[i])) for i in nz]
        b, my, mx = logfit(xs, ys)
        if len(xs) > 2:
            rstd = math.sqrt(sum((y - (my + b * (x - mx))) ** 2
                                 for x, y in zip(xs, ys)) / len(xs))
        else:
            rstd = 0.5
        lvl = math.exp(my + b * (n - 1 - mx))
        logfirst = math.log(d[nz[0]] + 1.0)
    else:
        b = 0.0
        rstd = 0.5
        lvl = 1.0
        logfirst = 0.0
    last7 = d[max(0, n - 7):] or [0.0]
    b7, _, _ = logfit([float(i) for i in range(n - len(last7), n)],
                      [math.log(max(1.0, v)) for v in last7])
    m3 = sum(d[-3:]) / 3.0 if n else 0.0
    m7 = sum(last7) / len(last7)
    m14 = sum(d) / n if n else 0.0
    fav = g.get("favorites", 0) / max(1, visits)
    sess = g.get("avg_session_min", 0.0)
    need = 100000 - visits
    logneed = math.log(need) if need > 0 else 0.0
    first7 = sum(d[:7]) / 7.0 if n else 0.0
    logm3 = math.log(m3 + 1.0)
    logm7 = math.log(m7 + 1.0)
    loglvl = math.log(lvl + 1.0)
    return [
        logm3, loglvl, math.log(d[-1] + 1.0) if n else 0.0,
        logm7, b, b7, rstd,
        math.log(max(1, g.get("days_since_release", 1))),
        fav, sess, math.log(visits + 1.0), med,
        m3 / max(1.0, first7), float(len(nz)),
        logfirst, d[-1] / max(1.0, m3) if n else 0.0, logneed,
        (max(d) / max(1.0, m14)) if n else 0.0, loglvl - logneed,
        b * loglvl, b7 - b, logm3 - logneed,
        logm3 - logm7, logm7 - math.log(m14 + 1.0),
    ]


def predict(feat, need):
    """P(breakout): predicted log 30-day visits vs log(needed visits)."""
    z = (sum(w * (x - mu) / sd for w, x, mu, sd in zip(W, feat, MU, SD))
         + BIAS - math.log(need)) / SIGMA
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def rank(games):
    eligible = [g for g in games if g.get("visits", 0) < 25000]
    inelig = [g for g in games if g.get("visits", 0) >= 25000]
    ratios = []
    for g in inelig:
        d = g.get("daily_visits") or []
        if d:
            ratios.append(sum(d[-7:]) / max(1.0, sum(d[:7])))
    ratios.sort()
    med = ratios[len(ratios) // 2] if ratios else 1.0
    if med < 0.89:
        return []  # week looks like nothing will break out: empty list
    if med >= 1.10:
        ebr, kmax = 14, 10  # viral week
    elif med >= 0.98:
        ebr, kmax = 6, 8    # normal week
    else:
        ebr, kmax = 2, 4    # quiet week: anchor on the low end (2 breakouts)
    scored = []
    for g in eligible:
        feat = features(g, med)
        p = predict(feat, 100000 - g.get("visits", 0))
        scored.append((p, g["id"]))
    scored.sort(key=lambda t: (-t[0], t[1]))
    best_k, best_v = 0, 0.0
    for k in range(0, min(kmax, len(scored)) + 1):
        num = sum(scored[i][0] * LOG2[i] for i in range(k))
        den = sum(LOG2[i] for i in range(min(max(k, ebr), 10)))
        v = num / den if den else 0.0
        if v > best_v + 0.01:  # add a pick only if it clearly helps
            best_v, best_k = v, k
    return [gid for _, gid in scored[:best_k]]


def resolve(env, argv_idx, default):
    if len(sys.argv) > argv_idx:
        return sys.argv[argv_idx]
    if os.environ.get(env):
        return os.environ[env]
    if os.path.isdir(default):
        return default
    return os.path.join(".", os.path.basename(default))


def main():
    in_dir = resolve("MAKEFUN_INPUT_DIR", 1, "/input")
    out_dir = resolve("MAKEFUN_OUTPUT_DIR", 2, "/output")
    ins = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    if not ins:
        return
    case_id = ins[0][:-3]
    with open(os.path.join(in_dir, ins[0]), encoding="utf-8") as fh:
        snap = json.load(fh)
    picks = rank(snap.get("games", []))
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, case_id + ".out"), "w",
              encoding="utf-8") as fh:
        json.dump({"ranked": picks}, fh)
        fh.write("\n")


if __name__ == "__main__":
    main()
