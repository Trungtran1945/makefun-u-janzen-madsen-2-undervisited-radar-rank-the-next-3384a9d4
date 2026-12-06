import json
import math
import os
import re
import sys


def log1(x):
    return math.log1p(max(0.0, float(x)))


def solve(data):
    games = data.get("games", [])
    if not games:
        return {"ranked": []}

    # Estimate the hidden week-wide environment from the robust median change
    # in daily traffic across games, comparing recent and earlier windows.
    market = []
    for g in games:
        d = g.get("daily_visits", [])
        if len(d) >= 8:
            old = sum(d[-8:-4]) / 4.0
            new = sum(d[-4:]) / 4.0
            if old + new >= 8:
                market.append(math.log((new + 1.0) / (old + 1.0)))
    market.sort()
    env = market[len(market) // 2] if market else 0.0

    scored = []
    for g in games:
        visits = max(0, g.get("visits", 0))
        if visits >= 25000:
            continue
        d = g.get("daily_visits", [])
        if not d:
            continue
        n = len(d)
        # Smooth trends to reduce one-day spikes while retaining recent change.
        a = sum(d[max(0, n - 14):max(1, n - 7)]) / max(1, min(7, n - 7)) if n > 7 else sum(d) / n
        b = sum(d[max(0, n - 7):]) / min(7, n)
        recent3 = sum(d[-3:]) / min(3, n)
        previous3 = sum(d[-6:-3]) / max(1, min(3, n - 3)) if n > 3 else b
        slope = math.log((b + 2) / (a + 2))
        short = math.log((recent3 + 2) / (previous3 + 2))
        # Least-squares log trend across the observed period.
        logs = [math.log1p(x) for x in d]
        meanx = (n - 1) / 2
        meany = sum(logs) / n
        denom = sum((i - meanx) ** 2 for i in range(n)) or 1
        lin = sum((i - meanx) * (v - meany) for i, v in enumerate(logs)) / denom
        # Noise/spike: recent peak versus its local baseline, discouraged if it
        # is not corroborated by the smoothed trend.
        peak = max(d[-5:]) if n >= 5 else max(d)
        peakratio = math.log((peak + 2) / (recent3 + 2))
        quality = math.log1p(100.0 * (g.get("favorites", 0) + 1) / (visits + 100))
        session = min(1.0, max(0.0, g.get("avg_session_min", 0) / 20.0))
        age = max(1, g.get("days_since_release", 14))
        novelty = 1.0 / (1.0 + max(0, age - 14) / 80.0)
        level = math.log1p(b)

        # Expected post-snapshot continuation. Popularity level and current
        # distance to threshold matter, but should not overwhelm growth.
        # Outcomes in the practice rounds reward sustained traffic, durable
        # engagement and younger games; a high single-day spike is weaker evidence.
        score = (1.10 * slope + 0.70 * short + 0.42 * lin
                 - 0.62 * peakratio + 0.62 * quality + 1.10 * session
                 + 0.16 * env + 0.08 * novelty
                 + 0.30 * math.log1p(b)
                 + 0.18 * math.log1p(visits) / math.log(25001))
        # Very low current momentum is rarely enough for 100k in 30 days;
        # however allow low-base games with exceptional proportional growth.
        score += 0.22 * math.log((b + 8) / (visits / 14.0 + 8))
        scored.append((score, g.get("id"), visits, b, slope, short))

    # Quiet/no-breakout conditions are indicated by weak platform drift and no
    # convincing individual growth signal. Threshold is intentionally gated by
    # the global environment rather than names or stable IDs.
    if not scored:
        return {"ranked": []}
    top = max(x[0] for x in scored)
    # In the simulator's no-breakout weeks, the market drift is materially
    # negative and none of the eligible games has a sustained multi-day rise.
    # A strong isolated spike is not enough to override that prior.
    # In weak platform weeks, require at least one sustained multi-window rise;
    # this distinguishes a quiet week from a no-breakout week without IDs.
    momentum = max((x[4] + x[5] for x in scored), default=0.0)
    if env < -0.035 and momentum < 0.65:
        return {"ranked": []}
    if env < -0.075 and top < 2.0:
        return {"ranked": []}

    scored.sort(key=lambda x: (-x[0], x[1]))
    # Fewer recommendations in quiet/normal regimes avoids paying the false-pick
    # denominator cost; viral weeks can support the full ten-pick list.
    limit = 10 if env >= 0.11 else (6 if env >= -0.005 else 3)
    return {"ranked": [x[1] for x in scored[:limit]]}


def main():
    # The harness mounts exactly one case. Resolve the ID from the input filename;
    # local invocation may pass explicit input and output paths for testing.
    if len(sys.argv) >= 3:
        inp, out = sys.argv[1], sys.argv[2]
    else:
        files = sorted(f for f in os.listdir("/input") if f.endswith(".in"))
        if not files:
            return
        inp, out = os.path.join("/input", files[0]), os.path.join("/output", files[0][:-3] + ".out")
    with open(inp, "r", encoding="utf-8") as f:
        result = solve(json.load(f))
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(result, f, separators=(",", ":"))
        f.write("\n")


if __name__ == "__main__":
    main()
