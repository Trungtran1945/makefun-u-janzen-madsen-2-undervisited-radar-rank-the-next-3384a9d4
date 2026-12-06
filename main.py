import json
import math
import os
import sys


def mean(values):
    return sum(values) / len(values) if values else 0.0


def solve(data):
    games = data.get("games", [])
    if not games:
        return {"ranked": []}

    # Estimate the platform drift using established games only. Medians make
    # this insensitive to launches and isolated viral spikes.
    drift = []
    for game in games:
        days = game.get("daily_visits", [])
        if len(days) != 14:
            continue
        old, new = mean(days[:7]), mean(days[7:])
        if old + new >= 16 and sum(days) >= 100:
            drift.append(math.log((new + 2.0) / (old + 2.0)))
    drift.sort()
    env = drift[len(drift) // 2] if drift else 0.0
    if env < -0.075:
        return {"ranked": []}

    scored = []
    for game in games:
        visits = max(0, int(game.get("visits", 0)))
        days = game.get("daily_visits", [])
        if visits >= 25000 or not days:
            continue

        # Ignore pre-release zero padding when estimating the launch trajectory.
        first = next((i for i, v in enumerate(days) if v > 0), len(days) - 1)
        active = days[first:]
        n = len(active)
        recent = active[-min(4, n):]
        prior = active[max(0, n - 8):max(0, n - 4)]
        recent_mean = mean(recent)
        prior_mean = mean(prior) if prior else max(1.0, mean(active[:max(1, n - 4)]))
        trend = math.log((recent_mean + 2.0) / (prior_mean + 2.0))

        # Robust active-day log slope avoids padding bias; positive late
        # acceleration adds evidence only when there are enough observations.
        logs = [math.log1p(v) for v in active]
        mx = (n - 1) / 2.0
        my = mean(logs)
        denom = sum((i - mx) ** 2 for i in range(n)) or 1.0
        slope = sum((i - mx) * (v - my) for i, v in enumerate(logs)) / denom
        accel = math.log((mean(active[-min(3, n):]) + 2.0) /
                         (mean(active[-min(6, n):-min(3, n)]) + 2.0)) if n >= 4 else 0.0

        # A one-day jump followed by decay is weak evidence; sustained recent
        # volume and repeatable daily gains are rewarded instead.
        peak = max(recent) if recent else 0
        spike = max(0.0, math.log((peak + 2.0) / (recent_mean + 2.0)))
        last = active[-1]
        prev = active[-2] if n > 1 else last
        one_day_jump = max(0.0, math.log((last + 2.0) / (prev + 2.0)))
        fade = max(0.0, -trend) + max(0.0, -slope * 2.0)
        # Reward a run of adjacent gains, but do not infer durable momentum
        # from a solitary last-day jump. This matters most for short histories.
        changes = [math.log((active[i] + 2.0) / (active[i - 1] + 2.0))
                   for i in range(max(1, n - 4), n)]
        consistency = (sum(change > 0.0 for change in changes) / len(changes)
                       if changes else 0.0)

        fav_rate = (game.get("favorites", 0) + 1.0) / (visits + 100.0)
        quality = math.log1p(100.0 * fav_rate)
        session = min(1.0, max(0.0, game.get("avg_session_min", 0) / 20.0))
        level = math.log1p(recent_mean)
        # New titles with 1-3 active days are judged mainly by growing demand
        # and quality; longer histories must show persistent momentum.
        short_history = 1.0 if n < 4 else 0.0
        score = (1.15 * level + 1.05 * trend + 0.72 * min(1.5, max(-1.5, slope))
                 + 0.42 * accel + 1.15 * quality + 0.8 * session
                 + 0.26 * math.log1p(visits) / math.log(25001)
                 - 0.72 * spike - 0.85 * fade - 0.35 * one_day_jump
                 + 0.38 * consistency
                 + short_history * (0.35 * level + 0.25 * quality))
        scored.append((score, game.get("id")))

    if not scored:
        return {"ranked": []}
    scored.sort(key=lambda item: (-item[0], item[1]))
    # Match expected breakout density to broad, cross-sectional platform regime.
    limit = 10 if env >= 0.18 else (6 if env >= 0.035 else 3)
    return {"ranked": [item[1] for item in scored[:limit]]}


def main():
    if len(sys.argv) >= 3:
        inp, out = sys.argv[1], sys.argv[2]
    else:
        input_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
        output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
        files = sorted(name for name in os.listdir(input_dir) if name.endswith(".in"))
        if not files:
            return
        inp = os.path.join(input_dir, files[0])
        out = os.path.join(output_dir, files[0][:-3] + ".out")
    with open(inp, "r", encoding="utf-8") as stream:
        result = solve(json.load(stream))
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, separators=(",", ":"))
        stream.write("\n")


if __name__ == "__main__":
    main()
