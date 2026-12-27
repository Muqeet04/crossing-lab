from collections import defaultdict
from pathlib import Path
import json
from math import hypot
import numpy as np
from scipy.optimize import linear_sum_assignment
from labels import labels
import gzip
from functools import lru_cache

SCENES = {"20011": "Sunny", "40152": "Cloudy", "63521": "Rainy"}


ORIGINAL = SCENES.copy()
HOLDOUT = {
    "39761": "Night",
    "40211": "Cloudy",
    "40751": "Night",
    "40981": "Night",
    "63561": "Rainy",
}
SCENES.update(HOLDOUT)


@lru_cache(maxsize=1)
def benchmark():
    return json.loads(gzip.decompress(Path("benchmark.json.gz").read_bytes()))


def pairs(a, b, cost):
    if not a or not b:
        return []
    matrix = np.array([[cost(x, y) for y in b] for x in a])
    return [
        (a[i], b[j])
        for i, j in zip(*linear_sum_assignment(matrix))
        if matrix[i, j] < 10000
    ]


def tracks(obs, threshold=0.5, gap=0, weak=False):
    history = {}
    for frame, boxes in obs.items():
        active = [k for k, t in history.items() if frame - t[-1][0] <= 6 * (gap + 1)]

        def distance(k, b):
            t = history[k]
            f, x, y, w, h, _ = t[-1]
            span = frame - f
            if len(t) > 1:
                prev = t[-2]
                factor = span / (f - prev[0])
                x += (x - prev[1]) * factor
                y += (y - prev[2]) * factor
            d = hypot(x - b[0], y - b[1]) / max(w, h)
            if d > 1.2 or not 0.45 < b[2] / w < 2.2 or not 0.45 < b[3] / h < 2.2:
                return 10000
            return d + 0.12 * (span / 6 - 1)

        for high in [True, False] if weak else [True]:
            candidates = [b for b in boxes if (b[-1] >= threshold) == high]
            for k, b in pairs(active, candidates, distance):
                history[k].append((frame, *b))
                candidates.remove(b)
                active.remove(k)
            if high:
                for b in candidates:
                    history[len(history) + 1] = [(frame, *b)]
    return history


def crossings(history, line):
    events = []
    for k, t in history.items():
        for a, b in zip(t, t[1:]):
            if (a[2] < line) == (b[2] < line):
                continue
            ratio = (line - a[2]) / (b[2] - a[2])
            events.append(
                dict(
                    track=k,
                    frame=a[0] + ratio * (b[0] - a[0]),
                    x=a[1] + ratio * (b[1] - a[1]),
                    direction="Down" if b[2] > a[2] else "Up",
                    span=b[0] - a[0],
                    score=min(a[-1], b[-1]) if len(a) == 6 else None,
                )
            )
            break
    return sorted(events, key=lambda e: e["frame"])


def match(truth, pred):
    def cost(a, b):
        dt, dx = abs(a["frame"] - b["frame"]), abs(a["x"] - b["x"])
        if a["direction"] != b["direction"] or dt > 12 or dx > 65:
            return 10000
        return dt / 12 + dx / 65

    linked = pairs(truth, pred, cost)
    return {a["track"]: b for a, b in linked}, [
        b for b in pred if b not in [p for _, p in linked]
    ]


def run(s, line=300, threshold=0.5, gap=2, weak=False, raw=False):
    gt = defaultdict(list)
    if raw or not Path("benchmark.json.gz").is_file():
        obs = {
            int(f): b for f, b in json.loads(Path(f"data/{s}.json").read_text()).items()
        }
        for f, i, *box in labels(s)[0]:
            gt[i].append((f, *box))
        truth = crossings(gt, line)
    else:
        cached = benchmark()[s]
        obs = {int(f): b for f, b in cached["obs"].items()}
        truth = cached["events"][str(line)]
        for k, markers in cached["markers"].items():
            gt[int(k)] = sorted((int(f), *box) for f, box in markers.items())
    results = []
    for g, w in [(0, False), (gap, weak)]:
        hist = tracks(obs, threshold, g, w)
        pred = crossings(hist, line)
        hit, extra = match(truth, pred)
        results.append(
            dict(
                count=len(pred),
                miss=len(truth) - len(hit),
                extra=len(extra),
                hits=hit,
                extras=extra,
                tracks=hist,
            )
        )
    return truth, results, gt


if __name__ == "__main__":
    for s in SCENES:
        for g, w in [(2, True), (2, False), (0, True)]:
            t, (a, b), _ = run(s, gap=g, weak=w)
            print(
                s,
                g,
                w,
                len(t),
                [(x["count"], x["miss"], x["extra"]) for x in [a, b]],
                "recovered",
                [
                    (k, v["span"], round(v["score"], 2))
                    for k, v in b["hits"].items()
                    if k not in a["hits"]
                ],
            )
