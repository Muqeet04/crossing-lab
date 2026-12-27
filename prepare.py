"""Build the small deployment cache and fixed benchmark report from local data."""

import csv, gzip, json
from pathlib import Path
from core import SCENES, HOLDOUT, run, crossings
from labels import labels
from collections import defaultdict

if __name__ == "__main__":
    cache = {}
    with open("results.csv", "w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(
            "split sequence weather line threshold max_skips reference count matched missed extra recovered_ids lost_ids".split()
        )
        for s, name in SCENES.items():
            obs = json.loads(Path(f"data/{s}.json").read_text())
            assert list(map(int, obs)) == list(range(1, 601, 6))
            ref = defaultdict(list)
            boxes, weather = labels(s)
            assert name.lower() == weather
            for f, k, *box in boxes:
                ref[k].append((f, *box))
            events = {y: crossings(ref, y) for y in (300, 240, 270, 330, 360)}
            # Only retain rounded markers around sampled crossings for the inspector.
            markers = defaultdict(dict)
            for group in events.values():
                for e in group:
                    k = e["track"]
                    for f, *box in ref[k]:
                        if str(f) in obs and abs(e["frame"] - f) <= 64:
                            markers[k][f] = list(map(round, box))
            cache[s] = dict(obs=obs, events=events, markers=markers)
            for y in events:
                truth, (a, b), _ = run(s, line=y, raw=True)
                for skip, m in [(0, a), (2, b)]:
                    writer.writerow(
                        [
                            "holdout" if s in HOLDOUT else "original",
                            s,
                            name,
                            y,
                            0.5,
                            skip,
                            len(truth),
                            m["count"],
                            len(m["hits"]),
                            m["miss"],
                            m["extra"],
                            sorted(m["hits"].keys() - a["hits"].keys()),
                            sorted(a["hits"].keys() - m["hits"].keys()),
                        ]
                    )
    Path("benchmark.json.gz").write_bytes(
        gzip.compress(json.dumps(cache, separators=(",", ":")).encode(), mtime=0)
    )
