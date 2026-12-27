from core import tracks, crossings, match, run, SCENES
from streamlit.testing.v1 import AppTest


def test_gap_requires_observations():
    sample = {1: [[50, 95, 20, 20, 0.8]], 7: [], 13: [[50, 105, 20, 20, 0.8]]}
    assert not crossings(tracks(sample), 100)
    assert len(crossings(tracks(sample, gap=1), 100)) == 1
    assert not crossings(tracks({1: sample[1], 7: []}, gap=1), 100)


def test_one_to_one():
    item = dict(frame=4, x=100, direction="Down", track=1)
    hits, extra = match([item], [item, dict(item, track=2), dict(item, direction="Up")])
    assert len(hits) == 1 and len(extra) == 2


def test_real_data():
    for s, expected in zip(SCENES, [(25, 2, 2, 0), (23, 4, 1, 1), (21, 0, 0, 0)]):
        t, (a, b), _ = run(s)
        assert (len(t), a["miss"], b["miss"], b["extra"]) == expected
        if s == "40152":
            assert set(b["hits"]) - set(a["hits"]) == {2, 13, 23}
            assert b["hits"][13]["span"] == 18


def test_ui():
    app = AppTest.from_file("app.py", default_timeout=30).run()
    assert not app.exception
    app.selectbox[0].select("40751").run()
    assert not app.exception
    app.slider[1].set_value(0).run()
    assert not app.exception


def test_benchmark_matches_report():
    import csv
    from collections import defaultdict

    groups = defaultdict(dict)
    with open("results.csv") as f:
        for row in csv.DictReader(f):
            groups[row["sequence"], int(row["line"])][int(row["max_skips"])] = row
    assert len(groups) == 40
    for (s, y), group in groups.items():
        t, models, _ = run(s, line=y)
        for gap, m in zip([0, 2], models):
            row = group[gap]
            assert len(t) == int(row["reference"])
            assert m["count"] == int(row["count"])
            assert m["miss"] == int(row["missed"])
            assert m["extra"] == int(row["extra"])


def test_holdout_night_empty_line():
    t, models, _ = run("40751", line=240)
    assert not t
    assert all(m["count"] == m["extra"] for m in models)


def test_unseen_totals():
    from core import HOLDOUT

    for gap, weak, expected in [
        (0, False, (113, 24, 7)),
        (2, False, (113, 22, 11)),
        (0, True, (113, 20, 8)),
    ]:
        runs = [run(s, gap=gap, weak=weak) for s in HOLDOUT]
        assert (
            sum(len(t) for t, _, _ in runs),
            sum(m[1]["miss"] for _, m, _ in runs),
            sum(m[1]["extra"] for _, m, _ in runs),
        ) == expected
