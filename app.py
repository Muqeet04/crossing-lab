from media import frame, replay
from pathlib import Path
from math import hypot

import pandas as pd
import streamlit as st
from core import SCENES, run, benchmark, HOLDOUT, ORIGINAL

st.set_page_config(
    page_title="Crossing Lab · Vehicle counts", page_icon="▰", layout="wide"
)
st.markdown(
    """<style>
.stMainBlockContainer{max-width:1360px;padding:3.4rem 3.5% 4rem}
header[data-testid=stHeader]{background:transparent}
h1{font-size:clamp(26px,3vw,40px)!important;letter-spacing:-1.3px;padding:.3rem 0!important}
.eyebrow,.tag{font:600 11px monospace;letter-spacing:1.5px;color:#5ce4c5}
.tag{float:right;color:#9aafc6;letter-spacing:1px}
.tile{background:linear-gradient(125deg,#182737,#101a26);padding:17px 20px;border:1px solid #263749;border-radius:14px}
.big{color:#edf6ff;font:600 33px system-ui;letter-spacing:-1px;margin:4px 0}
.note{font:14px system-ui;color:#aebed1;line-height:1.55}
.good{color:#54e2c0}.warn{color:#ffc385}
.bars{border-radius:4px;background:#263648;height:7px;margin:6px 0}
.bars div{height:100%;border-radius:4px}
.scene{margin-bottom:18px}
.view{width:100%;border-radius:12px;overflow:hidden;position:relative}
.view img,.view svg{display:block;width:100%}.view svg{position:absolute;inset:0}
@media(max-width:700px){.tag{display:none}}
</style>""",
    unsafe_allow_html=True,
)


def html(s):
    st.markdown(s, unsafe_allow_html=True)


html(
    '<div class="eyebrow">▰ &nbsp; CROSSING LAB <span class="tag">UA-DETRAC &nbsp; / &nbsp; INDEPENDENT STUDY</span></div>'
)
st.title("Vehicle counting reliability")
st.caption(
    "Compare two trackers on the same detections. Inspect each crossing against the dataset annotations."
)
with st.expander("Experiment settings  ·  counting line, confidence and gap tolerance"):
    l, m, r = st.columns(3)
    line = l.select_slider(
        "Horizontal line · pixels from top", [240, 270, 300, 330, 360], value=300
    )
    threshold = m.slider("Detection threshold", 0.2, 0.8, 0.5, 0.05)
    gap = r.slider("Allowed missed samples", 0, 4, 2)
    weak = st.checkbox(
        "Also use lower scores to continue existing tracks (experimental)", False
    )
    st.caption(
        "To explore score-assisted matching alone, set allowed missed samples to 0 and enable lower scores. This was explored after reviewing the new clips."
    )
    st.caption(
        "The baseline always requires consecutive detections. All settings apply to the selected clips."
    )


split = st.radio(
    "Evaluation set",
    ["Unseen · 5 clips", "Original · 3 clips", "All · 8 clips"],
    horizontal=True,
    label_visibility="collapsed",
)
scenes = [HOLDOUT, ORIGINAL, SCENES][
    ["Unseen · 5 clips", "Original · 3 clips", "All · 8 clips"].index(split)
]


@st.cache_data(show_spinner=False, max_entries=12)
def study(line, threshold, gap, weak, ids):
    return {s: run(s, line, threshold, gap, weak) for s in ids}


data = study(line, threshold, gap, weak, tuple(scenes))
total = sum(len(z[0]) for z in data.values())


def sums(key):
    return [sum(z[1][i][key] for z in data.values()) for i in (0, 1)]


miss, extra = sums("miss"), sums("extra")
rec = [100 * (total - n) / total for n in miss]
for c, (label, val, sub) in zip(
    st.columns(4),
    [
        (
            "Reference crossings",
            total,
            f"{len(data)} clips · {100 * len(data)} sampled frames",
        ),
        ("Missed crossings", f"{miss[0]} → {miss[1]}", "Baseline → adjusted"),
        ("Unmatched counts", f"{extra[0]} → {extra[1]}", "Predictions without a match"),
        (
            "Crossing recall",
            f"{rec[1]:.1f}%",
            f"{rec[1] - rec[0]:+.1f} pp vs. {rec[0]:.1f}% baseline",
        ),
    ],
):
    with c:
        html(
            f'<div class="tile"><div class="note">{label}</div><div class="big">{val}</div><div class="note">{sub}</div></div>'
        )
tp = [total - m for m in miss]
precision = [100 * n / (n + e) if n + e else 0 for n, e in zip(tp, extra)]
st.caption(
    f"Precision {precision[0]:.1f}% → {precision[1]:.1f}%   ·   Misses + extras {miss[0] + extra[0]} → {miss[1] + extra[1]}   ·   Baseline → adjusted"
)
review, summary, method = st.tabs(
    ["Crossing inspector", "Results & export", "Method & sources"]
)
rows = []
for seq, (truth, models, _) in data.items():
    a, b = models
    for e in truth:
        k = e["track"]
        state = {
            (True, True): "Matched",
            (False, True): "Recovered",
            (True, False): "Lost",
            (False, False): "Still missed",
        }[k in a["hits"], k in b["hits"]]
        rows.append(
            dict(
                scene=seq,
                status=state,
                reference=k,
                frame=round(e["frame"], 2),
                x=round(e["x"], 2),
                direction=e["direction"],
                baseline=a["hits"].get(k, {}).get("track"),
                adjusted=b["hits"].get(k, {}).get("track"),
            )
        )
    for model, name in zip(models, ["baseline", "adjusted"]):
        for e in model["extras"]:
            rows.append(
                dict(
                    scene=seq,
                    status="Extra · " + name,
                    reference=None,
                    frame=round(e["frame"], 2),
                    x=round(e["x"], 2),
                    direction=e["direction"],
                    **{name: e["track"]},
                )
            )
with review:
    left, right = st.columns([1.85, 1], gap="large")
    with left:
        u, v = st.columns([1, 1.5])
        s = u.selectbox(
            "Camera sequence",
            list(data),
            index=3 if scenes is HOLDOUT else 1,
            format_func=lambda k: f"{SCENES[k]} · {k}",
        )
        truth, (a, b), gt = data[s]
        choices = sorted(
            [r for r in rows if r["scene"] == s],
            key=lambda e: (
                [
                    "Recovered",
                    "Still missed",
                    "Lost",
                    "Extra · adjusted",
                    "Extra · baseline",
                    "Matched",
                ].index(e["status"]),
                e["frame"],
            ),
        )
        if not choices:
            choices = [
                dict(
                    frame=295,
                    reference=None,
                    baseline=None,
                    adjusted=None,
                    direction="—",
                    status="No crossings",
                    x=480,
                )
            ]
        idx = v.selectbox(
            "Crossing",
            range(len(choices)),
            index=next(
                (
                    i
                    for i, r in enumerate(choices)
                    if r["reference"] == 13 and r["status"] == "Recovered"
                ),
                0,
            ),
            format_func=lambda i: (
                f"{choices[i]['status']}  ·  frame {choices[i]['frame']:.0f}  ·  {choices[i]['direction']}"
            ),
            key=f"{s}_{line}_{threshold}_{gap}_{weak}",
        )
        event = choices[idx]
        center = round((event["frame"] - 1) / 6)
        offset = st.slider("Sample offset from crossing", -5, 5, 0)
        f = 1 + 6 * max(0, min(99, center + offset))

        try:
            src = "data:image/jpeg;base64," + frame(s, f)
        except (OSError, ValueError):
            src = ""
            st.caption("Frame unavailable from mirror · showing the tracking diagram.")
        svg = f'<path d="M0 {line}H960" stroke="#64f9df" stroke-width="3" stroke-dasharray="14 6"/><circle cx="{event["x"]}" cy="{line}" r="8" fill="#fff" stroke="#101825" stroke-width="3"/>'
        for hist, k, color in [
            (gt, event["reference"], "#ffd180"),
            (b["tracks"], event["adjusted"], "#50ffe1"),
            (
                a["tracks"],
                event["baseline"] if not event["adjusted"] else None,
                "#9dc1ff",
            ),
        ]:
            if not k:
                continue
            points = [t for t in hist[k] if f - 30 <= t[0] <= f]
            coords = " ".join(f"{p[1]},{p[2]}" for p in points)
            svg += f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="4"/>'
            for i, x, y, w, h, *_ in points:
                if i == f:
                    svg += f'<rect x="{x - w / 2}" y="{y - h / 2}" width="{w}" height="{h}" stroke="{color}" fill="none" stroke-width="3"/>'
        html(
            f'<div class="view"><img alt="Traffic frame {f}" style="aspect-ratio:16/9;background:#142131" src="{src}"><svg viewBox="0 0 960 540">{svg}</svg></div>'
        )
        html(
            f'<div class="note">Frame {f} &nbsp; · &nbsp; <span class="warn">■ Label</span> &nbsp; <span class="good">■ Adjusted</span> &nbsp; <span style="color:#9dc1ff">■ Baseline only</span> &nbsp; ● Crossing location</div>'
        )
        replay(s, center)
    with right:
        st.subheader("Crossing recall")
        html(
            '<div class="note"><span class="warn">● Baseline</span> &nbsp; <span class="good">● Adjusted</span></div>'
        )
        for cam, (t, models, _) in data.items():
            div = f'<div class="scene"><b>{SCENES[cam]} · {cam}</b><span style="float:right">{len(models[0]["hits"])} → {len(models[1]["hits"])} / {len(t)}</span>'
            for model, color in zip(models, ["#ffc385", "#54e2c0"]):
                div += f'<div class="bars"><div style="width:{100 * len(model["hits"]) / max(1, len(t))}%;background:{color}"></div></div>'
            html(div + "</div>")
        st.divider()
        st.subheader(event["status"])
        html(
            f'<div class="note">Reference ID {event["reference"] or "—"} &nbsp; · &nbsp; {event["direction"]} &nbsp; · &nbsp; x = {event["x"]:.0f} px</div>'
        )
        if event["status"] == "No crossings":
            st.write("Neither tracker nor the reference crosses this line.")
        elif event["reference"]:
            match = b["hits"].get(event["reference"])
            if match:
                n = match["span"] // 6 - 1
                st.write(
                    f"Adjusted track {match['track']} crossed between observations with {n} missing sample(s). The lower endpoint score was {match['score']:.3f}."
                )
            else:
                st.write(
                    "No adjusted crossing matched the label within the time, position and direction limits."
                )
        else:
            st.write(
                "This prediction has no matching labeled crossing. Check the frame edge and annotation coverage before treating it as a false alarm."
            )
        st.caption(
            f"Selected clip · {len(truth)} labeled, {b['count']} counted, {b['miss']} missed, {b['extra']} extra."
        )
        if b["miss"] and b["extra"]:
            st.warning("Misses and extra counts offset each other in the total.")
    if event["reference"]:
        st.subheader("Detector scores around this crossing")
        st.caption(
            "Nearest detected center to the labeled center in each sample. Distance helps flag a possible neighboring vehicle. These are diagnostic matches only."
        )
        obs = benchmark()[s]["obs"]
        details = []
        for i, x, y, *_ in gt[event["reference"]]:
            if str(i) not in obs or abs(i - event["frame"]) > 22:
                continue
            d, score = min(
                ((hypot(z[0] - x, z[1] - y), z[-1]) for z in obs[str(i)]),
                default=(None, None),
            )
            details.append(
                {
                    "Frame": i,
                    "Label y": round(y, 1),
                    "Distance (px)": round(d, 1) if d is not None else None,
                    "Score": score,
                    "Baseline filter": "Pass"
                    if score and score >= threshold
                    else "Below threshold / absent",
                }
            )
        st.dataframe(details, hide_index=True, width="stretch")
with summary:
    st.subheader("Counts and event errors")
    st.download_button(
        "Download fixed benchmark · all five lines",
        Path("results.csv").read_bytes(),
        "results.csv",
        "text/csv",
    )
    table = []
    for cam, (t, models, _) in data.items():
        for name, m in zip(["Baseline", "Adjusted"], models):
            table.append(
                dict(
                    Scene=f"{SCENES[cam]} · {cam}",
                    Tracker=name,
                    Labels=len(t),
                    Count=m["count"],
                    Matched=len(m["hits"]),
                    Missed=m["miss"],
                    Extra=m["extra"],
                    Recall=f"{len(m['hits']) / len(t):.1%}" if t else "—",
                    Precision=f"{len(m['hits']) / m['count']:.1%}"
                    if m["count"]
                    else "—",
                )
            )
    st.dataframe(table, hide_index=True, width="stretch")
    df = pd.DataFrame(rows).assign(line=line, threshold=threshold, gap=gap, weak=weak)
    st.download_button(
        "Download crossing log", df.to_csv(index=False), "crossings.csv", "text/csv"
    )
    st.dataframe(df, hide_index=True, width="stretch")
with method:
    st.markdown(Path("README.md").read_text())
