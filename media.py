"""Fetch only the requested public research sample. Do not bundle camera footage."""

import base64
from pathlib import Path
from urllib.request import urlopen
from concurrent.futures import ThreadPoolExecutor
import streamlit as st
from fetch import base


@st.cache_data(max_entries=128, ttl=1800, show_spinner=False)
def frame(s, f):
    path = Path(f"data/{s}/{f}.jpg")
    if path.is_file():
        data = path.read_bytes()
    else:
        url = base + f"DETRAC-Images/DETRAC-Images/MVI_{s}/img{f:05}.jpg"
        with urlopen(url, timeout=7) as r:
            data = r.read(500000)
    if not data.startswith(b"\xff\xd8"):
        raise ValueError("Invalid frame")
    return base64.b64encode(data).decode()


def replay(s, center):
    if Path(f"data/{s}.mp4").exists():
        with st.expander("Play sampled camera footage"):
            st.video(f"data/{s}.mp4")
    elif st.button("Replay 11 samples around this crossing"):
        start = min(89, max(0, center - 5))
        try:
            with st.spinner("Loading camera samples…"), ThreadPoolExecutor(4) as pool:
                frames = list(
                    pool.map(lambda i: frame(s, 1 + 6 * i), range(start, start + 11))
                )
            imgs = "".join(
                f'<img style="position:absolute;inset:0;opacity:0;animation:flash 2.64s steps(1) {i * 0.24}s infinite" src="data:image/jpeg;base64,{img}" alt="Sample {i + 1}">'
                for i, img in enumerate(frames)
            )
            st.markdown(
                '<style>@keyframes flash{0%{opacity:1}9.09%{opacity:0}}</style><div class="view" style="aspect-ratio:16/9">'
                + imgs
                + "</div>",
                unsafe_allow_html=True,
            )
        except (OSError, ValueError):
            st.info(
                "The footage mirror is unavailable. The crossing metrics remain accessible."
            )
