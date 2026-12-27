from pathlib import Path
import subprocess
from core import SCENES

for s in SCENES:
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "image2pipe",
            "-framerate",
            "25/6",
            "-vcodec",
            "mjpeg",
            "-i",
            "-",
            "-pix_fmt",
            "yuv420p",
            "-c:v",
            "libx264",
            "-crf",
            "19",
            "-movflags",
            "+faststart",
            f"data/{s}.mp4",
        ],
        input=b"".join(
            Path(f"data/{s}/{i}.jpg").read_bytes() for i in range(1, 601, 6)
        ),
        check=True,
    )
