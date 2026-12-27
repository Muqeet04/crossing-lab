from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import subprocess, sys

base = "https://huggingface.co/datasets/kalyan1729/sentineledgedataset/resolve/de18d2110ac93e94f9955029ee20341e4cd5ea61/DETRAC/"


def fetch(pair):
    dest, url = pair
    if dest.exists() and dest.stat().st_size > 1000:
        return
    dest.parent.mkdir(exist_ok=True, parents=True)
    if (
        subprocess.call(
            [
                "curl",
                "-fsSL",
                "--retry",
                "3",
                "--max-time",
                "45",
                url,
                "-o",
                str(dest) + ".tmp",
            ]
        )
        == 0
    ):
        Path(str(dest) + ".tmp").replace(dest)
    else:
        print("failed", dest, flush=True)


if __name__ == "__main__":
    tasks = []
    for s in sys.argv[1:]:
        tasks.append(
            (
                Path(f"data/{s}.xml"),
                base
                + f"DETRAC-Train-Annotations-XML/DETRAC-Train-Annotations-XML/MVI_{s}.xml",
            )
        )
        for i in range(1, 601, 6):
            tasks.append(
                (
                    Path(f"data/{s}/{i}.jpg"),
                    base + f"DETRAC-Images/DETRAC-Images/MVI_{s}/img{i:05}.jpg",
                )
            )
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(fetch, tasks))
