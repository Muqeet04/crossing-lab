import xml.etree.ElementTree as ET
from pathlib import Path


def labels(s):
    root = ET.parse(f"data/{s}.xml").getroot()
    rows = []
    for f in root.findall("frame"):
        i = int(f.get("num"))
        if i > 595:
            break
        for t in f.findall("target_list/target"):
            b = t.find("box")
            x, y, w, h = [float(b.get(k)) for k in ("left", "top", "width", "height")]
            rows.append((i, int(t.get("id")), x + w / 2, y + h / 2, w, h))
    return rows, root.find("sequence_attribute").get("sence_weather")


if __name__ == "__main__":
    for p in Path("data").glob("*.xml"):
        rows, name = labels(p.stem)
        print(p, name, rows[-1][0])
        for k in (2, 3):
            print(
                [
                    (
                        v,
                        sum(
                            min(z) < v < max(z)
                            for z in [
                                [r[k] for r in rows if r[1] == u]
                                for u in set(r[1] for r in rows)
                            ]
                        ),
                    )
                    for v in range(200, (801 if k == 2 else 451), 50)
                ]
            )
