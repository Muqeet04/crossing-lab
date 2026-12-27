"""Cache YOLOX-Tiny vehicle observations. No labels used here."""

import json
from pathlib import Path
import cv2
import numpy as np
import onnxruntime as ort

opts = ort.SessionOptions()
opts.intra_op_num_threads = 3
model = ort.InferenceSession(
    "data/model.onnx", opts, providers=["CPUExecutionProvider"]
)
inp = model.get_inputs()[0]
print(inp.shape, model.get_outputs()[0].shape, flush=True)
size = inp.shape[-1]
grids = []
for stride in (8, 16, 32):
    y, x = np.indices((size // stride,) * 2)
    grids.extend(zip(x.ravel(), y.ravel(), np.full(x.size, stride)))
grid = np.array(grids)


def detect(path):
    img = cv2.imread(str(path))
    assert img.shape[:2] == (540, 960)
    scale = size / 960
    canvas = np.full((size, size, 3), 114, np.uint8)
    canvas[: int(540 * scale)] = cv2.resize(img, (size, int(540 * scale)))
    pred = model.run(
        None, {inp.name: canvas.transpose(2, 0, 1)[None].astype("float32")}
    )[0][0]
    conf = pred[:, 4] * pred[:, 5:].max(1)
    ok = np.isin(pred[:, 5:].argmax(1), [2, 5, 7]) & (conf >= 0.1)
    b, g, s = pred[ok], grid[ok], conf[ok]
    center = (b[:, :2] + g[:, :2]) * g[:, 2:] / scale
    wh = np.exp(b[:, 2:4]) * g[:, 2:] / scale
    boxes = np.c_[center - wh / 2, wh]
    keep = cv2.dnn.NMSBoxes(boxes.tolist(), s.tolist(), 0.099, 0.5)
    return np.c_[center, wh, s][list(keep)].round(4).tolist()


if __name__ == "__main__":
    import sys
    from core import SCENES

    for seq in sys.argv[1:] or SCENES:
        result = {}
        for frame in range(1, 601, 6):
            path = Path(f"data/{seq}/{frame}.jpg")
            if not path.exists():
                raise FileNotFoundError(path)
            result[frame] = detect(path)
        print(seq, len(result), result[1][:2], flush=True)
        Path(f"data/{seq}.json").write_text(json.dumps(result))
