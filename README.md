# Crossing Lab
Interactive vehicle counting audit built by Muqeet Mahmood. Inspect real detector failures, compare tracking rules and export matched crossing events.

## Five unseen sequences

The baseline and two-sample gap policy were fixed before evaluating 500 more sampled frames. These are previously unused sequences from the training partition, not an official test-set result or a guarantee of new camera locations. We excluded MVI_20032 because it ended before frame 595.

| Policy at y = 300 | Matched / 113 | Missed | Extra | Recall | Precision |
|---|---:|---:|---:|---:|---:|
| Consecutive only | 89 | 24 | 7 | 78.8% | 92.7% |
| Two missed samples allowed | 91 | 22 | 11 | 80.5% | 89.2% |
| Lower scores for continuation only, no gaps (exploratory) | 93 | 20 | 8 | 82.3% | 92.1% |

**Finding** · Keeping tracks alive recovered night vehicle 22 in MVI_40981. In MVI_40211 it added four unmatched crossings. Total event errors grew from 31 to 33. In rain the tracker recovered two labels but lost one. The original improvement did not generalize consistently.

**Follow-up** · Set allowed missed samples to 0 and enable lower scores to reproduce the third row. This policy was explored after seeing results. Validate on additional footage before recommending it.

## Run the dashboard

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The dashboard runs both trackers on cached YOLOX detections. The cache includes reference crossing events and rounded review markers near crossings. Review images and 11-frame replays load on demand from the dataset mirror. If the mirror fails, measurements remain usable. No raw video, model weights or full annotation files are included.

## Counting protocol

This independent experiment evaluates a small tracking pipeline on public research footage. It does not test Roundabout Technologies, estimate its performance or control traffic signals.

- **Footage** · UA-DETRAC training sequences MVI_20011, MVI_40152 and MVI_63521 (original) and MVI_39761, MVI_40211, MVI_40751, MVI_40981 and MVI_63561 (new). Source frames 1–595, sampled every sixth frame. Each replay shows 100 samples at 25/6 fps. Weather comes from the sequence XML. Different clips can share viewpoints and lighting, scene geometry and traffic are confounded.
- **Detector** · COCO YOLOX-Tiny at 416 px. Car, bus and truck detections retained from score 0.10 with class-agnostic NMS at 0.50 IoU. Reference includes all labeled vehicles. No ignore-region masking. A disputed extra may reflect annotation coverage.
- **Counting** · Use the first crossing of the horizontal line by each track's bounding-box center. Interpolate time and position between observations. Full-rate annotation tracks supply the reference. At most one count per ID, so a return trip by the same ID is excluded.
- **Comparison** · Both trackers use constant velocity and one-to-one Hungarian assignment with center-distance and width gates. Baseline ends a track on the first missing sample. Adjusted keeps it eligible across up to two missing samples by default. No crossings are emitted from extrapolation alone. Optional low-score association only continues existing tracks. Longer gaps can cause identity swaps.
- **Scoring** · Match crossings one-to-one within 12 source frames and 65 horizontal pixels, same direction. Recall = matched / labeled. Precision = matched / predicted. Matching does not establish identity throughout a clip.

## Original three clips at default settings

At y = 300 and threshold 0.50, the baseline matched 63 of 69 labels. Gap tolerance raised that to 66, with one unmatched prediction in each pipeline. All three recovered crossings were in the cloudy clip. Reference ID 13 passed below the score cutoff at frames 259 and 265, between accepted observations at 253 and 271. Its crossing was recovered without lowering the threshold.

The cloudy clip has 23 labels and 23 adjusted predictions, but one miss and one extra. On the sunny clip both misses are near the right border. Review these separately before changing the detector.

| Line y | Labels | Baseline misses | Adjusted misses | Extras in each |
|---|---:|---:|---:|---:|
|240|75|12|7|0|
|270|72|11|4|0|
|300|69|6|3|1|
|330|67|2|1|2|
|360|67|2|1|1|

These checks reuse the same footage. They are exploratory and do not establish generalization. A follow-up should use unseen cameras and independently adjudicate disputed events.

## Sources and reproduction

[UA-DETRAC, Wen et al., CVIU 2020](https://sites.google.com/view/daweidu/projects/ua-detrac) · [Frame and XML mirror](https://huggingface.co/datasets/kalyan1729/sentineledgedataset/tree/main/DETRAC) · [YOLOX official release](https://github.com/Megvii-BaseDetection/YOLOX/releases/tag/0.1.1rc0)

For local research. Check upstream rights before sharing footage or weights. The source archive excludes both. Run from this folder with Python 3.12, curl and FFmpeg with libx264. To rebuild the cache from source, run the following commands.

```bash
python -m pip install -r requirements-lab.txt
python fetch.py 20011 40152 63521 39761 40211 40751 40981 63561
curl -fL https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_tiny.onnx -o data/model.onnx
python detect.py
python prepare.py
python render.py
python -m pytest -q
python -m streamlit run app.py
```
