# Turkish Sign Language Alphabet Recognition using CNN

[![Paper](https://img.shields.io/badge/Paper-VISAPP2023-blue)](https://www.scitepress.org/PublishedPapers/2023/116287/116287.pdf)
[![Dataset](https://img.shields.io/badge/Dataset-Open--Source-green)](https://www.dropbox.com/scl/fi/o8adlrw3jls6bz2sbpczr/TSL-DATASET.zip?rlkey=gpzkccmuzpndty0jgj03xpeuf&st=921j2s0r&dl=0)
[![License](https://img.shields.io/badge/License-MIT-red)](LICENSE)

Official implementation of the VISAPP 2023 paper:

**Turkish Sign Language Recognition Using CNN with New Alphabet Dataset**

**Authors:**
Tugce Temel, Revna Acar Vural

---

## Overview

Sign Language Recognition (SLR) aims to facilitate communication between the deaf community and people who do not know sign language. This repository presents a deep learning framework for recognizing **Turkish Sign Language (TSL) alphabet gestures** using a Convolutional Neural Network (CNN).

This work introduces the **first open-source Turkish Sign Language alphabet dataset**, collected from 30 volunteers under different conditions and used to train a custom CNN architecture for gesture classification.

Key contributions:

* First **open-source TSL alphabet dataset**
* Custom CNN architecture designed for efficient real-time inference
* High classification accuracy across multiple datasets

---

## Dataset

The dataset consists of static Turkish Sign Language alphabet gestures collected from volunteers using multiple cameras and environments.

![Dataset Distribution](figures/verriyapısı.png)

**Dataset statistics**

| Property          | Value      |
| ----------------- | ---------- |
| Number of classes | 22 letters |
| Volunteers        | 30         |
| Images            | 27,064     |
| Image resolution  | 64 × 64    |
| Format            | RGB        |

Dynamic letters excluded from the dataset:

Ğ, İ, J, Ö, Ş, Ü, Y


[![Dataset download link:](https://img.shields.io/badge/Download_Dataset-Dropbox--blue)](https://www.dropbox.com/scl/fi/o8adlrw3jls6bz2sbpczr/TSL-DATASET.zip?rlkey=gpzkccmuzpndty0jgj03xpeuf&st=921j2s0r&dl=0)


---

## Model Architecture

The proposed CNN architecture contains several convolutional and normalization layers designed to extract hand gesture features efficiently.

![CNN Architecture](figures/cnnyapisi.jpg)
Architecture summary:

| Layer Type                 | Count |
| -------------------------- | ----- |
| Convolution Layers         | 4     |
| Batch Normalization Layers | 5     |
| Pooling Layers             | 3     |
| Fully Connected Layers     | 5     |

Training configuration:

Optimizer: Adam
Loss Function: KL Divergence
Activation Function: ReLU
Input Resolution: 64×64×3

The architecture is designed to be lightweight while maintaining high recognition performance.

---

## Installation

Clone the repository:

```
git clone https://github.com/tugcetemel1/Turkish-Sign-Language-Recognation-using-CNN-with-new-Alphabet-dataset.git
cd Turkish-Sign-Language-Recognation-using-CNN-with-new-Alphabet-dataset
```

Install dependencies:

```
pip install -r requirements.txt
```

> **Windows users:** `requirements.txt` is a full Linux/Kaggle environment
> freeze and will not install on a normal PC. Use Python 3.12 and the minimal
> set in `requirements-win.txt`. A complete Turkish step-by-step guide is
> available in [KURULUM.md](KURULUM.md).
>
> **Model file:** `models/tsl_cnn.keras` is about 107 MB, above GitHub's
> 100 MB per-file limit, so it is not stored in the repository. Train it with
> `python training/train.py` or copy your own trained model next to
> `models/model_info.json`. The MediaPipe hand asset
> (`models/hand_landmarker.task`, 7.6 MB) is included so the demo works out of
> the box.

---

## Training

To train the CNN model:

```
python training/train.py
```

Training parameters can be modified inside:

```
training/config.yaml
```

The included model was trained for 15 epochs with batch 64 and early stopping
(20 epochs are configured). The paper's architecture is used as-is. On the
author's CPU (i3-10110U, 3.8 GB RAM, no GPU) one epoch takes about 3–4.5
minutes. The config keeps `augmentation: false`; enable it if you need extra
robustness to unusual camera angles, then re-run the evaluation below.

### Fixing B for real webcam orientation

The dataset B is **two-handed**: both hands form an O shape and are held side
by side with the forearms entering from the top of the image (O circles toward
the bottom). People naturally perform B in front of a webcam in the vertical
mirror orientation — forearms entering from below, O circles toward the top.
The CNN trained only on dataset images learned the first orientation: on a
held-out validation sample B was **99.0%** correct in the dataset orientation
but only **29.75%** when vertically flipped, and on a 10-frame live B capture
it predicted E/A/H instead of B.

`training/calibrate_b.py` fixes this without retraining the convolutional
layers. It freezes the conv stack and `fc1_relu` features and fine-tunes only
the classification head (`fc2` ... `classification`) using:

* the selected dataset images of all 22 classes (so every class stays intact),
* 74%-scale framed/padded variants of the other classes (on by default,
  `--other-pad 1`) so smaller or centred-in-ROI letters such as E/H do not
  drift to B after calibration,
* dataset B images and their **vertical flips** (both B orientations),
* any live B captures saved with the `b` key under `results/b_capture_*`
  (4 mirror/180° variants through the demo's exact 7-crop pipeline).

```
# auto-discovers results/b_capture_* and updates models/tsl_cnn.keras
python training/calibrate_b.py

# explicit capture folder(s), or disable captures with the flag alone
python training/calibrate_b.py --captures results/b_capture_20261216_131500
python training/calibrate_b.py --captures

# tune head training / padded negatives (defaults shown)
python training/calibrate_b.py --epochs 35 --user-weight 2 --other-pad 1 --other-train 120 --b-train 400 --learning-rate 5e-4
```

On the first run the original model is backed up to
`models/tsl_cnn.base.keras`; later runs start from that backup so corrections
do not compound. A JSON report is written to `results/b_calibration.json`.
The demo loads `models/tsl_cnn.keras` by default, so no extra flag is needed
after calibration. To restore the original model:

```
copy models\tsl_cnn.base.keras models\tsl_cnn.keras   # Windows (cp on Unix)
```

Measured results on this machine (holdout: 620 unseen dataset images, 21
non-B classes × 20 + 100 B images evaluated in both orientations):

| Test | Original model | Calibrated head |
| --- | --- | --- |
| Dataset holdout, centre crop | B normal 99.0%, B flip 29.75% | 99.19% overall, B normal 100%, B flip 99%, non-B→B 1/420 |
| Dataset holdout, demo 7-crop ensemble | — | 98.87% overall, B normal 100%, B flip 99%, non-B→B 1/420 |
| Live B capture (10 frames, 7 crops) | E/A/H, not B | B top-1 100%, mean B probability 100% |
| Live capture frame-split CV (5+5 frames) | — | both folds 100% B |

The 22-letter simulated webcam video remains **22/22** and blank frames still
produce **0** letters after calibration. B-head calibration takes about 2
minutes on this CPU.

### Calibrating all letters to your own webcam

`training/calibrate_b.py` only adjusts B. For the full alphabet, collect a
short labelled sample of your own hand in your own room and lighting:

```
# guided 22-letter capture (~2 minutes; big letter + mirrored dataset reference)
python training/collect_live.py

# or only the letters you want to improve
python training/collect_live.py --classes "Z,E,G,H,P,S"

# combine your captures with the dataset and save models/tsl_cnn.keras
python training/calibrate_live.py
```

`collect_live.py` shows each letter large on a right-hand panel next to the
dataset reference (mirrored to match the mirrored selfie preview), then asks
you to make the sign during a 2.2 s capture window. It writes 10 full frames
per class to `results/live_capture_<timestamp>/<letter>/frame_XX.jpg` plus a
`metadata.json`; nothing is committed because `results/` is ignored. Keep the
reference panel in view so the handshape matches the dataset sign (for example
two O hands side by side for B). If you miss a prompt, recapture just that
letter (`--classes A`); `calibrate_live.py` discovers every
`results/live_capture_*` folder and every older `results/b_capture_*` folder
automatically.

`calibrate_live.py` freezes the convolutional stack and `fc1_relu` features
and retrains only the classification head on the dataset plus your frames
(horizontal mirror for every class, and vertical mirror / 180° rotation for B).
Your frames get `--user-weight 2` and the other classes keep framed/padded
variants so they do not drift. It starts from `models/tsl_cnn.base.keras`
when writing the default `models/tsl_cnn.keras` so repeated calibrations do not
compound, and writes a report to `results/live_calibration.json`. Reported
live accuracy is **frame-split cross-validation**: even frames train and odd
frames are scored, then the reverse, so every reported frame is held out. On
this machine's capture (22 classes × 10 frames + an older B capture, 230
frames, 35 epochs, ~5 minutes on CPU):

| Test | Result |
| --- | --- |
| Dataset holdout, centre crop (620 unseen images) | 99.35% overall; B normal 100%, B vertical flip 99%, non-B→B 0/420 |
| Dataset holdout, demo 7-crop ensemble | 98.55% overall; B normal 100%, B vertical flip 99%, non-B→B 0/420 |
| Live frame-split CV (held-out frames) | 99.1% (230 frames; A/B/C…Ç all ≥90%, only F→H and P→K once each) |
| Replay of the captured frames through the demo state machine | 22/22 classes shown; blank / hand-free frames 0 letters |

`calibrate_live.py` learns both B orientations too, so it replaces
`calibrate_b.py` once you have live captures; rerunning `calibrate_b.py`
afterwards would overwrite the all-letter head with the older B-only one.
Useful options (defaults shown): `--epochs 35 --user-weight 2 --other-pad 1
--learning-rate 5e-4 --captures results/live_capture_...`. Pass `--no-cv` to
skip the frame-split report for a faster fit.

---

## Evaluation

To evaluate the trained model:

```
python evaluation/test.py
```

Evaluation metrics include:

* Accuracy
* Precision
* Recall
* F1-score

---

## Real-Time Demo

Run real-time gesture recognition with a webcam:

```
python realtime_demo/webcam_demo.py
```

The demo classifies an **unmirrored** central region of the camera frame
(90% of the shorter side) so that letters are not confused by the selfie
mirroring used for display. Seven crops are combined by confidence: three zoom
levels plus four small translations. This keeps the prediction stable when the
hand is slightly off-centre or closer/farther than the dataset framing.

Before classification the ROI brightness is scaled to the training-set mean
(92.4). This is not cosmetic: on validation images darkened to 50%, the raw
model fell to 63.45% overall and **46% for B**, while the normalised pipeline
kept **98.86% overall and 100% for B**. Hand detection first tries the raw ROI
at 192 px, then 160 px; if it still finds nothing it tries linear
brightness-stretched and gamma-lifted shadow copies (normal and horizontally
flipped, at 160 px), then a saturation-boosted copy at 160 px and a 2nd–98th
percentile contrast stretch at 256 px (normal and flipped). On the collected
dim live captures these fallbacks raised hand detection from 214/220 to
220/220 frames, while 10/10 hand-free frames and 90/90 sampled frames of a
blank video stayed at zero detections, so a dark room no longer rejects
visible hands and hand-free frames still show **"El yok"** instead of a letter.

A **small "B referans" thumbnail** in the corner always shows the expected B,
and `h` opens the full alphabet sheet. This matters because TİD B is
**two-handed**: both hands form an O shape (thumb tip and index tip touch) and
are held side by side, as in the official MEB dictionary and every B image in
the dataset. A one-handed flat B is a different sign and is not in this
dataset. Because live B is usually the vertical mirror of the dataset photos
(forearms from below instead of above), keep the classification head calibrated
with `training/calibrate_b.py` as described in [Fixing B](#fixing-b-for-real-webcam-orientation).
When MediaPipe sees two nearby O hands, the demo applies a measured B prior
(it fired on 17/24 B validation images and only 2 of the other 504 validation
images), so the CNN can recover B when lighting or viewpoint makes it
uncertain.

MediaPipe hand detection filters empty frames: the demo says **"El yok"**
instead of inventing a letter when no hand is visible, and warns when the
hands are too small, too large, or outside the central signing area. A new
letter must agree across two consecutive inferences, reach at least 65%
confidence and lead the runner-up by at least 30 points; otherwise the demo
shows **"Kararsız"** rather than guessing. This removes most flicker and
repeated false letters; all three limits are adjustable (see below). The exit
summary lists which letters were shown repeatedly and for how long.

The green box shows the classified region. The dashed inner box shows the hand
size used in the dataset (about 46% of the box); match your hand to it and
keep your arms, shoulders and background visible. **A, B, D, F, G, H, K, M,
N, R, S, T and Z are two-handed**: keep both hands in the box. If only one
hand is detected for B, the demo shows "iki elle yapılır" as a reminder.

| Key | Action |
| --- | --- |
| `q` / `ESC` | Quit |
| `s` | Save the annotated frame to `results/` |
| `b` | Save 10 frames + predictions of the current sign (B diagnostics) |
| `c` | Toggle the "what the model sees" preview |
| `h` | Show the alphabet / B reference sheet |
| `+` / `=` | Zoom the classified region in |
| `-` / `_` | Zoom the classified region out |

Useful options:

```
# another camera / starting zoom / faster updates
python realtime_demo/webcam_demo.py --camera 1 --roi 0.85 --interval 0.2

# even stricter: fewer wrong letters, a little more "Kararsız"
python realtime_demo/webcam_demo.py --min-confidence 0.80 --min-margin 0.45 --confirm 3

# more tolerant: letters appear sooner, slightly higher risk of a wrong letter
python realtime_demo/webcam_demo.py --min-confidence 0.50 --min-margin 0.20

# diagnose a webcam that is much darker than the dataset
python realtime_demo/webcam_demo.py --no-auto-brightness   # disable normalisation
python realtime_demo/webcam_demo.py --no-b-guide           # hide the B thumbnail

# classify a single image
python realtime_demo/webcam_demo.py --image path/to/hand.jpg --save results/test.jpg

# test on a video and record the annotated output
python realtime_demo/webcam_demo.py --video test.avi --record results/demo.avi
```

Accuracy tips: keep the upper body in frame, avoid showing only the palm,
use even lighting, and adjust the box with `+` / `-` if your hand is much
smaller or larger than the guide. If the demo says "El yok" even though your
hands are visible, improve the lighting or move them into the central green
box. If B still fails, press `b` while holding B: the demo saves 10 full
frames, 10 ROI crops and the model's top-3 to `results/b_capture_*`. Then run
`python training/calibrate_b.py`; it finds the new capture automatically and
updates `models/tsl_cnn.keras` (original backed up to
`models/tsl_cnn.base.keras`). That is the fastest way to see whether the
handshape, framing or lighting is the problem. `--no-hand-gate` disables the
empty-frame filter for diagnosis only.
On Windows, see [KURULUM.md](KURULUM.md) for the full Turkish setup and
troubleshooting guide.

---

## Results

The proposed model achieved the following results:

| Dataset               | Accuracy |
| --------------------- | -------- |
| TSL Alphabet Dataset  | 99.9%    |
| ASL Dataset           | 99.7%    |
| MU HandImages Dataset | 99.35%   |

These results demonstrate the effectiveness of the proposed architecture for static hand gesture recognition.

### Measured robustness of this implementation

These are local measurements on the 5,412-image validation split (24 images
per class were used for the focused tests), not the paper's numbers:

| Test | Result |
| --- | --- |
| Clean validation, 528 images | 98.67% overall, B 100% |
| Darkened ×0.5, raw model | 63.45% overall, B 46% |
| Darkened ×0.5, normalised pipeline | 98.86% overall, B 100% |
| 22-letter simulated webcam video | 22/22 correct |
| Blank / near-black / noise video (450 frames) | 0 letters shown |
| Calibrated B holdout (7-crop ensemble) | 98.87% overall, B normal 100%, B vertical flip 99%, non-B→B 1/420 |
| Live B capture, before → after calibration | E/A/H → B 10/10 (mean probability 100%) |
| Live all-letter capture: frame-split CV (230 held-out frames) | 99.1% overall, A/B 100%, F/P 90%, other 18 classes 100% |
| Live all-letter capture: dataset holdout (7-crop) | 98.55% overall, non-B→B 0/420 |
| Demo replay of live captures | 22/22 classes shown, 0 wrong letters, 0 letters on hand-free frames |
| Demo replay of dataset video / blank video | 22/22 classes shown / 0 letters |
| Demo speed (640×480, i3-10110U) | 30 FPS preview, 3.9 inferences/s, ~26 ms per inference |

---

## Repository Structure

```
tsl-alphabet-cnn
│
├── README.md
├── KURULUM.md
├── requirements.txt
├── requirements-win.txt
├── LICENSE
├── CITATION.cff
│
├── models
│   ├── cnn_model.py
│   ├── model_info.json
│   └── hand_landmarker.task
├── training
│   ├── train.py
│   ├── calibrate_b.py
│   ├── collect_live.py
│   ├── calibrate_live.py
│   └── config.yaml
├── evaluation
│   └── test.py
├── realtime_demo
│   ├── webcam_demo.py
│   └── hand_tracker.py
├── assets
│   └── b_reference.png
├── utils
│   ├── dataset.py
│   └── download_dataset.py
├── figures
│
└── results              (generated, ignored by git)
```

`models/tsl_cnn.keras` is generated by training and is ignored because it is
about 107 MB. `models/tsl_cnn.base.keras` (the uncalibrated backup) and
`results/` are ignored too.

---

## Citation

If you use this work or dataset in your research, please cite:

```
@inproceedings{temel2023turkish,
  title={Turkish Sign Language Recognition Using CNN with New Alphabet Dataset.},
  author={Temel, Tug{\c{c}}e and Vural, Revna Acar},
  year={2023}
}
```

---

## License

This project is released under the MIT License.

---

## Acknowledgements

This work was supported by TÜBİTAK 2209-A Research Support Program.
We thank all volunteers who participated in the dataset collection.
