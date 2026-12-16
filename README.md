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
kept **98.86% overall and 100% for B**. Hand detection still runs on the raw
ROI (MediaPipe is trained on natural images); if it finds nothing, the demo
retries on the brightened ROI so a dim webcam does not hide the hands.

A **small "B referans" thumbnail** in the corner always shows the expected B,
and `h` opens the full alphabet sheet. This matters because TİD B is
**two-handed**: both hands form an O shape (thumb tip and index tip touch) and
are held side by side, as in the official MEB dictionary and every B image in
the dataset. A one-handed flat B is a different sign and is not in this
dataset. When MediaPipe sees two nearby O hands, the demo applies a measured
B prior (it fired on 17/24 B validation images and only 2 of the other 504
validation images), so the CNN can recover B when lighting or viewpoint makes
it uncertain.

MediaPipe hand detection filters empty frames: the demo says **"El yok"**
instead of inventing a letter when no hand is visible, and warns when the
hands are too small, too large, or outside the central signing area. A new
letter must agree across two consecutive inferences and lead the runner-up by
a margin, which removes most flicker and repeated false letters. The exit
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

# stricter: fewer wrong letters, a little more "Kararsız"
python realtime_demo/webcam_demo.py --min-confidence 0.45 --min-margin 0.15 --confirm 3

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
frames, 10 ROI crops and the model's top-3 to `results/b_capture_*`. That is
the fastest way to see whether the handshape, framing or lighting is the
problem. `--no-hand-gate` disables the empty-frame filter for diagnosis only.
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
about 107 MB.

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
