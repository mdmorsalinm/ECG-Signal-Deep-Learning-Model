# ECG Biometric Authentication

Verifying a person's identity from a single heartbeat — fingerprint recognition
applied to cardiac signals, built with the constraints of a wearable in mind.

A 1-D convolutional network is trained with triplet loss to map one heartbeat to
a 128-dimensional embedding. Enrolment averages a recording's beats into a
template; a login attempt is accepted when its template is close enough to the
stored one.

**Current result: 6.0% equal error rate (93.98% balanced accuracy) on 300
identities held out from training.**

![Training curves, 1000 users](results/stages/stage5_current_1000users_training.png)

*Training loss keeps falling while validation loss stays flat from epoch 1 —
the model stops generalising early and memorises after that. Earlier versions of
this project hid that behaviour behind a leaky validation split; see
[A note on evaluation](#a-note-on-evaluation).*

---

## Quickstart

```bash
git clone https://github.com/mdmorsalinm/ECG-Signal-Deep-Learning-Model.git
cd ECG-Signal-Deep-Learning-Model
pip install -r requirements.txt
```

**Get the dataset.** PTB-XL is ~2 GB and is not stored in this repository.
Download it from [physionet.org/content/ptb-xl/1.0.3](https://physionet.org/content/ptb-xl/1.0.3/)
(the "ZIP file" link at the bottom of the page), extract it, and point an
environment variable at the folder containing `ptbxl_database.csv`:

```bash
# Windows (then reopen the terminal)
setx PTBXL_PATH "C:\path\to\ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3"

# macOS / Linux
export PTBXL_PATH=/path/to/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3
```

**Run.** A trained checkpoint is included, so you can evaluate without training:

```bash
python src/evaluate.py     # audits the included model, prints EER and the accuracy table
python src/train.py        # retrains from scratch (~15 min on CPU at 1000 users)
```

`NUM_USERS` at the top of `src/train.py` sets how many identities to train on.
`TRAINED_ON` in `src/evaluate.py` must match it.

---

## How it works

| Stage | Shape | What happens |
|---|---|---|
| Recording | `(1000,)` | 10 seconds of Lead I at 100 Hz, from one patient visit |
| Beats | `(90, 1)` × ~7 | A 0.9 s window is slid across the signal; windows whose peak sits in the middle third are kept as heartbeats and z-scored |
| Embedding | `(128,)` | Three conv blocks → global average pooling → dense → L2 normalisation, so every fingerprint lies on the unit sphere |
| Decision | 1 number | Beats are averaged into one template per recording; the Euclidean distance between enrolment and login templates is compared against a threshold |

Training uses **triplet loss**: an anchor beat and a positive beat from the same
person are pulled together, while a negative beat from someone else is pushed at
least a margin away. Two details matter:

- **The train/test split is by recording, not by beat.** Windows overlap by 40
  samples, so splitting individual beats puts near-identical signals on both
  sides and makes validation meaningless.
- **Anchor and positive come from different recordings** wherever possible, so
  the training task matches the deployed one: match a person today against a
  template enrolled on another day.

The network has **68,096 trainable parameters** — deliberately small, since the
target is a microcontroller.

---

## Results

Evaluated on **300 identities never seen during training**, with the decision
threshold derived from the score distribution rather than hard-coded.

| Metric | Value |
|---|---|
| Equal error rate (EER) | **6.0%** |
| Balanced accuracy | **93.98%** |
| True accept rate (genuine users let in) | 93.78% — 920 / 981 |
| True reject rate (imposters blocked) | 94.17% — 921 / 978 |
| Failure to acquire (no usable heartbeat) | 15 |

EER is the operating point where the false-accept and false-reject rates are
equal. It is reported because, unlike accuracy at a fixed threshold, it cannot
be inflated by choosing a flattering cutoff.

### Scaling study

How verification error changes with the number of training identities
(March–April 2026, 7 training runs):

| Training identities | Genuine accuracy | Imposter accuracy | Overall | Graph |
|---|---|---|---|---|
| 10 | 92.00% | 65.75% | 78.88% | [graph](results/sweep/sweep_10_users.png) |
| 50 | 89.00% | 90.92% | 89.96% | [graph](results/sweep/sweep_50_users.png) |
| 100 | 91.15% | 91.05% | 91.10% | [graph](results/sweep/sweep_100_users.png) |
| 250 | 91.57% | 94.31% | 92.94% | [graph](results/sweep/sweep_250_users.png) |
| 500 | 94.55% | 93.13% | 93.84% | [graph](results/sweep/sweep_500_users.png) |
| 1000 | 97.87% | 95.45% | 96.66% | [graph](results/sweep/sweep_1000_users.png) |
| 2000 | 93.74% | 94.35% | 94.05% | [graph](results/sweep/sweep_2000_users.png) |

More training identities clearly help, with most of the gain arriving by a few
hundred users. **These numbers were measured under the older evaluation
protocol** and are not directly comparable to the 93.98% above — see below.

These runs were trained on a university SLURM cluster inside a Podman container
with an NVIDIA RTX 6000; the batch scripts and container definition are in
[`archive/stage4_scaling_sweep/remote_gpu/`](archive/stage4_scaling_sweep/remote_gpu/).

---

## A note on evaluation

An earlier version of this project reported **96.66%** overall accuracy. That
number was inflated, and finding out why was the most useful thing I did here.

The verification script selected its test patients with
`value_counts().head(1000)` — the *same* selection the training script used. The
model was being graded on people whose recordings it had already memorised. On
top of that, the decision threshold was hard-coded to `0.80`, a value tuned once
on one model and then reused across every model, and the matching rule compared
all ~49 enrolment/login beat pairs and took the **smallest** distance, so one
lucky pair was enough to unlock.

Three changes fixed the measurement:

1. **Hold out identities.** Test patients are now a disjoint slice
   (`all_valid[1000:1300]`) that the model has never trained on.
2. **Derive the threshold.** Scores are collected first, then the threshold is
   placed where the false-accept and false-reject rates cross.
3. **Average, don't minimise.** Each recording becomes one averaged template, so
   the decision uses every beat instead of the single luckiest pair.

The honest number is **93.98% / 6.0% EER**. Measured under this protocol, the
earlier model scores about the same — so the model was never really a 96.66%
system, and the rewrite did not make it worse. It made the number trustworthy.

Full history in [docs/PROGRESSION.md](docs/PROGRESSION.md).

---

## Repository layout

```
src/
  train.py                  current training pipeline
  evaluate.py               current verification / security audit
models/
  model_4_1000_users_tr.keras   checkpoint behind the reported result (307 KB)
results/
  stages/                   training curves for each generation
  sweep/                    training curves for the scaling study
archive/
  stage1_siamese/           Siamese network, contrastive loss
  stage2_triplet/           triplet loss, augmentation
  stage3_peak_centered/     R-peak centred beats, z-score normalisation
  stage4_scaling_sweep/     the 10 -> 2000 user study
    remote_gpu/             SLURM + Podman scripts used to train it on a GPU node
docs/
  PROGRESSION.md            what changed at each stage and why
```

---

## Limitations

- **Single lead, 100 Hz.** Chosen to match wearable hardware, but it discards
  most of the information a 12-lead clinical ECG carries.
- **Clinical population.** PTB-XL patients have cardiac pathology, and some
  have recordings years apart, so this is a harder setting than healthy-subject
  benchmarks.
- **Tails are weak.** EER is respectable, but at a 1% false-accept rate the
  false-reject rate is far higher. A deployable system operates in the tails,
  not at the EER.
- **Correlated trials.** 1,000 audit draws come from ~283 enrollable people, so
  the confidence interval on 93.98% is roughly ±1.4 points. Differences smaller
  than ~3 points are noise.

## Next steps

- **Hard negative mining** — training loss sits at 0.043 against a margin of
  1.0, meaning ~96% of triplets produce no gradient. The model trains on easy
  examples and is graded on hard ones.
- **Proper R-peak detection** — replacing `argmax` with band-pass filtering plus
  Pan–Tompkins yields ~9.7 usable beats per recording instead of ~7.0.
- **More training identities** — the clearest lever in the data so far.
- **Microcontroller deployment** — TFLite conversion onto an Arduino Nano 33 BLE
  Sense with an AD8232 sensor.

---

## Dataset citation

Wagner, P., Strodthoff, N., Bousseljot, R., Samek, W., & Schaeffter, T. (2020).
*PTB-XL, a large publicly available electrocardiography dataset*. PhysioNet.

## License

MIT — see [LICENSE](LICENSE).
