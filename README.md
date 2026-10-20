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

- **The train/test split is by recording, not by beat.** The window is 90
  samples wide but steps 50 at a time, so consecutive beats share 14.2 samples
  on average. Splitting individual beats would put near-identical signals on
  both sides and make validation meaningless.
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

### Where the threshold comes from

Nothing in the system is born knowing how close is close enough. The threshold
is not a constant in the code and it is not learned during training — it is
worked out after the fact, from the scores themselves.

![Choosing the threshold](results/experiments/threshold_explained.png)

Run the audit and you get two piles of distances: pairs that really are the
same person, and pairs that are not. If those piles were cleanly separated any
cut-off between them would do. They overlap, so every choice trades one error
against the other. Set the threshold low and imposters get blocked but genuine
users get locked out; set it high and the reverse. The reported threshold is
the crossing point, where both mistakes happen equally often.

Two consequences worth stating plainly: the threshold is derived per run from
that run's own scores, so threshold *values* cannot be compared between runs,
while EER can. And EER is not the operating point a real system would use — a
door lock cares far more about keeping strangers out than about occasionally
asking someone to try again.

### Does the network actually earn its place?

A fair question: the beats are already z-scored, so why not just compare the
waveforms directly and skip the network? `experiments/compare_raw_vs_network.py`
tests exactly that. Same 300 unseen people, same recordings, same 400 trials —
only the comparison method changes.

| How two recordings are compared | Gets it wrong |
|---|---|
| **Network embedding** — each beat becomes 128 numbers, averaged | **10.2%** |
| Raw, averaged — average the waveforms, compare | 18.0% |
| Raw, closest pair — every beat vs every beat, keep the closest | 17.8% |
| Raw, aligned first — slide until they line up, then compare | 17.8% |
| Raw, correlation — slide until they line up, score by correlation | 17.8% |

The bottom three rows are classical template matching, which is the honest
comparison — without alignment the raw methods are handicapped by beats that
simply do not line up. The network roughly halves the error against all of
them, including the aligned ones.

### What the embedding actually looks like

![A heartbeat and its 128 numbers](results/experiments/embedding_vs_beat.png)

The embedding is not a compressed waveform. No single one of the 128 positions
means anything on its own, and reading them left to right tells you nothing —
only the distance between two whole vectors carries information.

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

## Current work — fixing the beat overlap

The sliding window has an obvious flaw. It is 90 samples wide but steps 50 at a
time, so consecutive beats share 14.2 samples on average: the same piece of
signal shows up in two different training examples. Several smaller problems
seemed to trace back to it, so the natural move was to cut beats properly —
find each R peak, take 20 samples before and 40 after, and get one clean
60-sample beat per heartbeat with no sharing at all.

The fix works as a fix. Here is the original extraction:

![Beats from the original sliding window](results/experiments/beats_original_90_samples.png)

The beats start at arbitrary points in the cardiac cycle, so two beats from the
same person can look less alike than beats from two different people. Compare
R-centring, where every R peak lands on the dashed line:

![Beats from R-centred extraction](results/experiments/beats_60_samples.png)

It did not improve accuracy. Nine variations were tried, and every one that
removed the overlap cost 2–3 points:

| Beat extraction | Window | Mean overlap | Overall accuracy |
|---|---|---|---|
| sliding, stride 50 (**original**) | 90 | 14.2 | **93.98%** |
| sliding, stride 90 | 90 | 0 | 91.20% |
| R-centred, 20 before / 70 after | 90 | 12.1 | 91.75% |
| R-centred, 20 before / 40 after | 60 | 0.6 | 91.05% |
| midpoints, stretched to equal length | 90 (warped) | 0 | 89.40% |

The leading explanation is that the overlap was never only a flaw. Because each
window started at an arbitrary point in the cycle, it also showed the network
the same beat at many different alignments — which is what shift augmentation
does. R-centring removes that for free, and nothing replaced it.

So `src/` still holds the pipeline behind the 93.98% result, and the R-centred
work lives in [`experiments/`](experiments/) with the full table and the rest of
what was measured along the way.

---

## Repository layout

```
src/
  train.py                  current training pipeline
  evaluate.py               current verification / security audit
experiments/
  train_rcentred.py         R-centred 60-sample beat extraction
  evaluate_rcentred.py      matching evaluation
  compare_raw_vs_network.py does the network beat plain template matching?
  visualize_beats.py        beats as R-centring cuts them
  visualize_beats_original.py  the same beats under the sliding window
  visualize_embedding.py    a heartbeat next to its 128 numbers
  show_threshold.py         where the decision threshold comes from
models/
  model_4_1000_users_tr.keras        checkpoint behind the reported result (307 KB)
  model_4_1000_users_rcentred.keras  the R-centred model experiments/ uses
results/
  stages/                   training curves for each generation
  sweep/                    training curves for the scaling study
  experiments/              figures and output from experiments/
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

- **Regenerate the triplets every epoch.** They are currently drawn once before
  training starts and reused unchanged, so the model sees the same fixed set
  every epoch. The curves show what that costs: training loss falls from 0.17 to
  0.067 while validation loss reaches its best at epoch 1 and never improves
  again, so early stopping ends a 100-epoch run after 8. The model is learning
  that particular set of triplets rather than the task. Redrawing them each
  epoch costs nothing but a reshuffle, and the pool of possible triplets is far
  larger than the number actually sampled.
- **Hard negative mining** — training loss sits at 0.043 against a margin of
  1.0, meaning ~96% of triplets produce no gradient. The model trains on easy
  examples and is graded on hard ones.
- **Wider shift jitter** — if the old sliding window was helping as accidental
  shift augmentation, widening `augment()` from ±2 to ±5 samples on the
  R-centred configuration should recover some of the 2–3 points it cost.
- **More training identities** — the clearest lever in the data so far.
- **Microcontroller deployment** — TFLite conversion onto an Arduino Nano 33 BLE
  Sense with an AD8232 sensor.

---

## Dataset citation

Wagner, P., Strodthoff, N., Bousseljot, R., Samek, W., & Schaeffter, T. (2020).
*PTB-XL, a large publicly available electrocardiography dataset*. PhysioNet.

## License

MIT — see [LICENSE](LICENSE).
