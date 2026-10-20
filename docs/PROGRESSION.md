# Progression

Five generations, each solving a specific failure of the one before. Code for
stages 1–4 is under [`archive/`](../archive/); stage 5 is the current
[`src/`](../src/).

| Stage | Approach | Overall accuracy |
|---|---|---|
| 1 | Siamese network, contrastive loss | 85.00% |
| 2 | Triplet loss, augmentation, global average pooling | 90.10% |
| 3 | R-peak centred beats, per-beat z-score | 96.13% |
| 4 | Scaling study, 10 → 2000 training identities | 96.66% |
| 5 | Honest evaluation protocol | 93.98% (EER 6.0%) |

The drop at stage 5 is the measurement becoming correct, not the model getting
worse. See [stage 5](#stage-5--honest-evaluation).

---

## Before stage 1 — why classification was abandoned

The first attempt framed this as classification: a softmax layer over enrolled
users. It reached `accuracy: 0.4988` with `val_accuracy: 0.0024` — no
generalisation at all.

Beyond the numbers, classification is structurally wrong for authentication.
Adding one new user means retraining the whole network, which a wearable cannot
do. That pushed the project to **metric learning**: learn a general notion of
"same person vs different person", then enrol anyone instantly by storing their
embedding.

---

## Stage 1 — Siamese network, contrastive loss

[`archive/stage1_siamese/`](../archive/stage1_siamese/)

Ten-second recordings were sliced into five 2-second (200-point) chunks. The
network saw **pairs**: positive pairs from one user, negative pairs across
users, trained with contrastive loss. A shared base network guaranteed both
inputs passed through identical weights. The final `Dense(128)` had no
activation, followed by L2 normalisation so embeddings lie on a unit sphere.

**Result: 85.00%** — 97.20% genuine, **72.80% imposter**.

**What broke:** contrastive loss only learned coarse features like heart rate.
An imposter with a similar heart rate scored a distance of 0.28 and got in.

![Stage 1 training](../results/stages/stage1_siamese_training.png)

---

## Stage 2 — Triplet loss and augmentation

[`archive/stage2_triplet/`](../archive/stage2_triplet/)

Pairs became **triplets**: anchor, positive, negative compared simultaneously,
which forces the network to learn fine detail rather than a single global
statistic.

Other changes:
- **Augmentation** — random amplitude scaling (±10%) and time shifts, so sensor
  pressure and recording start time stop mattering.
- **Dropout(0.3)** — training loss of 0.000001 against validation 0.0003 had
  shown clear memorisation.
- **`GlobalAveragePooling1D` replaced `Flatten`** — the biggest architectural
  change. Flatten forces the network to memorise *where* a feature occurs;
  average pooling asks only whether it is present, making the model
  shift-invariant.
- Kernel widened from 7 to 11 (110 ms, enough for a full QRS complex).

**Result: 90.10%** — 83.20% genuine, 97.00% imposter.

**What broke:** imposters were now pushed away properly, but genuine users were
being locked out. A slightly different heart rate between enrolment and login
misaligned the window.

![Stage 2 training](../results/stages/stage2_triplet_training.png)

---

## Stage 3 — R-peak centring and z-score normalisation

[`archive/stage3_peak_centered/`](../archive/stage3_peak_centered/)

The blind 2-second window was abandoned. Instead `get_all_peaks` hunts for the
largest electrical spike and crops exactly **90 points (0.9 s) around it**, so
heart-rate variability stops shifting the beat. Windows whose peak is not
safely in the middle third are discarded as half-captured beats.

`normalize_beat` then z-scores each 90-point beat individually — a volume
control, so the network sees shape rather than amplitude. The triplet margin was
raised from 0.5 to 1.0, because z-scoring makes all beats look more alike and a
stricter margin is needed to separate them. Kernel shrank from 11 to 5, and
Dropout was removed since the cleaner data no longer needed it.

**Result: 96.13%** — 96.39% genuine, 95.88% imposter.

![Stage 3 training](../results/stages/stage3_peak_centered_training.png)

---

## Stage 4 — Scaling study

[`archive/stage4_scaling_sweep/`](../archive/stage4_scaling_sweep/)

Same architecture as stage 3, parameterised by `NUM_USERS`, with the triplet
count scaled as `8000 · √NUM_USERS`.

| Identities | Train triplets | Genuine | Imposter | Overall |
|---|---|---|---|---|
| 10 | 25,298 | 92.00% | 65.75% | 78.88% |
| 50 | 56,568 | 89.00% | 90.92% | 89.96% |
| 100 | 80,000 | 91.15% | 91.05% | 91.10% |
| 250 | 126,491 | 91.57% | 94.31% | 92.94% |
| 500 | 178,885 | 94.55% | 93.13% | 93.84% |
| 1000 | 252,982 | 97.87% | 95.45% | 96.66% |
| 2000 | 357,770 | 93.74% | 94.35% | 94.05% |

Training diversity clearly matters — 10 identities is catastrophic for imposter
rejection (65.75%) because the network memorises ten people instead of learning
what makes people different. Most of the gain arrives by a few hundred users.

Training curves for every point are in [`results/sweep/`](../results/sweep/).
They are the exact images used on the research slides these numbers come from,
so each curve and its accuracy figure are guaranteed to be the same run.

### Running it

At 357,770 triplets the 2000-user run was impractical on CPU, so the sweep was
trained on a university SLURM cluster inside a Podman container on an NVIDIA
RTX 6000. The batch scripts, container definition and cluster setup are in
[`archive/stage4_scaling_sweep/remote_gpu/`](../archive/stage4_scaling_sweep/remote_gpu/).

---

## Stage 5 — Honest evaluation

[`src/`](../src/)

Stage 4's 96.66% did not survive scrutiny. Three separate problems inflated it.

### 1. The test set was the training set

Both scripts selected patients with `value_counts().head(1000)`. Since
`value_counts()` is sorted, both got **the same 1,000 people**. The model was
being graded on recordings it had memorised.

Measured directly on one fixed model, changing only who was tested:

| Audited on | EER | True accept rate |
|---|---|---|
| 300 patients, 41.7% seen in training | 4.01% | 97.15% |
| 175 patients, none seen in training | 6.16% | 94.29% |

That ~2.9-point drop in true-accept rate is the leakage, visible directly.

**Fix:** test identities are now a disjoint slice, `all_valid[1000:1300]`.

### 2. The threshold was a guess

`THRESHOLD = 0.80` was tuned once and reused everywhere. Across 18 trained
models the optimal threshold ranged from **0.58 to 1.10**. It was not even the
right scale for the matching rule: min-pairwise calibrates to 0.850,
mean-template to 1.102.

The clearest demonstration — same model, same people, changing only the rule and
threshold:

| Configuration | EER | Reported accuracy |
|---|---|---|
| mean template @ calibrated 1.07 | 6.66% | 92.95% |
| min pairwise @ hard-coded 0.80 | 7.49% | **96.15%** |

Accuracy went *up* while the model got *worse*.

**Fix:** collect every trial's distance first, then place the threshold where
the false-accept and false-reject rates cross, and report EER.

### 3. The matching rule rewarded luck

The original compared all ~7 × 7 beat pairs and kept the **minimum** distance —
an extreme-value statistic. One lucky pair unlocked the door, and an imposter
presenting more beats simply got more attempts.

**Fix:** average a recording's beats into one template, then re-normalise. At a
1% false-accept rate this cut false rejects from 24.6% to 18.3%.

### Also changed in training

- **Record-level train/test split.** The window is 90 samples wide but steps 50
  at a time, so consecutive beats share 14.2 samples on average and splitting
  individual beats put near-identical signals on both sides. After the fix,
  validation loss is flat from epoch 1 — the model's real behaviour, previously
  hidden.
- **Cross-recording positives.** Anchor and positive now come from different
  recordings where available, matching the deployed task.
- **Augmentation without wrap-around.** `np.roll` pasted the end of a beat onto
  its front, an artifact no real ECG contains; the shift now zero-fills.

### Result

**93.98% balanced accuracy, EER 6.0%**, on 300 identities never seen in
training.

Audited under this same protocol, the stage-4 model scores about 93.40% — within
noise of stage 5. The rewrite did not improve the model; it made the number
real.

![Stage 5 training](../results/stages/stage5_current_1000users_training.png)

---

## Stage 6 — Removing the beat overlap (October 2026)

Stage 5 noted in passing that the sliding window overlaps. This stage took that
seriously and tried to fix it.

The window is 90 samples wide and steps 50 samples at a time. Because the step
is shorter than the window, consecutive beats share part of the same signal —
14.2 samples on average, measured rather than assumed. (The figure quoted
earlier in this document was 40; that was wrong, and correcting it is part of
why this stage happened.)

Two things seemed to follow from the overlap, which is what made it worth
chasing:

- A beat-level train/test split leaks, because neighbouring beats share signal.
  Stage 5 had already worked around this by splitting at the recording level.
- A window that starts wherever the stride happens to put it does not start at
  a consistent point in the cardiac cycle, so two beats from the same person
  need not line up with each other at all.

### What replaced it

Find each R peak, take a fixed window around it: 20 samples before, 40 after.
Every beat is 60 samples, each beat comes from exactly one heartbeat, and the
R peak always lands at index 20.

Getting the peaks right took two fixes, both of which were measured:

- **`distance=50` in `find_peaks`.** Without it, a tall T wave gets counted as a
  second beat. Across 150 checked recordings this affected 14% of them; with the
  constraint, 0%.
- **Polarity normalisation.** In leads where the QRS complex points downward,
  the peak search finds T waves instead. Flipping those recordings first fixes
  it.

Two things that were tried and did not help: band-pass filtering before peak
detection changed the results not at all, and Pan–Tompkins detection was worse
here than plain `find_peaks` with `distance=50`.

The extraction itself clearly works. Under the original window, two beats from
the same person could sit further apart than beats from two different people:

![Original sliding window](../results/experiments/beats_original_90_samples.png)

Under R-centring they line up:

![R-centred extraction](../results/experiments/beats_60_samples.png)

### It did not improve accuracy

| Beat extraction | Window | Mean overlap | Triplets | No usable beat | Overall |
|---|---|---|---|---|---|
| sliding, stride 50 (**original**) | 90 | 14.2 | 8000·√N | 15 | **93.98%** |
| sliding, stride 90 | 90 | 0 | 8000·√N | 106 | 91.20% |
| 6-step R-centred | 90 | partial | 8000·√N | 65 | 91.16% |
| midpoints, stretched | 90 (warped) | 0 | 8000·√N | 0 | 89.40% |
| midpoints, stretched | 90 (warped) | 0 | 2000·√N | 0 | 89.55% |
| R-centred, 20 / 70 | 90 | 12.1 | 8000·√N | 0 | 91.75% |
| R-centred, 20 / 40 | 60 | 0.6 | 8000·√N | 0 | 91.05% |
| R-centred, 20 / 40 | 60 | 0.6 | 2000·√N | 0 | 89.80% |
| R-centred, 20 / 40, margin 2.0 | 60 | 0.6 | 2000·√N | 0 | 89.20% |

Every variant that removed the overlap cost 2–3 points. Note the
`sliding, stride 90` row in particular: that is the original pipeline with one
number changed, which isolates the overlap as the only variable. It still lost
2.8 points.

The best current explanation is that the overlap was doing two jobs. It was
duplicating signal, which is a flaw — but because each window began at an
arbitrary point in the cardiac cycle, it was also presenting the same beat at
many different alignments, which is exactly what shift augmentation does.
R-centring removes the duplication and the augmentation together, and nothing
replaced the second one.

That is a hypothesis, not a finding. The test is to widen the existing
`augment()` jitter from ±2 to ±5 samples on the R-centred configuration and see
whether the gap closes. It has not been run.

### Two things checked along the way

**Does the network earn its place?** The beats are already z-scored, so it is
fair to ask whether comparing the waveforms directly would do just as well.
`experiments/compare_raw_vs_network.py` runs the same 400 trials on the same
300 unseen people and only changes how two recordings get compared:

| How two recordings are compared | Gets it wrong |
|---|---|
| **Network embedding** | **10.2%** |
| Raw, averaged | 18.0% |
| Raw, closest pair | 17.8% |
| Raw, aligned first | 17.8% |
| Raw, correlation | 17.8% |

The last three are classical template matching with alignment, which is the
comparison that matters — an earlier version of this test skipped the alignment
and made the raw methods look far worse than they are. Even done fairly, the
network roughly halves the error.

**Where does the threshold come from?** It is not a constant and it is not
learned. The audit collects every trial's distance, then places the cut-off
where the false-accept and false-reject rates cross.

![Choosing the threshold](../results/experiments/threshold_explained.png)

Because it is derived per run from that run's own scores, threshold values are
not comparable between runs. EER is.

### Where this leaves things

`src/` still holds the stage-5 pipeline, because it is still the best measured
result. The R-centred work lives in `experiments/`, with its own model file —
the network is fully convolutional, so Keras will silently load 90-sample
weights into a 60-sample model and produce quietly wrong numbers if the two are
not kept apart.
