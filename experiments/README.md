# Experiments

Working scripts from the current round of work (October 2026). They are kept
separate from `src/` on purpose: `src/train.py` and `src/evaluate.py` still hold
the pipeline that produced the headline 93.98% result, and nothing in here has
beaten it yet. This folder is the record of what was tried.

Everything here needs `PTBXL_PATH` set to the extracted PTB-XL folder, the same
as `src/`. Figures are written to `results/experiments/`.

```bash
export PTBXL_PATH=/path/to/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3
python experiments/visualize_beats.py
```

## The question these were written to answer

The original pipeline cut beats with a fixed sliding window: 90 samples wide,
moving 50 samples at a time. Because the step is shorter than the window,
consecutive beats share samples — 14.2 of them on average. The same piece of
signal therefore appears in two different training beats.

That looked like a flaw worth fixing, and several smaller problems downstream
seemed to trace back to it. So the experiment was to cut beats a different way:
find each R peak and take a fixed window around it, 20 samples before and 40
after. Every beat is then 60 samples, each beat comes from exactly one
heartbeat, and the R peak always sits at index 20.

It works — the beats line up properly now, which `visualize_beats.py` shows
clearly against `visualize_beats_original.py`. But it did not improve accuracy.

| Beat extraction | Window | Mean overlap | Triplets | Recordings yielding no beats | Overall accuracy |
|---|---|---|---|---|---|
| sliding, stride 50 (**original**) | 90 | 14.2 | 8000·√N | 15 | **93.98%** |
| sliding, stride 90 | 90 | 0 | 8000·√N | 106 | 91.20% |
| 6-step R-centred | 90 | partial | 8000·√N | 65 | 91.16% |
| midpoints, stretched to equal length | 90 (warped) | 0 | 8000·√N | 0 | 89.40% |
| midpoints, stretched to equal length | 90 (warped) | 0 | 2000·√N | 0 | 89.55% |
| R-centred, 20 before / 70 after | 90 | 12.1 | 8000·√N | 0 | 91.75% |
| R-centred, 20 before / 40 after | 60 | 0.6 | 8000·√N | 0 | 91.05% |
| R-centred, 20 before / 40 after | 60 | 0.6 | 2000·√N | 0 | 89.80% |
| R-centred, 20/40, margin 2.0 | 60 | 0.6 | 2000·√N | 0 | 89.20% |

Removing the overlap cost roughly 2–3 points every way it was tried. The
leading explanation is that the overlapping windows were never only a flaw:
because each window started at an arbitrary point in the cardiac cycle, they
also fed the network the same beat at many different alignments, which is
exactly what shift augmentation does. R-centring removes that for free. The
untested follow-up is to widen the existing `augment()` jitter from ±2 to ±5
samples on the 20/40 configuration and see whether the gap closes.

Two smaller things that were measured rather than assumed along the way:

- Band-pass filtering before peak detection changed nothing. The two fixes that
  did matter were `distance=50` in `find_peaks`, which stopped tall T waves
  being counted as beats (14% of recordings double-detected, down to 0% across
  150 checked), and flipping leads whose QRS points downward.
- Pan–Tompkins peak detection was tried and was worse here than plain
  `find_peaks` with `distance=50`.

## What each script does

| Script | What it does |
|---|---|
| `train_rcentred.py` | `src/train.py` with R-centred 60-sample beat extraction instead of the sliding window. Saves to `models/model_4_<N>_users_rcentred.keras`. |
| `evaluate_rcentred.py` | The matching evaluation. Same protocol as `src/evaluate.py`, same 60-sample extraction. |
| `visualize_beats.py` | Beats as the R-centred method cuts them, for four people. Every R peak lands on the dashed line. |
| `visualize_beats_original.py` | The same four people cut by the original sliding window, for comparison. The beats sit at arbitrary phases. |
| `compare_raw_vs_network.py` | Asks whether the network earns its place: compares recordings five ways, from the learned embedding down to plain template matching on the raw waveform. |
| `visualize_embedding.py` | One heartbeat next to the 128 numbers the network turns it into, for two recordings of one person and one of another. |
| `show_threshold.py` | Where the decision threshold comes from: the two distance distributions, and the error rates crossing as the cut-off slides. |

## Is the network actually doing anything?

`compare_raw_vs_network.py` is the honest check. Same 300 unseen people, same
recordings, same 400 trials — the only thing that changes between rows is how
two recordings get compared. Rows 4 and 5 are classical template matching,
which is the fair comparison, since without alignment the raw methods are
handicapped by beats that simply do not line up.

The learned embedding roughly halves the error rate against every raw method,
including the aligned ones. See `results/experiments/baseline_output.txt` for
the table.

## A warning about the model files

The network is fully convolutional, so Keras will load 90-sample weights into a
60-sample model without any complaint and give you quietly wrong numbers. That
is why the R-centred weights are stored under their own name
(`model_4_1000_users_rcentred.keras`) rather than overwriting the one in
`models/` that `src/` uses.
