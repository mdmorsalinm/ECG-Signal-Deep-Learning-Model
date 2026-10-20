"""
visualize_beats.py
==================
Shows what the proposed extraction produces: R peaks detected, then a fixed
60-sample window per beat - 20 samples before the peak, 40 after. No stretching,
no resampling, leftover samples between beats are simply discarded.

Plots four beats so you can judge the approach by eye:

    A1  person A, recording 1
    A2  person A, recording 2   (different visit)
    B   person B
    C   person C

Change SEED to look at a different set of people.
Run: python visualize_beats.py
"""

import os
import numpy as np
import pandas as pd
import wfdb
import matplotlib.pyplot as plt
from scipy.signal import find_peaks

# PTB-XL is ~2 GB and lives outside this repository. Point PTBXL_PATH at the
# extracted folder (the one containing ptbxl_database.csv):
#   Windows : setx PTBXL_PATH "C:\path\to\ptb-xl-...-1.0.3"   then reopen the terminal
#   Linux   : export PTBXL_PATH=/path/to/ptb-xl-...-1.0.3
DATA_PATH = os.environ.get("PTBXL_PATH", "")
if not os.path.isfile(os.path.join(DATA_PATH, "ptbxl_database.csv")):
    raise SystemExit(
        "\nPTB-XL dataset not found.\n"
        "  Download : https://physionet.org/content/ptb-xl/1.0.3/\n"
        "  Then set : PTBXL_PATH to the extracted folder containing ptbxl_database.csv\n"
        f"  Currently: PTBXL_PATH = {DATA_PATH or '(not set)'}\n"
    )

# Outputs go to <repo>/results/experiments, wherever this is run from.
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(REPO_ROOT, "results", "experiments")
os.makedirs(OUT_DIR, exist_ok=True)
MODELS_DIR = os.path.join(REPO_ROOT, "models")
PRE, POST = 20, 40          # 20 samples before the R peak, 40 after -> 60 total
TRAINED_ON = 1000           # audit identities start after this many
SEED = 3
OUT_PNG = os.path.join(OUT_DIR, "beats_60_samples.png")


def normalize_beat(beat):
    std = np.std(beat)
    if std < 1e-6:
        std = 1e-6
    return (beat - np.mean(beat)) / std


def get_all_peaks(signal, pre=PRE, post=POST):
    """One fixed-size beat per R peak, R always at index `pre`."""
    sig = np.asarray(signal, dtype=float)
    # if the QRS points downward in this lead, flip it - otherwise the peak
    # search finds T waves instead of R peaks
    if (np.median(sig) - sig.min()) > (sig.max() - np.median(sig)):
        sig = -sig
    peaks, _ = find_peaks(sig, distance=50, prominence=np.std(sig))
    beats = []
    for p in peaks:
        if p - pre >= 0 and p + post <= len(sig):
            beats.append(normalize_beat(sig[p - pre: p + post]))
    return beats


print("Loading database ...")
df = pd.read_csv(os.path.join(DATA_PATH, "ptbxl_database.csv"), index_col="ecg_id")
df["filename"] = df["filename_lr"]
counts = df["patient_id"].value_counts()
all_valid = counts[counts >= 2].index
unseen = all_valid[TRAINED_ON:TRAINED_ON + 300]
df = df[df["patient_id"].isin(unseen)]

rng = np.random.default_rng(SEED)


def beats_of(pid, which):
    rows = df[df["patient_id"] == pid]
    if len(rows) <= which:
        return []
    sig, _ = wfdb.rdsamp(os.path.join(DATA_PATH, rows.iloc[which].filename))
    return get_all_peaks(sig[:, 0])


# pick one person with two usable recordings, plus two other people
A = B = C = None
for pid in rng.permutation(np.asarray(unseen)):
    if A is None:
        if len(beats_of(pid, 0)) >= 3 and len(beats_of(pid, 1)) >= 3:
            A = pid
    elif B is None and pid != A and len(beats_of(pid, 0)) >= 3:
        B = pid
    elif C is None and pid not in (A, B) and len(beats_of(pid, 0)) >= 3:
        C = pid
        break

a1, a2 = beats_of(A, 0), beats_of(A, 1)
b1, c1 = beats_of(B, 0), beats_of(C, 0)
print(f"Person A = {A:.0f}  (rec 1: {len(a1)} beats, rec 2: {len(a2)} beats)")
print(f"Person B = {B:.0f}  ({len(b1)} beats)")
print(f"Person C = {C:.0f}  ({len(c1)} beats)")

# ---- sanity numbers on the extraction itself
sig, _ = wfdb.rdsamp(os.path.join(DATA_PATH, df[df.patient_id == A].iloc[0].filename))
s = sig[:, 0]
pk, _ = find_peaks(s, distance=50, prominence=np.std(s))
gaps = np.diff(pk)
win = PRE + POST
overlaps = np.maximum(0, win - gaps)
print(f"\nwindow = {win} samples ({PRE} before R, {POST} after)")
print(f"RR gaps in this record: min {gaps.min()}, median {int(np.median(gaps))}, max {gaps.max()}")
print(f"overlap between consecutive windows: max {overlaps.max()}, mean {overlaps.mean():.1f} samples")
print(f"heart rate implied by median gap: {60 * 100 / np.median(gaps):.0f} bpm")

panels = [
    ("A1  person A, visit 1", a1, "#1f4e9c"),
    ("A2  person A, visit 2", a2, "#5b9bd5"),
    ("B   person B",          b1, "#c2762a"),
    ("C   person C",          c1, "#a33a3a"),
]

fig = plt.figure(figsize=(16, 8))
t = np.arange(win)

# top row: one panel per beat, with that recording's other beats faint behind it
for i, (label, beats, colour) in enumerate(panels):
    ax = fig.add_subplot(2, 4, i + 1)
    for b in beats[1:8]:
        ax.plot(t, b, color=colour, lw=0.8, alpha=0.22)
    ax.plot(t, beats[0], color=colour, lw=2.0)
    ax.axvline(PRE, color="#555", lw=0.9, ls="--")
    ax.set_title(label, fontsize=11, loc="left")
    ax.set_xlabel("sample"); ax.set_ylim(-3.2, 4.6); ax.grid(alpha=.3)
    if i == 0:
        ax.set_ylabel("z-scored mV")

# bottom: all four overlaid - the panel that answers the question
ax = fig.add_subplot(2, 1, 2)
for label, beats, colour in panels:
    ax.plot(t, beats[0], color=colour, lw=2.2, label=label)
ax.axvline(PRE, color="#555", lw=1.0, ls="--")
ax.text(PRE + 0.4, 4.3, "R peak (index 20)", fontsize=10, color="#555")
ax.set_title("All four overlaid — do the two shades of blue (same person) track each other "
             "more closely than the other two?", fontsize=12, loc="left")
ax.set_xlabel("sample"); ax.set_ylabel("z-scored mV")
ax.legend(fontsize=10); ax.grid(alpha=.3); ax.set_ylim(-3.2, 4.6)

fig.suptitle(f"Fixed {win}-sample beats, R peak centred at index {PRE} "
             f"({PRE} before, {POST} after) — no stretching", fontsize=14, y=0.98)
fig.tight_layout(rect=[0, 0, 1, 0.95])
fig.savefig(OUT_PNG, dpi=130, bbox_inches="tight")
print(f"\nSaved {OUT_PNG}")

# ---- distances on the raw beats, for a number alongside the picture
d = lambda x, y: float(np.linalg.norm(x - y) / np.sqrt(win))
print(f"\n{'pair':<34}{'distance':>10}")
print("-" * 44)
print(f"{'A1 vs A2  (same person)':<34}{d(a1[0], a2[0]):>10.3f}")
print(f"{'A1 vs B   (different)':<34}{d(a1[0], b1[0]):>10.3f}")
print(f"{'A1 vs C   (different)':<34}{d(a1[0], c1[0]):>10.3f}")
print(f"{'B  vs C   (different)':<34}{d(b1[0], c1[0]):>10.3f}")
plt.show()
