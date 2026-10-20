"""
visualize_beats_original.py
===========================
Same picture as visualize_beats.py, but using the ORIGINAL sliding-window
extraction: a 90-sample window stepped every 50 samples, kept whenever the
window's maximum happens to land between index 30 and 60.

Side by side with visualize_beats.py this shows what changed:
  - beats here overlap by up to 40 samples
  - the R peak sits anywhere in a 30-sample band, not at a fixed index

Same people and same seed as visualize_beats.py so the two are comparable.
Run: python visualize_beats_original.py
"""

import os
import numpy as np
import pandas as pd
import wfdb
import matplotlib.pyplot as plt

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
WINDOW = 90                 # original window size
STRIDE = 50                 # original stride -> up to 40 samples of overlap
TRAINED_ON = 1000
SEED = 3                    # same seed as visualize_beats.py = same people
OUT_PNG = os.path.join(OUT_DIR, "beats_original_90_samples.png")


def normalize_beat(beat):
    std = np.std(beat)
    if std < 1e-6:
        std = 1e-6
    return (beat - np.mean(beat)) / std


def get_all_peaks(signal, window_size=WINDOW):
    """The ORIGINAL extraction, unchanged."""
    extracted_beats = []
    stride = STRIDE
    for i in range(0, len(signal) - window_size, stride):
        segment = signal[i: i + window_size]
        peak_idx = np.argmax(segment)
        if 30 <= peak_idx <= 60:
            extracted_beats.append(normalize_beat(segment))
    return extracted_beats


def starts_of(signal, window_size=WINDOW):
    """Window start positions that were kept - used to measure overlap."""
    out = []
    for i in range(0, len(signal) - window_size, STRIDE):
        seg = signal[i: i + window_size]
        if 30 <= np.argmax(seg) <= 60:
            out.append(i)
    return out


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

# ---- overlap and alignment, measured
sig, _ = wfdb.rdsamp(os.path.join(DATA_PATH, df[df.patient_id == A].iloc[0].filename))
st = starts_of(sig[:, 0])
ovs = [max(0, WINDOW - (st[j + 1] - st[j])) for j in range(len(st) - 1)]
apex = [int(np.argmax(b)) for grp in (a1, a2, b1, c1) for b in grp]
print(f"\nwindow = {WINDOW} samples, stride = {STRIDE}")
print(f"overlap between consecutive kept windows: max {max(ovs) if ovs else 0}, "
      f"mean {np.mean(ovs) if ovs else 0:.1f} samples")
print(f"R peak position in beat: range {min(apex)}-{max(apex)} "
      f"(the filter only requires 30-60)")

panels = [
    ("A1  person A, visit 1", a1, "#1f4e9c"),
    ("A2  person A, visit 2", a2, "#5b9bd5"),
    ("B   person B",          b1, "#c2762a"),
    ("C   person C",          c1, "#a33a3a"),
]

fig = plt.figure(figsize=(16, 8))
t = np.arange(WINDOW)

for i, (label, beats, colour) in enumerate(panels):
    ax = fig.add_subplot(2, 4, i + 1)
    for b in beats[1:8]:
        ax.plot(t, b, color=colour, lw=0.8, alpha=0.22)
    ax.plot(t, beats[0], color=colour, lw=2.0)
    ax.axvspan(30, 60, color="#888", alpha=0.13)
    ax.set_title(label, fontsize=11, loc="left")
    ax.set_xlabel("sample"); ax.set_ylim(-3.2, 4.6); ax.grid(alpha=.3)
    if i == 0:
        ax.set_ylabel("z-scored mV")

ax = fig.add_subplot(2, 1, 2)
for label, beats, colour in panels:
    ax.plot(t, beats[0], color=colour, lw=2.2, label=label)
ax.axvspan(30, 60, color="#888", alpha=0.13)
ax.text(31, 4.3, "R peak lands anywhere in this 30-sample band", fontsize=10, color="#555")
ax.set_title("All four overlaid - note the R peaks do not line up with each other",
             fontsize=12, loc="left")
ax.set_xlabel("sample"); ax.set_ylabel("z-scored mV")
ax.legend(fontsize=10); ax.grid(alpha=.3); ax.set_ylim(-3.2, 4.6)

fig.suptitle(f"ORIGINAL extraction: {WINDOW}-sample sliding window, stride {STRIDE}, "
             f"kept when the max falls in 30-60", fontsize=14, y=0.98)
fig.tight_layout(rect=[0, 0, 1, 0.95])
fig.savefig(OUT_PNG, dpi=130, bbox_inches="tight")
print(f"\nSaved {OUT_PNG}")

d = lambda x, y: float(np.linalg.norm(x - y) / np.sqrt(WINDOW))
print(f"\n{'pair':<34}{'distance':>10}")
print("-" * 44)
print(f"{'A1 vs A2  (same person)':<34}{d(a1[0], a2[0]):>10.3f}")
print(f"{'A1 vs B   (different)':<34}{d(a1[0], b1[0]):>10.3f}")
print(f"{'A1 vs C   (different)':<34}{d(a1[0], c1[0]):>10.3f}")
print(f"{'B  vs C   (different)':<34}{d(b1[0], c1[0]):>10.3f}")
