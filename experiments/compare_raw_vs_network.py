"""
compare_raw_vs_network.py
=========================
Does the neural network actually help, or could you just compare the heartbeat
waveforms directly?

Same 300 people the model never trained on, same enrolment and login recordings,
same trials. The only thing that changes between rows is HOW two recordings get
compared:

  1. Network embedding      each beat becomes 128 numbers, averaged, then compared
  2. Raw, averaged          average the raw waveforms and compare them directly
  3. Raw, closest pair      compare every beat to every beat, keep the closest match
  4. Raw, aligned first     same, but slide the two waveforms until they line up
  5. Raw, correlation       same as 4, scored by correlation instead of distance

Rows 4 and 5 are classical template matching, which is the fair comparison -
without alignment the raw methods are handicapped by beats that do not line up.

Run: python compare_raw_vs_network.py
"""

import os
import numpy as np
import pandas as pd
import wfdb
import tensorflow as tf
from scipy.signal import find_peaks
from sklearn.metrics import roc_curve, auc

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
# This is the R-centred (60-sample) model, NOT the 90-sample one in src/.
# The network is fully convolutional, so Keras will happily load either set of
# weights into either input length without complaining - hence the separate name.
MODEL_PATH = os.path.join(MODELS_DIR, "model_4_1000_users_rcentred.keras")
TRAINED_ON = 1000
PRE, POST = 20, 40
BEAT_LEN = PRE + POST
MAX_SHIFT = 10              # how far the aligned methods may slide, in samples
TRIALS = 400
np.random.seed(0)


def normalize_beat(beat):
    std = np.std(beat)
    if std < 1e-6:
        std = 1e-6
    return (beat - np.mean(beat)) / std


def get_all_peaks(signal):
    """Must match model4.py: one beat per R peak, R at index PRE."""
    sig = np.asarray(signal, dtype=float)
    if (np.median(sig) - sig.min()) > (sig.max() - np.median(sig)):
        sig = -sig
    peaks, _ = find_peaks(sig, distance=50, prominence=np.std(sig))
    return [normalize_beat(sig[p - PRE: p + POST])
            for p in peaks if p - PRE >= 0 and p + POST <= len(sig)]


def build_model(shape):
    L = tf.keras.layers
    inp = L.Input(shape)
    x = L.Conv1D(32, 5, padding="same", activation="relu")(inp)
    x = L.MaxPooling1D(2)(x)
    x = L.Conv1D(64, 5, padding="same", activation="relu")(x)
    x = L.MaxPooling1D(2)(x)
    x = L.Conv1D(128, 5, padding="same", activation="relu")(x)
    x = L.GlobalAveragePooling1D()(x)
    x = L.Dense(128, activation=None)(x)
    x = L.Lambda(lambda v: tf.math.l2_normalize(v, axis=1), output_shape=(128,))(x)
    return tf.keras.Model(inp, x)


# ---------------------------------------------------------------- comparisons
def compare_embedding(a, b):
    """a and b are the averaged 128-number fingerprints."""
    return float(np.linalg.norm(a - b))


def compare_raw_averaged(A, B):
    """Average each recording's beats into one waveform, then compare."""
    return float(np.linalg.norm(A.mean(axis=0) - B.mean(axis=0)) / np.sqrt(BEAT_LEN))


def compare_raw_closest(A, B):
    """Smallest distance over every enrolment beat x login beat pair."""
    d = np.linalg.norm(A[:, None, :] - B[None, :, :], axis=2) / np.sqrt(BEAT_LEN)
    return float(d.min())


def compare_raw_aligned(A, B, m=MAX_SHIFT):
    """Same, but slide one waveform against the other and keep the best fit."""
    core = A[:, m:BEAT_LEN - m]
    best = np.inf
    for s in range(0, 2 * m + 1):
        seg = B[:, s:s + core.shape[1]]
        d = np.linalg.norm(core[:, None, :] - seg[None, :, :], axis=2)
        best = min(best, float(d.min()) / np.sqrt(core.shape[1]))
    return best


def compare_raw_correlation(A, B, m=MAX_SHIFT):
    """Aligned like above, but scored as 1 - correlation."""
    core = A[:, m:BEAT_LEN - m]
    core = (core - core.mean(1, keepdims=True)) / (core.std(1, keepdims=True) + 1e-9)
    best = -np.inf
    for s in range(0, 2 * m + 1):
        seg = B[:, s:s + core.shape[1]]
        seg = (seg - seg.mean(1, keepdims=True)) / (seg.std(1, keepdims=True) + 1e-9)
        best = max(best, float((core @ seg.T).max() / core.shape[1]))
    return float(1.0 - best)


METHODS = [
    ("Network embedding",    "each beat -> 128 numbers, averaged"),
    ("Raw, averaged",        "average the waveforms, compare"),
    ("Raw, closest pair",    "every beat vs every beat, keep closest"),
    ("Raw, aligned first",   "slide to line up, then compare"),
    ("Raw, correlation",     "slide to line up, score by correlation"),
]

print("Loading database ...")
df = pd.read_csv(os.path.join(DATA_PATH, "ptbxl_database.csv"), index_col="ecg_id")
df["filename"] = df["filename_lr"]
counts = df["patient_id"].value_counts()
all_valid = counts[counts >= 2].index
valid_patients = all_valid[TRAINED_ON:TRAINED_ON + 300]
df = df[df["patient_id"].isin(valid_patients)]
print(f"Testing on {len(valid_patients)} people the model has never seen")

model = build_model((BEAT_LEN, 1))
model.load_weights(MODEL_PATH)

_cache = {}
def recording(pid, which):
    """(averaged 128-number fingerprint, all raw beats) for one recording."""
    key = (float(pid), which)
    if key not in _cache:
        rows = df[df["patient_id"] == pid]
        if len(rows) <= which:
            _cache[key] = None
        else:
            sig, _ = wfdb.rdsamp(os.path.join(DATA_PATH, rows.iloc[which].filename))
            beats = get_all_peaks(sig[:, 0])
            if not beats:
                _cache[key] = None
            else:
                arr = np.stack(beats)
                e = model(arr[..., None], training=False).numpy().mean(axis=0)
                _cache[key] = (e / (np.linalg.norm(e) + 1e-12), arr)
    return _cache[key]


same_person = {name: [] for name, _ in METHODS}
different    = {name: [] for name, _ in METHODS}
skipped = 0

print(f"Running {TRIALS} same-person and {TRIALS} different-person comparisons ...")
for i in range(TRIALS):
    target = np.random.choice(valid_patients)
    enrol, login = recording(target, 0), recording(target, 1)
    if enrol is None or login is None:
        skipped += 1
        continue
    other = np.random.choice(valid_patients)
    while other == target:
        other = np.random.choice(valid_patients)
    stranger = recording(other, 0)
    if stranger is None:
        skipped += 1
        continue

    for bucket, partner in ((same_person, login), (different, stranger)):
        bucket["Network embedding"].append(compare_embedding(enrol[0], partner[0]))
        bucket["Raw, averaged"].append(compare_raw_averaged(enrol[1], partner[1]))
        bucket["Raw, closest pair"].append(compare_raw_closest(enrol[1], partner[1]))
        bucket["Raw, aligned first"].append(compare_raw_aligned(enrol[1], partner[1]))
        bucket["Raw, correlation"].append(compare_raw_correlation(enrol[1], partner[1]))

    if (i + 1) % 100 == 0:
        print(f"  {i + 1}/{TRIALS}")


def separation(same, diff):
    """How far apart the two groups sit, counted in spreads rather than units.

    A plain difference of averages cannot be compared across rows, because each
    row measures distance on its own scale. Dividing by the spread fixes that.
    """
    pooled = np.sqrt((np.var(same) + np.var(diff)) / 2) + 1e-12
    return (diff.mean() - same.mean()) / pooled


def error_rate(same, diff):
    """The rate at which it is wrong, where both kinds of mistake happen equally."""
    scores = np.concatenate([same, diff])
    labels = np.concatenate([np.ones(len(same)), np.zeros(len(diff))])
    fpr, tpr, _ = roc_curve(labels, -scores)
    fnr = 1 - tpr
    k = int(np.nanargmin(np.abs(fnr - fpr)))
    return (fpr[k] + fnr[k]) / 2 * 100, auc(fpr, tpr)


n = len(same_person["Network embedding"])
print(f"\n{n} same-person and {n} different-person comparisons  (skipped {skipped})")
print("=" * 86)
print("  DOES THE NETWORK ACTUALLY HELP?")
print("  Same people, same recordings - only the way of comparing them changes")
print("=" * 86)
print(f"{'how two recordings are compared':<34}{'wrong':>8}{'same person':>14}"
      f"{'different':>12}{'separation':>12}")
print("-" * 86)
for name, _ in METHODS:
    sm, df_ = np.array(same_person[name]), np.array(different[name])
    eer, _a = error_rate(sm, df_)
    print(f"{name:<34}{eer:>7.1f}%{sm.mean():>14.3f}{df_.mean():>12.3f}"
          f"{separation(sm, df_):>12.2f}")
print("=" * 86)
print("  wrong       how often it gets it wrong, at the setting where letting a")
print("              stranger in and locking the real person out happen equally")
print("              often. Lower is better.")
print("  same person average distance between two recordings of one person.")
print("  different   average distance between recordings of two different people.")
print("  separation  how far those two averages sit apart, measured in spreads.")
print("              Each row uses its own distance scale, so the two averages")
print("              above cannot be compared across rows - this can. Higher is")
print("              better, and it should track the 'wrong' column.")
print("=" * 86)
