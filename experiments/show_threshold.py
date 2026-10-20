"""
show_threshold.py
=================
Draws where the threshold comes from, using real scores from the current model.

Left  : the two score distributions and three candidate thresholds
Right : the FAR and FRR curves - the threshold is where they cross

Run: python show_threshold.py
"""

import os
import numpy as np
import pandas as pd
import wfdb
import tensorflow as tf
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
from sklearn.metrics import roc_curve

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
TRIALS = 400
np.random.seed(0)


def normalize_beat(b):
    s = np.std(b)
    return (b - np.mean(b)) / (s if s >= 1e-6 else 1e-6)


def get_all_peaks(signal):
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


print("Loading ...")
df = pd.read_csv(os.path.join(DATA_PATH, "ptbxl_database.csv"), index_col="ecg_id")
df["filename"] = df["filename_lr"]
counts = df["patient_id"].value_counts()
all_valid = counts[counts >= 2].index
valid_patients = all_valid[TRAINED_ON:TRAINED_ON + 300]
df = df[df["patient_id"].isin(valid_patients)]

model = build_model((BEAT_LEN, 1))
model.load_weights(MODEL_PATH)

_cache = {}
def template(pid, which):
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
                e = model(np.stack(beats)[..., None], training=False).numpy().mean(axis=0)
                _cache[key] = e / (np.linalg.norm(e) + 1e-12)
    return _cache[key]


gen, imp = [], []
print(f"Scoring {TRIALS} genuine + {TRIALS} imposter trials ...")
for i in range(TRIALS):
    t = np.random.choice(valid_patients)
    en, lo = template(t, 0), template(t, 1)
    if en is None or lo is None:
        continue
    o = np.random.choice(valid_patients)
    while o == t:
        o = np.random.choice(valid_patients)
    io_ = template(o, 0)
    if io_ is None:
        continue
    gen.append(float(np.linalg.norm(en - lo)))
    imp.append(float(np.linalg.norm(en - io_)))

gen, imp = np.array(gen), np.array(imp)
scores = np.concatenate([gen, imp])
labels = np.concatenate([np.ones(len(gen)), np.zeros(len(imp))])

fpr, tpr, thr = roc_curve(labels, -scores)
fnr = 1 - tpr
dist_thr = -thr
k = int(np.nanargmin(np.abs(fnr - fpr)))
EER, T_EER = (fpr[k] + fnr[k]) / 2 * 100, dist_thr[k]

# two alternative operating points, for comparison
acc = 1 - (fpr + fnr) / 2
k_acc = int(np.nanargmax(acc))
T_ACC, ACC = dist_thr[k_acc], acc[k_acc] * 100
k_far = int(np.nanargmin(np.abs(fpr - 0.01)))
T_FAR, FRR_at = dist_thr[k_far], fnr[k_far] * 100

print(f"\ntrials: {len(gen)} genuine / {len(imp)} imposter")
print(f"{'operating point':<26}{'threshold':>11}{'FAR':>9}{'FRR':>9}{'balanced acc':>15}")
print("-" * 72)
print(f"{'EER (what you use)':<26}{T_EER:>11.3f}{fpr[k]*100:>8.2f}%{fnr[k]*100:>8.2f}%{(1-(fpr[k]+fnr[k])/2)*100:>14.2f}%")
print(f"{'max balanced accuracy':<26}{T_ACC:>11.3f}{fpr[k_acc]*100:>8.2f}%{fnr[k_acc]*100:>8.2f}%{ACC:>14.2f}%")
print(f"{'FAR = 1% (security)':<26}{T_FAR:>11.3f}{fpr[k_far]*100:>8.2f}%{FRR_at:>8.2f}%{(1-(fpr[k_far]+fnr[k_far])/2)*100:>14.2f}%")

# ------------------------------------------------- plot
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

bins = np.linspace(0, max(scores.max(), 1e-6), 55)
ax1.hist(gen, bins=bins, alpha=.6, color="#2563C9", label=f"genuine (n={len(gen)})", density=True)
ax1.hist(imp, bins=bins, alpha=.6, color="#C2762A", label=f"imposter (n={len(imp)})", density=True)
for x, c, lab in [(T_EER, "#000000", f"EER threshold {T_EER:.3f}"),
                  (T_ACC, "#2E7D32", f"max-accuracy {T_ACC:.3f}"),
                  (T_FAR, "#9C27B0", f"FAR=1% {T_FAR:.3f}")]:
    ax1.axvline(x, color=c, lw=1.8, ls="--", label=lab)
ax1.set_title("Where the two distributions overlap is the whole problem", fontsize=12, loc="left")
ax1.set_xlabel("embedding distance"); ax1.set_ylabel("density")
ax1.legend(fontsize=9); ax1.grid(alpha=.3)

m = np.isfinite(dist_thr)
ax2.plot(dist_thr[m], fpr[m] * 100, color="#C2762A", lw=2.2, label="FAR  (imposters let in)")
ax2.plot(dist_thr[m], fnr[m] * 100, color="#2563C9", lw=2.2, label="FRR  (real users locked out)")
ax2.plot(T_EER, EER, "o", ms=11, color="#000000", zorder=5)
ax2.annotate(f"they cross here\nthreshold = {T_EER:.3f}\nEER = {EER:.2f}%",
             xy=(T_EER, EER), xytext=(T_EER + 0.18, EER + 26),
             arrowprops=dict(arrowstyle="->", lw=1.4), fontsize=11)
ax2.axvline(T_EER, color="#000000", lw=1.0, ls="--", alpha=.5)
ax2.set_xlim(max(0, T_EER - 0.9), T_EER + 0.9); ax2.set_ylim(0, 100)
ax2.set_title("Slide the threshold right and more imposters get in; "
              "slide it left and more real users are locked out", fontsize=12, loc="left")
ax2.set_xlabel("threshold (embedding distance)"); ax2.set_ylabel("error rate (%)")
ax2.legend(fontsize=10); ax2.grid(alpha=.3)

fig.suptitle("How the threshold is chosen: the point where the two error rates are equal",
             fontsize=14, y=0.99)
fig.tight_layout(rect=[0, 0, 1, 0.94])
fig.savefig(os.path.join(OUT_DIR, "threshold_explained.png"), dpi=130, bbox_inches="tight")
print("\nSaved " + os.path.join(OUT_DIR, "threshold_explained.png"))
