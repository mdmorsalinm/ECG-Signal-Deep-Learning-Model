"""
visualize_embedding.py
======================
A heartbeat next to the 128 numbers the network turns it into, for three beats:

    A1  person A, recording 1
    A2  person A, recording 2   (a different visit - should land near A1)
    B1  person B                (a different person - should land far away)

It also compares, on those same three beats, the distance measured between the
network's embeddings against the distance measured on the raw waveform.

Beats come from people the model has never trained on, and use the current
extraction: one beat per R peak, 20 samples before and 40 after.

Run: python visualize_embedding.py
"""

import os
import numpy as np
import pandas as pd
import wfdb
import tensorflow as tf
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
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
# This is the R-centred (60-sample) model, NOT the 90-sample one in src/.
# The network is fully convolutional, so Keras will happily load either set of
# weights into either input length without complaining - hence the separate name.
MODEL_PATH = os.path.join(MODELS_DIR, "model_4_1000_users_rcentred.keras")
TRAINED_ON = 1000
PRE, POST = 20, 40
BEAT_LEN = PRE + POST
SEED = 3          # median draw of 12 tried - see the note at the bottom of the figure
OUT_PNG = os.path.join(OUT_DIR, "embedding_vs_beat.png")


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


person_a = person_b = None
for pid in rng.permutation(np.asarray(unseen)):
    if person_a is None:
        if len(beats_of(pid, 0)) and len(beats_of(pid, 1)):
            person_a = pid
    elif pid != person_a and len(beats_of(pid, 0)):
        person_b = pid
        break

print(f"Person A = {person_a:.0f}   Person B = {person_b:.0f}  (neither seen in training)")

beat_a1 = beats_of(person_a, 0)[0]
beat_a2 = beats_of(person_a, 1)[0]
beat_b1 = beats_of(person_b, 0)[0]

model = build_model((BEAT_LEN, 1))
model.load_weights(MODEL_PATH)

stack = np.stack([beat_a1, beat_a2, beat_b1])[..., None]
emb = model(stack, training=False).numpy()
e_a1, e_a2, e_b1 = emb

print(f"\nbeat shape      : {beat_a1.shape}   -> {beat_a1.size} numbers")
print(f"embedding shape : {e_a1.shape}   -> {e_a1.size} numbers")
print(f"embedding length: {np.linalg.norm(e_a1):.4f}  (always 1 - it is L2 normalised)")
print(f"value range     : {emb.min():+.3f} to {emb.max():+.3f}")

d_emb_same = np.linalg.norm(e_a1 - e_a2)
d_emb_diff = np.linalg.norm(e_a1 - e_b1)
d_raw_same = np.linalg.norm(beat_a1 - beat_a2) / np.sqrt(BEAT_LEN)
d_raw_diff = np.linalg.norm(beat_a1 - beat_b1) / np.sqrt(BEAT_LEN)

print(f"\n{'':24}{'same person':>14}{'different':>14}{'gap':>10}")
print(f"{'embedding distance':24}{d_emb_same:>14.3f}{d_emb_diff:>14.3f}"
      f"{d_emb_diff - d_emb_same:>+10.3f}")
print(f"{'raw waveform distance':24}{d_raw_same:>14.3f}{d_raw_diff:>14.3f}"
      f"{d_raw_diff - d_raw_same:>+10.3f}")

rows = [
    ("A1  person A, visit 1", beat_a1, e_a1, "#1f4e9c"),
    ("A2  person A, visit 2", beat_a2, e_a2, "#5b9bd5"),
    ("B1  person B",          beat_b1, e_b1, "#c2762a"),
]

fig = plt.figure(figsize=(16, 11))
gs = GridSpec(4, 3, height_ratios=[1, 1, 1, 1.15], hspace=0.45, wspace=0.25)
t = np.arange(BEAT_LEN)

for i, (label, beat, e, colour) in enumerate(rows):
    ax = fig.add_subplot(gs[i, 0])
    ax.plot(t, beat, color=colour, lw=1.8)
    ax.axvline(PRE, color="#555", lw=0.9, ls="--")
    ax.set_title(f"{label}  —  the heartbeat ({BEAT_LEN} samples)", fontsize=11, loc="left")
    ax.set_xlabel("sample"); ax.set_ylabel("z-scored mV")
    ax.grid(alpha=.3)

    ax = fig.add_subplot(gs[i, 1:])
    ax.bar(np.arange(128), e, color=colour, width=1.0)
    ax.axhline(0, color="#555", lw=.8)
    ax.set_title(f"{label}  —  its 128 numbers", fontsize=11, loc="left")
    ax.set_xlabel("position in the embedding (0-127) — the order carries no meaning")
    ax.set_ylabel("value")
    ax.set_xlim(-1, 128); ax.set_ylim(-0.42, 0.42)
    ax.grid(alpha=.3, axis="y")

ax = fig.add_subplot(gs[3, :2])
im = ax.imshow(emb, aspect="auto", cmap="RdBu_r", vmin=-0.35, vmax=0.35,
               interpolation="nearest")
ax.set_yticks([0, 1, 2]); ax.set_yticklabels(["A1", "A2", "B1"])
ax.set_xlabel("position in the embedding (0-127)")
ax.set_title("The three embeddings stacked — no single position tells you who it is; "
             "only the whole row does", fontsize=11, loc="left")
fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)

ax = fig.add_subplot(gs[3, 2])
x = np.arange(2); w = 0.36
ax.bar(x - w/2, [d_emb_same, d_emb_diff], w, label="embedding", color="#2563C9")
ax.bar(x + w/2, [d_raw_same, d_raw_diff], w, label="raw waveform", color="#8294AB")
ax.set_xticks(x); ax.set_xticklabels(["same\nperson", "different\npeople"])
ax.set_ylabel("distance")
ax.set_title("A bigger gap is better", fontsize=11, loc="left")
ax.legend(fontsize=9); ax.grid(alpha=.3, axis="y")

fig.text(0.5, 0.012,
         "These are single beats, so this bar chart is one noisy example, not a measurement. "
         "Over 12 random pairs the embedding gap was the larger one 8 times.\n"
         "The real system averages every beat in a recording before comparing - "
         "compare_raw_vs_network.py measures that properly over 400 trials.",
         ha="center", fontsize=10, color="#444")

fig.suptitle(
    "A heartbeat and the 128 numbers it becomes\n"
    "The embedding is not a squashed waveform — only the distance between whole vectors means anything",
    fontsize=14, y=0.985)
fig.savefig(OUT_PNG, dpi=130, bbox_inches="tight")
print(f"\nSaved {OUT_PNG}")
