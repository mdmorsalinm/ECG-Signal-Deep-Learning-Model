import numpy as np
import tensorflow as tf
import os
import pandas as pd
import wfdb
from scipy.signal import find_peaks

PRE, POST = 20, 40             # must match model4.py
BEAT_LEN = PRE + POST          # 60 samples per beat

# ==========================================
# 0. SETUP
# ==========================================
tf.keras.config.enable_unsafe_deserialization()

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

print("Loading Database...")
df = pd.read_csv(os.path.join(DATA_PATH, 'ptbxl_database.csv'), index_col='ecg_id')
df['filename'] = df['filename_lr']

# Get 1000 valid patients to match the V7 training data
counts = df['patient_id'].value_counts()
all_valid = counts[counts >= 2].index

TRAINED_ON = 1000                                  # must match NUM_USERS in model4.py
train_patients = all_valid[:TRAINED_ON]            # the model HAS seen these
valid_patients = all_valid[TRAINED_ON:TRAINED_ON + 300]   # it has NEVER seen these

df = df[df['patient_id'].isin(valid_patients)]
print(f"Auditing on {len(valid_patients)} identities the model never trained on "
      f"(patients ranked {TRAINED_ON}-{TRAINED_ON + 300} by record count)")

# ==========================================
# 1. REBUILD MODEL 3 (V7) ARCHITECTURE
# ==========================================
print("Rebuilding Model 3 Architecture...")


def build_model(shape):
    inputs = tf.keras.layers.Input(shape)
    # The final architecture: Kernel size 5, no Dropout, 3 dense layers
    x = tf.keras.layers.Conv1D(32, 5, padding='same', activation='relu')(inputs)
    x = tf.keras.layers.MaxPooling1D(2)(x)

    x = tf.keras.layers.Conv1D(64, 5, padding='same', activation='relu')(x)
    x = tf.keras.layers.MaxPooling1D(2)(x)

    x = tf.keras.layers.Conv1D(128, 5, padding='same', activation='relu')(x)
    x = tf.keras.layers.GlobalAveragePooling1D()(x)

    x = tf.keras.layers.Dense(128, activation=None)(x)
    x = tf.keras.layers.Lambda(lambda v: tf.math.l2_normalize(v, axis=1), output_shape=(128,))(x)
    return tf.keras.Model(inputs, x)


model = build_model((BEAT_LEN, 1))
model.load_weights(MODEL_PATH)
print("Model 3 weights loaded successfully!\n")


# ==========================================
# 2. THE NEW SINGLE-BEAT PIPELINE
# ==========================================
def normalize_beat(beat):
    std = np.std(beat)
    if std < 1e-6: std = 1e-6
    return (beat - np.mean(beat)) / std


def get_all_peaks(signal):
    """One fixed-size beat per R peak, R always landing at index PRE.

    Identical to model4.py apart from the final reshape to (BEAT_LEN, 1).
    """
    sig = np.asarray(signal, dtype=float)
    # if the QRS points downward in this lead, flip it - otherwise the peak
    # search finds T waves instead of R peaks
    if (np.median(sig) - sig.min()) > (sig.max() - np.median(sig)):
        sig = -sig
    # distance=50 means peaks must be >= 0.5 s apart (120 bpm ceiling), which
    # stops a tall T wave being counted as a second beat
    peaks, _ = find_peaks(sig, distance=50, prominence=np.std(sig))

    beats = []
    for p in peaks:
        if p - PRE >= 0 and p + POST <= len(sig):
            beats.append(normalize_beat(sig[p - PRE: p + POST]).reshape(BEAT_LEN, 1))
    return beats


def get_full_signal(user_id):
    user_files = df[df['patient_id'] == user_id]
    f1, f2 = user_files.iloc[0].filename, user_files.iloc[1].filename
    s1, _ = wfdb.rdsamp(os.path.join(DATA_PATH, f1))
    s2, _ = wfdb.rdsamp(os.path.join(DATA_PATH, f2))
    return s1[:, 0], s2[:, 0]

# NEW: one averaged fingerprint per recording
def template(beats):
    """Average all beats into ONE fingerprint, then re-normalise to unit length."""
    e = model(np.array(beats), training=False).numpy()   # also ~20x faster than .predict
    t = e.mean(axis=0)
    return t / (np.linalg.norm(t) + 1e-12)


# ==========================================
# 3. THE 1000-TEST SECURITY AUDIT
# ==========================================
np.random.seed(0)                       # reproducible audits
total_tests = 1000

genuine_scores, imposter_scores = [], []
failed_to_acquire = 0

print(f"Starting Security Audit ({total_tests} iterations)...")

for i in range(total_tests):
    target_user_id = np.random.choice(valid_patients)

    try:
        enroll_full, login_full = get_full_signal(target_user_id)
    except Exception:
        continue

    # --- STEP 1: CREATE THE MASTER TEMPLATE ---
    enroll_beats = get_all_peaks(enroll_full)
    if not enroll_beats: continue
    master = template(enroll_beats)                    # <-- was master_keys = model.predict(...)

    # --- STEP 2: GENUINE LOGIN ATTEMPT ---
    login_beats = get_all_peaks(login_full)
    if login_beats:
        distance = np.linalg.norm(master - template(login_beats))   # <-- replaces the double loop

        genuine_scores.append(distance)
    else:
        failed_to_acquire += 1

        # --- STEP 3: IMPOSTER LOGIN ATTEMPT ---
    imp_id = np.random.choice(valid_patients)
    while imp_id == target_user_id:
        imp_id = np.random.choice(valid_patients)

    imp_full, _ = get_full_signal(imp_id)
    imp_beats = get_all_peaks(imp_full)

    if imp_beats:
        imp_distance = np.linalg.norm(master - template(imp_beats))  # <-- replaces the double loop

        imposter_scores.append(imp_distance)
    else:
        failed_to_acquire += 1

    if (i + 1) % 100 == 0:
        print(f"[{i + 1}/{total_tests}] tests completed...")


# ---- derive the threshold from the data instead of guessing it
from sklearn.metrics import roc_curve, auc

g = np.array(genuine_scores)
im = np.array(imposter_scores)
scores = np.concatenate([g, im])
labels = np.concatenate([np.ones(len(g)), np.zeros(len(im))])

fpr, tpr, thr = roc_curve(labels, -scores)     # negate: smaller distance = more genuine
fnr = 1 - tpr
k = int(np.nanargmin(np.abs(fnr - fpr)))
EER = (fpr[k] + fnr[k]) / 2 * 100
AUC = auc(fpr, tpr)
THRESHOLD = -thr[k]

# rebuild your original counters at that threshold - the rest of your report is unchanged
correct_accepts = int((g < THRESHOLD).sum())
false_rejects   = len(g) - correct_accepts
false_accepts   = int((im < THRESHOLD).sum())
correct_rejects = len(im) - false_accepts

print(f"\nEqual Error Rate: {EER:.2f}%   AUC: {AUC:.4f}   "
      f"threshold derived from data: {THRESHOLD:.3f}")

# ==========================================
# 4. FINAL REPORT GENERATION
# ==========================================
total_genuine = correct_accepts + false_rejects
total_imposter = correct_rejects + false_accepts
total_scans = total_genuine + total_imposter

genuine_acc = (correct_accepts / total_genuine) * 100 if total_genuine > 0 else 0
imposter_acc = (correct_rejects / total_imposter) * 100 if total_imposter > 0 else 0
overall_acc = ((correct_accepts + correct_rejects) / total_scans) * 100 if total_scans > 0 else 0

print("\n==========================================")
print("    MODEL 4 1000 USERS: SECURITY AUDIT RESULTS    ")
print("==========================================")
print(f"Total Scans Performed: {total_scans}\n")

print(f"GENUINE USER TESTS (Should Unlock):")
print(f"  ✅ Correct Accepts: {correct_accepts}")
print(f"  ❌ False Rejects:   {false_rejects}")
print(f"  Accuracy: {genuine_acc:.2f}%\n")

print(f"IMPOSTER TESTS (Should Lock):")
print(f"  ✅ Correct Rejects: {correct_rejects}")
print(f"  ❌ False Accepts:   {false_accepts}")
print(f"  Accuracy: {imposter_acc:.2f}%\n")

print(f"  Failure-to-acquire (no usable heartbeat): {failed_to_acquire}")

print("------------------------------------------")
print(f"🏆 OVERALL SYSTEM ACCURACY: {overall_acc:.2f}%")
print("==========================================")