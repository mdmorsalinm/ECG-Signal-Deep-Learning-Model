import pandas as pd
import numpy as np
import wfdb
import os
import tensorflow as tf
from tensorflow.keras import layers, models, Model, callbacks
from tensorflow.keras import backend as K
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from scipy.signal import find_peaks
import matplotlib.pyplot as plt

# ==========================================
# 0. EXPERIMENT CONFIGURATION (NEW)
# ==========================================
NUM_USERS = 1000               # Change this to test with more/fewer people
NUM_TRAIN_TRIPLETS = int(2000 * np.sqrt(NUM_USERS))   # Scaled down slightly so 10 users don't overfit instantly
NUM_TEST_TRIPLETS = int(0.2 * NUM_TRAIN_TRIPLETS)

# ==========================================
# 1. SETUP & LOAD DATA
# ==========================================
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
PRE, POST = 20, 40             # 20 samples before the R peak, 40 after
BEAT_LEN = PRE + POST          # 60 samples per beat
INPUT_SHAPE = (BEAT_LEN, 1)

print("Loading database...")
df = pd.read_csv(os.path.join(DATA_PATH, 'ptbxl_database.csv'), index_col='ecg_id')
df['filename'] = df['filename_lr']

# MODIFIED: Dynamically filter based on NUM_USERS variable
valid_patients = df['patient_id'].value_counts()[df['patient_id'].value_counts() >= 2].head(NUM_USERS).index
df_filtered = df[df['patient_id'].isin(valid_patients)]

print(f"Training on {len(valid_patients)} unique users.")

def load_waveforms(dataframe, path):
    data = []
    print("Loading waveform files...")
    for file_path in dataframe.filename:
        full_path = os.path.join(path, file_path)
        signals, metadata = wfdb.rdsamp(full_path)
        data.append(signals[:, 0])
    return np.array(data)

X_all = load_waveforms(df_filtered, DATA_PATH)
y_all = LabelEncoder().fit_transform(df_filtered['patient_id'].values)

# ==========================================
# 2. NORMALIZATION HELPER
# ==========================================
def normalize_beat(beat):
    std = np.std(beat)
    if std < 1e-6: std = 1e-6
    return (beat - np.mean(beat)) / std

def get_all_peaks(signal):
    """One fixed-size beat per R peak, R always landing at index PRE.

    Replaces the sliding window: beats are placed by physiology instead of by a
    blind stride, so neighbouring beats never overlap and the R peak is always at
    the same index. Samples between beats are simply discarded.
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
            beats.append(normalize_beat(sig[p - PRE: p + POST]))
    return beats

def prepare_training_data(X, y):
    new_X, new_y, new_rec = [], [], []
    print("Extracting and Normalizing single beats...")
    for i in range(len(X)):
        for beat in get_all_peaks(X[i]):
            new_X.append(beat)
            new_y.append(y[i])
            new_rec.append(i)                    # NEW: which recording this beat came from
    return np.array(new_X), np.array(new_y), np.array(new_rec)

X_beats, y_beats, rec_beats = prepare_training_data(X_all, y_all)
X_beats = X_beats.reshape(X_beats.shape[0], BEAT_LEN, 1)

# split by RECORDING so no recording has beats on both sides of the split
rng = np.random.default_rng(42)
all_recs  = np.unique(rec_beats)
test_recs = set(rng.choice(all_recs, size=int(0.2 * len(all_recs)), replace=False).tolist())
is_test   = np.isin(rec_beats, list(test_recs))

X_train, y_train, rec_train = X_beats[~is_test], y_beats[~is_test], rec_beats[~is_test]
X_test,  y_test,  rec_test  = X_beats[is_test],  y_beats[is_test],  rec_beats[is_test]
print(f"Split by recording: {len(all_recs) - len(test_recs)} train / {len(test_recs)} test recordings")

# ==========================================
# 3. TRIPLETS & MODEL
# ==========================================
def augment(signal):
    shift = np.random.randint(-2, 3)
    if shift == 0:
        return signal.copy()
    out = np.zeros_like(signal)                  # 0 == the mean, since beats are z-scored
    if shift > 0: out[shift:] = signal[:-shift]
    else:         out[:shift] = signal[-shift:]
    return out


def make_triplets(X, y, rec, num_triplets=50000):
    anchors, positives, negatives = [], [], []
    present_classes = np.unique(y)
    class_indices = {label: np.where(y == label)[0] for label in present_classes}
    # NEW: index each person's beats by which recording they came from
    class_recs = {c: [np.where((y == c) & (rec == r))[0] for r in np.unique(rec[y == c])]
                  for c in present_classes}

    if len(present_classes) < 2: return np.array([]), np.array([]), np.array([])

    for _ in range(num_triplets):
        label = np.random.choice(present_classes)
        pools = class_recs[label]
        if len(pools) >= 2:
            # anchor and positive from DIFFERENT recordings - the real task
            a_pool, p_pool = np.random.choice(len(pools), 2, replace=False)
            idx_a = np.random.choice(pools[a_pool])
            idx_p = np.random.choice(pools[p_pool])
        else:
            if len(class_indices[label]) < 2: continue
            idx_a, idx_p = np.random.choice(class_indices[label], 2, replace=False)

        neg_label = np.random.choice(present_classes)
        while neg_label == label: neg_label = np.random.choice(present_classes)
        idx_n = np.random.choice(class_indices[neg_label])

        anchors.append(augment(X[idx_a]))
        positives.append(augment(X[idx_p]))
        negatives.append(augment(X[idx_n]))     # NEW: augment negatives too
    return np.array(anchors), np.array(positives), np.array(negatives)

print("Generating Triplets...")
# MODIFIED: Uses the configurable variables from the top
tr_A, tr_P, tr_N = make_triplets(X_train, y_train, rec_train, num_triplets=NUM_TRAIN_TRIPLETS)
te_A, te_P, te_N = make_triplets(X_test,  y_test,  rec_test,  num_triplets=NUM_TEST_TRIPLETS)

def normalize_vectors(x): return tf.math.l2_normalize(x, axis=1)

def build_model(shape):
    inputs = layers.Input(shape)
    x = layers.Conv1D(32, 5, padding='same', activation='relu')(inputs)
    x = layers.MaxPooling1D(2)(x)
    x = layers.Conv1D(64, 5, padding='same', activation='relu')(x)
    x = layers.MaxPooling1D(2)(x)
    x = layers.Conv1D(128, 5, padding='same', activation='relu')(x)
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(128, activation=None)(x)
    x = layers.Lambda(normalize_vectors, output_shape=(128,))(x)
    return Model(inputs, x)

base_net = build_model(INPUT_SHAPE)

in_A, in_P, in_N = layers.Input(INPUT_SHAPE), layers.Input(INPUT_SHAPE), layers.Input(INPUT_SHAPE)
out = layers.concatenate([base_net(in_A), base_net(in_P), base_net(in_N)], axis=1)
model = Model([in_A, in_P, in_N], out)

def triplet_loss(y_true, y_pred):
    a, p, n = y_pred[:, :128], y_pred[:, 128:256], y_pred[:, 256:]
    pos_dist = K.sum(K.square(a - p), axis=1)
    neg_dist = K.sum(K.square(a - n), axis=1)
    return K.mean(K.maximum(pos_dist - neg_dist + 1.0, 0.0))

def triplet_accuracy(y_true, y_pred):
    a, p, n = y_pred[:, :128], y_pred[:, 128:256], y_pred[:, 256:]
    pos_dist = K.sum(K.square(a - p), axis=1)
    neg_dist = K.sum(K.square(a - n), axis=1)
    return K.mean(K.cast(tf.less(pos_dist, neg_dist), tf.float32))

model.compile(loss=triplet_loss, optimizer='adam', metrics=[triplet_accuracy])

# ==========================================
# 4. TRAIN & GRAPH
# ==========================================
early_stop = callbacks.EarlyStopping(monitor='val_loss', patience=6, restore_best_weights=True)

print("\nStarting Training...")
history = model.fit(
    [tr_A, tr_P, tr_N], np.zeros(len(tr_A)),
    validation_data=([te_A, te_P, te_N], np.zeros(len(te_A))),
    epochs=100,
    batch_size=64,
    callbacks=[early_stop]
)

# MODIFIED: Save dynamically based on NUM_USERS
model_filename = os.path.join(MODELS_DIR, f'model_4_{NUM_USERS}_users_rcentred.keras')
base_net.save(model_filename)
print(f"✅ Saved Normalized Model 4 as '{model_filename}'")

# --- GRAPHING CODE ---

plt.figure(figsize=(12, 5))

# Plot 1: Triplet Loss
plt.subplot(1, 2, 1)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title(f'Model 4 ({NUM_USERS} Users): Triplet Loss over Time')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()

# Plot 2: Triplet Accuracy
plt.subplot(1, 2, 2)
plt.plot(history.history['triplet_accuracy'], label='Train Accuracy')
plt.plot(history.history['val_triplet_accuracy'], label='Validation Accuracy')
plt.title(f'Model 4 ({NUM_USERS} Users): Single-Beat Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()

# MODIFIED: Output graph name dynamically
graph_filename = os.path.join(OUT_DIR, f'model_4_{NUM_USERS}_users_training_graphs.png')
plt.savefig(graph_filename)
print(f"Graphs saved as '{graph_filename}'")
plt.show()