import pandas as pd
import numpy as np
import wfdb
import os
import tensorflow as tf
from tensorflow.keras import layers, models, Model, callbacks
from tensorflow.keras import backend as K
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt

# ==========================================
# 0. EXPERIMENT CONFIGURATION (NEW)
# ==========================================
NUM_USERS = 1000               # Change this to test with more/fewer people
NUM_TRAIN_TRIPLETS = int(8000 * np.sqrt(NUM_USERS))   # Scaled down slightly so 10 users don't overfit instantly
NUM_TEST_TRIPLETS = int(0.2 * NUM_TRAIN_TRIPLETS)

# ==========================================
# 1. SETUP & LOAD DATA
# ==========================================
DATA_PATH = r"C:\Users\morsa\Downloads\ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3\ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3"
INPUT_SHAPE = (90, 1)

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

def get_all_peaks(signal, window_size=90):
    extracted_beats = []
    stride = 50
    for i in range(0, len(signal) - window_size, stride):
        segment = signal[i: i + window_size]
        peak_idx = np.argmax(segment)
        if 30 <= peak_idx <= 60:
            norm_segment = normalize_beat(segment)
            extracted_beats.append(norm_segment)
    return extracted_beats

def prepare_training_data(X, y):
    new_X, new_y = [], []
    print("Extracting and Normalizing single beats...")
    for i in range(len(X)):
        beats = get_all_peaks(X[i], window_size=90)
        for beat in beats:
            new_X.append(beat)
            new_y.append(y[i])
    return np.array(new_X), np.array(new_y)

X_beats, y_beats = prepare_training_data(X_all, y_all)
X_beats = X_beats.reshape(X_beats.shape[0], 90, 1)

X_train, X_test, y_train, y_test = train_test_split(X_beats, y_beats, test_size=0.2, random_state=42)

# ==========================================
# 3. TRIPLETS & MODEL
# ==========================================
def augment(signal):
    shift = np.random.randint(-2, 3)
    signal = np.roll(signal, shift, axis=0)
    return signal

def make_triplets(X, y, num_triplets=50000):
    anchors, positives, negatives = [], [], []
    present_classes = np.unique(y)
    class_indices = {label: np.where(y == label)[0] for label in present_classes}

    if len(present_classes) < 2: return np.array([]), np.array([]), np.array([])

    for _ in range(num_triplets):
        label = np.random.choice(present_classes)
        if len(class_indices[label]) < 2: continue
        idx_a, idx_p = np.random.choice(class_indices[label], 2, replace=False)

        neg_label = np.random.choice(present_classes)
        while neg_label == label: neg_label = np.random.choice(present_classes)
        idx_n = np.random.choice(class_indices[neg_label])

        anchors.append(augment(X[idx_a]))
        positives.append(augment(X[idx_p]))
        negatives.append(X[idx_n])

    return np.array(anchors), np.array(positives), np.array(negatives)

print("Generating Triplets...")
# MODIFIED: Uses the configurable variables from the top
tr_A, tr_P, tr_N = make_triplets(X_train, y_train, num_triplets=NUM_TRAIN_TRIPLETS)
te_A, te_P, te_N = make_triplets(X_test, y_test, num_triplets=NUM_TEST_TRIPLETS)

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
model_filename = f'model_4_{NUM_USERS}_users_tr.keras'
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
graph_filename = f'model_4_{NUM_USERS}_users_training_graphs.png'
plt.savefig(graph_filename)
print(f"✅ Graphs saved as '{graph_filename}'!")
plt.show()