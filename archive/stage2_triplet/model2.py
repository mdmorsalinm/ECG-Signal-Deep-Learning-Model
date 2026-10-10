import pandas as pd
import numpy as np
import wfdb
import os
import tensorflow as tf
from tensorflow.keras import layers, models, Model, callbacks
from tensorflow.keras import backend as K
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt  # Added for graphing

# ==========================================
# 1. SETUP & LOAD DATA
# ==========================================
DATA_PATH = r"C:\Users\morsa\Downloads\ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3\ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3"

print("Loading database...")
df = pd.read_csv(os.path.join(DATA_PATH, 'ptbxl_database.csv'), index_col='ecg_id')
df['filename'] = df['filename_lr']

# UPGRADED: Top 1000 Users for harder training
valid_patients = df['patient_id'].value_counts()[df['patient_id'].value_counts() >= 2].index
top_users = valid_patients[:1000]
df_filtered = df[df['patient_id'].isin(top_users)]
print(f"Training on {len(top_users)} users.")


def load_waveforms(dataframe, path):
    data = []
    print("Loading waveform files...")
    for file_path in dataframe.filename:
        full_path = os.path.join(path, file_path)
        signals, metadata = wfdb.rdsamp(full_path)
        sig = signals[:, 0]
        data.append(sig)
    return np.array(data)


X_all = load_waveforms(df_filtered, DATA_PATH)
X_all = X_all.reshape(X_all.shape[0], X_all.shape[1], 1)

encoder = LabelEncoder()
y_all = encoder.fit_transform(df_filtered['patient_id'].values)


# ==========================================
# 2. SLICE & AUGMENT
# ==========================================
def slice_data(X, y, num_slices=5):
    new_X, new_y = [], []
    slice_len = X.shape[1] // num_slices
    for i in range(len(X)):
        for s in range(num_slices):
            start = s * slice_len
            chunk = X[i][start:start + slice_len]
            new_X.append(chunk)
            new_y.append(y[i])
    return np.array(new_X), np.array(new_y)


X_sliced, y_sliced = slice_data(X_all, y_all)
INPUT_SHAPE = (200, 1)

X_train, X_test, y_train, y_test = train_test_split(
    X_sliced, y_sliced, test_size=0.2, stratify=y_sliced, random_state=42
)


def augment(signal):
    # Gentle Augmentation (Scale and Shift)
    scale = np.random.uniform(0.9, 1.1)
    signal = signal * scale
    shift = np.random.randint(-5, 5)
    signal = np.roll(signal, shift, axis=0)
    return signal


def make_triplets(X, y):
    anchors, positives, negatives = [], [], []
    num_classes = len(np.unique(y))
    class_indices = [np.where(y == i)[0] for i in range(num_classes)]

    for idx_a in range(len(X)):
        current_img = X[idx_a]
        label = y[idx_a]

        idx_p = np.random.choice(class_indices[label])

        neg_label = np.random.randint(0, num_classes)
        while neg_label == label:
            neg_label = np.random.randint(0, num_classes)
        idx_n = np.random.choice(class_indices[neg_label])

        anchors.append(augment(current_img))
        positives.append(augment(X[idx_p]))
        negatives.append(X[idx_n])

    return np.array(anchors), np.array(positives), np.array(negatives)


print("Creating Augmented Triplets...")
tr_A, tr_P, tr_N = make_triplets(X_train, y_train)
te_A, te_P, te_N = make_triplets(X_test, y_test)


# ==========================================
# 3. BUILD MODEL
# ==========================================
def normalize_vectors(x):
    return tf.math.l2_normalize(x, axis=1)


def build_embedding_network(shape):
    inputs = layers.Input(shape)
    x = layers.Conv1D(32, 11, padding='same', activation='relu')(inputs)
    x = layers.MaxPooling1D(2)(x)
    x = layers.Conv1D(64, 11, padding='same', activation='relu')(x)
    x = layers.MaxPooling1D(2)(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Conv1D(128, 11, padding='same', activation='relu')(x)
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(128, activation=None)(x)
    x = layers.Lambda(normalize_vectors, output_shape=(128,))(x)
    return Model(inputs, x)


base_network = build_embedding_network(INPUT_SHAPE)

input_anchor = layers.Input(shape=INPUT_SHAPE)
input_positive = layers.Input(shape=INPUT_SHAPE)
input_negative = layers.Input(shape=INPUT_SHAPE)

emb_A = base_network(input_anchor)
emb_P = base_network(input_positive)
emb_N = base_network(input_negative)

output = layers.concatenate([emb_A, emb_P, emb_N], axis=1)
model = Model(inputs=[input_anchor, input_positive, input_negative], outputs=output)


def triplet_loss(y_true, y_pred):
    anchor = y_pred[:, 0:128]
    positive = y_pred[:, 128:256]
    negative = y_pred[:, 256:]
    pos_dist = K.sum(K.square(anchor - positive), axis=1)
    neg_dist = K.sum(K.square(anchor - negative), axis=1)
    return K.mean(K.maximum(pos_dist - neg_dist + 0.5, 0.0))


# --- CUSTOM ACCURACY METRIC FOR GRAPHS ---
def triplet_accuracy(y_true, y_pred):
    anchor = y_pred[:, 0:128]
    positive = y_pred[:, 128:256]
    negative = y_pred[:, 256:]
    pos_dist = K.sum(K.square(anchor - positive), axis=1)
    neg_dist = K.sum(K.square(anchor - negative), axis=1)
    # Returns 1 (True) if Positive is closer than Negative, else 0 (False)
    return K.mean(K.cast(tf.less(pos_dist, neg_dist), tf.float32))


model.compile(loss=triplet_loss, optimizer='adam', metrics=[triplet_accuracy])

# ==========================================
# 4. TRAIN & GRAPH
# ==========================================
dummy_train = np.zeros((len(tr_A), 1))
dummy_test = np.zeros((len(te_A), 1))

# Let it run up to 100, but stop when it peaks
early_stop = callbacks.EarlyStopping(monitor='val_loss', patience=6, restore_best_weights=True)

print("\nStarting Training...")
history = model.fit(
    [tr_A, tr_P, tr_N], dummy_train,
    validation_data=([te_A, te_P, te_N], dummy_test),
    epochs=100,  # Upgraded
    batch_size=64,
    callbacks=[early_stop]
)

# Avoid folder errors by saving to root directory
base_network.save('model_2_v5.keras')
print("✅ Saved Model 2 (V5)!")

# --- GRAPHING CODE ---

plt.figure(figsize=(12, 5))

# Plot 1: Triplet Loss
plt.subplot(1, 2, 1)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Model 2: Triplet Loss over Time')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()

# Plot 2: Triplet Accuracy
plt.subplot(1, 2, 2)
plt.plot(history.history['triplet_accuracy'], label='Train Accuracy')
plt.plot(history.history['val_triplet_accuracy'], label='Validation Accuracy')
plt.title('Model 2: Triplet Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()

plt.savefig('model_2_training_graphs.png')
print("Graphs saved as 'model_2_training_graphs.png'!")
plt.show()