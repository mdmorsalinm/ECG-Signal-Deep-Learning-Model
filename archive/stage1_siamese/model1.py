import pandas as pd
import numpy as np
import wfdb
import os
import random
import tensorflow as tf
from tensorflow.keras import layers, models, Model, callbacks
from tensorflow.keras import backend as K
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt # Added for graphing

# ==========================================
# 1. SETUP & LOAD DATA
# ==========================================
DATA_PATH = r"C:\Users\morsa\Downloads\ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3\ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3"

print("Loading database...")
df = pd.read_csv(os.path.join(DATA_PATH, 'ptbxl_database.csv'), index_col='ecg_id')
df['filename'] = df['filename_lr']

patient_counts = df['patient_id'].value_counts()
valid_patients = patient_counts[patient_counts >= 2].index
df_filtered = df[df['patient_id'].isin(valid_patients)]

# UPSCALED TO 500 USERS
top_500_users = valid_patients[:500]
df_filtered = df_filtered[df_filtered['patient_id'].isin(top_500_users)]
print(f"Training on {len(top_500_users)} users.")

def load_waveforms(dataframe, path):
    data = []
    print("Loading waveform files...")
    for file_path in dataframe.filename:
        full_path = os.path.join(path, file_path)
        signals, metadata = wfdb.rdsamp(full_path)
        data.append(signals)
    return np.array(data)

X_all = load_waveforms(df_filtered, DATA_PATH)
X_all = X_all[:, :, 0]
X_all = X_all.reshape(X_all.shape[0], X_all.shape[1], 1)

y_patient_ids = df_filtered['patient_id'].values
encoder = LabelEncoder()
y_all = encoder.fit_transform(y_patient_ids)

# ==========================================
# 2. SLICE DATA (Augmentation)
# ==========================================
def slice_data(X, y, num_slices=5):
    new_X, new_y = [], []
    slice_len = X.shape[1] // num_slices

    for i in range(len(X)):
        full_signal = X[i]
        label = y[i]
        for s in range(num_slices):
            start = s * slice_len
            end = start + slice_len # FIX: Added the missing 'end' calculation
            chunk = full_signal[start:end]
            new_X.append(chunk)
            new_y.append(label)
    return np.array(new_X), np.array(new_y)

print("Slicing data...")
X_sliced, y_sliced = slice_data(X_all, y_all)
INPUT_SHAPE = (200, 1)

X_train, X_test, y_train, y_test = train_test_split(
    X_sliced, y_sliced, test_size=0.2, stratify=y_sliced, random_state=42
)

# ==========================================
# 3. CREATE PAIRS
# ==========================================
def make_pairs(X, y):
    pairs, labels = [], []
    num_classes = len(np.unique(y))
    class_indices = [np.where(y == i)[0] for i in range(num_classes)]

    for idx_a in range(len(X)):
        current_img = X[idx_a]
        label = y[idx_a]

        # Positive Pair
        idx_b = np.random.choice(class_indices[label])
        pairs.append([current_img, X[idx_b]])
        labels.append(1)

        # Negative Pair
        neg_label = np.random.randint(0, num_classes)
        while neg_label == label:
            neg_label = np.random.randint(0, num_classes)
        idx_neg = np.random.choice(class_indices[neg_label])
        pairs.append([current_img, X[idx_neg]])
        labels.append(0)

    return np.array(pairs), np.array(labels)

print("Creating Siamese Pairs...")
pair_train, label_train = make_pairs(X_train, y_train)
pair_test, label_test = make_pairs(X_test, y_test)

# ==========================================
# 4. BUILD SIAMESE NETWORK
# ==========================================
def euclidean_distance(vectors):
    (featA, featB) = vectors
    sum_squared = K.sum(K.square(featA - featB), axis=1, keepdims=True)
    return K.sqrt(K.maximum(sum_squared, K.epsilon()))

def build_embedding_network(shape):
    inputs = layers.Input(shape)
    x = layers.Conv1D(32, 7, activation='relu', padding='same')(inputs)
    x = layers.MaxPooling1D(2)(x)
    x = layers.Conv1D(64, 7, activation='relu', padding='same')(x)
    x = layers.MaxPooling1D(2)(x)
    x = layers.Flatten()(x)
    x = layers.Dense(128, activation=None)(x)
    x = layers.Lambda(lambda v: K.l2_normalize(v, axis=1))(x)
    return Model(inputs, x)

base_network = build_embedding_network(INPUT_SHAPE)
imgA = layers.Input(shape=INPUT_SHAPE)
imgB = layers.Input(shape=INPUT_SHAPE)
featA = base_network(imgA)
featB = base_network(imgB)
distance = layers.Lambda(euclidean_distance)([featA, featB])
model = Model(inputs=[imgA, imgB], outputs=distance)

def contrastive_loss(y_true, y_pred):
    margin = 1.0
    square_pred = K.square(y_pred)
    margin_square = K.square(K.maximum(margin - y_pred, 0))
    y_true = K.cast(y_true, y_pred.dtype)
    return K.mean(y_true * square_pred + (1 - y_true) * margin_square)

# Custom metric to graph accuracy (Assumes distance < 0.5 is a "Match")
def accuracy(y_true, y_pred):
    pred_match = K.cast(y_pred < 0.5, y_true.dtype)
    return K.mean(K.equal(y_true, pred_match))

model.compile(loss=contrastive_loss, optimizer='adam', metrics=[accuracy])

# ==========================================
# 5. TRAIN & GRAPH
# ==========================================
train_inputs = [pair_train[:, 0], pair_train[:, 1]]
test_inputs = [pair_test[:, 0], pair_test[:, 1]]

early_stop = callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

print("Starting Training...")
history = model.fit(
    train_inputs, label_train,
    validation_data=(test_inputs, label_test),
    batch_size=64,
    epochs=100, # Increased to 100
    callbacks=[early_stop]
)

base_network.save('ecg_model_1.keras')
print("Saved Model 1!")

# --- GRAPHING CODE ---
plt.figure(figsize=(12, 5))

# Plot 1: Loss (Distance Error)
plt.subplot(1, 2, 1)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Model 1: Contrastive Loss over Time')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()

# Plot 2: Accuracy
plt.subplot(1, 2, 2)
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Model 1: Verification Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()

plt.savefig('model_1_training_graphs.png')
print("Graphs saved as 'model_1_training_graphs.png'!")
plt.show()