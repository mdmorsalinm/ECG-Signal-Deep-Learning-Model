import numpy as np
import tensorflow as tf
import os
import pandas as pd
import wfdb

# ==========================================
# 0. SETUP
# ==========================================
tf.keras.config.enable_unsafe_deserialization()

DATA_PATH = r"C:\Users\morsa\Downloads\ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3\ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3"
MODEL_PATH = 'ecg_model_1.keras'

print("Loading Database...")
df = pd.read_csv(os.path.join(DATA_PATH, 'ptbxl_database.csv'), index_col='ecg_id')
df['filename'] = df['filename_lr']

# Get 500 valid patients to match training
valid_patients = df['patient_id'].value_counts()[df['patient_id'].value_counts() >= 2].head(500).index
df = df[df['patient_id'].isin(valid_patients)]

# ==========================================
# 1. THE BUG FIX: REBUILD & LOAD WEIGHTS
# ==========================================
print("Rebuilding Architecture to bypass Lambda Error...")
def build_embedding_network(shape):
    inputs = tf.keras.layers.Input(shape)
    x = tf.keras.layers.Conv1D(32, 7, activation='relu', padding='same')(inputs)
    x = tf.keras.layers.MaxPooling1D(2)(x)
    x = tf.keras.layers.Conv1D(64, 7, activation='relu', padding='same')(x)
    x = tf.keras.layers.MaxPooling1D(2)(x)
    x = tf.keras.layers.Flatten()(x)
    x = tf.keras.layers.Dense(128, activation=None)(x)
    # FIX: Explicitly state output_shape so Keras stops panicking
    x = tf.keras.layers.Lambda(lambda v: tf.math.l2_normalize(v, axis=1), output_shape=(128,))(x)
    return tf.keras.Model(inputs, x)

model = build_embedding_network((200, 1))
# Load just the trained brain, not the broken architecture wrapper
model.load_weights(MODEL_PATH)
print("Model weights loaded successfully!\n")

# ==========================================
# 2. HELPER FUNCTIONS
# ==========================================
def get_slice(signal, start_idx):
    end_idx = start_idx + 200
    if end_idx > len(signal):
        return None
    chunk = signal[start_idx:end_idx]
    return chunk.reshape(1, 200, 1)

def get_full_signal(user_id):
    user_files = df[df['patient_id'] == user_id]
    f1, f2 = user_files.iloc[0].filename, user_files.iloc[1].filename
    s1, _ = wfdb.rdsamp(os.path.join(DATA_PATH, f1))
    s2, _ = wfdb.rdsamp(os.path.join(DATA_PATH, f2))
    return s1[:, 0], s2[:, 0]

# ==========================================
# 3. THE 500-TEST SECURITY AUDIT
# ==========================================
total_tests = 500
THRESHOLD = 0.75

# Score trackers
correct_accepts = 0   # Real user allowed in
false_rejects = 0     # Real user locked out (Model 1's main flaw)
correct_rejects = 0   # Imposter locked out
false_accepts = 0     # Imposter allowed in

print(f"Starting Security Audit ({total_tests} iterations)... This may take a minute.")

for i in range(total_tests):
    target_user_id = np.random.choice(valid_patients)

    try:
        enroll_full, login_full = get_full_signal(target_user_id)
    except Exception:
        continue # Skip if there's a file reading issue

    # --- CREATE MASTER KEY ---
    templates = []
    for t in [0, 200, 400]:
        chunk = get_slice(enroll_full, t)
        if chunk is not None:
            templates.append(model.predict(chunk, verbose=0))

    if not templates: continue
    master_key = np.mean(templates, axis=0)
    master_key = master_key / np.linalg.norm(master_key)

    # --- 1. GENUINE LOGIN ATTEMPT ---
    login_chunk = get_slice(login_full, 0)
    if login_chunk is not None:
        probe = model.predict(login_chunk, verbose=0)
        probe = probe / np.linalg.norm(probe)
        score = np.linalg.norm(master_key - probe)

        if score < THRESHOLD:
            correct_accepts += 1
        else:
            false_rejects += 1

    # --- 2. IMPOSTER LOGIN ATTEMPT ---
    imp_id = np.random.choice(valid_patients)
    while imp_id == target_user_id:
        imp_id = np.random.choice(valid_patients)

    imp_full, _ = get_full_signal(imp_id)
    imp_chunk = get_slice(imp_full, 0)

    if imp_chunk is not None:
        imp_vec = model.predict(imp_chunk, verbose=0)
        imp_vec = imp_vec / np.linalg.norm(imp_vec)
        imp_score = np.linalg.norm(master_key - imp_vec)

        if imp_score < THRESHOLD:
            false_accepts += 1
        else:
            correct_rejects += 1

    # Print progress every 50 tests
    if (i + 1) % 50 == 0:
        print(f"[{i + 1}/{total_tests}] tests completed...")

# ==========================================
# 4. FINAL REPORT GENERATION
# ==========================================
total_genuine = correct_accepts + false_rejects
total_imposter = correct_rejects + false_accepts
total_scans = total_genuine + total_imposter

# Calculate Percentages
genuine_acc = (correct_accepts / total_genuine) * 100 if total_genuine > 0 else 0
imposter_acc = (correct_rejects / total_imposter) * 100 if total_imposter > 0 else 0
overall_acc = ((correct_accepts + correct_rejects) / total_scans) * 100 if total_scans > 0 else 0

print("\n==========================================")
print("     MODEL 1: SECURITY AUDIT RESULTS    ")
print("==========================================")
print(f"Total Scans Performed: {total_scans}\n")

print(f"GENUINE USER TESTS (Should Unlock):")
print(f"  ✅ Correct Accepts: {correct_accepts}")
print(f"  ❌ False Rejects:   {false_rejects}  <-- The 'Time Shift' Flaw")
print(f"  Accuracy: {genuine_acc:.2f}%\n")

print(f"IMPOSTER TESTS (Should Lock):")
print(f"  ✅ Correct Rejects: {correct_rejects}")
print(f"  ❌ False Accepts:   {false_accepts}")
print(f"  Accuracy: {imposter_acc:.2f}%\n")

print("------------------------------------------")
print(f"🏆 OVERALL SYSTEM ACCURACY: {overall_acc:.2f}%")
print("==========================================")