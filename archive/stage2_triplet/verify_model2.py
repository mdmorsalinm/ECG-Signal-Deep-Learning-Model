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
MODEL_PATH = 'model_2_v5.keras'  # Updated to point to your new model

print("Loading Database...")
df = pd.read_csv(os.path.join(DATA_PATH, 'ptbxl_database.csv'), index_col='ecg_id')
df['filename'] = df['filename_lr']

# Get 1000 valid patients to match the V5 training data
valid_patients = df['patient_id'].value_counts()[df['patient_id'].value_counts() >= 2].head(1000).index
df = df[df['patient_id'].isin(valid_patients)]

# ==========================================
# 1. REBUILD MODEL 2 (V5) ARCHITECTURE
# ==========================================
print("Rebuilding Model 2 Architecture...")


def build_embedding_network(shape):
    inputs = tf.keras.layers.Input(shape)
    # Upgraded kernel sizes and Global Average Pooling
    x = tf.keras.layers.Conv1D(32, 11, padding='same', activation='relu')(inputs)
    x = tf.keras.layers.MaxPooling1D(2)(x)

    x = tf.keras.layers.Conv1D(64, 11, padding='same', activation='relu')(x)
    x = tf.keras.layers.MaxPooling1D(2)(x)
    x = tf.keras.layers.Dropout(0.3)(x)

    x = tf.keras.layers.Conv1D(128, 11, padding='same', activation='relu')(x)
    x = tf.keras.layers.GlobalAveragePooling1D()(x)  # The Shift-Invariant fix!

    x = tf.keras.layers.Dense(128, activation=None)(x)
    x = tf.keras.layers.Lambda(lambda v: tf.math.l2_normalize(v, axis=1), output_shape=(128,))(x)
    return tf.keras.Model(inputs, x)


model = build_embedding_network((200, 1))
model.load_weights(MODEL_PATH)
print("Model 2 weights loaded successfully!\n")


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
THRESHOLD = 0.75  # Keeping the same threshold for a fair comparison

correct_accepts = 0
false_rejects = 0
correct_rejects = 0
false_accepts = 0

print(f"Starting Security Audit ({total_tests} iterations)...")

for i in range(total_tests):
    target_user_id = np.random.choice(valid_patients)

    try:
        enroll_full, login_full = get_full_signal(target_user_id)
    except Exception:
        continue

        # --- STEP 1: CREATE THE "KEYCHAIN" (Best Match Logic) ---
    templates = []
    for t in [0, 200, 400]:
        chunk = get_slice(enroll_full, t)
        if chunk is not None:
            # Model already normalizes, so we just save the vector
            templates.append(model.predict(chunk, verbose=0))

    if not templates: continue

    # --- STEP 2: GENUINE LOGIN ATTEMPT ---
    login_chunk = get_slice(login_full, 0)
    if login_chunk is not None:
        probe = model.predict(login_chunk, verbose=0)

        # Calculate distance to ALL enrollment keys, take the lowest (Best Match)
        distances = [np.linalg.norm(t - probe) for t in templates]
        score = min(distances)

        if score < THRESHOLD:
            correct_accepts += 1
        else:
            false_rejects += 1

    # --- STEP 3: IMPOSTER LOGIN ATTEMPT ---
    imp_id = np.random.choice(valid_patients)
    while imp_id == target_user_id:
        imp_id = np.random.choice(valid_patients)

    imp_full, _ = get_full_signal(imp_id)
    imp_chunk = get_slice(imp_full, 0)

    if imp_chunk is not None:
        imp_vec = model.predict(imp_chunk, verbose=0)

        # Imposter is also checked against the Best Match logic
        imp_distances = [np.linalg.norm(t - imp_vec) for t in templates]
        imp_score = min(imp_distances)

        if imp_score < THRESHOLD:
            false_accepts += 1
        else:
            correct_rejects += 1

    if (i + 1) % 50 == 0:
        print(f"[{i + 1}/{total_tests}] tests completed...")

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
print("    MODEL 2 (V5): SECURITY AUDIT RESULTS    ")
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

print("------------------------------------------")
print(f"🏆 OVERALL SYSTEM ACCURACY: {overall_acc:.2f}%")
print("==========================================")