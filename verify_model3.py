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
MODEL_PATH = 'model_4_2000_users_tr.keras'

print("Loading Database...")
df = pd.read_csv(os.path.join(DATA_PATH, 'ptbxl_database.csv'), index_col='ecg_id')
df['filename'] = df['filename_lr']

# Get 1000 valid patients to match the V7 training data
valid_patients = df['patient_id'].value_counts()[df['patient_id'].value_counts() >= 2].head(1000).index
df = df[df['patient_id'].isin(valid_patients)]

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


model = build_model((90, 1))
model.load_weights(MODEL_PATH)
print("Model 3 weights loaded successfully!\n")


# ==========================================
# 2. THE NEW SINGLE-BEAT PIPELINE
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
        # Only keep the beat if the spike is perfectly centered
        if 30 <= peak_idx <= 60:
            norm_segment = normalize_beat(segment)
            extracted_beats.append(norm_segment.reshape(90, 1))
    return extracted_beats


def get_full_signal(user_id):
    user_files = df[df['patient_id'] == user_id]
    f1, f2 = user_files.iloc[0].filename, user_files.iloc[1].filename
    s1, _ = wfdb.rdsamp(os.path.join(DATA_PATH, f1))
    s2, _ = wfdb.rdsamp(os.path.join(DATA_PATH, f2))
    return s1[:, 0], s2[:, 0]


# ==========================================
# 3. THE 1000-TEST SECURITY AUDIT
# ==========================================
total_tests = 1000
THRESHOLD = 0.80  # The optimal cutoff for Model 3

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

        # --- STEP 1: CREATE THE "MASTER KEYCHAIN" ---
    enroll_beats = get_all_peaks(enroll_full)
    if not enroll_beats: continue
    # Predict all valid enrollment beats at once
    master_keys = model.predict(np.array(enroll_beats), verbose=0)

    # --- STEP 2: GENUINE LOGIN ATTEMPT ---
    login_beats = get_all_peaks(login_full)
    if login_beats:
        probe_keys = model.predict(np.array(login_beats), verbose=0)

        # Cross-reference every login beat against every master beat
        min_distance = float('inf')
        for p_key in probe_keys:
            for m_key in master_keys:
                dist = np.linalg.norm(m_key - p_key)
                if dist < min_distance:
                    min_distance = dist

        if min_distance < THRESHOLD:
            correct_accepts += 1
        else:
            false_rejects += 1
    else:
        false_rejects += 1  # Locked out because no valid heartbeat was found

    # --- STEP 3: IMPOSTER LOGIN ATTEMPT ---
    imp_id = np.random.choice(valid_patients)
    while imp_id == target_user_id:
        imp_id = np.random.choice(valid_patients)

    imp_full, _ = get_full_signal(imp_id)
    imp_beats = get_all_peaks(imp_full)

    if imp_beats:
        imp_keys = model.predict(np.array(imp_beats), verbose=0)

        imp_min_dist = float('inf')
        for i_key in imp_keys:
            for m_key in master_keys:
                dist = np.linalg.norm(m_key - i_key)
                if dist < imp_min_dist:
                    imp_min_dist = dist

        if imp_min_dist < THRESHOLD:
            false_accepts += 1
        else:
            correct_rejects += 1
    else:
        correct_rejects += 1  # Imposter locked out (no valid heartbeat found)

    if (i + 1) % 100 == 0:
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
print("    MODEL 4 2000 USERS: SECURITY AUDIT RESULTS    ")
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