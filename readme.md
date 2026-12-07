# Driver Fatigue Detection System (Multimodal ML Pipeline)

A multimodal machine learning system for detecting driver drowsiness and fatigue in real time by combining **computer vision facial biometrics** (MediaPipe) with **physiological heart rate variability (HRV)** signals (Polar H9).

The project was developed as part of a Master's thesis research pipeline, covering data acquisition, artifact filtering, person-specific feature engineering, hyperparameter optimization, and cross-subject evaluation.

---

## Key Features & Results

* **Multimodal Sensor Fusion:** Synchronizes high-frequency facial landmarks (~30 FPS) with ECG/RR-interval heart rate data and subjective Karolinska Sleepiness Scale (KSS) ground-truth ratings.
* **Person-Specific Normalization:** Applies Z-score scaling per driver (`driver_id`) to eliminate anatomical and baseline physiological differences (e.g., resting heart rate or natural eye openness).
* **Rigorous Cross-Subject Validation:** Evaluated using **Leave-One-Group-Out (LOGO)** cross-validation grouped by `driver_id` to prevent data leakage and ensure generalization to unseen drivers.
* **Tuned Classification Performance (XGBoost, Decision Threshold = 0.38):**
  * **ROC-AUC:** `0.9071`
  * **Overall Accuracy:** `84%` (across 62,984 time windows)
  * **Fatigue Recall (KSS ≥ 7):** `0.84` (84% sensitivity to drowsiness episodes)
  * **Fatigue Precision:** `0.66` (`F1-score: 0.74`)

---

## Methodology & Data Pipeline

### 1. Signal Extraction & Time-Windowing
Raw multi-rate streams are synchronized into sliding time windows (default: **60-second window**, **5-second step**):
* **Visual Biometrics (MediaPipe + `solvePnP`):**
  * `perclos`: Percentage of frames with Eye Aspect Ratio ($\text{EAR} < 0.20$).
  * `avg_ear`, `std_ear`: Mean and standard deviation of eye openness.
  * `avg_mar`, `yawn_count`: Mouth Aspect Ratio ($\text{MAR} > 0.50$) and filtered yawn frequency.
  * `std_pitch`, `std_yaw`: Head pose dynamics capturing nodding and micro-sleep movements.
* **Physiological Metrics (Polar H9):**
  * `bpm_mean`: Mean heart rate in beats per minute.
  * `rmssd`: Root Mean Square of Successive Differences between normal heartbeats (parasympathetic activity indicator).
* **Ground Truth Labels:**
  * Subjective KSS ratings (1–9) mapped to binary target `target_kss_binary`: `0` (Alert, $\text{KSS} \le 6$) vs. `1` (Fatigued, $\text{KSS} \ge 7$).

### 2. Quality Control & Normalization
* Windows with $>40\%$ missing face-tracking frames (`NaN`) are discarded.
* Non-physiological tracking artifacts (e.g., continuous eye closure $>3\text{ s}$ or mouth opening $>8\text{ s}$ during speech) are filtered out.
* Key features are standardized per driver using Z-score normalization (`*_norm`).

---

## Privacy & Data Protection (GDPR / RODO)

Raw video (`.mp4`) and audio recordings collected during driving sessions contain personally identifiable facial imagery and private conversations. In compliance with **GDPR / RODO** privacy standards, raw media files are strictly excluded from this repository via `.gitignore`.

All published datasets (`data/dataset_ready_for_ml.csv`), notebooks, and evaluation metrics rely exclusively on **anonymized numerical time-series features** (`EAR`, `MAR`, head angles, `BPM`, `RMSSD`) from which neither the driver's identity nor speech can be reconstructed.
````[cite: 1, 2, 3, 4]