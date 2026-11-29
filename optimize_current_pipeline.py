import json
import os
import warnings
import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

BASE_DIR = "nagrania"
MAX_MISSING_PCT_PER_WINDOW = 0.30


def get_driver_id_from_metadata(session_dir):
    json_path = os.path.join(session_dir, "metadata.json")
    session_id = os.path.basename(session_dir)
    if os.path.exists(json_path):
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                if "driver_id" in data:
                    return str(data["driver_id"])
        except Exception:
            pass
    return session_id.split("_")[0] if "_" in session_id else session_id


def load_all_raw_sessions(base_dir):
    sessions = []
    for item in sorted(os.listdir(base_dir)):
        session_path = os.path.join(base_dir, item)
        if not os.path.isdir(session_path) or item.startswith("IGNORE"):
            continue

        video_path = os.path.join(session_path, "video_features.csv")
        if not os.path.exists(video_path):
            continue

        df_vid = pd.read_csv(video_path)
        if df_vid.empty:
            continue
        df_vid["ear_avg"] = (df_vid["ear_left"] + df_vid["ear_right"]) / 2.0

        df_hr = None
        hr_path = os.path.join(session_path, "hr_rr.csv")
        if os.path.exists(hr_path):
            df_hr = pd.read_csv(hr_path)
            if "experiment_time_s" in df_hr.columns and "timestamp_sec" not in df_hr.columns:
                df_hr["timestamp_sec"] = df_hr["experiment_time_s"]

        df_labels = None
        labels_path = os.path.join(session_path, "frame_labels.csv")
        if os.path.exists(labels_path):
            df_labels = pd.read_csv(labels_path)

        sessions.append({
            "driver_id": get_driver_id_from_metadata(session_path),
            "session_id": item,
            "video": df_vid,
            "hr": df_hr,
            "labels": df_labels,
        })
    return sessions


RAW_SESSIONS = load_all_raw_sessions(BASE_DIR)
print(f"Wczytano do pamięci {len(RAW_SESSIONS)} sesji. Rozpoczynam optymalizację...")


def build_dataset_from_params(window_size_sec, step_size_sec, ear_thresh, mar_thresh, max_blink_sec, max_yawn_sec):
    all_records = []

    for sess in RAW_SESSIONS:
        df = sess["video"].copy()
        df_hr = sess["hr"]
        df_labels = sess["labels"]
        driver_id = sess["driver_id"]
        session_id = sess["session_id"]

        # Czyszczenie artefaktów (identycznie jak w Twoim skrypcie)
        ear_closed = df["ear_avg"] < ear_thresh
        mar_open = df["mar"] > mar_thresh

        ear_group = (~ear_closed).cumsum()
        mar_group = (~mar_open).cumsum()
        fps = 1.0 / df["timestamp_sec"].diff().mean() if len(df) > 1 else 30.0

        ear_durations = df.groupby(ear_group)["ear_avg"].transform("count") / fps
        df.loc[ear_closed & (ear_durations > max_blink_sec), "ear_avg"] = np.nan

        mar_durations = df.groupby(mar_group)["mar"].transform("count") / fps
        df.loc[mar_open & (mar_durations > max_yawn_sec), "mar"] = np.nan

        max_time = df["timestamp_sec"].max()
        current_start = 0.0

        while current_start + window_size_sec <= max_time:
            current_end = current_start + window_size_sec
            w_df = df[(df["timestamp_sec"] >= current_start) & (df["timestamp_sec"] < current_end)]

            if len(w_df) > 0 and w_df["ear_avg"].isna().mean() <= MAX_MISSING_PCT_PER_WINDOW:
                valid_w = w_df.dropna(subset=["ear_avg", "mar", "head_pitch", "head_yaw"])

                if len(valid_w) > 0 and df_labels is not None and "fatigue_label" in df_labels.columns:
                    w_labels = df_labels[
                        (df_labels["timestamp_sec"] >= current_start) & (df_labels["timestamp_sec"] < current_end)
                    ]
                    if len(w_labels) > 0:
                        kss_raw = w_labels["fatigue_label"].mean()
                        record = {
                            "driver_id": driver_id,
                            "perclos": (valid_w["ear_avg"] < ear_thresh).mean(),
                            "avg_ear": valid_w["ear_avg"].mean(),
                            "std_ear": valid_w["ear_avg"].std() if len(valid_w) > 1 else 0.0,
                            "avg_mar": valid_w["mar"].mean(),
                            "yawn_count": (valid_w["mar"] > mar_thresh).sum(),
                            "std_pitch": valid_w["head_pitch"].std() if len(valid_w) > 1 else 0.0,
                            "std_yaw": valid_w["head_yaw"].std() if len(valid_w) > 1 else 0.0,
                            "target_kss_binary": 1 if kss_raw >= 7.0 else 0,
                        }

                        if df_hr is not None and "timestamp_sec" in df_hr.columns:
                            w_hr = df_hr[
                                (df_hr["timestamp_sec"] >= current_start) & (df_hr["timestamp_sec"] < current_end)
                            ]
                            if len(w_hr) > 0:
                                if "heart_rate_bpm" in w_hr.columns:
                                    record["bpm_mean"] = w_hr["heart_rate_bpm"].mean()
                                if "rr_ms" in w_hr.columns:
                                    rr_vals = w_hr["rr_ms"].dropna()
                                    if len(rr_vals) > 1:
                                        record["rmssd"] = np.sqrt(np.mean(np.diff(rr_vals) ** 2))

                        all_records.append(record)

            current_start += step_size_sec

    if not all_records:
        return None, None

    master_df = pd.DataFrame(all_records)

    # Normalizacja Z-Score per kierowca
    features_to_scale = ["avg_ear", "avg_mar", "std_pitch", "std_yaw"]
    for hr_col in ["bpm_mean", "rmssd"]:
        if hr_col in master_df.columns:
            features_to_scale.append(hr_col)

    for col in features_to_scale:
        master_df[f"{col}_norm"] = master_df.groupby("driver_id")[col].transform(
            lambda x: (x - x.mean()) / (x.std() + 1e-6)
        )

    # Zestaw cech wejściowych do modelu
    feature_cols = ["perclos", "std_ear", "yawn_count"] + [f"{c}_norm" for c in features_to_scale]
    return master_df, feature_cols


def objective(trial):
    # Ciągłe poszukiwanie rozmiaru okna, kroku i progów
    window_size_sec = trial.suggest_float("WINDOW_SIZE_SEC", 15.0, 120.0)
    step_size_sec = trial.suggest_float("STEP_SIZE_SEC", 2.0, 15.0)
    ear_thresh = trial.suggest_float("EAR_THRESHOLD", 0.16, 0.25)
    mar_thresh = trial.suggest_float("MAR_THRESHOLD", 0.40, 0.60)
    max_blink_sec = trial.suggest_float("MAX_BLINK_DURATION_SEC", 1.5, 5.0)
    max_yawn_sec = trial.suggest_float("MAX_YAWN_DURATION_SEC", 5.0, 12.0)

    df, feature_cols = build_dataset_from_params(
        window_size_sec, step_size_sec, ear_thresh, mar_thresh, max_blink_sec, max_yawn_sec
    )
    if df is None or len(df) < 50:
        return 0.0

    X = df[feature_cols]
    y = df["target_kss_binary"]
    groups = df["driver_id"]

    if groups.nunique() < 2 or y.nunique() < 2:
        return 0.0

    logo = LeaveOneGroupOut()
    y_true_all, y_prob_all = [], []
    scale_pos = (y == 0).sum() / max(1, (y == 1).sum())

    # Wpisz tutaj swoje obecne najlepsze hiperparametry XGBoost
    for train_idx, test_idx in logo.split(X, y, groups):
        model = XGBClassifier(
            n_estimators=150,
            max_depth=3,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos,
            random_state=42,
            eval_metric="logloss",
            n_jobs=-1,
        )
        model.fit(X.iloc[train_idx], y.iloc[train_idx])
        probs = model.predict_proba(X.iloc[test_idx])[:, 1]
        y_true_all.extend(y.iloc[test_idx])
        y_prob_all.extend(probs)

    auc = roc_auc_score(y_true_all, y_prob_all)
    print(
        f"Próba #{trial.number:03d} | AUC: {auc:.4f} | "
        f"Win: {window_size_sec:.1f}s, Step: {step_size_sec:.1f}s, "
        f"EAR: {ear_thresh:.3f}, MAR: {mar_thresh:.3f}"
    )
    return auc


if __name__ == "__main__":
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=200)

    print("\n=======================================================")
    print(f" NAJLEPSZY WYNIK ROC-AUC: {study.best_value:.5f}")
    print(" OPTYMALNE PARAMETRY DLA TWOJEGO SKRYPTU:")
    for param, val in study.best_params.items():
        print(f"   {param} = {val:.4f}")
    print("=======================================================")