"""
FloodSense AI - Model Trainer
Trains a RandomForest + GradientBoosting ensemble classifier.
Saves model, scaler, and feature importance to /model/ directory.
Run this once before starting the server: python train_model.py
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# Project root so `data.generate_training_data` imports when the CSV is missing
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data.generate_training_data import generate_dataset

MODEL_DIR = os.path.join(os.path.dirname(__file__), 'model')
os.makedirs(MODEL_DIR, exist_ok=True)

LABEL_NAMES = {0: 'Safe', 1: 'Flood', 2: 'Landslide', 3: 'Flood + Landslide'}
FEATURES = ['rain_raw', 'soil_raw', 'water_dist_cm',
            'temperature_c', 'humidity_pct', 'water_rise_velocity']


def train():
    print("=" * 60)
    print("  FloodSense AI - Model Training")
    print("=" * 60)

    # --- Generate / load data ---
    data_path = os.path.join(os.path.dirname(__file__), 'data', 'training_data.csv')
    if os.path.exists(data_path):
        print(f"[1/6] Loading existing dataset from {data_path}")
        df = pd.read_csv(data_path)
    else:
        print("[1/6] Generating training dataset (5000 samples)...")
        df = generate_dataset(5000)
        df.to_csv(data_path, index=False)

    print(f"      Dataset: {len(df)} samples, {df['label'].nunique()} classes")
    for k, v in df['label'].value_counts().sort_index().items():
        print(f"      Class {k} ({LABEL_NAMES[k]}): {v} samples")

    # --- Features & labels ---
    X = df[FEATURES].values
    y = df['label'].values.astype(int)

    # --- Scale ---
    print("\n[2/6] Scaling features...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # --- Split ---
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"      Train: {len(X_train)}  |  Test: {len(X_test)}")

    # --- Build ensemble ---
    print("\n[3/6] Training ensemble (RandomForest + GradientBoosting)...")
    rf = RandomForestClassifier(
        n_estimators=200, max_depth=12, min_samples_split=4,
        min_samples_leaf=2, n_jobs=-1, random_state=42
    )
    gb = GradientBoostingClassifier(
        n_estimators=150, max_depth=6, learning_rate=0.08,
        subsample=0.85, random_state=42
    )
    ensemble = VotingClassifier(
        estimators=[('rf', rf), ('gb', gb)],
        voting='soft', weights=[2, 1]
    )
    ensemble.fit(X_train, y_train)
    print("      Training complete.")

    # --- Evaluate ---
    print("\n[4/6] Evaluating model...")
    y_pred = ensemble.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"      Test Accuracy: {acc*100:.2f}%")
    print("\n      Classification Report:")
    print(classification_report(y_test, y_pred,
          target_names=[LABEL_NAMES[i] for i in range(4)], digits=3))

    cv_scores = cross_val_score(ensemble, X_scaled, y, cv=5, n_jobs=-1)
    print(f"      5-Fold CV Accuracy: {cv_scores.mean()*100:.2f}% ± {cv_scores.std()*100:.2f}%")

    # --- Feature importance (from RF sub-model) ---
    print("\n[5/6] Computing feature importance...")
    rf_fitted = ensemble.estimators_[0]
    fi = rf_fitted.feature_importances_
    fi_dict = {FEATURES[i]: float(round(fi[i], 4)) for i in range(len(FEATURES))}
    print("      Feature importances:")
    for f, v in sorted(fi_dict.items(), key=lambda x: -x[1]):
        bar = '█' * int(v * 40)
        print(f"        {f:<25} {bar} {v:.4f}")

    # --- Save artefacts ---
    print("\n[6/6] Saving model artefacts to /model/...")
    joblib.dump(ensemble, os.path.join(MODEL_DIR, 'flood_model.pkl'))
    joblib.dump(scaler,   os.path.join(MODEL_DIR, 'scaler.pkl'))

    meta = {
        'accuracy': round(acc * 100, 2),
        'cv_mean':  round(cv_scores.mean() * 100, 2),
        'cv_std':   round(cv_scores.std()  * 100, 2),
        'features': FEATURES,
        'labels':   LABEL_NAMES,
        'n_train':  len(X_train),
        'n_test':   len(X_test),
        'feature_importance': fi_dict,
        'confusion_matrix': confusion_matrix(y_test, y_pred).tolist()
    }
    with open(os.path.join(MODEL_DIR, 'metadata.json'), 'w') as f:
        json.dump(meta, f, indent=2)

    print(f"\n  ✅  Model saved  →  model/flood_model.pkl")
    print(f"  ✅  Scaler saved →  model/scaler.pkl")
    print(f"  ✅  Metadata     →  model/metadata.json")
    print("=" * 60)
    print(f"  FINAL ACCURACY: {acc*100:.2f}%")
    print("=" * 60)
    return acc


if __name__ == '__main__':
    train()