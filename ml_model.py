# ============================================================
# BUILDING OCCUPANCY ENERGY ANALYTICS — ML PIPELINE
# Trains 2 models:
#   1. Occupancy Classifier  (will a person be present?)
#   2. Power Forecaster      (how much power next interval?)
# ============================================================

import os
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, classification_report,
                             mean_absolute_error, mean_squared_error, r2_score)

CSV_FILE  = "thingspeak_data.csv"
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

# ============================================================
# 1. LOAD DATA (real CSV or synthetic fallback)
# ============================================================
def load_or_generate():
    if os.path.exists(CSV_FILE):
        try:
            df = pd.read_csv(CSV_FILE)
            if len(df) >= 50:
                print(f"✅ Loaded {len(df)} real rows from {CSV_FILE}")
                return df
            else:
                print(f"⚠️ Only {len(df)} rows — using synthetic")
        except Exception as e:
            print(f"⚠️ Could not read CSV ({e}) — using synthetic")
    else:
        print("⚠️ No CSV file — using synthetic data")

    return generate_synthetic()

def generate_synthetic():
    print("🧪 Generating synthetic dataset (2000 rows)...")
    np.random.seed(42)
    n = 2000

    hours = np.tile(np.arange(24), n // 24 + 1)[:n]
    hour_of_day = hours % 24

    # Occupancy: high 9am–6pm
    occ_prob = np.where((hour_of_day >= 9) & (hour_of_day <= 18), 0.85, 0.10)
    occupancy = (np.random.rand(n) < occ_prob).astype(int)

    temperature = 25 + 5 * np.sin(2 * np.pi * hour_of_day / 24) + np.random.randn(n)
    humidity    = 60 - 15 * np.sin(2 * np.pi * hour_of_day / 24) + np.random.randn(n) * 3

    # LDR: low at night, high in day
    ldr = np.where((hour_of_day >= 6) & (hour_of_day <= 18),
                   np.random.randint(2000, 4000, n),
                   np.random.randint(200, 1500, n))

    # Power: base + occupancy-driven
    power = 50 + occupancy * (100 + 30 * np.random.rand(n)) + np.random.randn(n) * 10
    power = np.clip(power, 0, None)

    df = pd.DataFrame({
        "created_at": pd.date_range("2025-01-01", periods=n, freq="20s"),
        "field1": occupancy,
        "field2": temperature,
        "field3": humidity,
        "field4": ldr,
        "field5": 230 + np.random.randn(n),
        "field6": power / 230,
        "field7": power,
        "field8": np.cumsum(power) / 3600000.0,
    })
    return df

# ============================================================
# 2. PREPROCESS
# ============================================================
def preprocess(df):
    df = df.copy()
    df.columns = [c.lower() for c in df.columns]

    if "created_at" in df.columns:
        df["created_at"] = pd.to_datetime(df["created_at"], errors="coerce")
    else:
        df["created_at"] = pd.date_range("2025-01-01", periods=len(df), freq="20s")

    df = df.dropna(subset=["created_at"])
    df["hour"]      = df["created_at"].dt.hour
    df["dayofweek"] = df["created_at"].dt.dayofweek

    # Rename ThingSpeak fields → semantic names
    df = df.rename(columns={
        "field1": "occupancy",
        "field2": "temperature",
        "field3": "humidity",
        "field4": "ldr",
        "field5": "voltage1",
        "field6": "current1",
        "field7": "power",
        "field8": "energy_kwh",
    })

    # Make sure all needed columns exist
    needed = ["occupancy","temperature","humidity","ldr","power"]
    for col in needed:
        if col not in df.columns:
            df[col] = 0
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["occupancy", "power"])
    df["occupancy"] = (df["occupancy"] > 0.5).astype(int)

    # Lag & rolling features
    df["occ_lag1"]    = df["occupancy"].shift(1)
    df["power_lag1"]  = df["power"].shift(1)
    df["power_lag2"]  = df["power"].shift(2)
    df["power_roll3"] = df["power"].rolling(3).mean()

    df = df.dropna().reset_index(drop=True)
    print(f"✅ Preprocessed shape: {df.shape}")
    return df

# ============================================================
# 3. TRAIN OCCUPANCY CLASSIFIER
# ============================================================
def train_occupancy(df):
    features = ["hour","dayofweek","temperature","humidity","ldr",
                "power_lag1","occ_lag1"]
    X = df[features]
    y = df["occupancy"]

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    model = RandomForestClassifier(n_estimators=150, random_state=42)
    model.fit(X_tr, y_tr)
    pred = model.predict(X_te)

    acc = accuracy_score(y_te, pred)
    print("\n" + "="*50)
    print("  OCCUPANCY PREDICTION MODEL")
    print("="*50)
    print(f"  Accuracy : {acc*100:.2f}%")
    print("\nClassification report:")
    print(classification_report(y_te, pred, zero_division=0))

    imp = pd.Series(model.feature_importances_, index=features)\
            .sort_values(ascending=False)
    print("Feature importance:")
    print(imp.to_string())

    joblib.dump(model,    f"{MODEL_DIR}/occupancy_model.pkl")
    joblib.dump(features, f"{MODEL_DIR}/occupancy_features.pkl")
    return acc

# ============================================================
# 4. TRAIN POWER FORECASTER
# ============================================================
def train_power(df):
    features = ["hour","dayofweek","temperature","humidity","ldr",
                "occupancy","power_lag1","power_lag2","power_roll3"]
    X = df[features]
    y = df["power"]

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=42)

    model = RandomForestRegressor(n_estimators=150, random_state=42)
    model.fit(X_tr, y_tr)
    pred = model.predict(X_te)

    mae  = mean_absolute_error(y_te, pred)
    rmse = np.sqrt(mean_squared_error(y_te, pred))
    r2   = r2_score(y_te, pred)

    print("\n" + "="*50)
    print("  POWER FORECAST MODEL")
    print("="*50)
    print(f"  MAE  : {mae:.2f} W")
    print(f"  RMSE : {rmse:.2f} W")
    print(f"  R²   : {r2:.4f}")

    imp = pd.Series(model.feature_importances_, index=features)\
            .sort_values(ascending=False)
    print("Feature importance:")
    print(imp.to_string())

    joblib.dump(model,    f"{MODEL_DIR}/power_model.pkl")
    joblib.dump(features, f"{MODEL_DIR}/power_features.pkl")
    return mae, rmse, r2

# ============================================================
# 5. MAIN
# ============================================================
if __name__ == "__main__":
    print("="*60)
    print("  BUILDING OCCUPANCY ENERGY ANALYTICS — ML TRAINING")
    print("="*60)

    raw = load_or_generate()
    df  = preprocess(raw)

    acc = train_occupancy(df)
    mae, rmse, r2 = train_power(df)

    print("\n" + "="*60)
    print("  ✅ TRAINING COMPLETE")
    print("="*60)
    print(f"  Occupancy accuracy : {acc*100:.2f}%")
    print(f"  Power MAE          : {mae:.2f} W")
    print(f"  Power RMSE         : {rmse:.2f} W")
    print(f"  Power R²           : {r2:.4f}")
    print(f"\n  Models saved in: ./{MODEL_DIR}/")
    print("     • occupancy_model.pkl")
    print("     • power_model.pkl")
    print("="*60) 