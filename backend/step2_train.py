import pandas as pd
import numpy as np
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, ConfusionMatrixDisplay
)

# ── Paths ─────────────────────────────────────────────────────────────────────
CSV_PATH     = Path(__file__).parent.parent / "data" / "landmarks.csv"
MODEL_DIR    = Path(__file__).parent / "model"
MODEL_PATH   = MODEL_DIR / "proximity_model.pkl"
SCALER_PATH  = MODEL_DIR / "scaler.pkl"
ENCODER_PATH = MODEL_DIR / "label_encoder.pkl"
RESULT_PATH  = MODEL_DIR / "result.txt"

def main():
    print("\n" + "="*55)
    print("  FocusGuard — Model Training")
    print("="*55)

    if not CSV_PATH.exists():
        print(f"\n  [ERROR] CSV not found: {CSV_PATH}")
        print("  Run step1_collect.py first.")
        return

    # ── Load ──────────────────────────────────────────────────────
    print("\n  Loading data...")
    df = pd.read_csv(CSV_PATH)
    print(f"  Total samples : {len(df)}")
    print(f"\n  Class breakdown:")
    for label, count in df["label"].value_counts().items():
        bar = "█" * (count // 2)
        print(f"    {label:20s} {count:4d}  {bar}")

    if len(df) < 20:
        print("\n  [ERROR] Not enough data. Add more photos.")
        return

    X = df.drop("label", axis=1).values
    y = df["label"].values

    # ── Encode + Scale ────────────────────────────────────────────
    le     = LabelEncoder()
    y_enc  = le.fit_transform(y)
    scaler = StandardScaler()
    X_sc   = scaler.fit_transform(X)

    print(f"\n  Labels: {dict(zip(le.classes_, range(len(le.classes_))))}")

    # ── Split ─────────────────────────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X_sc, y_enc, test_size=0.2, random_state=42, stratify=y_enc
    )
    print(f"  Train: {len(X_train)}   Test: {len(X_test)}")

    # ── Train ─────────────────────────────────────────────────────
    print("\n  Training Random Forest...")
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=15,
        min_samples_split=4,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)

    # ── Cross-validation ──────────────────────────────────────────
    cv_scores = cross_val_score(model, X_sc, y_enc, cv=5)
    print(f"  Cross-val accuracy: {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")

    # ── Evaluate ──────────────────────────────────────────────────
    y_pred = model.predict(X_test)
    acc    = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=le.classes_)

    print(f"\n  Test Accuracy: {acc:.4f} ({acc*100:.1f}%)")
    print(f"\n{report}")

    # Confusion matrix
    cm   = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=le.classes_)
    disp.plot(cmap="Blues")
    plt.title("FocusGuard — Proximity Model Confusion Matrix")
    plt.tight_layout()
    cm_path = MODEL_DIR / "confusion_matrix.png"
    plt.savefig(cm_path)
    plt.close()

    # ── Save ──────────────────────────────────────────────────────
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model,  MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    joblib.dump(le,     ENCODER_PATH)

    result_text = (
        f"Accuracy     : {acc*100:.1f}%\n"
        f"CV Score     : {cv_scores.mean():.3f} ± {cv_scores.std():.3f}\n"
        f"Train samples: {len(X_train)}\n"
        f"Test samples : {len(X_test)}\n"
        f"Classes      : {list(le.classes_)}\n\n"
        f"{report}"
    )
    RESULT_PATH.write_text(result_text)

    print("="*55)
    print(f"  Model saved  : {MODEL_PATH}")
    print(f"  Results saved: {RESULT_PATH}")
    print(f"  Confusion matrix: {cm_path}")
    print("="*55)

    if acc < 0.80:
        print("\n  [TIP] Accuracy below 80%. Try:")
        print("  → Add more photos (150+ per class)")
        print("  → Make sure lighting is clear")
        print("  → Ensure your face is fully visible in each photo")

if __name__ == "__main__":
    main()
