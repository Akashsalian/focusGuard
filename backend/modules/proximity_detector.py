import numpy as np
import joblib
from pathlib import Path

MODEL_DIR    = Path(__file__).parent.parent / "model"
MODEL_PATH   = MODEL_DIR / "proximity_model.pkl"
SCALER_PATH  = MODEL_DIR / "scaler.pkl"
ENCODER_PATH = MODEL_DIR / "label_encoder.pkl"


class ProximityDetector:
    def __init__(self):
        self.ready = False
        self._load()

    def _load(self):
        if not MODEL_PATH.exists():
            print("[ProximityDetector] No model found — run step2_train.py first.")
            return
        try:
            self.model   = joblib.load(MODEL_PATH)
            self.scaler  = joblib.load(SCALER_PATH)
            self.encoder = joblib.load(ENCODER_PATH)
            self.n_features = self.scaler.n_features_in_
            self.ready   = True
            print(f"[ProximityDetector] Model loaded. Classes: {list(self.encoder.classes_)}")
        except Exception as e:
            print(f"[ProximityDetector] Load error: {e}")

    def predict(self, landmarks_list) -> dict:
        """
        landmarks_list: flat list of landmark objects with .x .y .z
        """
        if not self.ready:
            return self._result("unknown", 0.0)
        if landmarks_list is None:
            return self._result("no_face", 0.0)

        coords = []
        for lm in landmarks_list:
            coords.extend([lm.x, lm.y, lm.z])

        # Pad or trim to match training feature count
        expected = self.n_features
        if len(coords) < expected:
            coords += [0.0] * (expected - len(coords))
        elif len(coords) > expected:
            coords = coords[:expected]

        X    = np.array(coords).reshape(1, -1)
        X_sc = self.scaler.transform(X)
        pred = self.model.predict(X_sc)[0]
        prob = self.model.predict_proba(X_sc)[0]
        label = self.encoder.inverse_transform([pred])[0]
        conf  = float(np.max(prob))

        return self._result(label, conf)

    def _result(self, label, confidence):
        warning = label == "too_close"
        messages = {
            "too_close":       "⚠️ You are too close to the screen! Move back.",
            "normal_distance": "✅ Good distance.",
            "no_face":         "No face detected.",
            "unknown":         "Model not ready — run step2_train.py",
        }
        return {
            "label":      label,
            "confidence": round(confidence, 3),
            "warning":    warning,
            "message":    messages.get(label, ""),
        }