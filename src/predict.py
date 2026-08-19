import os
import joblib
import numpy as np
import pandas as pd
import shap

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "models")
DATA_DIR = os.path.join(BASE_DIR, "data")

FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]

_model = joblib.load(os.path.join(MODEL_DIR, "crop_model.pkl"))
_scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))
_label_encoder = joblib.load(os.path.join(MODEL_DIR, "label_encoder.pkl"))
_market_df = pd.read_csv(os.path.join(DATA_DIR, "market_data.csv")).set_index("label")

try:
    _explainer = shap.TreeExplainer(_model)
    _shap_type = "tree"
except Exception:
    _background = _scaler.transform(np.zeros((1, len(FEATURES))))
    _explainer = shap.KernelExplainer(_model.predict_proba, _background)
    _shap_type = "kernel"


def _get_shap_values(x_scaled, class_idx):
    if _shap_type == "tree":
        raw = _explainer.shap_values(x_scaled)
        if isinstance(raw, list):
            return raw[class_idx][0]
        return raw[0, :, class_idx]
    else:
        raw = _explainer.shap_values(x_scaled, nsamples=100)
        return raw[class_idx][0]


def recommend(N, P, K, temperature, humidity, ph, rainfall, top_k=3):
    x = pd.DataFrame([[N, P, K, temperature, humidity, ph, rainfall]], columns=FEATURES)
    x_scaled = _scaler.transform(x)

    if not hasattr(_model, "predict_proba"):
        raise ValueError("Model predict_proba support nahi karta.")

    probs = _model.predict_proba(x_scaled)[0]
    top_idx = np.argsort(probs)[::-1][:top_k]

    results = []
    for idx in top_idx:
        crop = _label_encoder.inverse_transform([idx])[0]
        confidence = round(float(probs[idx]) * 100, 1)

        try:
            shap_vals = _get_shap_values(x_scaled, idx)
            drivers = sorted(zip(FEATURES, shap_vals), key=lambda t: abs(t[1]), reverse=True)[:3]
            drivers = [{"feature": f, "impact": round(float(v), 4)} for f, v in drivers]
        except Exception:
            drivers = []

        profit = None
        if crop in _market_df.index:
            m = _market_df.loc[crop]
            profit = {
                "yield_per_ha_tonnes": float(m["yield_per_ha_tonnes"]),
                "price_per_kg_inr": float(m["price_per_kg_inr"]),
                "cost_per_ha_inr": float(m["cost_per_ha_inr"]),
                "revenue_per_ha_inr": float(m["revenue_per_ha_inr"]),
                "profit_per_ha_inr": float(m["profit_per_ha_inr"]),
            }

        results.append({"crop": crop, "confidence": confidence, "drivers": drivers, "profit": profit})

    return results


if __name__ == "__main__":
    for r in recommend(N=90, P=42, K=43, temperature=25, humidity=80, ph=6.5, rainfall=200):
        print(r)