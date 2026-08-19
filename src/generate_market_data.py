"""
generate_market_data.py
Creates data/market_data.csv with yield, price, cost, revenue and profit
estimates per crop (per hectare), used by predict.py for profit estimation.
"""
import os
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
os.makedirs(DATA_DIR, exist_ok=True)

# label = crop names as used in the Crop Recommendation dataset (Kaggle "Crop_recommendation.csv")
# yield_per_ha_tonnes, price_per_kg_inr, cost_per_ha_inr are rough India-average estimates
market_data = [
    {"label": "rice",        "yield_per_ha_tonnes": 3.5, "price_per_kg_inr": 20, "cost_per_ha_inr": 35000},
    {"label": "maize",       "yield_per_ha_tonnes": 3.0, "price_per_kg_inr": 18, "cost_per_ha_inr": 25000},
    {"label": "chickpea",    "yield_per_ha_tonnes": 1.2, "price_per_kg_inr": 55, "cost_per_ha_inr": 20000},
    {"label": "kidneybeans", "yield_per_ha_tonnes": 1.5, "price_per_kg_inr": 60, "cost_per_ha_inr": 22000},
    {"label": "pigeonpeas",  "yield_per_ha_tonnes": 1.0, "price_per_kg_inr": 65, "cost_per_ha_inr": 18000},
    {"label": "mothbeans",   "yield_per_ha_tonnes": 0.6, "price_per_kg_inr": 50, "cost_per_ha_inr": 12000},
    {"label": "mungbean",    "yield_per_ha_tonnes": 0.8, "price_per_kg_inr": 70, "cost_per_ha_inr": 15000},
    {"label": "blackgram",   "yield_per_ha_tonnes": 0.9, "price_per_kg_inr": 65, "cost_per_ha_inr": 16000},
    {"label": "lentil",      "yield_per_ha_tonnes": 1.1, "price_per_kg_inr": 60, "cost_per_ha_inr": 18000},
    {"label": "pomegranate", "yield_per_ha_tonnes": 10.0, "price_per_kg_inr": 80, "cost_per_ha_inr": 150000},
    {"label": "banana",      "yield_per_ha_tonnes": 35.0, "price_per_kg_inr": 15, "cost_per_ha_inr": 120000},
    {"label": "mango",       "yield_per_ha_tonnes": 8.0, "price_per_kg_inr": 40, "cost_per_ha_inr": 100000},
    {"label": "grapes",      "yield_per_ha_tonnes": 20.0, "price_per_kg_inr": 35, "cost_per_ha_inr": 200000},
    {"label": "watermelon",  "yield_per_ha_tonnes": 25.0, "price_per_kg_inr": 8,  "cost_per_ha_inr": 60000},
    {"label": "muskmelon",   "yield_per_ha_tonnes": 15.0, "price_per_kg_inr": 12, "cost_per_ha_inr": 55000},
    {"label": "apple",       "yield_per_ha_tonnes": 12.0, "price_per_kg_inr": 60, "cost_per_ha_inr": 180000},
    {"label": "orange",      "yield_per_ha_tonnes": 15.0, "price_per_kg_inr": 25, "cost_per_ha_inr": 90000},
    {"label": "papaya",      "yield_per_ha_tonnes": 40.0, "price_per_kg_inr": 12, "cost_per_ha_inr": 80000},
    {"label": "coconut",     "yield_per_ha_tonnes": 10.0, "price_per_kg_inr": 25, "cost_per_ha_inr": 60000},
    {"label": "cotton",      "yield_per_ha_tonnes": 1.8, "price_per_kg_inr": 65, "cost_per_ha_inr": 40000},
    {"label": "jute",        "yield_per_ha_tonnes": 2.5, "price_per_kg_inr": 45, "cost_per_ha_inr": 30000},
    {"label": "coffee",      "yield_per_ha_tonnes": 1.0, "price_per_kg_inr": 250, "cost_per_ha_inr": 90000},
]

df = pd.DataFrame(market_data)
df["revenue_per_ha_inr"] = df["yield_per_ha_tonnes"] * 1000 * df["price_per_kg_inr"]
df["profit_per_ha_inr"] = df["revenue_per_ha_inr"] - df["cost_per_ha_inr"]

out_path = os.path.join(DATA_DIR, "market_data.csv")
df.to_csv(out_path, index=False)
print(f"Saved {len(df)} crop market records to {out_path}")