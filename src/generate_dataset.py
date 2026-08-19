"""
generate_market_data.py
Creates illustrative yield/price/cost data per crop for profit estimation.
"""
import pandas as pd
import os

MARKET_DATA = {
    "rice":        {"yield_per_ha": 2.7, "price_per_kg": 21, "cost_per_ha": 35000},
    "maize":       {"yield_per_ha": 2.9, "price_per_kg": 19, "cost_per_ha": 25000},
    "chickpea":    {"yield_per_ha": 1.0, "price_per_kg": 55, "cost_per_ha": 20000},
    "kidneybeans": {"yield_per_ha": 1.3, "price_per_kg": 65, "cost_per_ha": 28000},
    "pigeonpeas":  {"yield_per_ha": 0.9, "price_per_kg": 68, "cost_per_ha": 22000},
    "mothbeans":   {"yield_per_ha": 0.5, "price_per_kg": 60, "cost_per_ha": 15000},
    "mungbean":    {"yield_per_ha": 0.6, "price_per_kg": 72, "cost_per_ha": 18000},
    "blackgram":   {"yield_per_ha": 0.7, "price_per_kg": 65, "cost_per_ha": 18000},
    "lentil":      {"yield_per_ha": 0.9, "price_per_kg": 58, "cost_per_ha": 19000},
    "pomegranate": {"yield_per_ha": 8.0, "price_per_kg": 65, "cost_per_ha": 180000},
    "banana":      {"yield_per_ha": 35.0,"price_per_kg": 12, "cost_per_ha": 150000},
    "mango":       {"yield_per_ha": 7.0, "price_per_kg": 30, "cost_per_ha": 90000},
    "grapes":      {"yield_per_ha": 20.0,"price_per_kg": 35, "cost_per_ha": 220000},
    "watermelon":  {"yield_per_ha": 22.0,"price_per_kg": 8,  "cost_per_ha": 45000},
    "muskmelon":   {"yield_per_ha": 12.0,"price_per_kg": 15, "cost_per_ha": 40000},
    "apple":       {"yield_per_ha": 12.0,"price_per_kg": 60, "cost_per_ha": 200000},
    "orange":      {"yield_per_ha": 10.0,"price_per_kg": 25, "cost_per_ha": 80000},
    "papaya":      {"yield_per_ha": 40.0,"price_per_kg": 10, "cost_per_ha": 90000},
    "coconut":     {"yield_per_ha": 9.0, "price_per_kg": 22, "cost_per_ha": 60000},
    "cotton":      {"yield_per_ha": 0.5, "price_per_kg": 65, "cost_per_ha": 40000},
    "jute":        {"yield_per_ha": 2.3, "price_per_kg": 45, "cost_per_ha": 30000},
    "coffee":      {"yield_per_ha": 0.9, "price_per_kg": 220,"cost_per_ha": 120000},
}

rows = []
for crop, d in MARKET_DATA.items():
    revenue = d["yield_per_ha"] * 1000 * d["price_per_kg"]
    profit = revenue - d["cost_per_ha"]
    rows.append({
        "label": crop,
        "yield_per_ha_tonnes": d["yield_per_ha"],
        "price_per_kg_inr": d["price_per_kg"],
        "cost_per_ha_inr": d["cost_per_ha"],
        "revenue_per_ha_inr": round(revenue, 0),
        "profit_per_ha_inr": round(profit, 0),
    })

df = pd.DataFrame(rows)
out_path = os.path.join(os.path.dirname(__file__), "..", "data", "market_data.csv")
os.makedirs(os.path.dirname(out_path), exist_ok=True)
df.to_csv(out_path, index=False)
print(f"Saved market data for {len(df)} crops -> {out_path}")