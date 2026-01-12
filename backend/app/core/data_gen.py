import pandas as pd
import numpy as np

def run_data_generation(n_parts=5, suppliers_per_part=1000):
    data = []
    weights = {
        'price': -0.3,
        'reliability': 0.45,
        'lead_time': -0.1,
        'country_risk': -0.35,
        'co2': -0.1
    }

    for p_id in range(1, n_parts + 1):
        for _ in range(suppliers_per_part):
            price = np.random.uniform(50, 1000)
            reliability = np.random.uniform(0.65, 0.99)
            lead_time = np.random.randint(3, 60)
            c_risk = np.random.choice([0.05, 0.15, 0.4, 0.9], p=[0.3, 0.3, 0.3, 0.1])
            co2 = np.random.uniform(2, 50)
            
            norm_score = (reliability * weights['reliability']) + \
                         ((1 - (price/1000)) * abs(weights['price'])) + \
                         ((1 - (c_risk)) * abs(weights['country_risk'])) + \
                         ((1 - (lead_time/60)) * abs(weights['lead_time']))
            
            is_good = 1 if norm_score > 0.48 else 0
            
            data.append({
                "part_id": p_id,
                "supplier_name": f"Supplier_{np.random.randint(1000, 9999)}",
                "price": round(price, 2),
                "reliability": round(reliability, 2),
                "lead_time_days": lead_time,
                "country_risk": c_risk,
                "co2_per_unit": round(co2, 2),
                "norm_system": np.random.choice(["ISO_Metric", "ANSI_Imperial"], p=[0.7, 0.3]),
                "tech_stack": np.random.choice(["SAP", "Oracle", "Modern_Cloud", "Legacy_Excel"], p=[0.4, 0.2, 0.3, 0.1]),
                "is_good_supplier": is_good
            })
    
    df = pd.DataFrame(data)
    # Wichtig: Pfad relativ zur Ausführung
    df.to_csv("supply_chain_data.csv", index=False)
    return f"{len(df)} Zeilen generiert."