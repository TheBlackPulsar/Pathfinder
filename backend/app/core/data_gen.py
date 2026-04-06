import pandas as pd
import numpy as np
import random
import os

def generate_company_name():
    regions = [
        # Deutschland
        (["Müller", "Schneider", "Weber", "Krause", "Becker", "Hoffmann"],
         ["Maschinenbau", "Technik", "Industrie", "Logistik", "Systeme"],
         ["GmbH", "AG"]),
        
        # USA
        (["Blue", "Iron", "Silver", "Golden", "Liberty", "Pioneer"],
         ["Technologies", "Systems", "Industries", "Solutions", "Logistics"],
         ["Inc.", "Corp."]),
        
        # Frankreich
        (["Groupe", "Société", "Nouvelle", "Compagnie"],
         ["Industrielle", "Technologique", "Logistique"],
         ["S.A.", "SAS"]),
        
        # Japan
        (["Takeda", "Mitsui", "Hoshino", "Kawasaki", "Fujita"],
         ["Industrial", "Manufacturing", "Tech"],
         ["Co., Ltd.", "KK"]),
        
        # Niederlande
        (["Van", "De", "Royal", "Holland"],
         ["Logistics", "Systems", "Industries"],
         ["B.V."]),
        
        # Global neutral
        (["Global", "Prime", "Apex", "Nova", "Vertex", "Quantum"],
         ["Solutions", "Industries", "Technologies", "Group"],
         ["Ltd.", "International"])
    ]

    prefix, core, suffix = random.choice(regions)
    structure = random.choice(["simple", "founder"])

    if structure == "simple":
        return f"{random.choice(prefix)} {random.choice(core)} {random.choice(suffix)}"
    else:
        return f"{random.choice(prefix)} & {random.choice(prefix)} {random.choice(core)} {random.choice(suffix)}"

def run_data_generation(n_parts=5, suppliers_per_part=1000):
    data = []
    
    weights = {
        'price': -0.3,
        'reliability': 0.45,
        'lead_time': -0.1,
        'country_risk': -0.35,
        'co2': -0.1
    }

    # 1. Daten generieren
    for p_id in range(1, n_parts + 1):
        for _ in range(suppliers_per_part):
            price = np.random.uniform(50, 1000)
            reliability = np.random.uniform(0.65, 0.99)
            lead_time = np.random.randint(3, 60)
            c_risk = np.random.choice([0.05, 0.15, 0.4, 0.9], p=[0.3, 0.3, 0.3, 0.1])
            co2 = np.random.uniform(2, 50)
            
            base_discount = 0.05 + (c_risk * 0.1) 
            reliability_penalty = (reliability - 0.65) * 0.1 
            
            discount_percent = np.clip(base_discount - reliability_penalty + np.random.uniform(-0.02, 0.05), 0.02, 0.15)
            discount_threshold = random.choice([500, 1000, 1500, 2500, 5000])
            
            # Scoring
            norm_score = (reliability * weights['reliability']) + \
                         ((1 - (price/1000)) * abs(weights['price'])) + \
                         ((1 - (c_risk)) * abs(weights['country_risk'])) + \
                         ((1 - (lead_time/60)) * abs(weights['lead_time']))
            
            is_good = 1 if norm_score > 0.48 else 0
            
            data.append({
                "part_id": p_id,
                "supplier_name": generate_company_name(),
                "price": round(price, 2),
                "reliability": round(reliability, 2),
                "lead_time_days": lead_time,
                "country_risk": c_risk,
                "co2_per_unit": round(co2, 2),
                "norm_system": np.random.choice(["ISO_Metric", "ANSI_Imperial"], p=[0.7, 0.3]),
                "tech_stack": np.random.choice(["SAP", "Oracle", "Modern_Cloud", "Legacy_Excel"], p=[0.4, 0.2, 0.3, 0.1]),
                "is_good_supplier": is_good,
                "discount_threshold": discount_threshold,
                "discount_percent": round(discount_percent, 4) 
            })
    
    df = pd.DataFrame(data)

    # 2. Dynamisches Hinzufügen der Koordinaten aus der worldcities.csv
    cities_path = r"E:\Pathlight\backend\worldcities\worldcities.csv"
    
    if os.path.exists(cities_path):
        # Nur benötigte Spalten laden, um Speicher zu sparen
        cities_df = pd.read_csv(cities_path, usecols=['lat', 'lng'])
        
        # Zufällige Stichprobe ziehen (so groß wie unser aktuelles df)
        # replace=True erlaubt mehrfaches Ziehen, falls worldcities weniger Zeilen hat als generiert werden
        coords_sample = cities_df.sample(n=len(df), replace=True).reset_index(drop=True)
        
        df['lat'] = coords_sample['lat']
        df['lng'] = coords_sample['lng']
    else:
        print(f"Warnung: {cities_path} nicht gefunden. CSV wird ohne Koordinaten gespeichert.")

    # 3. Speichern der CSV
    output_path = r"E:\Pathlight\backend\supply_chain_data.csv"
    df.to_csv(output_path, index=False)

    return f"{len(df)} Zeilen generiert und unter {output_path} gespeichert."

# Ausführung
if __name__ == "__main__":
    result = run_data_generation(n_parts=5, suppliers_per_part=1000)
    print(result)