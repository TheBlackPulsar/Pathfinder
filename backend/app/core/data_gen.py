import pandas as pd
import numpy as np
import random
import os

def run_data_generation(n_parts=5, suppliers_per_part=1000):
    total_rows = n_parts * suppliers_per_part

    current_dir = os.path.dirname(os.path.abspath(__file__))
    base_path = os.path.abspath(os.path.join(current_dir, "..", ".."))

    # Path to Sourcefiles
    names_path = os.path.join(base_path, "supplier_name.csv")
    cities_path = os.path.join(base_path, "worldcities", "worldcities.csv")
    gpi_path = os.path.join(base_path, "global_peace_index_2023.csv")
    output_path = os.path.join(base_path, "supply_chain_data.csv")

    # Materials
    part_names = ["screw", "case", "board", "seal", "fan"]

    # Load data and import names
    if not all(os.path.exists(p) for p in [names_path, cities_path, gpi_path]):
        raise FileNotFoundError("Checke deine Pfade: Eine der CSV-Dateien fehlt!")

    with open(names_path, 'r', encoding='utf-8') as f:
        all_names = [line.strip() for line in f if line.strip() and line.strip().lower() != "supplier_name"]

    # GPI to country risk mapping
    gpi_df = pd.read_csv(gpi_path)
    gpi_df['Country_Match'] = gpi_df['Country'].str.strip().str.lower()
    gpi_clean = gpi_df.groupby('Country_Match')['Overall Scores'].mean().reset_index()
    
    # Special cases
    gpi_clean.loc[gpi_clean['Overall Scores'] <= 0.1, 'Overall Scores'] = 5.0
    gpi_clean['country_risk'] = np.clip(np.round((gpi_clean['Overall Scores'] - 1) / 4, 4), 0, 1)

    # City and country mapping
    cities_df = pd.read_csv(cities_path, usecols=['city', 'country', 'lat', 'lng'])
    country_mapping = {
        "united states": "united states of america", 
        "korea, south": "south korea",
        "korea, north": "north korea", 
        "russia": "russian federation",
        "congo (kinshasa)": "democratic republic of the congo"
    }
    cities_df['Country_Match'] = cities_df['country'].str.strip().str.lower().replace(country_mapping)
    
    # Random coords sample
    coords_sample = cities_df.sample(n=total_rows, replace=True).reset_index(drop=True)

    # Main generation loop
    weights = {'price': 0.3, 'reliability': 0.45, 'lead_time': 0.1, 'country_risk': 0.35}
    data = []

    for i in range(total_rows):
        part_id = (i // suppliers_per_part)
        current_part_name = part_names[part_id]
        price = np.random.uniform(50, 1000)
        reliability = np.random.uniform(0.65, 0.99)
        lead_time = np.random.randint(3, 60)
        
        # City/Country
        current_geo = coords_sample.iloc[i]
        country_match_val = current_geo['Country_Match']
        
        # Risk-Match
        risk_row = gpi_clean[gpi_clean['Country_Match'] == country_match_val]
        c_risk = risk_row['country_risk'].values[0] if not risk_row.empty else 0.275
        
        discount_percent = np.clip(0.05 + (c_risk * 0.1) - (reliability - 0.65) * 0.1 + np.random.uniform(-0.02, 0.05), 0.02, 0.15)
        discount_threshold = random.choice([500, 1000, 1500, 2500, 5000])

        # Scores
        norm_score = (reliability * weights['reliability']) + \
                     ((1 - (price/1000)) * weights['price']) + \
                     ((1 - c_risk) * weights['country_risk']) + \
                     ((1 - (lead_time/60)) * weights['lead_time'])

        data.append({
            "part_id": part_id + 1,
            "part_name": current_part_name,
            "supplier_name": np.random.choice(all_names),
            "price": round(price, 2),
            "reliability": round(reliability, 2),
            "lead_time_days": lead_time,
            "country_risk": round(c_risk, 4),
            "co2_per_unit": round(np.random.uniform(2, 50), 2),
            "norm_system": np.random.choice(["ISO_Metric", "ANSI_Imperial"], p=[0.7, 0.3]),
            "tech_stack": np.random.choice(["SAP", "Oracle", "Modern_Cloud", "Legacy_Excel"], p=[0.4, 0.2, 0.3, 0.1]),
            "city": current_geo['city'],
            "country": current_geo['country'],
            "lat": current_geo['lat'],
            "lng": current_geo['lng'],
            "is_good_supplier": 1 if norm_score > 0.48 else 0,
            "discount_threshold": discount_threshold,
            "discount_percent": round(discount_percent, 4)
        })

    # Shuffle and save
    df = pd.DataFrame(data)
    df = df.sample(frac=1).reset_index(drop=True)
    df.to_csv(output_path, index=False, encoding='utf-8')
    return f"Erfolg: {len(df)} Zeilen mit echten Namen aus CSV generiert."

if __name__ == "__main__":
    try:
        print(run_data_generation())
    except Exception as e:
        print(f"Fehler: {e}")