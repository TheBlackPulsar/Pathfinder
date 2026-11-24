import os
import random

import numpy as np
import pandas as pd

from app.core.supply_chain.paths import backend_root


def run_data_generation(n_parts=5, suppliers_per_part=1000, progress_callback=None):
    """Generate the synthetic supplier dataset and write ``supply_chain_data.csv``.

    Supplier names, locations and country risk come from real source files in
    the backend folder; prices, reliability, lead times, CO2 and discounts are
    random.

    Args:
        n_parts: Number of parts. Must not exceed the five built-in part names.
        suppliers_per_part: Number of supplier rows generated per part.
        progress_callback: Optional ``callback(percent, message)`` for the UI.

    Returns:
        A short status message with the number of generated rows.

    Raises:
        FileNotFoundError: If the names, cities or peace index CSV is missing.
    """
    def _progress(percent, message):
        if progress_callback:
            progress_callback(int(percent), message)

    _progress(2, "Initializing dataset generation")
    total_rows = n_parts * suppliers_per_part

    base_path = str(backend_root())

    names_path = os.path.join(base_path, "supplier_name.csv")
    cities_path = os.path.join(base_path, "worldcities", "worldcities.csv")
    gpi_path = os.path.join(base_path, "global_peace_index_2023.csv")
    output_path = os.path.join(base_path, "supply_chain_data.csv")

    part_names = ["screw", "case", "board", "seal", "fan"]

    if not all(os.path.exists(p) for p in [names_path, cities_path, gpi_path]):
        raise FileNotFoundError("Checke deine Pfade: Eine der CSV-Dateien fehlt!")

    _progress(8, "Loading supplier names")
    with open(names_path, 'r', encoding='utf-8') as f:
        all_names = [line.strip() for line in f if line.strip() and line.strip().lower() != "supplier_name"]

    _progress(18, "Preparing country risk source data")
    gpi_df = pd.read_csv(gpi_path)
    gpi_df['Country_Match'] = gpi_df['Country'].str.strip().str.lower()
    gpi_clean = gpi_df.groupby('Country_Match')['Overall Scores'].mean().reset_index()

    # A peace index near 0 marks missing data, not a perfectly safe country; treat it as maximum risk.
    gpi_clean.loc[gpi_clean['Overall Scores'] <= 0.1, 'Overall Scores'] = 5.0
    gpi_clean['country_risk'] = np.clip(np.round((gpi_clean['Overall Scores'] - 1) / 4, 4), 0, 1)

    _progress(28, "Sampling supplier geolocations")
    cities_df = pd.read_csv(cities_path, usecols=['city', 'country', 'lat', 'lng'])
    country_mapping = {
        "united states": "united states of america",
        "korea, south": "south korea",
        "korea, north": "north korea",
        "russia": "russian federation",
        "congo (kinshasa)": "democratic republic of the congo"
    }
    cities_df['Country_Match'] = cities_df['country'].str.strip().str.lower().replace(country_mapping)

    coords_sample = cities_df.sample(n=total_rows, replace=True).reset_index(drop=True)

    data = []

    for i in range(total_rows):
        part_id = (i // suppliers_per_part)
        current_part_name = part_names[part_id]
        price = np.random.uniform(50, 1000)
        reliability = np.random.uniform(0.65, 0.99)
        lead_time = np.random.randint(3, 60)

        current_geo = coords_sample.iloc[i]
        country_match_val = current_geo['Country_Match']

        # Countries without a peace index entry get the average risk instead of being dropped.
        risk_row = gpi_clean[gpi_clean['Country_Match'] == country_match_val]
        c_risk = risk_row['country_risk'].values[0] if not risk_row.empty else 0.275

        discount_percent = np.clip(0.05 + (c_risk * 0.1) - (reliability - 0.65) * 0.1 + np.random.uniform(-0.02, 0.05), 0.02, 0.15)
        discount_threshold = random.choice([500, 1000, 1500, 2500, 5000])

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
            "discount_threshold": discount_threshold,
            "discount_percent": round(discount_percent, 4)
        })

        if i % 100 == 0 or i == total_rows - 1:
            row_progress = 28 + int(((i + 1) / total_rows) * 62)
            _progress(row_progress, f"Generating rows ({i + 1}/{total_rows})")

    _progress(94, "Shuffling generated data")
    df = pd.DataFrame(data)
    df = df.sample(frac=1).reset_index(drop=True)
    _progress(98, "Writing CSV file")
    df.to_csv(output_path, index=False, encoding='utf-8')
    _progress(100, "Dataset generation completed")
    return f"Erfolg: {len(df)} Zeilen mit echten Namen aus CSV generiert."


if __name__ == "__main__":
    try:
        print(run_data_generation())
    except Exception as e:
        print(f"Fehler: {e}")
