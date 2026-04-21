import pandas as pd
import numpy as np
import joblib
import os
import multiprocessing

# Warnung CPU Kerne beheben
os.environ["LOKY_MAX_CPU_COUNT"] = str(multiprocessing.cpu_count())
joblib.parallel_config(backend="threading")

class FeaturePreprocessor:
    def _prepare_scout_features(self, df):
        """Konvertiert tech_stack Strings in numerische Scores basierend auf dem Generator"""
        df_ready = df.copy()
        
        # Mapping basierend auf deinen Generator-Optionen
        # Wir geben Modern_Cloud den höchsten Score, Legacy_Excel den niedrigsten
        stack_mapping = {
            "Modern_Cloud": 1.0,
            "SAP": 0.8,
            "Oracle": 0.6,
            "Legacy_Excel": 0.2
        }
        
        # Falls die Spalte 'tech_stack_score' noch fehlt, erstellen wir sie
        if 'tech_stack_score' not in df_ready.columns:
            if 'tech_stack' in df_ready.columns:
                # Umwandlung der Strings in Floats, Standardwert 0.5 falls unbekannt
                df_ready['tech_stack_score'] = df_ready['tech_stack'].map(stack_mapping).fillna(0.5)
            else:
                # Sicherheitsnetz: Falls gar kein tech_stack da ist
                df_ready['tech_stack_score'] = 0.5
                
        return df_ready
    
    def _calculate_judge_features(self, df, order_quantity=None):
        df_tech = self._prepare_scout_features(df)
        avg_tech = float(df_tech['tech_stack_score'].mean())

        # 1. Tech-Resilienz (erfolgsbasiert)
        unique_stacks = df['tech_stack'].nunique()
        tech_resilience = 1.0 if unique_stacks <= 2 else (0.7 if unique_stacks == 3 else 0.3)

        # 2. Kosten & Mengen (Robustere Normalisierung)
        total_mix_cost = 0
        total_units = 0
        for _, row in df.iterrows():
            p_id = row.get('part_id')
            q = order_quantity if order_quantity is not None else self._get_quantity_for_part(p_id)
            total_mix_cost += self._calculate_effective_costs(pd.DataFrame([row]), q)
            total_units += q

        # NEU: Benchmark statt willkürlicher 1000
        # Wir nehmen einen realistischen Durchschnitts-Preis pro Einheit als Basis
        avg_price_benchmark = 500.0 
        if total_units > 0:
            # Verhältnis zwischen tatsächlichem Preis und Benchmark
            cost_norm = np.clip((total_mix_cost / total_units) / avg_price_benchmark, 0, 1)
        else:
            cost_norm = 0.5

        # 3. CO2 Impact (Einfluss in die Features integriert)
        # Wir normalisieren den CO2-Wert gegen einen Schwellenwert (z.B. 40 Einheiten)
        avg_co2 = np.clip(df['co2_per_unit'].mean() / 40.0, 0, 1)

        return {
            "tech_diversity": tech_resilience,
            "avg_tech_level": avg_tech,
            "norm_mismatch": float(1.0 if df['norm_system'].nunique() > 1 else 0.0),
            "max_country_risk": float(df['country_risk'].max()),
            "avg_reliability": float(df['reliability'].mean()),
            "total_cost_norm": np.clip(cost_norm, 0, 1), # Deckelung bei 1.0
            # "geo_dispersion": geo_resilience,
            "avg_co2_impact": float(avg_co2)
        }