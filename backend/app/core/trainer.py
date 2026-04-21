import pandas as pd
import numpy as np
import joblib
import os
import warnings
from sklearn.ensemble import RandomForestClassifier
from tqdm import tqdm
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split, cross_val_score
import lightgbm as lgb
import multiprocessing

# Warnungen für Feature-Names ignorieren
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")
# Warnung CPU Kerne beheben
os.environ["LOKY_MAX_CPU_COUNT"] = str(multiprocessing.cpu_count())
joblib.parallel_config(backend="threading")

class ModelTrainer:
    def train(self, csv_path):
        print("\n--- Starte KI-Training Pipeline (Per Part-ID) ---")
        df_main = pd.read_csv(csv_path)

        df_main = self._prepare_scout_features(df_main)
        
        # Alle einzigartigen Bauteil-IDs finden
        unique_parts = df_main['part_id'].unique()
        
        # Speicher für Modelle und Metriken
        self.scout_models = {} 
        scout_matrices = {} # Speziell für den Confusion-Matrix-Endpoint

        for p_id in unique_parts:
            print(f"\n--- Training für Part-ID: {p_id} ---")
            
            # 1. Daten filtern für die aktuelle ID
            df_part = df_main[df_main['part_id'] == p_id].copy()
            
            # Label-Funktion (unverändert)
            def calculate_balanced_label(row):
                if not self.is_compliant(row):
                    return 0
                risk_score = (1 - row['country_risk']) * 0.45
                price_score = (1 - (row['price'] / 1000)) * 0.25
                discount_bonus = (row.get('discount_percent', 0) * 0.2) + \
                                (0.1 if row.get('discount_threshold', 5000) <= 1000 else 0)
                rel_score = row['reliability'] * 0.15
                co2_score = (1 - (row['co2_per_unit'] / 50)) * 0.05
                total = risk_score + price_score + rel_score + co2_score + discount_bonus
                return 1 if total > 0.65 else 0

            # Synthetische Daten für Scout generieren
            balanced_data = []
            for _ in range(2000):
                res = {
                    'part_id': p_id,
                    'price': np.random.uniform(200, 900),
                    'reliability': np.random.uniform(0.3, 1.0),
                    'lead_time_days': np.random.uniform(5, 40),
                    'country_risk': np.random.uniform(0.0, 0.9),
                    'co2_per_unit': np.random.uniform(5, 45),
                    'tech_stack_score': np.random.uniform(0.1, 1.0),
                    'norm_system': np.random.choice(["ISO_Metric", "ANSI_Imperial"], p=[0.7, 0.3]) 
                }
                res['is_good_supplier'] = calculate_balanced_label(res)
                balanced_data.append(res)
            
            df_balanced = pd.DataFrame(balanced_data)
            df_scout_final = pd.concat([df_part, df_balanced], ignore_index=True)

            X_s = df_scout_final[self.scout_features]
            y_s = df_scout_final['is_good_supplier']

            model = RandomForestClassifier(n_estimators=150, max_depth=10, random_state=42)

            # Training & Validierung
            X_train_s, X_test_s, y_train_s, y_test_s = train_test_split(X_s, y_s, test_size=0.2, random_state=42)
            model.fit(X_train_s, y_train_s)
            
            # Modell speichern
            model_filename = f"{self.model_dir}/scout_model_{p_id}.pkl"
            joblib.dump(model, model_filename)
            self.scout_models[p_id] = model 

            # Matrix für diesen Part in das Dictionary schreiben (wichtig für Router!)
            cm = confusion_matrix(y_test_s, model.predict(X_test_s)).tolist()
            scout_matrices[int(p_id)] = cm
            
            print(f"ID {p_id} fertig trainiert.")

        # --- Judge Training ---
        print("\nSchritt 2/2: Globales Judge Training...")
        expert_df = self._generate_expert_dataset(df_main, iterations=5000)
    
        balance = expert_df['target'].value_counts(normalize=True)
        print(f"\n--- Klassen-Verteilung im Judge-Training ---")
        print(balance)
        if balance.get(0, 0) < 0.3 or balance.get(1, 0) < 0.3:
            print("WARNUNG: Klassen-Ungleichgewicht! Das Modell könnte bias-anfällig sein.")

        X_j = expert_df[self.judge_features]
        y_j = expert_df['target']

        # LightGBM Setup
        self.judge_model = lgb.LGBMClassifier(
            n_estimators=250, 
            learning_rate=0.05,
            max_depth=6,
            num_leaves=31, 
            random_state=42,
            verbose=-1,
            n_jobs=multiprocessing.cpu_count(),
            is_unbalance=True
        )
        
        X_train_j, X_test_j, y_train_j, y_test_j = train_test_split(X_j, y_j, test_size=0.2, random_state=42)
        self.judge_model.fit(X_train_j, y_train_j)
        
        joblib.dump(self.judge_model, self.judge_path)
        judge_cm = confusion_matrix(y_test_j, self.judge_model.predict(X_test_j)).tolist()

        # --- FINALES SPEICHERN DER METRIKEN ---
        # Diese Struktur erwartet dein Router in confusion_route:
        metrics_to_save = {
            "scout": scout_matrices,  # Ein Dictionary {1: [[...]], 2: [[...]]}
            "judge": judge_cm        # Eine Liste [[...]]
        }
        joblib.dump(metrics_to_save, f"{self.model_dir}/metrics.pkl")
        
        return f"{len(unique_parts)} Scout-Modelle & Judge erfolgreich trainiert."
    
    def _generate_expert_dataset(self, df_full, iterations):
        expert_data = []
        targets = {0: 0, 1: 0}
        limit = iterations // 2
        
        with tqdm(total=iterations, desc="Generiere balanciertes Dataset") as pbar:
            while len(expert_data) < iterations:
                # 1. Sample ziehen
                sample_size = np.random.randint(5, 21)
                chain = df_full.sample(n=sample_size)
                
                # 2. Features und Score MÜSSEN hier innerhalb der Schleife berechnet werden!
                f = self._calculate_judge_features(chain, order_quantity=None)
                risk_penalty = sum([0.5 for _, row in chain.iterrows() if not self.is_compliant(row)])
                
                base_risk = (
                    (f['max_country_risk'] * 0.30) + 
                    (f['total_cost_norm'] * 0.20) + 
                    ((1 - f['avg_reliability']) * 0.30) +
                    (f['avg_co2_impact'] * 0.20)
                )
                
                noise = np.random.normal(0, 0.08) 
                score = base_risk + (0.15 if f.get('norm_mismatch', 0) > 0 else 0) + risk_penalty + noise
                
                # 3. Label bestimmen
                target = 1 if score > 0.50 else 0
                
                # 4. Balancing-Check
                if targets[target] < limit:
                    expert_data.append({**f, 'target': target})
                    targets[target] += 1
                    pbar.update(1)
                    
        return pd.DataFrame(expert_data)