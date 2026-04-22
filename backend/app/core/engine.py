import pandas as pd
import numpy as np
import joblib
import os
import warnings
from sklearn.ensemble import RandomForestClassifier
from tqdm import tqdm
import shap
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.tree import DecisionTreeRegressor, export_text
import yaml
from alibi.explainers import AnchorTabular, ALE
import lightgbm as lgb
import multiprocessing

# Warnungen für Feature-Names ignorieren
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")
# Warnung CPU Kerne beheben
os.environ["LOKY_MAX_CPU_COUNT"] = str(multiprocessing.cpu_count())
joblib.parallel_config(backend="threading")

class SupplyChainAI:
    def __init__(self):

        current_dir = os.path.dirname(os.path.abspath(__file__))
        self.base_path = os.path.abspath(os.path.join(current_dir, "..", ".."))

        self.model_dir = os.path.join(self.base_path, "models")
        self.judge_path = os.path.join(self.model_dir, "judge_model.pkl")
        self.settings_path = os.path.join(self.base_path, "app", "core", "settings.yaml")
        self.data_path = os.path.join(self.base_path, "supply_chain_data.csv")
        
        self.scout_features = ['price', 'reliability', 'lead_time_days', 'country_risk', 'co2_per_unit', 'discount_threshold', 'discount_percent', 'tech_stack_score']
        self.judge_features = ['tech_diversity', 'norm_mismatch', 'max_country_risk', 'avg_reliability', 'total_cost_norm', 'avg_co2_impact', 'avg_tech_level', 'risk_reliability_ratio', 'cost_co2_interaction']
        
        if not os.path.exists(self.model_dir):
            os.makedirs(self.model_dir)

        # Scout Dictionary
        self.scout_models = {}
        self._load_all_scouts()
        
        # Judge
        self.judge_model = self._load_model(self.judge_path)

    def _get_quantity_for_part(self, part_id):
        """Sucht die spezifische Menge für eine Part-ID (YAML), sonst globaler Default"""
        try:
            if os.path.exists(self.settings_path):
                with open(self.settings_path, "r", encoding="utf-8") as f:
                    # YAML laden (unterstützt Kommentare automatisch!)
                    data = yaml.safe_load(f)
                    
                    # Wenn Datei leer ist
                    if not data: return 0

                    # Zugriff auf die Sektionen
                    inventory = data.get("inventory_settings", {})
                    specific_map = inventory.get("part_specific_quantities", {})
                    
                    # 1. Check in der part-spezifischen Map
                    if str(part_id) in specific_map:
                        return specific_map[str(part_id)]
                    
                    # 2. Fallback auf globalen Default
                    return inventory.get("default_order_quantity", 0)
                    
        except Exception as e:
            print(f"Fehler beim Laden der Menge für Part {part_id}: {e}")
        
        return 0

    def _load_all_scouts(self):
        """Lädt alle verfügbaren Scout-Modelle in das Dictionary"""
        self.scout_models = {}
        if not os.path.exists(self.model_dir):
            return

        for file in os.listdir(self.model_dir):
            if file.startswith("scout_model_") and file.endswith(".pkl"):
                p_id = int(file.split("_")[-1].split(".")[0])
                # Nutze os.path.join mit dem dynamischen Pfad
                self.scout_models[p_id] = joblib.load(os.path.join(self.model_dir, file))

        # Wir suchen nach Dateien wie scout_model_1.pkl, scout_model_2.pkl...
        for file in os.listdir("models"):
            if file.startswith("scout_model_") and file.endswith(".pkl"):
                try:
                    # Extrahiere die ID aus dem Dateinamen
                    p_id = int(file.split("_")[-1].split(".")[0])
                    self.scout_models[p_id] = joblib.load(f"models/{file}")
                except Exception as e:
                    print(f"Fehler beim Laden von {file}: {e}")

    def _load_model(self, path):
        return joblib.load(path) if os.path.exists(path) else None

    # --- 1. TRAINING PIPELINE ---
    def train(self, csv_path):
        print("\n--- Starte KI-Training Pipeline (Per Part-ID) ---")
        print("\n--- Schritt 1/2: Lokales Scout Training... ---")
        
        df_main = pd.read_csv(csv_path)
        df_main = self._prepare_scout_features(df_main)
        unique_parts = df_main['part_id'].unique()
        
        # Speicher für Modelle und Metriken
        self.scout_models = {} 
        scout_matrices = {} # Speziell für den Confusion-Matrix-Endpoint

        for p_id in tqdm(unique_parts, desc="\nTraining Scout-Modelle", unit="part"):
            df_part = df_main[df_main['part_id'] == p_id].copy()
            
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

            cv_scores = cross_val_score(model, X_s, y_s, cv=3, scoring='f1')

            # Training & Validierung
            X_train_s, X_test_s, y_train_s, y_test_s = train_test_split(X_s, y_s, test_size=0.2, random_state=42)
            model.fit(X_train_s, y_train_s)
            
            print(f"\nPart {p_id} | CV-F1-Score: {cv_scores.mean():.3f} (+/- {cv_scores.std():.3f})")

            # Modell speichern
            model_filename = f"{self.model_dir}/scout_model_{p_id}.pkl"
            joblib.dump(model, model_filename)
            self.scout_models[p_id] = model 

            # Matrix für diesen Part in das Dictionary schreiben (wichtig für Router!)
            cm = confusion_matrix(y_test_s, model.predict(X_test_s)).tolist()
            scout_matrices[int(p_id)] = cm

        # --- Judge Training ---
        print("\n--- Schritt 2/2: Globales Judge Training... ---\n")
        expert_df = self._generate_expert_dataset(df_main, iterations=5000)
    
        balance = expert_df['target'].value_counts(normalize=True)
        print(f"\n--- Klassen-Verteilung im Judge-Training ---")
        print(balance)
        if balance.get(0, 0) < 0.3 or balance.get(1, 0) < 0.3:
            print("\nWARNUNG: Klassen-Ungleichgewicht! Das Modell könnte bias-anfällig sein.")

        X_j = expert_df[self.judge_features]
        y_j = expert_df['target']

        # LightGBM Setup
        self.judge_model = lgb.LGBMClassifier(
            n_estimators=1000, 
            learning_rate=0.01,
            max_depth=10,
            num_leaves=64, 
            random_state=42,
            verbose=-1,
            n_jobs=multiprocessing.cpu_count(),
            is_unbalance=True,
            reg_lambda=0.5
        )
        
        X_train_j, X_test_j, y_train_j, y_test_j = train_test_split(X_j, y_j, test_size=0.2, random_state=42)
        self.judge_model.fit(X_train_j, y_train_j)

        cv_scores = cross_val_score(self.judge_model, X_j, y_j, cv=5, scoring='accuracy')
        
        print(f"\nScores der 5 Folds: {np.round(cv_scores, 3)}")
        print(f"\nDurchschnittliche Accuracy: {cv_scores.mean():.2%}")
        print(f"\nStandardabweichung: {cv_scores.std():.3f}")
        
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

    def _prepare_scout_features(self, df):
        """
        Konvertiert tech_stack Strings in Scores und integriert Compliance als Feature.
        """

        df_ready = df.copy()
        
        # 1. Tech-Stack Mapping
        stack_mapping = {
            "Modern_Cloud": 1.0,
            "SAP": 0.8,
            "Oracle": 0.6,
            "Legacy_Excel": 0.2
        }
        
        if 'tech_stack_score' not in df_ready.columns:
            if 'tech_stack' in df_ready.columns:
                df_ready['tech_stack_score'] = df_ready['tech_stack'].map(stack_mapping).fillna(0.5)
            else:
                df_ready['tech_stack_score'] = 0.5
        
        # 2. Compliance als explizites Feature integrieren
        # Das Modell sieht so direkt: 'Ist dieser Lieferant regelkonform?'
        # Wir nutzen .apply mit axis=1, um die is_compliant Logik auf jede Zeile anzuwenden
        df_ready['is_compliant_int'] = df_ready.apply(
            lambda row: 1.0 if self.is_compliant(row) else 0.0, axis=1
        )
        
        return df_ready

    def _generate_expert_dataset(self, df_full, iterations):
        n_rows = len(df_full)
        expert_rows = []
        MARGIN = 0.05
        
        # Tracking für die Batch-Normalisierung (Moving Average)
        score_history = []
        moving_offset = 0.0
        
        for iteration in tqdm(range(iterations // 10), desc="Training Judge-Modell", unit="batch"):
            indices = np.random.choice(n_rows, size=(10, 15))
            batch_scores = []
            
            # --- Schritt 1: Batch-Scores sammeln ---
            for i in range(10):
                sample_df = df_full.iloc[indices[i]]
                f = self._calculate_judge_features(sample_df)
                
                # Deine modifizierten Features (Interaktion eingebaut)
                f['reliability_mod'] = f['avg_reliability'] * (0.5 if f['tech_diversity'] < 0.5 else 1.0)
                norm_penalty = 0.4 if f['norm_mismatch'] > 0 else 0.0
                
                raw_score = (f['max_country_risk'] * 0.25) + \
                    (f['total_cost_norm'] * 0.2) + \
                    ((1 - f['reliability_mod']) * 0.2) + \
                    (f['avg_co2_impact'] * 0.2) - \
                    norm_penalty
                batch_scores.append(raw_score)
            
            # --- Schritt 2: Batch-Normalization (Dynamischer Shift) ---
            # Wir berechnen den Mittelwert der aktuellen Batch und passen den Offset an
            batch_mean = np.mean(batch_scores)
            score_history.append(batch_mean)
            # Gleitender Durchschnitt der letzten 20 Batches für Stabilität
            moving_offset = np.mean(score_history[-20:]) - 0.5 
            
            # --- Schritt 3: Zentrierte Scores verwenden ---
            for i in range(10):
                f = self._calculate_judge_features(df_full.iloc[indices[i]])
                # ... (Features hier nochmal kurz berechnen für den Append)
                f['reliability_mod'] = f['avg_reliability'] * (0.5 if f['tech_diversity'] < 0.5 else 1.0)
                norm_penalty = 0.4 if f['norm_mismatch'] > 0 else 0.0
                
                f_raw_score = (f['max_country_risk'] * 0.25) + \
                              (f['total_cost_norm'] * 0.2) + \
                              ((1 - f['reliability_mod']) * 0.2) + \
                              (f['avg_co2_impact'] * 0.2) - \
                              norm_penalty

                # Zentrierung anwenden:
                final_score = (f_raw_score - moving_offset) 
                noisy_score = final_score + np.random.normal(0, 0.16)

                if abs(noisy_score - 0.5) < MARGIN:
                    continue
                
                target = 1 if final_score > 0.5 else 0
                expert_rows.append({**f, 'target': target})
                
        return pd.DataFrame(expert_rows)

    # --- 2. KALKULATION & FEATURES ---
    def _calculate_effective_costs(self, df, order_quantity=None):
        """Berechnet die Gesamtkosten unter Berücksichtigung individueller Mengen & Rabatte"""
        total = 0
        
        for _, row in df.iterrows():
            # LOGIK: 
            # 1. Wenn order_quantity (Simulation) gegeben ist, nimm diese.
            # 2. Sonst nimm die spezifische Menge für das Part aus den Settings.
            # 3. Falls beides fehlt, nimm den globalen Default.
            p_id = row.get('part_id')
            current_qty = order_quantity if order_quantity is not None else self._get_quantity_for_part(p_id)
            
            base_price_total = row['price'] * current_qty
            
            # Rabatt-Logik
            threshold = row.get('discount_threshold', float('inf')) 
            rate = row.get('discount_percent', 0.0)
            
            if current_qty >= threshold:
                effective_price = base_price_total * (1 - rate)
            else:
                effective_price = base_price_total
                
            total += effective_price
            
        return total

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

        features = {
            "tech_diversity": tech_resilience,
            "avg_tech_level": avg_tech,
            "norm_mismatch": float(1.0 if df['norm_system'].nunique() > 1 else 0.0),
            "max_country_risk": float(df['country_risk'].max()),
            "avg_reliability": float(df['reliability'].mean()),
            "total_cost_norm": np.clip(cost_norm, 0, 1),
            "avg_co2_impact": float(avg_co2)
        }
        
        features['risk_reliability_ratio'] = features['max_country_risk'] / (features['avg_reliability'] + 1e-6)
        features['cost_co2_interaction'] = features['total_cost_norm'] * features['avg_co2_impact']
        
        return features

    def _get_effective_rules(self, part_id):
        """
        Lädt Regeln mit striktem Override-Mechanismus:
        - strict_override = True: Globale Regeln gelten für alle (lokale werden ignoriert).
        - strict_override = False: Spezifische Regeln überschreiben globale Regeln komplett.
        """

        try:
            if not os.path.exists(self.settings_path):
                return {}
            
            with open(self.settings_path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f)
            
            if not data:
                return {}

            rules = data.get("compliance_rules", {})
            global_rules = rules.get("global", {}).copy()
            
            # Hole spezifische Regeln für diesen Part
            part_specific = rules.get("part_specific", {}).get(str(part_id), {}).copy()
            
            # Prüfe das Flag aus den globalen Regeln
            strict_override = global_rules.get("strict_override", False)

            if strict_override:
                # Verhalten: Global ist Gesetz. Lokale Anpassungen werden ignoriert.
                return global_rules
            else:
                # Verhalten: Part-spezifisch überschreibt alles.
                # Wir starten mit Global und überschreiben mit den spezifischen Werten.
                effective = global_rules.copy()
                effective.update(part_specific)
                return effective
                
        except Exception as e:
            print(f"Fehler beim Laden der Regeln für Part {part_id}: {e}")
            return {}

    def is_compliant(self, row):
        """Prüft Compliance, kompatibel mit Series und Dict."""
        
        # Sicherer Zugriff: Wenn es eine Series ist, row['key'] funktioniert.
        # Wenn es ein dict ist, row['key'] funktioniert auch.
        try:
            p_id = row['part_id']
            rules = self._get_effective_rules(p_id)
            
            if not rules:
                return True
            
            # Wir greifen direkt über die Keys zu, da diese in beiden Typen existieren
            if float(row['country_risk']) > rules.get('max_country_risk', 1.0):
                return False
            if float(row['reliability']) < rules.get('min_reliability', 0):
                return False
            if float(row['co2_per_unit']) > rules.get('max_co2', 999999.0):
                return False
                
            required_norms = rules.get('required_norms', [])
            if required_norms and row['norm_system'] not in required_norms:
                return False
                
            return True
            
        except KeyError as e:
            print(f"DEBUG: Spalte {e} fehlt in {type(row)}")
            return False # Oder True, je nachdem ob unbekannte Daten erlaubt sein sollen
        except Exception as e:
            print(f"DEBUG: Fehler bei Compliance-Check: {e}")
            return False

    # --- 3. CORE LOGIC (Scout, Judge, Optimize) ---
    def predict_scout(self, df_instance):
        final_scores = []

        df_prepared = self._prepare_scout_features(df_instance)
        
        for idx, row in df_prepared.iterrows():
            # 1. Die richtige Part-ID für diese Zeile finden
            p_id = int(row.get('part_id', 1)) 
            
            # 2. Das passende Modell aus dem Dictionary holen (mit Fallback auf ID 1)
            model = self.scout_models.get(p_id, self.scout_models.get(1))
            
            if model is not None:
                # Vorhersage für diese einzelne Zeile (reshape nötig für Einzelvorhersage)
                # Wir nehmen die Wahrscheinlichkeit für Klasse 1 (guter Lieferant)
                features = row[self.scout_features].values.reshape(1, -1)
                prob = model.predict_proba(features)[0, 1]
            else:
                # Falls gar kein Modell gefunden wurde
                prob = 0.0
            
            # 3. Compliance-Check (dein Veto-Recht)
            if not self.is_compliant(row):
                modifier = 0.0
            else:
                modifier = 1.0
            
            # 4. Finalen Score berechnen
            final_scores.append(float(prob * modifier))
            
        return np.array(final_scores)

    def evaluate(self, suppliers_list, order_quantity=None):
        """
        Führt die finale Bewertung des Portfolios durch.
        Berücksichtigt individuelle Mengen pro Bauteil aus den Settings.
        """
        if not suppliers_list:
            return {}

        df = pd.DataFrame(suppliers_list)
        
        # 1. Variablen für die Gesamtkalkulation
        total_effective_cost = 0
        raw_price_sum = 0
        total_co2 = 0
        weighted_qty_sum = 0
        
        # 2. Iteration über alle Lieferanten/Parts für individuelle Mengen
        for _, row in df.iterrows():
            # Bestimme die Menge: 
            # Prio 1: Übergebene Menge (Simulation)
            # Prio 2: Part-spezifische Menge aus Settings
            # Prio 3: Default Menge aus Settings
            p_id = row.get('part_id')
            p_qty = order_quantity if order_quantity is not None else self._get_quantity_for_part(p_id)
            
            # Effektive Kosten für diese Zeile (inkl. Rabatte)
            row_df = pd.DataFrame([row])
            eff_cost = self._calculate_effective_costs(row_df, p_qty)
            
            # Summen bilden
            total_effective_cost += eff_cost
            raw_price_sum += (row['price'] * p_qty)
            total_co2 += (row.get('co2_per_unit', 0) * p_qty)
            weighted_qty_sum += p_qty

        # 3. Features für den Judge berechnen
        # Wir übergeben order_quantity an _calculate_judge_features, 
        # damit dort intern die gleiche Mengen-Logik greift.
        feats = self._calculate_judge_features(df, order_quantity)
        
        feats['total_cost_norm'] = 0.5

        # 4. KI-Risiko-Bewertung (Judge)
        if self.judge_model:
            feat_df = pd.DataFrame([feats])[self.judge_features]
            # Wahrscheinlichkeit für Klasse 1 (Instabil/Risiko)
            base_risk = self.judge_model.predict_proba(feat_df)[0][1]
        else:
            base_risk = 0.5

        # 5. Direkte Feature-Sensitivität (Reaktions-Schicht für das UI)
        direct_impact = (
            (feats.get('max_country_risk', 0) * 0.50) +
            ((1 - feats.get('avg_reliability', 1)) * 0.35) +
            ((1 - feats.get('tech_diversity', 1)) * 0.15)
        )

        # Hybrid-Score: 60% KI, 40% Lineare Reaktion
        final_risk_score = max(0, min(1.0, (base_risk * 0.6) + (direct_impact * 0.4)))

        # 6. Finanzielle Metriken finalisieren
        savings = raw_price_sum - total_effective_cost
        savings_pct = (savings / raw_price_sum * 100) if raw_price_sum > 0 else 0

        return {
            "calculator": {
                "total_cost": round(total_effective_cost, 2),
                "savings": round(savings, 2),
                "savings_percent": round(savings_pct, 2),
                "total_co2": round(total_co2, 2),
                "max_lead_time": int(df['lead_time_days'].max())
            },
            "judge": {
                "risk_score": round(float(final_risk_score), 3),
                "status": "Critical" if final_risk_score > 0.65 else ("Warning" if final_risk_score > 0.3 else "Stable")
            },
            "features": feats,
            "meta": {
                "applied_mixed_quantities": order_quantity is None,
                "total_units": weighted_qty_sum
            }
        }

    def optimize(self, candidates_map, order_quantity=None):
        """
        Findet die risikoärmste Kombination aus den Scout-Vorschlägen.
        Nutzt automatisch die individuellen Mengen pro Part-ID aus der settings.json,
        sofern order_quantity (für globale Simulationen) None ist.
        """
        
        # 1. Wir setzen KEINEN globalen Default mehr am Anfang fest.
        # Dadurch kann evaluate() intern für jedes Part die eigene Menge ziehen.
        
        # Sortiere Part-IDs, um eine stabile Reihenfolge beim Iterieren zu haben
        part_ids = sorted([int(k) for k in candidates_map.keys()])
        
        # Start-Konfiguration: Jeweils der erste (beste) Scout-Vorschlag pro Part
        current_best_chain = {p_id: candidates_map[p_id][0] for p_id in part_ids}
        
        # Interne Hilfsfunktion zur Bewertung einer Kette während der Suche
        def get_eval(chain_dict):
            # Wandle das Dict in eine Liste für die evaluate-Methode um
            ordered_list = [chain_dict[p] for p in part_ids]
            # Falls order_quantity None ist, greift in evaluate die Mixed-Quantity-Logik
            return self.evaluate(ordered_list, order_quantity)

        # Initialer Stand (Baseline Risiko)
        current_eval = get_eval(current_best_chain)
        current_risk = current_eval['judge']['risk_score']
        
        logs = [f"Optimierung gestartet. Initiales Risiko: {round(current_risk, 3)}"]

        # 2. Iterative Verbesserung (Hill Climbing)
        # Wir gehen jedes Bauteil nacheinander durch und prüfen Synergien
        for p_id in part_ids:
            scout_options = candidates_map[p_id]
            best_found_for_this_part = current_best_chain[p_id]
            
            for option in scout_options:
                # Test-Setup: Tausche nur den Lieferanten für das aktuelle Part
                test_chain = current_best_chain.copy()
                test_chain[p_id] = option 
                
                # Neue Bewertung einholen
                temp_eval = get_eval(test_chain)
                temp_risk = temp_eval['judge']['risk_score']
                
                # OPTIMIERUNGS-LOGIK:
                # Wir nehmen den neuen Lieferanten, wenn das Risiko sinkt.
                # TIE-BREAKER: Bei gleichem Risiko nehmen wir den, der die Kosten senkt.
                if temp_risk < current_risk:
                    current_risk = temp_risk
                    best_found_for_this_part = option
                    logs.append(f"Part {p_id}: Risiko gesenkt auf {round(current_risk, 3)} durch {option['supplier_name']}")
                
                elif temp_risk == current_risk:
                    # Falls Risiko gleich bleibt, prüfe ob Kostenersparnis vorliegt
                    if temp_eval['calculator']['total_cost'] < current_eval['calculator']['total_cost']:
                        best_found_for_this_part = option
                        # (Optional: Log für Kosteneinsparung hinzufügen)

            # Update die "Best Chain" für den nächsten Loop-Durchlauf (nächstes Part)
            current_best_chain[p_id] = best_found_for_this_part
            current_eval = get_eval(current_best_chain)

        # 3. Finale Auswahl zusammenstellen
        final_selection = [current_best_chain[p] for p in part_ids]
        final_eval = self.evaluate(final_selection, order_quantity)
        
        # Ergebnisse für das Frontend anreichern
        final_eval["recommended_selection"] = final_selection
        final_eval["optimization_logs"] = logs
        
        return final_eval

    # --- 4. EXPLAINABLE AI (XAI) ---
    def get_feature_importance(self, model_type="scout", part_id=1):
        """Liefert die Feature-Relevanz für einen spezifischen Scout oder den Judge"""
        
        # 1. Auswahl des richtigen Modells
        if model_type == "scout":
            # Wir casten sicherheitshalber auf int, falls die ID als String vom Frontend kommt
            model = self.scout_models.get(int(part_id))
            features = self.scout_features
        else:
            model = self.judge_model
            features = self.judge_features

        # 2. Sicherheits-Check (Modell vorhanden?)
        if model is None or not hasattr(model, 'feature_importances_'):
            return None
        
        importances = model.feature_importances_

        if model_type == "judge":
            total_importance = importances.sum()
            if total_importance > 0:
                importances = importances / total_importance

        return dict(zip(features, importances))
    
    def _get_background_data(self, model_type, part_id):
        if os.path.exists(self.data_path):
            df = pd.read_csv(self.data_path)
            
            # 1. Use the shared preparation method as-is
            df = self._prepare_scout_features(df)
            
            # 2. Local cleanup for the ALE process only
            # Create a copy so the original 'df' remains untouched for other callers
            df_for_ale = df.copy()
            
            # Drop columns that are definitely not numerical
            # These will be stripped ONLY from this specific version of the dataframe
            cols_to_drop = ['tech_stack', 'part_type'] 
            df_for_ale = df_for_ale.drop(columns=[c for c in cols_to_drop if c in df_for_ale.columns])
            
            # Ensure it is purely numerical
            df_for_ale = df_for_ale.select_dtypes(include=['number'])
            
            return df_for_ale
        return None
    
    def _get_predictor_for_ale(self, model_type, part_id):
        # Retrieve the model
        model = self.scout_models.get(int(part_id))
        
        def noisy_predictor(X):
            # 1. Get raw model predictions
            base_probs = model.predict_proba(X)[:, 1]
            
            # 2. Add noise to see if the explainer 'wakes up'
            # If this returns values, the library works and the model is the problem.
            noise = np.random.normal(0, 0.1, size=base_probs.shape)
            return np.clip(base_probs + noise, 0, 1)
            
        return noisy_predictor
    
    def get_analysis_data(self, X_background, feature_name, model_type, part_id):
        # 1. Setup
        features = self.scout_features if model_type == "scout" else self.judge_features
        predictor = self._get_predictor_for_ale(model_type, part_id)
        X_aligned = X_background[features]
        
        # 2. Heuristic: Determine if feature is 'Continuous-like' or 'Categorical'
        # We use 15 as a safe threshold for your supply chain data types
        unique_vals = X_aligned[feature_name].nunique()
        
        if unique_vals <= 15:
            # Categorical branch: Calculate Mean Probability per category
            return self._get_categorical_data(predictor, X_aligned, feature_name)
        else:
            # Continuous branch: Fallback to ALE
            return self._get_ale_data(X_background, feature_name, model_type, part_id)

    def _get_ale_data(self, X_background, feature_name, model_type, part_id):
        # 1. Define features and predictor
        features = self.scout_features if model_type == "scout" else self.judge_features
        predictor = self._get_predictor_for_ale(model_type, part_id)
        
        # 2. Initialize ALE
        ale = ALE(predictor=predictor, feature_names=features)
        
        # 3. Explain
        X_aligned = X_background[features]
        exp = ale.explain(X_aligned.values)
        
        # 4. Find the index
        if feature_name not in features:
            return {"error": f"Feature '{feature_name}' not found."}
        idx = features.index(feature_name)

        return {
            "type": "ale",
            "feature": feature_name,
            "ale_values": exp.ale_values[idx].tolist(),
            "feature_values": exp.feature_values[idx].tolist()
        }
    
    def _get_categorical_data(self, predictor, X, feature_name):
        # Group by the category and calculate mean probability
        # This replaces the need for ALE on categorical data
        df_temp = X.copy()
        df_temp['prob'] = predictor(X.values)
        
        stats = df_temp.groupby(feature_name)['prob'].mean().reset_index()
        return {
            "type": "categorical",
            "feature": feature_name,
            "categories": stats[feature_name].tolist(),
            "mean_probs": stats['prob'].tolist()
        }

    def get_shap_values(self, input_df, model_type="scout", part_id=1):
        """Erklärt eine spezifische Entscheidung (Scout oder Judge) mittels SHAP"""
        
        # 1. Modell und Features wählen
        if model_type == "scout":
            model = self.scout_models.get(int(part_id))
            features = self.scout_features
            # WICHTIG: Daten transformieren (tech_stack -> tech_stack_score)
            input_df = self._prepare_scout_features(input_df.copy())
        else:
            model = self.judge_model
            features = self.judge_features
        
        if model is None: 
            return {"error": f"Modell für {model_type} (ID {part_id}) nicht geladen"}

        # 2. Feature-Alignment: Sicherstellen, dass alle Features existieren
        # Falls Features im Input fehlen, füllen wir sie mit 0.0 auf, 
        # um den KeyError zu verhindern und die SHAP-Berechnung stabil zu halten.
        for f in features:
            if f not in input_df.columns:
                input_df[f] = 0.0 

        # 3. Nur die relevanten Features für das Modell extrahieren und konvertieren
        try:
            X_numeric = input_df[features].astype(float)
        except Exception as e:
            return {"error": f"Datenkonvertierung fehlgeschlagen: {str(e)}"}

        # 4. SHAP TreeExplainer initialisieren
        # TreeExplainer ist hochgradig optimiert für Random Forests und LightGBM
        explainer = shap.TreeExplainer(model)
        
        # Berechne SHAP-Werte
        # check_additivity=False ist wichtig, um bei Rundungsfehlern in Ensembles nicht zu crashen
        shap_values = explainer.shap_values(X_numeric, check_additivity=False)
        
        # 5. SHAP-Format-Handling (Output-Struktur variiert je nach Modelltyp)
        if isinstance(shap_values, list):
            # RandomForestClassifier Output (Liste von Arrays)
            actual_values = shap_values[1][0]
        elif len(shap_values.shape) == 3:
            # Multi-Class Output (z.B. bei komplexeren Ensembles)
            actual_values = shap_values[0, :, 1]
        else:
            # Single Output (Regression oder binäre Klassifikation)
            actual_values = shap_values[0]

        # 6. Basis-Wert (Der Durchschnitts-Score des Modells aus dem Training)
        base_val = explainer.expected_value
        if isinstance(base_val, (list, np.ndarray)) and len(base_val) > 1:
            base_val = base_val[1]

        # Rückgabe der Daten in einem für den Frontend-SHAP-Plot nutzbaren Format
        return {
            "base_value": float(base_val),
            "shap_values": [float(v) for v in actual_values.tolist()],
            "feature_names": features,
            "prediction_value": float(base_val + sum(actual_values))
        }

    def get_local_sensitivity_tree(self, input_df, model_type="scout", part_id=1):
        """Erstellt ein lokales Surrogat-Modell und markiert den Pfad des Samples."""
        
        # 1. Vorbereitung & Features identifizieren
        # Wir stellen sicher, dass die Daten das korrekte Format für das Modell haben
        input_df = self._prepare_scout_features(input_df.copy())
        
        if model_type == "scout":
            model = self.scout_models.get(int(part_id))
            features = self.scout_features
        else:
            model = self.judge_model
            features = self.judge_features
        
        if model is None: 
            return {"error": f"Modell {model_type} (ID {part_id}) nicht geladen"}

        # 2. Daten vorbereiten & Perturbation
        # Wir nutzen das vorbereitete DataFrame für die Extraktion der Werte
        instance_values = input_df[features].values.astype(float).reshape(1, -1)
        
        # 1000 Varianten erzeugen
        noise = np.random.normal(0, 0.15, (1000, len(features))) * instance_values
        perturbed_data = np.clip(instance_values + noise, 0, None)
        perturbed_df = pd.DataFrame(perturbed_data, columns=features)
        
        # Scout-spezifische Logik (part_id muss für predict_scout/Compliance vorhanden sein)
        if model_type == "scout":
            perturbed_df['part_id'] = int(part_id)
            # Nutzung deiner internen predict_scout Methode
            predictions = self.predict_scout(perturbed_df)
        else:
            # Judge verwendet standardmäßig predict_proba/predict
            if hasattr(model, "predict_proba"):
                predictions = model.predict_proba(perturbed_df)[:, 1]
            else:
                predictions = model.predict(perturbed_df)

        # 3. Den Surrogat-Baum trainieren
        surrogate_tree = DecisionTreeRegressor(max_depth=3, random_state=42)
        surrogate_tree.fit(perturbed_data, predictions)
        
        fidelity_r2 = surrogate_tree.score(perturbed_data, predictions)

        # 4. PATH HIGHLIGHTING (Pfad für das Original-Sample)
        node_indicator = surrogate_tree.decision_path(instance_values)
        node_index = node_indicator.indices[node_indicator.indptr[0]:node_indicator.indptr[1]]

        active_path_rules = []
        for node_id in node_index:
            if surrogate_tree.tree_.children_left[node_id] != -1:
                feat_idx = surrogate_tree.tree_.feature[node_id]
                threshold = surrogate_tree.tree_.threshold[node_id]
                feat_name = features[feat_idx]
                val = instance_values[0, feat_idx]
                direction = "≤" if val <= threshold else ">"
                active_path_rules.append(f"{feat_name} ({val:.2f}) {direction} {threshold:.2f}")

        # 5. Regeln & Metriken
        tree_rules = export_text(surrogate_tree, feature_names=list(features))
        rules_list = [line.strip() for line in tree_rules.split('\n') if len(line.strip()) > 0]

        # Prediction des Original-Samples für das Ergebnis
        if model_type == "scout":
            current_prob = self.predict_scout(input_df.iloc[[0]])[0]
        else:
            current_prob = model.predict_proba(input_df[features])[0][1] if hasattr(model, "predict_proba") else model.predict(input_df[features])[0]

        return {
            "logic_tree": rules_list,
            "fidelity_r2": round(float(fidelity_r2), 4),
            "active_path": active_path_rules,
            "current_prediction": round(float(current_prob), 4),
            "surrogate_prediction": round(float(surrogate_tree.predict(instance_values)[0]), 4),
            "part_id": part_id,
            "status": "trustworthy" if fidelity_r2 > 0.7 else "unstable"
        }
    
    def get_anchor_explanation(self, input_df, model_type="scout", part_id=1):
        
        # Selecting model and features
        if model_type == "scout":
            model_obj = self.scout_models.get(int(part_id))
            features = self.scout_features
        else:
            model_obj = self.judge_model
            features = self.judge_features

        # alibi predict functiion
        def predict_fn(x):
            df_temp = pd.DataFrame(x, columns=features)
            if model_type == "scout":
                df_temp['part_id'] = int(part_id)
                preds, _ = self.predict_scout(df_temp)
                return (preds > 0.90).astype(int)
            else:
                return model_obj.predict(df_temp)

        # alibi anchor explainer
        explainer = AnchorTabular(predict_fn, features)
        
        # background sample
        bg_data = self._get_background_data()
        
        if bg_data is not None:
            explainer.fit(bg_data[features].values)
        else:
            noise = np.random.normal(0, 0.1, (500, len(features)))
            synthetic_bg = input_df[features].values + noise
            explainer.fit(synthetic_bg) 

        # generate explanation
        instance = input_df[features].values[0].reshape(1, -1)
        explanation = explainer.explain(instance, threshold=0.95)
        
        # mapping for frontend
        
        prec_val = float(explanation.precision)
        
        anchors = explanation.anchor
        logic_tree = [f"Anchor Rule (Precision: {prec_val:.2f}):"]
        logic_tree.extend([f"IF {rule}" for rule in anchors])

        # critical_thresholds
        critical_thresholds = []
        if prec_val < 0.90:
            critical_thresholds.append(
                f"Current prediction is unstable. Precision {prec_val*100:.1f}%"
            )
        
        if model_type == "scout":
            temp_df = input_df[features].copy()
            temp_df['part_id'] = int(part_id)
            current_prob, _ = self.predict_scout(temp_df)
            current_prob = float(current_prob[0])
        else:
            raw_prob = model_obj.predict_proba(input_df[features])[0][1] if hasattr(model_obj, "predict_proba") else model_obj.predict(input_df[features])[0]
            current_prob = float(raw_prob)

        return {
            "logic_tree": logic_tree,
            "critical_thresholds": critical_thresholds,
            "confidence_score": round(current_prob, 4),
            "is_robust": bool(prec_val > 0.90),
            "part_id": int(part_id)
        }