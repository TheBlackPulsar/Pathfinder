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
import re
import json
from alibi.explainers import AnchorTabular

# Warnungen für Feature-Names ignorieren
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

class SupplyChainAI:
    def __init__(self):
        self.model_dir = "models"
        self.judge_path = f"{self.model_dir}/judge_model.pkl"
        self.settings_path = "app/core/settings.json"
        
        self.scout_features = ['price', 'reliability', 'lead_time_days', 'country_risk', 'co2_per_unit', 'discount_threshold', 'discount_percent', 'tech_stack_score']
        self.judge_features = ['tech_diversity', 'norm_mismatch', 'max_country_risk', 'avg_reliability', 'total_cost_norm', 'geo_dispersion', 'avg_co2_impact', 'avg_tech_level']
        
        if not os.path.exists(self.model_dir):
            os.makedirs(self.model_dir)

        # Scout Dictionary
        self.scout_models = {}
        self._load_all_scouts()
        
        # Judge
        self.judge_model = self._load_model(self.judge_path)

    def _get_default_quantity(self):
            """Hilfsmethode zum Laden der Menge aus der JSON"""
            try:
                if os.path.exists(self.settings_path):
                    with open(self.settings_path, "r") as f:
                        data = json.load(f)
                        return data.get("default_order_quantity", 1000)
            except:
                pass
            return 1000

    def _load_all_scouts(self):
        """Lädt alle verfügbaren Scout-Modelle in das Dictionary"""
        self.scout_models = {}
        if not os.path.exists("models"):
            os.makedirs("models")
            return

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
                if row['country_risk'] > 0.7 or row.get('tech_stack_score', 1) <0.3: return 0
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
            for _ in range(200000):
                res = {
                    'part_id': p_id,
                    'price': np.random.uniform(200, 900),
                    'reliability': np.random.uniform(0.3, 1.0),
                    'lead_time_days': np.random.uniform(5, 40),
                    'country_risk': np.random.uniform(0.0, 0.9),
                    'co2_per_unit': np.random.uniform(5, 45),
                    'tech_stack_score': np.random.uniform(0.1, 1.0) # Feature hinzugefügt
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
        expert_df = self._generate_expert_dataset(df_main, iterations=300000) 
        X_j = expert_df[self.judge_features]
        y_j = expert_df['target']

        self.judge_model = RandomForestClassifier(n_estimators=250, max_depth=12, random_state=42)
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

    def _generate_expert_dataset(self, df_full, iterations):
        """Erzeugt Ground Truth für den Judge: Wann ist eine Kette stabil UND günstig?"""
        expert_data = []
        
        # HOL DIR DIE MENGE AUS DEINEN SETTINGS (Lila Kachel)
        current_qty = self._get_default_quantity()
        
        for _ in tqdm(range(iterations), desc="Generiere Synergie-Szenarien", unit="szn"):
            sample_size = np.random.randint(5, 21)
            chain = df_full.sample(n=sample_size)
            
            # 1. Berechne die Features (Risiko, Diversität etc.)
            f = self._calculate_judge_features(chain)
            
            # 2. BERECHNE DIE REALEN KOSTEN (inkl. Rabatte bei aktueller Menge)
            actual_costs = self._calculate_effective_costs(chain, order_quantity=current_qty)
            
            # 3. NORMALISIERE DIE KOSTEN (Wichtig für das Modell)
            # Wir setzen die Kosten in Relation (z.B. Durchschnittspreis pro Teil)
            # Ein Wert von 0.0 ist billig, 1.0 ist teuer
            avg_price_in_chain = actual_costs / (sample_size * current_qty)
            f['total_cost_norm'] = np.clip(avg_price_in_chain / 1000, 0, 1) 

            # 4. EXPERTEN-LOGIK FÜR DAS LABEL (Inklusive Kosten!)
            # Ein hohes Score-Ergebnis bedeutet hier "Instabil/Teuer" (target=1)
            score = (f['max_country_risk'] * 0.25) + \
                    (f['total_cost_norm'] * 0.25) + \
                    ((1 - f['avg_reliability']) * 0.55) + \
                    ((1 - f['tech_diversity']) * 0.08) + \
                    ((1 - f['avg_tech_level']) * 0.1) + \
                    (0.20 if f['norm_mismatch'] > 0 else 0)
            
            target = 1 if score > 0.55 else 0
            expert_data.append({**f, 'target': target})
            
        return pd.DataFrame(expert_data)

    # --- 2. KALKULATION & FEATURES ---
    def _calculate_effective_costs(self, df, order_quantity=None):
        """Berechnet die Gesamtkosten unter Berücksichtigung lokaler Rabatte"""
        
        # Falls keine Menge explizit im Funktionsaufruf steht, nimm die aus den Settings
        if order_quantity is None:
            order_quantity = self._get_default_quantity()
            
        total = 0
        for _, row in df.iterrows():
            base_price_total = row['price'] * order_quantity
            
            threshold = row.get('discount_threshold', float('inf')) 
            rate = row.get('discount_percent', 0.0)
            
            if order_quantity >= threshold:
                effective_price = base_price_total * (1 - rate)
            else:
                effective_price = base_price_total
                
            total += effective_price
        return total

    def _calculate_judge_features(self, df, order_quantity=None):
        """Berechnet die KPI-Matrix für ein Lieferanten-Portfolio"""
    
        # 1. Prio: Übergebener Wert (für Simulationen)
        # 2. Prio: Wert aus der lila Kachel (settings.json)
        # 3. Prio: Hardcoded Fallback (1000)
        if order_quantity is None:
            order_quantity = self._get_default_quantity()

        # Tech-Stacks in Scores umwandeln für den Durchschnitt
        df_tech = self._prepare_scout_features(df)
        avg_tech = float(df_tech['tech_stack_score'].mean())

        # 2. NEU: Technische Resilienz / Diversitäts-Check
        unique_stacks = df['tech_stack'].nunique()
        
        # Logik: 
        # 1-2 Stacks = Stabil & Effizient (Score 1.0)
        # 3 Stacks = Akzeptabel (Score 0.7)
        # >3 Stacks = Technisches Chaos/Inkompatibilität (Score 0.3)
        if unique_stacks <= 2:
            tech_resilience = 1.0
        elif unique_stacks == 3:
            tech_resilience = 0.7
        else:
            tech_resilience = 0.3

        # Effektive Kosten inkl. Rabatte berechnen
        effective_cost = self._calculate_effective_costs(df, order_quantity)
        
        # Berechne die Anzahl der Teile im Portfolio (meist 5)
        n_parts = len(df) if len(df) > 0 else 1

        # Geografische Resilienz
        geo_resilience = float(np.std(df['lat']) + np.std(df['lng'])) if n_parts > 1 else 0.0

        # Durchschnittliches CO2-Profil der Kette
        avg_co2 = float(df['co2_per_unit'].mean())

        return {
            "tech_diversity": tech_resilience,
            "avg_tech_level": avg_tech,
            "norm_mismatch": float(1.0 if df['norm_system'].nunique() > 1 else 0.0),
            "max_country_risk": float(df['country_risk'].max()),
            "avg_reliability": float(df['reliability'].mean()),
            "total_cost_norm": float(effective_cost / (n_parts * order_quantity * 1000)),
            "geo_dispersion": geo_resilience,
            "avg_co2_impact": avg_co2
        }

    # --- 3. CORE LOGIC (Scout, Judge, Optimize) ---
    def scout_compliance(self, row):
        reasons = []
        score_modifier = 1.0
        
        if row['country_risk'] > 0.7:
            score_modifier = 0.0
            reasons.append("Länderrisiko kritisch (> 0.7)")
            
        if row['reliability'] < 0.4:
            score_modifier = 0.0
            reasons.append("Zuverlässigkeit ungenügend (< 0.4)")

        if row.get('tech_stack_score', 1) < 0.3:
            score_modifier *= 0.5
            reasons.append("Technischer Tech-Stack Score zu niedrig (< 0.3)")
            
        return score_modifier, reasons

    def predict_scout(self, df_instance):
        final_scores = []
        all_reasons = []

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
            modifier, reasons = self.scout_compliance(row)
            
            # 4. Finalen Score berechnen
            final_scores.append(float(prob * modifier))
            all_reasons.append(reasons)
            
        return np.array(final_scores), all_reasons

    def scout(self, part_id, df_all):
        # 1. Filtere alle Lieferanten, die genau dieses Bauteil anbieten
        alternatives_df = df_all[df_all['part_id'] == part_id].copy()
        if alternatives_df.empty: 
            return []

        # 2. Vorhersage (WICHTIG: Wir übergeben den ganzen DF, damit part_id für das Modell-Matching da ist)
        scores, reasons = self.predict_scout(alternatives_df)
        
        # 3. Ergebnisse anhängen
        alternatives_df['scout_score'] = scores
        # Liste von Gründen in einen lesbaren String für das Frontend umwandeln
        alternatives_df['compliance_reasons'] = [", ".join(r) for r in reasons]
        
        # 4. Sortieren nach Score (Beste zuerst) und die Top 5 nehmen
        top_proposals = alternatives_df.sort_values(by='scout_score', ascending=False).head(5)
        
        # 5. Als Liste von Dicts für die API zurückgeben
        return top_proposals.to_dict(orient='records')

    def evaluate(self, suppliers_list, order_quantity=None):
        """Führt die finale Bewertung durch - mit erhöhter Sensitivität für Feature-Änderungen"""
        
        if order_quantity is None:
            order_quantity = self._get_default_quantity()
            
        df = pd.DataFrame(suppliers_list)
        feats = self._calculate_judge_features(df, order_quantity)
        
        # 1. KI-Basis-Score
        if self.judge_model:
            feat_df = pd.DataFrame([feats])[self.judge_features]
            # predict_proba gibt oft sehr statische Werte (z.B. 0.01 oder 0.99)
            base_risk = self.judge_model.predict_proba(feat_df)[0][1]
        else:
            base_risk = 0.5

        # 2. Direkte Feature-Sensitivität (Die "Reaktions-Schicht")
        # Wir berechnen einen rein mathematischen Risiko-Wert aus den Features.
        # Das stellt sicher, dass jede Änderung (z.B. 23% -> 9%) sofort einen Ausschlag gibt.
        
        direct_impact = (
            (feats.get('max_country_risk', 0) * 0.40) +        # Hoher Impact für Country Risk
            ((1 - feats.get('avg_reliability', 1)) * 0.30) +  # Zuverlässigkeit
            (feats.get('total_cost_norm', 0) * 0.20) +         # Kosten-Risiko
            ((1 - feats.get('tech_diversity', 1)) * 0.10)     # Tech-Einheitlichkeit
        )

        # 3. Hybrid-Score: Wir mischen KI-Intelligenz mit direkter Daten-Reaktion
        # Mischverhältnis: 60% KI (für die Tiefe), 40% Linear (für die Klick-Reaktion)
        risk_score = (base_risk * 0.6) + (direct_impact * 0.4)
        
        # Sicherstellen, dass wir im Bereich [0, 1] bleiben
        final_risk_score = max(0, min(1.0, risk_score))

        # Rest der Kalkulation
        total_effective_cost = self._calculate_effective_costs(df, order_quantity)
        raw_price_sum = (df['price'] * order_quantity).sum()
        savings = raw_price_sum - total_effective_cost
        total_co2 = df['co2_per_unit'].sum() * order_quantity
        
        return {
            "calculator": {
                "total_cost": round(total_effective_cost, 2),
                "savings": round(savings, 2),
                "savings_percent": round((savings / raw_price_sum * 100), 2) if raw_price_sum > 0 else 0,
                "total_co2": round(total_co2, 2),
                "max_lead_time": int(df['lead_time_days'].max())
            },
            "judge": {
                "risk_score": round(float(final_risk_score), 3),
                "status": "Critical" if final_risk_score > 0.65 else ("Warning" if final_risk_score > 0.3 else "Stable")
            },
            "features": feats,
            "meta": {
                "applied_quantity": order_quantity
            }
        }

    def optimize(self, candidates_map, order_quantity=None):
        """Findet die risikoärmste Kombination aus den Scout-Vorschlägen"""
        
        # 1. Menge synchronisieren
        if order_quantity is None:
            order_quantity = self._get_default_quantity()
            
        part_ids = sorted([int(k) for k in candidates_map.keys()])
        # Start-Konfiguration: Jeweils der erste (beste) Scout-Vorschlag
        current_best_chain = {p_id: candidates_map[p_id][0] for p_id in part_ids}
        
        # Interne Hilfsfunktion zur Bewertung einer Kette
        def get_eval(chain_dict):
            ordered_list = [chain_dict[p] for p in part_ids]
            # WICHTIG: Die Menge wird hier an evaluate weitergereicht
            return self.evaluate(ordered_list, order_quantity)

        # Initialer Stand
        current_eval = get_eval(current_best_chain)
        current_risk = current_eval['judge']['risk_score']
        logs = [f"Initiales Risiko (Start-Auswahl): {current_risk}"]

        # Iterative Verbesserung (Hill Climbing)
        for p_id in part_ids:
            scout_options = candidates_map[p_id] 
            for option in scout_options:
                # Teste einen Tausch des Lieferanten für dieses Teil
                test_chain = current_best_chain.copy()
                test_chain[p_id] = option 
                
                temp_eval = get_eval(test_chain)
                temp_risk = temp_eval['judge']['risk_score']
                
                # Wenn das Risiko sinkt, behalten wir die Änderung
                if temp_risk < current_risk:
                    current_risk = temp_risk
                    current_best_chain[p_id] = option
                    logs.append(f"Part {p_id}: Synergie verbessert durch {option['supplier_name']} (Neues Risiko: {round(current_risk, 3)})")

        # Finale Auswahl zusammenstellen
        final_selection = [current_best_chain[p] for p in part_ids]
        final_eval = self.evaluate(final_selection, order_quantity)
        
        # Ergebnisse anreichern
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

        # 3. Mapping: Feature-Name -> Wichtigkeit (0.0 bis 1.0)
        importances = model.feature_importances_.tolist()
        return dict(zip(features, importances))

    def get_shap_values(self, input_df, model_type="scout", part_id=1):
        """Erklärt eine spezifische Entscheidung (Scout oder Judge) mittels SHAP"""
        
        # 1. Das richtige Modell und die Features wählen
        if model_type == "scout":
            # Wir holen den Spezial-Scout für dieses Teil
            model = self.scout_models.get(int(part_id))
            features = self.scout_features
        else:
            # Globaler Judge
            model = self.judge_model
            features = self.judge_features
        
        if model is None: 
            return {"error": f"Modell für {model_type} (ID {part_id}) nicht geladen"}

        # 2. Daten vorbereiten
        # Wir stellen sicher, dass nur die relevanten Spalten als float übergeben werden
        try:
            X_numeric = input_df[features].astype(float)
        except KeyError as e:
            return {"error": f"Fehlende Features im Input: {str(e)}"}

        # 3. SHAP TreeExplainer initialisieren
        # TreeExplainer ist optimiert für RandomForest/XGBoost
        explainer = shap.TreeExplainer(model)
        
        # Berechne SHAP-Werte (Beitrag jedes Features zum Ergebnis)
        # Wir deaktivieren check_additivity für Performance bei Einzelabfragen
        shap_values = explainer.shap_values(X_numeric, check_additivity=False)
        
        # 4. SHAP-Format-Handling (Abhängig von der sklearn Version)
        # Wir wollen immer den Beitrag zur "Positiv-Klasse" (Index 1)
        if isinstance(shap_values, list):
            # Klassischer RandomForest Output (Liste von Arrays)
            actual_values = shap_values[1][0]
        elif len(shap_values.shape) == 3:
            # Multi-Class Output Format
            actual_values = shap_values[0, :, 1]
        else:
            # Single Output Format
            actual_values = shap_values[0]

        # 5. Basis-Wert (Der Durchschnitts-Score des Modells)
        base_val = explainer.expected_value
        if isinstance(base_val, (list, np.ndarray)) and len(base_val) > 1:
            base_val = base_val[1]

        return {
            "base_value": float(base_val),
            "shap_values": [float(v) for v in actual_values.tolist()], # Sicherstellen, dass alles float ist
            "feature_names": features,
            "prediction_value": float(base_val + sum(actual_values)) # Der finale Score (zur Kontrolle)
        }
    
    def _get_background_data(self):
        df = pd.read_csv("supply_chain_data.csv") 
        df = self._prepare_scout_features(df)
        return df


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
            "is_robust": bool(prec_val > 0.90), # bool() für JSON-Kompatibilität
            "part_id": int(part_id)
        }