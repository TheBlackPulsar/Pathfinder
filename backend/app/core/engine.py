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

# Warnungen für Feature-Names ignorieren
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

class SupplyChainAI:
    def __init__(self):
        self.model_dir = "models"
        self.scout_path = f"{self.model_dir}/scout_model.pkl"
        self.judge_path = f"{self.model_dir}/judge_model.pkl"
        
        self.scout_features = ['price', 'reliability', 'lead_time_days', 'country_risk', 'co2_per_unit']
        self.judge_features = ['geo_spread', 'tech_diversity', 'norm_mismatch', 'max_country_risk', 'avg_reliability', 'total_cost_norm']
        
        if not os.path.exists(self.model_dir):
            os.makedirs(self.model_dir)

        self.scout_model = self._load_model(self.scout_path)
        self.judge_model = self._load_model(self.judge_path)

    def _load_model(self, path):
        return joblib.load(path) if os.path.exists(path) else None

    def train(self, csv_path):
        print("\n--- Starte KI-Training Pipeline mit Cross-Validation ---")
        df = pd.read_csv(csv_path)
        
        # --- 1. Scout Training (Lokale Ebene) ---
        print(f"Schritt 1/2: Scout Training & Validierung...")
        
        def calculate_balanced_label(row):
            if row['country_risk'] > 0.7: return 0
            risk_score = (1 - row['country_risk']) * 0.5
            price_score = (1 - (row['price'] / 1000)) * 0.3
            rel_score = row['reliability'] * 0.15
            co2_score = (1 - (row['co2_per_unit'] / 50)) * 0.05
            total = risk_score + price_score + rel_score + co2_score
            return 1 if total > 0.6 else 0

        # Synthetische Daten für Scout
        balanced_data = []
        for _ in range(2000):
            res = {
                'price': np.random.uniform(200, 900),
                'reliability': np.random.uniform(0.3, 1.0),
                'lead_time_days': np.random.uniform(5, 40),
                'country_risk': np.random.uniform(0.0, 0.9),
                'co2_per_unit': np.random.uniform(5, 45)
            }
            res['is_good_supplier'] = calculate_balanced_label(res)
            balanced_data.append(res)
        
        df_balanced = pd.DataFrame(balanced_data)
        df_scout_final = pd.concat([df, df_balanced], ignore_index=True)

        X_s = df_scout_final[self.scout_features]
        y_s = df_scout_final['is_good_supplier']

        # Scout Modell Definition
        self.scout_model = RandomForestClassifier(
            n_estimators=150, 
            max_depth=10, 
            min_samples_leaf=3,
            random_state=42
        )

        # --- NEU: Cross-Validation für Scout ---
        cv_scores_s = cross_val_score(self.scout_model, X_s, y_s, cv=5)
        print(f"Scout CV-Accuracy: {cv_scores_s.mean():.4f} (+/- {cv_scores_s.std() * 2:.4f})")

        # Finales Training & Matrix
        X_train_s, X_test_s, y_train_s, y_test_s = train_test_split(X_s, y_s, test_size=0.2, random_state=42)
        self.scout_model.fit(X_train_s, y_train_s)
        scout_cm = confusion_matrix(y_test_s, self.scout_model.predict(X_test_s)).tolist()
        
        joblib.dump(self.scout_model, self.scout_path)

        # --- 2. Judge Training (Globale Synergie Ebene) ---
        print("\nSchritt 2/2: Judge Training & Validierung...")
        expert_df = self._generate_expert_dataset(df, iterations=3000) 
        
        X_j = expert_df[self.judge_features]
        y_j = expert_df['target']

        self.judge_model = RandomForestClassifier(
            n_estimators=250, 
            max_depth=12, 
            random_state=42
        )

        # --- NEU: Cross-Validation für Judge ---
        cv_scores_j = cross_val_score(self.judge_model, X_j, y_j, cv=5)
        print(f"Judge CV-Accuracy: {cv_scores_j.mean():.4f} (+/- {cv_scores_j.std() * 2:.4f})")

        # Finales Training & Matrix
        X_train_j, X_test_j, y_train_j, y_test_j = train_test_split(X_j, y_j, test_size=0.2, random_state=42)
        self.judge_model.fit(X_train_j, y_train_j)
        judge_cm = confusion_matrix(y_test_j, self.judge_model.predict(X_test_j)).tolist()
        
        joblib.dump(self.judge_model, self.judge_path)

        # --- 3. Metriken speichern ---
        metrics_path = f"{self.model_dir}/metrics.pkl"
        joblib.dump({
            'scout': scout_cm,
            'judge': judge_cm,
            'scout_cv_mean': float(cv_scores_s.mean()),
            'judge_cv_mean': float(cv_scores_j.mean())
        }, metrics_path)
        
        print("\n--- Training erfolgreich abgeschlossen ---")
        return "Scout & Judge erfolgreich trainiert und validiert."

    def _generate_expert_dataset(self, df_full, iterations):
        """Erzeugt Ground Truth für den Judge: Wann ist eine Kette stabil?"""
        expert_data = []
        for _ in tqdm(range(iterations), desc="Generiere Synergie-Szenarien", unit="szn"):
            sample_size = np.random.randint(5, 21)
            chain = df_full.sample(n=sample_size)
            f = self._calculate_judge_features(chain)
            
            # Experten-Logik für das Training-Label:
            # Risiko steigt bei Krisengebieten (>0.7) massiv
            # Risiko steigt bei Norm-Mix
            # Risiko steigt, wenn viele verschiedene Tech-Stacks (Schnittstellenprobleme)
            score = (f['max_country_risk'] * 0.5) + \
                    (0.3 if f['norm_mismatch'] > 0 else 0) + \
                    (0.15 if f['tech_diversity'] > 2 else 0) + \
                    ((1 - f['avg_reliability']) * 0.2)
            
            target = 1 if score > 0.55 else 0
            expert_data.append({**f, 'target': target})
        return pd.DataFrame(expert_data)

    def _calculate_judge_features(self, df):
        return {
            "geo_spread": float(df['country_risk'].std() * 100 if len(df)>1 else 0),
            "tech_diversity": float(df['tech_stack'].nunique()),
            "norm_mismatch": float(1.0 if df['norm_system'].nunique() > 1 else 0.0),
            "max_country_risk": float(df['country_risk'].max()),
            "avg_reliability": float(df['reliability'].mean()),
            "total_cost_norm": float(df['price'].sum() / 5000) 
        }

    def evaluate(self, suppliers_list):
        df = pd.DataFrame(suppliers_list)
        feats = self._calculate_judge_features(df)
        feat_df = pd.DataFrame([feats])
        
        risk_score = self.judge_model.predict_proba(feat_df)[0][1]
        
        # Calculator Logik integriert
        raw_price = df['price'].sum()
        discount = 0.15 if len(df) >= 10 else (0.05 if len(df) >= 5 else 0)
        
        return {
            "calculator": {
                "total_cost": round(raw_price * (1-discount), 2),
                "savings": round(raw_price * discount, 2),
                "total_co2": round(df['co2_per_unit'].sum(), 2),
                "max_lead_time": int(df['lead_time_days'].max())
            },
            "judge": {
                "risk_score": round(float(risk_score), 3),
                "status": "Critical" if risk_score > 0.7 else ("Warning" if risk_score > 0.3 else "Stable")
            },
            "features": feats
        }

    def optimize(self, candidates_map):
        # 1. Sicherstellen, dass wir die IDs korrekt als Integer sortiert haben
        part_ids = sorted([int(k) for k in candidates_map.keys()])
        
        # 2. Initialisierung: Der Judge startet mit dem jeweils 1. Vorschlag der Scouts (Index 0)
        current_best_chain = {p_id: candidates_map[p_id][0] for p_id in part_ids}
        
        # Hilfsfunktion, um das Dictionary für die Bewertung in eine Liste zu wandeln
        def get_eval(chain_dict):
            ordered_list = [chain_dict[p] for p in part_ids]
            return self.evaluate(ordered_list)

        current_eval = get_eval(current_best_chain)
        current_risk = current_eval['judge']['risk_score']
        logs = [f"Initiales Risiko (Start-Auswahl): {current_risk}"]

        # 3. Optimierungsschleife: Der Judge prüft Synergien INNERHALB der Scout-Vorgaben
        for p_id in part_ids:
            # Er nimmt die 5 Vorschläge, die der Scout für DIESEN Part gemacht hat
            scout_options = candidates_map[p_id] 
            
            for option in scout_options:
                # Erstelle ein Test-Szenario für die gesamte Kette
                test_chain = current_best_chain.copy()
                test_chain[p_id] = option 
                
                temp_eval = get_eval(test_chain)
                temp_risk = temp_eval['judge']['risk_score']
                
                # Wenn diese Kombination das Gesamtrisiko senkt, wird sie übernommen
                if temp_risk < current_risk:
                    current_risk = temp_risk
                    current_best_chain[p_id] = option
                    logs.append(f"Part {p_id}: Synergie verbessert durch {option['supplier_name']} (Neues Risiko: {round(current_risk, 3)})")

        # 4. Rückgabeformat für das Frontend vorbereiten
        final_selection = [current_best_chain[p] for p in part_ids]
        final_eval = self.evaluate(final_selection)
        final_eval["recommended_selection"] = final_selection
        final_eval["optimization_logs"] = logs
        
        return final_eval
    
    def scout(self, part_id, df_all):
        # Filtere alle verfügbaren Lieferanten für dieses Bauteil
        alternatives_df = df_all[df_all['part_id'] == part_id].copy()
        
        if alternatives_df.empty:
            return []

        # Der Scout bewertet die Qualität jedes einzelnen Lieferanten
        X = alternatives_df[self.scout_features]
        scores, reasons = self.predict_scout(X)
        alternatives_df['scout_score'] = scores
        alternatives_df['compliance_reasons'] = [", ".join(r) for r in reasons]
        
        top_proposals = alternatives_df.sort_values(by='scout_score', ascending=False).head(5)
        return top_proposals.to_dict(orient='records')
    
    def scout_compliance(self, row):
        reasons = []
        score_modifier = 1.0
        
        # Regel 1: Länderrisiko K.O.
        if row['country_risk'] > 0.7:
            score_modifier = 0.0
            reasons.append("Länderrisiko kritisch (> 0.7)")
            
        # Regel 2: Mindest-Zuverlässigkeit
        if row['reliability'] < 0.4:
            score_modifier = 0.0
            reasons.append("Zuverlässigkeit ungenügend (< 0.4)")
            
        return score_modifier, reasons

    def predict_scout(self, df_instance):
        # Basis KI-Score
        probs = self.scout_model.predict_proba(df_instance)[:, 1]
        
        final_scores = []
        all_reasons = []
        
        for i, (idx, row) in enumerate(df_instance.iterrows()):
            modifier, reasons = self.scout_compliance(row)
            final_scores.append(float(probs[i] * modifier))
            all_reasons.append(reasons)
            
        return np.array(final_scores), all_reasons

    def get_feature_importance(self, model_type="scout"):
        model = self.scout_model if model_type == "scout" else self.judge_model
        features = self.scout_features if model_type == "scout" else self.judge_features
        
        if model is None: return None
        
        importances = model.feature_importances_
        return dict(zip(features, importances.tolist()))

    def get_shap_values(self, input_df, model_type="scout"):
        model = self.scout_model if model_type == "scout" else self.judge_model
        features = self.scout_features if model_type == "scout" else self.judge_features
        
        if model is None:
            return {"error": "Modell nicht geladen"}

        # Prüfen, ob wirklich alle benötigten Features im Input sind
        missing = [f for f in features if f not in input_df.columns]
        if missing:
            # Falls Features fehlen, werfen wir einen klaren Fehler statt eines KeyErrors
            raise ValueError(f"Folgende Felder fehlen im Input: {missing}")

        # Nur die relevanten Spalten in der richtigen Reihenfolge nehmen
        X_numeric = input_df[features].astype(float)

        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_numeric, check_additivity=False)
        
        # 4. Dimensionen-Check (Hier lag der Fehler)
        # SHAP gibt bei Random Forest oft [Samples, Features, Classes] zurück
        if isinstance(shap_values, list):
            # Format: Liste von Arrays (eines pro Klasse) -> Wir nehmen Klasse 1 (Positiv)
            # Und davon die erste Zeile [0]
            actual_values = shap_values[1][0]
        elif len(shap_values.shape) == 3:
            # Format: 3D-Array [Samples, Features, Classes]
            actual_values = shap_values[0, :, 1]
        else:
            # Format: 2D-Array [Samples, Features]
            actual_values = shap_values[0]

        # 5. Base Value (Erwartungswert) sicher extrahieren
        base_val = explainer.expected_value
        if isinstance(base_val, (list, np.ndarray)):
            base_val = base_val[1] # Erwartungswert für die positive Klasse

        return {
            "base_value": float(base_val),
            "shap_values": actual_values.tolist(),
            "feature_names": features
        }
    
    def get_anchor_explanation(self, input_df, model_type="scout", df_train=None):
      
        model = self.scout_model if model_type == "scout" else self.judge_model
        features = self.scout_features if model_type == "scout" else self.judge_features
        
        if model is None: 
            return {"error": "Modell nicht geladen"}

        instance = input_df[features].values
        
        # 1. Perturbation (Rauschen) für die Umgebung
        # Wir nutzen 20% relatives Rauschen für eine gute Abdeckung
        noise = np.random.normal(0, 0.2, (1000, len(features))) * instance
        noise += np.random.normal(0, 0.05, (1000, len(features)))
        perturbed_data = np.clip(instance + noise, 0, None)

        perturbed_df = pd.DataFrame(perturbed_data, columns=features)

        # 2. Wahrscheinlichkeiten abfragen (für Nuancen in den Top 5)
        if model_type == "scout":
            # Hier nutzen wir unsere neue "safe" Methode inkl. Compliance-Check
            predictions, _ = self.predict_scout(perturbed_df)
        else:
            # Für den Judge nutzen wir die normale Wahrscheinlichkeit
            if hasattr(model, "predict_proba"):
                predictions = model.predict_proba(perturbed_df)[:, 1]
            else:
                predictions = model.predict(perturbed_df)
        
        # 3. Den Erklärungs-Baum trainieren
        surrogate_tree = DecisionTreeRegressor(max_depth=3)
        surrogate_tree.fit(perturbed_data, predictions)
        
        # 4. Roh-Regeln extrahieren
        tree_rules = export_text(surrogate_tree, feature_names=list(features))
        rules_list = [line.strip() for line in tree_rules.split('\n') if len(line.strip()) > 0]

        # 5. KRITISCHE SCHWELLENWERTE EXTRAHIEREN
        # Wir suchen nach Pfaden, die den Score unter 0.90 ziehen
        critical_thresholds = []
        lines = rules_list
        for i, line in enumerate(lines):
            if "value:" in line:
                # Extrahiere den Zahlenwert aus [0.XX]
                val_match = re.search(r"\[([0-9.]+)\]", line)
                if val_match:
                    val = float(val_match.group(1))
                    if val < 0.90: # Unsere Warnschwelle
                        # Finde die Bedingung direkt über diesem Wert
                        condition = lines[i-1].replace("|", "").replace("-", "").strip()
                        critical_thresholds.append(
                            f"Risiko-Szenario: Wenn {condition}, sinkt Konfidenz auf {val*100:.1f}%"
                        )

        # Aktuellen Punkt-Score für die Response berechnen
        if model_type == "scout":
            current_prob, _ = self.predict_scout(input_df[features])
            current_prob = current_prob[0]
        else:
            current_prob = model.predict_proba(input_df[features])[0][1] if hasattr(model, "predict_proba") else model.predict(input_df[features])[0]

        return {
            "logic_tree": rules_list,
            "critical_thresholds": list(set(critical_thresholds)), # Duplikate entfernen
            "confidence_score": round(float(current_prob), 4),
            "is_robust": len(critical_thresholds) == 0,
            "model_type": model_type
        }