import pandas as pd
import numpy as np
import os
import shap
from sklearn.tree import DecisionTreeRegressor, export_text
from alibi.explainers import AnchorTabular, ALE

class XAIExplainer:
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
    
    def get_ale_values(self, X_background, feature_name, model_type="scout", part_id=1):
        """
        Berechnet ALE-Werte für ein spezifisches Feature.
        
        :param X_background: Ein DataFrame mit repräsentativen Daten (z.B. Trainingsdaten-Sample)
        :param feature_name: Der Name des Features, für das der Plot erstellt werden soll
        """
        # 1. Modell auswählen
        if model_type == "scout":
            model = self.scout_models.get(int(part_id))
        else:
            model = self.judge_model
            
        if model is None:
            return {"error": "Modell nicht gefunden"}

        # 2. ALE Explainer initialisieren
        # predict_fn muss eine Funktion sein, die Modellvorhersagen als Array zurückgibt
        predict_fn = model.predict_proba if hasattr(model, "predict_proba") else model.predict
        
        ale = ALE(predict_fn, feature_names=self.scout_features if model_type == "scout" else self.judge_features)
        
        # 3. ALE berechnen
        # X_background sollte ein repräsentativer Datensatz (z.B. X_train) sein
        exp = ale.explain(X_background.values)
        
        # 4. Daten für das Frontend extrahieren
        idx = (self.scout_features if model_type == "scout" else self.judge_features).index(feature_name)
        
        return {
            "feature": feature_name,
            "ale_values": exp.ale_values[idx].tolist(),
            "feature_values": exp.feature_values[idx].tolist()
        }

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
        if os.path.exists(self.data_path):
            df = pd.read_csv(self.data_path) 
            df = self._prepare_scout_features(df)
            return df
        return None

    def get_local_sensitivity_tree(self, input_df, model_type="scout", part_id=1):
        """Erstellt ein lokales Surrogat-Modell und markiert den Pfad des Samples"""
        
        # 1. Modell und Features wählen (unverändert)
        if model_type == "scout":
            model = self.scout_models.get(int(part_id))
            features = self.scout_features
        else:
            model = self.judge_model
            features = self.judge_features
        
        if model is None: return {"error": f"Modell {model_type} (ID {part_id}) nicht geladen"}

        # 2. Daten vorbereiten & Perturbation
        # Das Original-Sample als Basis
        instance = input_df[features].values.astype(float).reshape(1, -1)
        
        # 1000 Varianten erzeugen
        noise = np.random.normal(0, 0.15, (1000, len(features))) * instance
        perturbed_data = np.clip(instance + noise, 0, None)
        perturbed_df = pd.DataFrame(perturbed_data, columns=features)
        
        if model_type == "scout":
            perturbed_df['part_id'] = int(part_id)
            predictions, _ = self.predict_scout(perturbed_df)
        else:
            predictions = model.predict_proba(perturbed_df)[:, 1] if hasattr(model, "predict_proba") else model.predict(perturbed_df)

        # 3. Den Surrogat-Baum trainieren
        surrogate_tree = DecisionTreeRegressor(max_depth=3, random_state=42)
        surrogate_tree.fit(perturbed_data, predictions)
        
        # --- NEU: VALIDIERUNG (Fidelity Score) ---
        # Wie gut erklärt der Baum den Random Forest an dieser Stelle?
        fidelity_r2 = surrogate_tree.score(perturbed_data, predictions)

        if fidelity_r2 < 0.5:
            print(f"Niedrige Fidelity (R2 = {fidelity_r2:.4f})")

        # --- NEU: PATH HIGHLIGHTING ---
        # Wir finden heraus, welche Knoten die 'instance' (das Original) durchläuft
        node_indicator = surrogate_tree.decision_path(instance)
        leaf_id = surrogate_tree.apply(instance)[0]
        # IDs der durchlaufenen Knoten
        node_index = node_indicator.indices[node_indicator.indptr[0]:node_indicator.indptr[1]]

        # Pfad-Logik in Textform extrahieren
        active_path_rules = []
        for node_id in node_index:
            # Wenn es kein Blatt ist, gibt es eine Entscheidungskante
            if surrogate_tree.tree_.children_left[node_id] != -1:
                feat_idx = surrogate_tree.tree_.feature[node_id]
                threshold = surrogate_tree.tree_.threshold[node_id]
                feat_name = features[feat_idx]
                val = instance[0, feat_idx]
                
                direction = "≤" if val <= threshold else ">"
                active_path_rules.append(f"{feat_name} ({val:.2f}) {direction} {threshold:.2f}")

        # 4. Regeln extrahieren (für die komplette Baum-Visualisierung)
        tree_rules = export_text(surrogate_tree, feature_names=list(features))
        rules_list = [line.strip() for line in tree_rules.split('\n') if len(line.strip()) > 0]

        # 5. Aktuellen Status (Prediction) ermitteln
        if model_type == "scout":
            temp_df = input_df[features].copy()
            temp_df['part_id'] = int(part_id)
            current_prob, _ = self.predict_scout(temp_df)
            current_prob = current_prob[0]
        else:
            current_prob = model.predict_proba(input_df[features])[0][1] if hasattr(model, "predict_proba") else model.predict(input_df[features])[0]

        return {
            "logic_tree": rules_list,
            "fidelity_r2": round(float(fidelity_r2), 4),
            "active_path": active_path_rules,
            "current_prediction": round(float(current_prob), 4),
            "surrogate_prediction": round(float(surrogate_tree.predict(instance)[0]), 4),
            "part_id": part_id,
            "status": "trustworthy" if fidelity_r2 > 0.7 else "unstable"
        }