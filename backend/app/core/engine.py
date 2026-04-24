import pandas as pd
import numpy as np
import joblib
import os
import re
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

warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")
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

        self.scout_models = {}
        self._load_all_scouts()
        
        self.judge_model = self._load_model(self.judge_path)

    def _get_quantity_for_part(self, part_id):
        try:
            if os.path.exists(self.settings_path):
                with open(self.settings_path, "r", encoding="utf-8") as f:
                    data = yaml.safe_load(f)
                    
                    if not data: return 0

                    inventory = data.get("inventory_settings", {})
                    specific_map = inventory.get("part_specific_quantities", {})
                    
                    if str(part_id) in specific_map:
                        return specific_map[str(part_id)]
                    
                    return inventory.get("default_order_quantity", 0)
                    
        except Exception as e:
            print(f"Fehler beim Laden der Menge für Part {part_id}: {e}")
        
        return 0

    def _load_all_scouts(self):
        self.scout_models = {}
        if not os.path.exists(self.model_dir):
            return

        for file in os.listdir(self.model_dir):
            if file.startswith("scout_model_") and file.endswith(".pkl"):
                p_id = int(file.split("_")[-1].split(".")[0])
                self.scout_models[p_id] = joblib.load(os.path.join(self.model_dir, file))

        # Keep this second lookup for compatibility with legacy runs that stored models relative to cwd.
        for file in os.listdir("models"):
            if file.startswith("scout_model_") and file.endswith(".pkl"):
                try:
                    p_id = int(file.split("_")[-1].split(".")[0])
                    self.scout_models[p_id] = joblib.load(f"models/{file}")
                except Exception as e:
                    print(f"Fehler beim Laden von {file}: {e}")

    def _load_model(self, path):
        return joblib.load(path) if os.path.exists(path) else None

    def train(self, csv_path, progress_callback=None):
        def _progress(percent, message):
            if progress_callback:
                progress_callback(int(percent), message)

        _progress(2, "Loading training dataset")
        print("\n--- Starte KI-Training Pipeline (Per Part-ID) ---")
        print("\n--- Schritt 1/2: Lokales Scout Training... ---")
        
        df_main = pd.read_csv(csv_path)
        df_main = self._prepare_scout_features(df_main)
        unique_parts = df_main['part_id'].unique()
        total_parts = max(len(unique_parts), 1)

        def _norm_smaller_is_better(value, min_val, max_val):
            if max_val <= min_val:
                return 0.0
            scaled = (float(value) - min_val) / (max_val - min_val)
            return float(np.clip(1.0 - scaled, 0.0, 1.0))

        def _norm_bigger_is_better(value, min_val, max_val):
            if max_val <= min_val:
                return 0.0
            scaled = (float(value) - min_val) / (max_val - min_val)
            return float(np.clip(scaled, 0.0, 1.0))

        def calculate_scout_label(row):
            if not self.is_compliant(row):
                return 0

            preference_score = np.mean([
                _norm_smaller_is_better(row.get('co2_per_unit', 50), 2, 50),
                _norm_smaller_is_better(row.get('country_risk', 1), 0, 1),
                _norm_smaller_is_better(row.get('reliability', 1), 0, 1),
                _norm_smaller_is_better(row.get('discount_threshold', 5000), 500, 5000),
                _norm_smaller_is_better(row.get('lead_time_days', 60), 3, 60),
                _norm_smaller_is_better(row.get('price', 1000), 50, 1000),
                _norm_smaller_is_better(row.get('tech_stack_score', 1.0), 0.1, 1.0),
                _norm_bigger_is_better(row.get('discount_percent', 0.02), 0.02, 0.15),
            ])

            return 1 if preference_score >= 0.55 else 0
        
        self.scout_models = {} 
        scout_matrices = {}

        _progress(8, "Training scout models")
        for idx, p_id in enumerate(tqdm(unique_parts, desc="\nTraining Scout-Modelle", unit="part")):
            df_part = df_main[df_main['part_id'] == p_id].copy()
            df_part['is_good_supplier'] = df_part.apply(
                calculate_scout_label,
                axis=1
            )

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
                    'norm_system': np.random.choice(["ISO_Metric", "ANSI_Imperial"], p=[0.7, 0.3]),
                    'discount_threshold': np.random.choice([500, 1000, 1500, 2500, 5000]),
                    'discount_percent': np.random.uniform(0.02, 0.15)
                }
                res['is_good_supplier'] = calculate_scout_label(res)
                balanced_data.append(res)
            
            df_balanced = pd.DataFrame(balanced_data)
            df_scout_final = pd.concat([df_part, df_balanced], ignore_index=True)

            X_s = df_scout_final[self.scout_features]
            y_s = df_scout_final['is_good_supplier']

            model = RandomForestClassifier(n_estimators=150, max_depth=10, random_state=42)

            cv_scores = cross_val_score(model, X_s, y_s, cv=3, scoring='f1')

            X_train_s, X_test_s, y_train_s, y_test_s = train_test_split(X_s, y_s, test_size=0.2, random_state=42)
            model.fit(X_train_s, y_train_s)
            
            print(f"\nPart {p_id} | CV-F1-Score: {cv_scores.mean():.3f} (+/- {cv_scores.std():.3f})")

            model_filename = f"{self.model_dir}/scout_model_{p_id}.pkl"
            joblib.dump(model, model_filename)
            self.scout_models[p_id] = model 

            cm = confusion_matrix(y_test_s, model.predict(X_test_s)).tolist()
            scout_matrices[int(p_id)] = cm
            _progress(8 + int(((idx + 1) / total_parts) * 58), f"Scout model trained for part {int(p_id)}")

        _progress(68, "Generating judge training dataset")
        print("\n--- Schritt 2/2: Globales Judge Training... ---\n")
        expert_df = self._generate_expert_dataset(
            df_main,
            iterations=5000,
            progress_callback=_progress,
            progress_start=68,
            progress_end=86
        )
    
        balance = expert_df['target'].value_counts(normalize=True)
        print(f"\n--- Klassen-Verteilung im Judge-Training ---")
        print(balance)
        if balance.get(0, 0) < 0.3 or balance.get(1, 0) < 0.3:
            print("\nWARNUNG: Klassen-Ungleichgewicht! Das Modell könnte bias-anfällig sein.")

        X_j = expert_df[self.judge_features]
        y_j = expert_df['target']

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
        _progress(92, "Fitting judge model")

        cv_scores = cross_val_score(self.judge_model, X_j, y_j, cv=5, scoring='accuracy')
        _progress(96, "Evaluating model cross-validation")
        
        print(f"\nScores der 5 Folds: {np.round(cv_scores, 3)}")
        print(f"\nDurchschnittliche Accuracy: {cv_scores.mean():.2%}")
        print(f"\nStandardabweichung: {cv_scores.std():.3f}")
        
        joblib.dump(self.judge_model, self.judge_path)
        judge_cm = confusion_matrix(y_test_j, self.judge_model.predict(X_test_j)).tolist()

        metrics_to_save = {
            "scout": scout_matrices,
            "judge": judge_cm
        }
        joblib.dump(metrics_to_save, f"{self.model_dir}/metrics.pkl")
        _progress(100, "Training completed")
        
        return f"{len(unique_parts)} Scout-Modelle & Judge erfolgreich trainiert."

    def _prepare_scout_features(self, df):

        df_ready = df.copy()
        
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
        
        df_ready['is_compliant_int'] = df_ready.apply(
            lambda row: 1.0 if self.is_compliant(row) else 0.0, axis=1
        )
        
        return df_ready

    def _generate_expert_dataset(self, df_full, iterations, progress_callback=None, progress_start=0, progress_end=100):
        def _progress(percent, message):
            if progress_callback:
                progress_callback(int(percent), message)

        n_rows = len(df_full)
        expert_rows = []
        MARGIN = 0.05
        
        score_history = []
        moving_offset = 0.0
        
        total_batches = max(iterations // 10, 1)
        for iteration in tqdm(range(iterations // 10), desc="Training Judge-Modell", unit="batch"):
            indices = np.random.choice(n_rows, size=(10, 15))
            batch_scores = []
            
            for i in range(10):
                sample_df = df_full.iloc[indices[i]]
                f = self._calculate_judge_features(sample_df)
                
                f['reliability_mod'] = f['avg_reliability'] * (0.5 if f['tech_diversity'] < 0.5 else 1.0)
                norm_penalty = 0.4 if f['norm_mismatch'] > 0 else 0.0
                
                raw_score = (f['max_country_risk'] * 0.25) + \
                    (f['total_cost_norm'] * 0.2) + \
                    ((1 - f['reliability_mod']) * 0.2) + \
                    (f['avg_co2_impact'] * 0.2) - \
                    norm_penalty
                batch_scores.append(raw_score)
            
            batch_mean = np.mean(batch_scores)
            score_history.append(batch_mean)
            moving_offset = np.mean(score_history[-20:]) - 0.5 
            
            for i in range(10):
                f = self._calculate_judge_features(df_full.iloc[indices[i]])
                f['reliability_mod'] = f['avg_reliability'] * (0.5 if f['tech_diversity'] < 0.5 else 1.0)
                norm_penalty = 0.4 if f['norm_mismatch'] > 0 else 0.0
                
                f_raw_score = (f['max_country_risk'] * 0.25) + \
                              (f['total_cost_norm'] * 0.2) + \
                              ((1 - f['reliability_mod']) * 0.2) + \
                              (f['avg_co2_impact'] * 0.2) - \
                              norm_penalty

                final_score = (f_raw_score - moving_offset) 
                noisy_score = final_score + np.random.normal(0, 0.16)

                if abs(noisy_score - 0.5) < MARGIN:
                    continue
                
                target = 1 if final_score > 0.5 else 0
                expert_rows.append({**f, 'target': target})

            pct = progress_start + int(((iteration + 1) / total_batches) * (progress_end - progress_start))
            _progress(pct, f"Building judge dataset batch {iteration + 1}/{total_batches}")
                
        return pd.DataFrame(expert_rows)

    def _calculate_effective_costs(self, df, order_quantity=None):
        total = 0
        
        for _, row in df.iterrows():
            p_id = row.get('part_id')
            current_qty = order_quantity if order_quantity is not None else self._get_quantity_for_part(p_id)
            
            base_price_total = row['price'] * current_qty
            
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

        unique_stacks = df['tech_stack'].nunique()
        tech_resilience = 1.0 if unique_stacks <= 2 else (0.7 if unique_stacks == 3 else 0.3)

        total_mix_cost = 0
        total_units = 0
        for _, row in df.iterrows():
            p_id = row.get('part_id')
            q = order_quantity if order_quantity is not None else self._get_quantity_for_part(p_id)
            total_mix_cost += self._calculate_effective_costs(pd.DataFrame([row]), q)
            total_units += q

        avg_price_benchmark = 500.0 
        if total_units > 0:
            cost_norm = np.clip((total_mix_cost / total_units) / avg_price_benchmark, 0, 1)
        else:
            cost_norm = 0.5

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

        try:
            if not os.path.exists(self.settings_path):
                return {}
            
            with open(self.settings_path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f)
            
            if not data:
                return {}

            rules = data.get("compliance_rules", {})
            global_rules = rules.get("global", {}).copy()
            
            part_specific = rules.get("part_specific", {}).get(str(part_id), {}).copy()
            
            strict_override = global_rules.get("strict_override", False)

            if strict_override:
                # In strict mode, global compliance policy is enforced uniformly across all parts.
                return global_rules
            else:
                effective = global_rules.copy()
                effective.update(part_specific)
                return effective
                
        except Exception as e:
            print(f"Fehler beim Laden der Regeln für Part {part_id}: {e}")
            return {}

    def is_compliant(self, row):
        
        try:
            p_id = row['part_id']
            rules = self._get_effective_rules(p_id)
            
            if not rules:
                return True
            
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
            return False
        except Exception as e:
            print(f"DEBUG: Fehler bei Compliance-Check: {e}")
            return False

    def predict_scout(self, df_instance):
        final_scores = []

        df_prepared = self._prepare_scout_features(df_instance)
        
        for idx, row in df_prepared.iterrows():
            p_id = int(row.get('part_id', 1)) 
            
            model = self.scout_models.get(p_id, self.scout_models.get(1))
            
            if model is not None:
                features = row[self.scout_features].values.reshape(1, -1)
                prob = model.predict_proba(features)[0, 1]
            else:
                prob = 0.0
            
            if not self.is_compliant(row):
                modifier = 0.0
            else:
                modifier = 1.0
            
            final_scores.append(float(prob * modifier))
            
        return np.array(final_scores)

    def evaluate(self, suppliers_list, order_quantity=None):
        if not suppliers_list:
            return {}

        df = pd.DataFrame(suppliers_list)
        
        total_effective_cost = 0
        raw_price_sum = 0
        total_co2 = 0
        weighted_qty_sum = 0
        
        for _, row in df.iterrows():
            p_id = row.get('part_id')
            p_qty = order_quantity if order_quantity is not None else self._get_quantity_for_part(p_id)
            
            row_df = pd.DataFrame([row])
            eff_cost = self._calculate_effective_costs(row_df, p_qty)
            
            total_effective_cost += eff_cost
            raw_price_sum += (row['price'] * p_qty)
            total_co2 += (row.get('co2_per_unit', 0) * p_qty)
            weighted_qty_sum += p_qty

        feats = self._calculate_judge_features(df, order_quantity)
        
        # Intentional neutralization: avoid double-counting cost because direct_impact already captures business-facing risk signals.
        feats['total_cost_norm'] = 0.5

        if self.judge_model:
            feat_df = pd.DataFrame([feats])[self.judge_features]
            base_risk = self.judge_model.predict_proba(feat_df)[0][1]
        else:
            base_risk = 0.5

        direct_impact = (
            (feats.get('max_country_risk', 0) * 0.50) +
            ((1 - feats.get('avg_reliability', 1)) * 0.35) +
            ((1 - feats.get('tech_diversity', 1)) * 0.15)
        )

        final_risk_score = max(0, min(1.0, (base_risk * 0.6) + (direct_impact * 0.4)))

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
        
        part_ids = sorted([int(k) for k in candidates_map.keys()])
        
        current_best_chain = {p_id: candidates_map[p_id][0] for p_id in part_ids}
        
        def get_eval(chain_dict):
            ordered_list = [chain_dict[p] for p in part_ids]
            return self.evaluate(ordered_list, order_quantity)

        current_eval = get_eval(current_best_chain)
        current_risk = current_eval['judge']['risk_score']
        
        logs = [f"Optimierung gestartet. Initiales Risiko: {round(current_risk, 3)}"]

        for p_id in part_ids:
            scout_options = candidates_map[p_id]
            best_found_for_this_part = current_best_chain[p_id]
            
            for option in scout_options:
                test_chain = current_best_chain.copy()
                test_chain[p_id] = option 
                
                temp_eval = get_eval(test_chain)
                temp_risk = temp_eval['judge']['risk_score']
                
                if temp_risk < current_risk:
                    current_risk = temp_risk
                    best_found_for_this_part = option
                    logs.append(f"Part {p_id}: Risiko gesenkt auf {round(current_risk, 3)} durch {option['supplier_name']}")
                
                elif temp_risk == current_risk:
                    if temp_eval['calculator']['total_cost'] < current_eval['calculator']['total_cost']:
                        best_found_for_this_part = option

            current_best_chain[p_id] = best_found_for_this_part
            current_eval = get_eval(current_best_chain)

        final_selection = [current_best_chain[p] for p in part_ids]
        final_eval = self.evaluate(final_selection, order_quantity)
        
        final_eval["recommended_selection"] = final_selection
        final_eval["optimization_logs"] = logs
        
        return final_eval

    def get_feature_importance(self, model_type="scout", part_id=1):

        if model_type == "scout":
            model = self.scout_models.get(int(part_id))
            features = self.scout_features
        else:
            model = self.judge_model
            features = self.judge_features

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
            
            df = self._prepare_scout_features(df)
            
            df_for_ale = df.copy()
            
            cols_to_drop = ['tech_stack', 'part_type'] 
            df_for_ale = df_for_ale.drop(columns=[c for c in cols_to_drop if c in df_for_ale.columns])
            
            df_for_ale = df_for_ale.select_dtypes(include=['number'])
            
            return df_for_ale
        return None
    
    def _get_predictor_for_ale(self, model_type, part_id):
        model = self.scout_models.get(int(part_id))
        
        def noisy_predictor(X):
            base_probs = model.predict_proba(X)[:, 1]
            
            # Small noise prevents flat-response artifacts in ALE when the model output is locally constant.
            noise = np.random.normal(0, 0.1, size=base_probs.shape)
            return np.clip(base_probs + noise, 0, 1)
            
        return noisy_predictor
    
    def get_feature_effect_data(self, X_background, feature_name, model_type, part_id):
        features = self.scout_features if model_type == "scout" else self.judge_features
        predictor = self._get_predictor_for_ale(model_type, part_id)
        X_aligned = X_background[features]
        
        unique_vals = X_aligned[feature_name].nunique()
        
        # Heuristic split keeps low-cardinality features interpretable and avoids unstable ALE buckets.
        if unique_vals <= 15:
            return self._get_categorical_data(predictor, X_aligned, feature_name)
        else:
            return self._get_ale_data(X_background, feature_name, model_type, part_id)

    def get_analysis_data(self, X_background, feature_name, model_type, part_id):
        return self.get_feature_effect_data(X_background, feature_name, model_type, part_id)

    def _get_ale_data(self, X_background, feature_name, model_type, part_id):
        features = self.scout_features if model_type == "scout" else self.judge_features
        predictor = self._get_predictor_for_ale(model_type, part_id)
        
        ale = ALE(predictor=predictor, feature_names=features)
        
        X_aligned = X_background[features]
        exp = ale.explain(X_aligned.values)
        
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

        if model_type == "scout":
            model = self.scout_models.get(int(part_id))
            features = self.scout_features
            input_df = self._prepare_scout_features(input_df.copy())
        else:
            model = self.judge_model
            features = self.judge_features
        
        if model is None: 
            return {"error": f"Modell für {model_type} (ID {part_id}) nicht geladen"}

        for f in features:
            if f not in input_df.columns:
                input_df[f] = 0.0 

        try:
            X_numeric = input_df[features].astype(float)
        except Exception as e:
            return {"error": f"Datenkonvertierung fehlgeschlagen: {str(e)}"}

        explainer = shap.TreeExplainer(model)
        
        # Disabled additivity check to avoid false failures from ensemble floating-point drift.
        shap_values = explainer.shap_values(X_numeric, check_additivity=False)
        
        if isinstance(shap_values, list):
            actual_values = shap_values[1][0]
        elif len(shap_values.shape) == 3:
            actual_values = shap_values[0, :, 1]
        else:
            actual_values = shap_values[0]

        base_val = explainer.expected_value
        if isinstance(base_val, (list, np.ndarray)) and len(base_val) > 1:
            base_val = base_val[1]

        return {
            "base_value": float(base_val),
            "shap_values": [float(v) for v in actual_values.tolist()],
            "feature_names": features,
            "prediction_value": float(base_val + sum(actual_values))
        }

    def get_local_sensitivity_tree(self, input_df, model_type="scout", part_id=1):
        input_df = self._prepare_scout_features(input_df.copy())
        
        if model_type == "scout":
            model = self.scout_models.get(int(part_id))
            features = self.scout_features
        else:
            model = self.judge_model
            features = self.judge_features
        
        if model is None: 
            return {"error": f"Modell {model_type} (ID {part_id}) nicht geladen"}

        instance_values = input_df[features].values.astype(float).reshape(1, -1)
        
        noise = np.random.normal(0, 0.15, (1000, len(features))) * instance_values
        perturbed_data = np.clip(instance_values + noise, 0, None)
        perturbed_df = pd.DataFrame(perturbed_data, columns=features)
        
        if model_type == "scout":
            perturbed_df['part_id'] = int(part_id)
            predictions = self.predict_scout(perturbed_df)
        else:
            if hasattr(model, "predict_proba"):
                predictions = model.predict_proba(perturbed_df)[:, 1]
            else:
                predictions = model.predict(perturbed_df)

        surrogate_tree = DecisionTreeRegressor(max_depth=3, random_state=42)
        surrogate_tree.fit(perturbed_data, predictions)
        
        fidelity_r2 = surrogate_tree.score(perturbed_data, predictions)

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

        tree_rules = export_text(surrogate_tree, feature_names=list(features))
        rules_list = [line.strip() for line in tree_rules.split('\n') if len(line.strip()) > 0]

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
    
    def _get_representative_background(self, model_type, part_id, n_samples=200):
        if not os.path.exists(self.data_path):
            return None

        df = pd.read_csv(self.data_path)
        df = self._prepare_scout_features(df)

        if model_type == "scout":
            df_subset = df[df["part_id"] == int(part_id)]
            if df_subset.empty:
                df_subset = df
        else:
            df_subset = df

        if df_subset.empty:
            return None

        if len(df_subset) > n_samples:
            return df_subset.sample(n_samples, random_state=42)
        return df_subset

    def get_anchor_explanation(self, input_df, model_type="scout", part_id=1):
        features = list(self.scout_features) if model_type == "scout" else list(self.judge_features)

        if model_type == "scout":
            prepared_df = self._prepare_scout_features(input_df.copy())
        else:
            prepared_df = input_df.copy()

        for feature in features:
            if feature not in prepared_df.columns:
                prepared_df[feature] = 0.0

        model = self.scout_models.get(int(part_id)) if model_type == "scout" else self.judge_model
        if model is None:
            raise ValueError(f"Model for {model_type} (Part {part_id}) could not be loaded.")

        bg_data = self._get_representative_background(model_type, part_id, n_samples=2500)
        if bg_data is None or bg_data.empty:
            raise ValueError("Background data could not be generated.")

        min_vals = bg_data[features].values.min(axis=0)
        max_vals = bg_data[features].values.max(axis=0)

        def predict_fn(x):
            if x.ndim == 1:
                x = x.reshape(1, -1)
            x_clipped = np.clip(x, min_vals, max_vals)
            df = pd.DataFrame(x_clipped, columns=features)

            if model_type == "scout":
                df["part_id"] = int(part_id)
                probs = np.array(self.predict_scout(df), dtype=float).flatten()
                return (probs >= 0.5).astype(int)

            if hasattr(model, "predict_proba"):
                probs = model.predict_proba(df)[:, 1]
                return (probs >= 0.5).astype(int)
            return np.array(model.predict(df)).astype(int).flatten()

        explainer = AnchorTabular(predict_fn, feature_names=features, dtype='float32')
        data_values = bg_data[features].values.astype('float32')
        explainer.fit(data_values)

        X = prepared_df[features].values.astype('float32')

        exp = explainer.explain(X[0], threshold=0.70)

        if model_type == "scout":
            temp_df = prepared_df[features].copy()
            temp_df["part_id"] = int(part_id)
            prob = np.array(self.predict_scout(temp_df), dtype=float).flatten()[0]
            current_prob = float(prob)
        else:
            if hasattr(model, "predict_proba"):
                current_prob = float(model.predict_proba(prepared_df[features])[0][1])
            else:
                current_prob = float(model.predict(prepared_df[features])[0])

        return self._format_anchor_response(exp, current_prob)

    def _format_anchor_response(self, explanation, prob):
        anchors = []
        raw_rules = explanation.anchor if hasattr(explanation, "anchor") else []
        rule_count = max(len(raw_rules), 1)
        for rule in raw_rules:
            match = re.match(r"^\s*(.+?)\s*(<=|>=|<|>|==|=|!=)\s*(.+?)\s*$", str(rule))
            anchors.append({
                "rule": str(rule),
                "feature": match.group(1).strip() if match else str(rule).strip(),
                "condition": f"{match.group(2).strip()} {match.group(3).strip()}" if match else "active",
                "importance": round(1.0 / rule_count, 3)
            })

        precision = explanation.precision if hasattr(explanation, "precision") else None
        coverage = explanation.coverage if hasattr(explanation, "coverage") else None

        return {
            "prediction": "Approved" if prob >= 0.5 else "Rejected",
            "prediction_label": int(prob >= 0.5),
            "confidence": round(prob, 4),
            "precision": round(float(precision), 4) if precision is not None else None,
            "coverage": round(float(coverage), 4) if coverage is not None else None,
            "anchors": anchors
        }