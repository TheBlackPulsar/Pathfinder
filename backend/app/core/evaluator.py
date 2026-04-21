import pandas as pd
import joblib
import os
import multiprocessing

# Warnung CPU Kerne beheben
os.environ["LOKY_MAX_CPU_COUNT"] = str(multiprocessing.cpu_count())
joblib.parallel_config(backend="threading")

class SupplyChainEvaluator:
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