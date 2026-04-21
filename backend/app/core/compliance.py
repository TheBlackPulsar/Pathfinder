import joblib
import os
import yaml
import multiprocessing

# Warnung CPU Kerne beheben
os.environ["LOKY_MAX_CPU_COUNT"] = str(multiprocessing.cpu_count())
joblib.parallel_config(backend="threading")

class ComplianceEngine:
    def _get_effective_rules(self, part_id):
        """Lädt Regeln mit optionalem Strict-Override Mechanismus."""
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
            
            # Prüfe, ob spezifische Regeln alles überschreiben dürfen
            strict_override = global_rules.get("strict_override", False)

            if strict_override:
                # Verhalten: Alles wird starr überschrieben
                effective = global_rules.copy()
                effective.update(part_specific)
            else:
                # Verhalten: Global ist gesetzt, spezifische Regeln dürfen nur verschärfen
                effective = global_rules.copy()
                for key, val in part_specific.items():
                    # Wir schützen max_country_risk und andere Limits davor, 
                    # durch lockere lokale Werte (wie 1.0) ausgehebelt zu werden
                    if key in ['max_country_risk', 'min_reliability', 'max_co2', 'max_lead_time']:
                        # Bei Risiken/LeadTime wollen wir das strengere Limit (min/max Logik)
                        if key == 'max_country_risk':
                            effective[key] = min(global_rules.get(key, 1.0), val)
                        elif key == 'max_lead_time':
                            effective[key] = min(global_rules.get(key, 999), val)
                        # ... weitere Logik nach Bedarf
                    else:
                        effective[key] = val
            
            return effective
            
        except Exception as e:
            print(f"Fehler beim Laden der Regeln für Part {part_id}: {e}")
            return {}

    def is_compliant(self, row):
        """Prüft, ob eine Zeile die definierten Compliance-Regeln einhält."""
        rules = self._get_effective_rules(row.get('part_id'))
        
        # Falls keine Regeln definiert sind, erlauben wir es (Default=True)
        if not rules:
            return True
            
        # Logik-Check
        if row.get('country_risk', 0) > rules.get('max_country_risk', 1.0):
            return False
        if row.get('reliability', 1) < rules.get('min_reliability', 0):
            return False
        if row.get('co2_per_unit', 0) > rules.get('max_co2', 999999.0):
            return False
            
        # Beispiel für Listen-Prüfung (Norms)
        required_norms = rules.get('required_norms', [])
        if required_norms and row.get('norm_system') not in required_norms:
            return False
            
        return True