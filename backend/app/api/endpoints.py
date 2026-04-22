from app.core.data_gen import run_data_generation
from fastapi import APIRouter, HTTPException, UploadFile, File, Body
from app.core.engine import SupplyChainAI
import pandas as pd
import os
import joblib
import shutil
import yaml
from pydantic import BaseModel
import traceback

router = APIRouter()
ai = SupplyChainAI()
DATA_FILE = "supply_chain_data.csv"
SETTINGS_FILE = "app/core/settings.yaml"
SETTINGS_DEFAULT_FILE = "app/core/settings_default.yaml"

class Settings(BaseModel):
    default_order_quantity: int

def load_config(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        # yaml.safe_load ist der Standard für sicheres Einlesen von YAML
        return yaml.safe_load(f)

@router.post("/train")
def train_route():
    if not os.path.exists(DATA_FILE):
        raise HTTPException(status_code=404, detail="CSV nicht gefunden")
    try:
        # Ruft die Trainings-Pipeline in der Engine auf
        msg = ai.train(DATA_FILE)
        return {"status": "success", "message": msg}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Training fehlgeschlagen: {str(e)}")

@router.post("/optimize")
def optimize_route():

    df = pd.read_csv(DATA_FILE)
    all_part_ids = sorted(df['part_id'].unique().tolist())
    
    # 2. Buffet mit der AKTUELLEN Menge aufbauen
    candidates_map = {p_id: get_stable_top_5(p_id, df, ai) for p_id in all_part_ids}
    
    # 3. Optimierung starten
    return ai.optimize(candidates_map)

@router.post("/evaluate")
def evaluate_route(suppliers: list = Body(...)):
    """Berechnet Kosten und Risiko für eine spezifische Auswahl"""
    try:
        if not suppliers or len(suppliers) == 0:
            return {
                "calculator": {"total_cost": 0, "total_co2": 0, "max_lead_time": 0},
                "judge": {"risk_score": 0, "status": "Unknown"}
            }
        
        # Die KI-Klasse berechnet nun basierend auf der Liste
        return ai.evaluate(suppliers)
    except Exception as e:
        print(f"Evaluation Error: {e}")
        return {"error": str(e), "status": "Error"}

@router.post("/generate_data")
def generate_data():
    try:
        msg = run_data_generation()
        return {"status": "success", "message": msg}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Fehler bei der Datengenerierung: {str(e)}")

@router.post("/shap_values")
def shap_route(data: dict, model_type: str = "scout", part_id: int = 1): # part_id hinzugefügt
    try:
        input_df = pd.DataFrame([data])
        # Reicht die part_id an die Engine weiter
        return ai.get_shap_values(input_df, model_type, part_id=part_id)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.post("/explainlocal")
def local_explanation_route(data: dict, model_type: str = "scout", part_id: int = 1):
    try:
        input_df = pd.DataFrame([data])
        
        # Aufruf der aktualisierten Logik
        explanation = ai.get_local_sensitivity_tree(input_df, model_type, part_id=part_id)
        
        # Zusätzlicher Backend-Print für den API-Status
        r2 = explanation.get("fidelity_r2", 0)
        status = "OK" if r2 >= 0.5 else "UNSTABLE"
        print(f"API Call /explain-local: {model_type} (ID {part_id}) -> Fidelity: {r2:.4f} [{status}]")
            
        return explanation
    except Exception as e:
        print(f"ERROR in /explain-local: {str(e)}") # Fehler-Logging
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))
    
def get_stable_top_5(p_id, df, ai_model, quantity=None):
    """
    Berechnet die besten 5 Lieferanten basierend auf Compliance-Filterung,
    effektiven Kosten und dem KI-Scout-Score.
    """
    # 1. Datenbasis für das Teil isolieren
    part_df = df[df['part_id'] == p_id].copy()
    if part_df.empty: 
        return []

    # 2. DER TÜRSTEHER: Compliance-Filter
    # Entfernt alle Lieferanten, die laut is_compliant(row) False zurückgeben
    part_df = part_df[part_df.apply(ai_model.is_compliant, axis=1)]
    
    if part_df.empty:
        return [] # Wenn niemand die Regeln erfüllt, gibt es keine Vorschläge

    # 3. Mengenermittlung
    if quantity is None:
        quantity = ai_model._get_quantity_for_part(p_id)

    # 4. Berechnung der effektiven Kosten für die verbleibenden Kandidaten
    eff_costs = []
    for _, row in part_df.iterrows():
        # Wir übergeben die Zeile als DataFrame-Kopie für die Kostenberechnung
        c = ai_model._calculate_effective_costs(pd.DataFrame([row]), order_quantity=quantity)
        eff_costs.append(c)
    
    part_df['effective_total_cost'] = eff_costs

    # 5. Scout-Score Berechnung (nur für die complianten Kandidaten)
    part_df_prepared = ai_model._prepare_scout_features(part_df)
    model = ai_model.scout_models.get(int(p_id))
    
    if model:
        X = part_df_prepared[ai_model.scout_features]
        part_df['scout_score'] = model.predict_proba(X)[:, 1]
    else:
        part_df['scout_score'] = 0.0
    
    # 6. Sortierung: Erst nach Scout-Score (Qualität), dann nach Kosten
    return part_df.sort_values(
        by=['scout_score', 'effective_total_cost'], 
        ascending=[False, True]
    ).head(5).to_dict(orient='records')

@router.post("/upload_csv")
async def upload_csv(file: UploadFile = File(...)):
    target_path = r"E:\Pathlight\backend\supply_chain_data.csv"
    try:
        with open(target_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        return {"status": "success", "message": f"Datei erfolgreich nach {target_path} kopiert."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Upload fehlgeschlagen: {str(e)}")
    
@router.get("/settings")
def get_settings():
    try:
        with open(SETTINGS_FILE, "r", encoding="utf-8") as f:
            raw_content = f.read()
        
        # Parse mit PyYAML für das Frontend-Logik-Objekt
        # safe_load ist sicher und verarbeitet YAML korrekt
        data = yaml.safe_load(raw_content)
        
        return {"data": data, "raw": raw_content}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Fehler beim Laden der Settings: {str(e)}")

# 2. POST: Speichert den Rohtext 1:1
@router.post("/settings")
def update_settings(payload: dict = Body(...)):
    raw_content = payload.get("raw_content")
    
    if not raw_content:
        raise HTTPException(status_code=400, detail="Kein Inhalt empfangen")

    # Validierung: Prüfen, ob das YAML valide ist
    try:
        yaml.safe_load(raw_content)
    except yaml.YAMLError as e:
        raise HTTPException(status_code=400, detail=f"YAML-Syntax-Fehler: {str(e)}")
    
    # Speichern
    with open(SETTINGS_FILE, "w", encoding="utf-8") as f:
        f.write(raw_content)
        
    return {"status": "success"}
    
@router.get("/settings/defaults")
def get_default_settings():
    # Lädt einfach die Datei und gibt sie zurück, ohne etwas zu schreiben
    return {"data": load_config(SETTINGS_DEFAULT_FILE)}

@router.get("/proposals/{part_id}")
def get_proposals(part_id: int):
    df = pd.read_csv(DATA_FILE)
    return {"part_id": part_id, "proposals": get_stable_top_5(part_id, df, ai)}
    
@router.get("/feature_importance")
def feature_importance_route(model_type: str = "scout", part_id: int = 1):
    # part_id wird jetzt an die Engine übergeben
    importance = ai.get_feature_importance(model_type, part_id=part_id)
    if not importance:
        raise HTTPException(status_code=400, detail="Modell nicht gefunden")
    return importance

@router.get("/analysis_data")
def analysis_data_route(feature_name: str, model_type: str = "scout", part_id: int = 1):
    
    # 1. Get the background data
    X_background = ai._get_background_data(model_type, part_id)
    
    # 2. Call the traffic controller that selects ALE or Categorical logic
    # This now handles the branching logic internally
    data = ai.get_analysis_data(X_background, feature_name, model_type, part_id)
    
    # 3. Standardized response
    if not data:
        raise HTTPException(status_code=404, detail="Analysis could not be generated.")
        
    return data

@router.get("/confusion_matrix")
def confusion_route(model_type: str = "scout", part_id: int = 1):
    metrics = joblib.load("models/metrics.pkl")
    
    # Bei Scouts müssen wir jetzt in die Unter-Struktur schauen
    if model_type == "scout":
        # Erwartet in metrics.pkl: {"scout": {1: [[...]], 2: [[...]]}, "judge": [[...]]}
        matrix = metrics["scout"].get(int(part_id), metrics["scout"].get(1))
    else:
        matrix = metrics["judge"]
        
    return {
        "labels": ["Geringes Risiko", "Hohes Risiko"],
        "matrix": matrix
    }

@router.post("/settings/reset")
def reset_settings():
    try:
        if not os.path.exists(SETTINGS_DEFAULT_FILE):
            raise HTTPException(status_code=404, detail="Default settings file not found")
        
        # 1. Datei kopieren
        shutil.copy2(SETTINGS_DEFAULT_FILE, SETTINGS_FILE)
        
        # 2. Rohtext einlesen
        with open(SETTINGS_FILE, "r", encoding="utf-8") as f:
            raw_content = f.read()
            
        # 3. Logik-Daten für die App via yaml.safe_load laden
        data = yaml.safe_load(raw_content)
            
        # 4. Beides zurückgeben: Das Objekt für die App-Logik und den Rohtext für den Editor
        return {
            "status": "reset", 
            "data": data,
            "raw": raw_content  # WICHTIG: Damit der Editor nach dem Reset wieder Kommentare hat
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Fehler beim Zurücksetzen: {str(e)}")

@router.get("/sample_data")
def sample_data_route(model_type: str = "scout"):
    try:
        if not os.path.exists(DATA_FILE):
            raise HTTPException(status_code=404, detail="Datenbasis fehlt.")
        
        df_all = pd.read_csv(DATA_FILE)

        if model_type == "scout":
            # --- WICHTIG: Erst transformieren, dann Spalten wählen ---
            df_prepared = ai._prepare_scout_features(df_all)

            cols = list(ai.scout_features) + ['part_id', 'part_name']
            valid_cols = [c for c in cols if c in df_prepared.columns]
            
            # Jetzt existiert 'tech_stack_score' im DataFrame
            sample_row = df_prepared[valid_cols].sample(1).iloc[0]
            return sample_row.to_dict()

        elif model_type == "judge":
            # Beim Judge ist es ähnlich: Wir brauchen eine Kette
            all_part_ids = df_all['part_id'].unique()
            random_chain = []
            for p_id in all_part_ids:
                part_suppliers = df_all[df_all['part_id'] == p_id]
                if not part_suppliers.empty:
                    random_chain.append(part_suppliers.sample(1).iloc[0])
            
            chain_df = pd.DataFrame(random_chain)
            
            # _calculate_judge_features ruft intern bereits _prepare_scout_features auf,
            # daher sollte das hier (wie du es hattest) funktionieren.
            return ai._calculate_judge_features(chain_df)

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    
@router.get("/gpi_data")
def get_gpi_data():
    """
    Liest das GPI CSV ein und gibt ein Mapping {CountryName: {score, rank}} zurück.
    Optimiert für die Frontend-Nutzung zur Risikokartierung.
    """
    csv_file = "global_peace_index_2023.csv"
    
    if not os.path.exists(csv_file):
        raise HTTPException(status_code=404, detail="GPI CSV Datei nicht gefunden")
    
    try:
        df = pd.read_csv(csv_file, usecols=['Country', 'Overall Scores', 'iso3c'])
        # Mapping der Namen, falls nötig (z.B. CSV vs GeoJSON)
        name_mapping = {
            "United States of America": "United States",
            "Czech Republic": "Czechia",
            "Bosnia and Herzegovina": "Bosnia and Herz.",
            "Dominican Republic": "Dominican Rep.",
            "Central African Republic": "Central African Rep."
        }
        
        gpi_results = {}
        # Spalten sind 'Country', 'Overall Scores'
        for _, row in df.iterrows():
            raw_name = row['Country']
            clean_name = name_mapping.get(raw_name, raw_name)
            
            gpi_results[clean_name] = {
                "score": float(row['Overall Scores']),
                "iso3c": row['iso3c']
            }
            
        return gpi_results
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))