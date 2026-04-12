from app.core.data_gen import run_data_generation
from fastapi import APIRouter, HTTPException, UploadFile, File, Body
from app.core.engine import SupplyChainAI
import pandas as pd
import os
import joblib
import shutil
import json
from pydantic import BaseModel

router = APIRouter()
ai = SupplyChainAI()
DATA_FILE = "supply_chain_data.csv"
SETTINGS_FILE = "app/core/settings.json"

class Settings(BaseModel):
    default_order_quantity: int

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
    
    # Wir bauen das Buffet exakt so auf, wie das Frontend es sieht
    candidates_map = {p_id: get_stable_top_5(p_id, df, ai) for p_id in all_part_ids}
    
    # Der Judge wählt nun NUR noch aus diesen Listen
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

@router.post("/anchors")
def anchor_route(data: dict, model_type: str = "scout", part_id: int = 1): # part_id hinzugefügt
    try:
        input_df = pd.DataFrame([data])
        return ai.get_anchor_explanation(input_df, model_type, part_id=part_id)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    
def get_stable_top_5(p_id, df, ai_model):
    part_df = df[df['part_id'] == p_id].copy()
    if part_df.empty: return []

    part_df = ai._prepare_scout_features(part_df)
    
    # NEU: Den spezifischen Scout für diese ID holen
    model = ai_model.scout_models.get(int(p_id))
    
    if model:
        X = part_df[ai_model.scout_features]
        part_df['scout_score'] = model.predict_proba(X)[:, 1]
    else:
        part_df['scout_score'] = 0.0 # Fallback
    
    return part_df.sort_values(
        by=['scout_score', 'price'], 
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
    
@router.post("/settings")
def update_settings(settings: Settings):
    try:
        with open(SETTINGS_FILE, "w") as f:
            json.dump(settings.dict(), f)
        return {"message": "Settings updated successfully"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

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

@router.get("/settings", response_model=Settings)
def get_settings():
    if not os.path.exists(SETTINGS_FILE):
        return {"default_order_quantity": 1000}
    with open(SETTINGS_FILE, "r") as f:
        return json.load(f)

@router.get("/sample_data")
def sample_data_route(model_type: str = "scout"):
    try:
        if not os.path.exists(DATA_FILE):
            raise HTTPException(status_code=404, detail="Datenbasis fehlt.")
        
        df_all = pd.read_csv(DATA_FILE)

        if model_type == "scout":
            # --- WICHTIG: Erst transformieren, dann Spalten wählen ---
            df_prepared = ai._prepare_scout_features(df_all)
            
            # Jetzt existiert 'tech_stack_score' im DataFrame
            sample_row = df_prepared[list(ai.scout_features) + ['part_id']].sample(1).iloc[0]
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