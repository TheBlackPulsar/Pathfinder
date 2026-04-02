from app.core.data_gen import run_data_generation
from fastapi import APIRouter, HTTPException, UploadFile, File, Body
from app.core.engine import SupplyChainAI
import pandas as pd
import os
import joblib
import shutil

router = APIRouter()
ai = SupplyChainAI()
DATA_FILE = "supply_chain_data.csv"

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
def shap_route(data: dict, model_type: str = "scout"):
    """
    data: Erwartet ein Dictionary der Features, z.B. {"price": 100, ...}
    """
    try:
        # Wir zwingen Pandas, das Dictionary als eine Zeile (Row) zu interpretieren
        input_df = pd.DataFrame([data])
        
        # DEBUG-PRINT: Schau in dein Terminal, was hier ausgegeben wird!
        print(f"Empfangene Spalten: {input_df.columns.tolist()}")
        
        return ai.get_shap_values(input_df, model_type)
    except Exception as e:
        # Wir geben den Fehler detaillierter zurück
        raise HTTPException(status_code=400, detail=f"Datenformat-Fehler: {str(e)}")
    
@router.post("/anchors")
def anchor_route(data: dict, model_type: str = "scout"):
    try:
        if not os.path.exists(DATA_FILE):
            raise HTTPException(status_code=404, detail="Datenbasis fehlt")
            
        df_all = pd.read_csv(DATA_FILE)
        
        # Für den Judge brauchen wir das Expert-Dataset als Referenz
        if model_type == "judge":
            df_ref = ai._generate_expert_dataset(df_all, iterations=500)
        else:
            df_ref = df_all
            
        input_df = pd.DataFrame([data])
        return ai.get_anchor_explanation(input_df, model_type, df_ref)
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Anchor-Fehler: {str(e)}")
    
def get_stable_top_5(p_id, df, ai_model):
    part_df = df[df['part_id'] == p_id].copy()
    if part_df.empty: return []
    
    X = part_df[ai_model.scout_features]
    # Scout berechnet die Qualität
    part_df['scout_score'] = ai_model.scout_model.predict_proba(X)[:, 1]
    
    # STABILE SORTIERUNG: Erst Score, dann Preis als Tie-Breaker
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

@router.get("/proposals/{part_id}")
def get_proposals(part_id: int):
    df = pd.read_csv(DATA_FILE)
    return {"part_id": part_id, "proposals": get_stable_top_5(part_id, df, ai)}
    
@router.get("/feature_importance")
def feature_importance_route(model_type: str = "scout"):
    """Liefert die Wichtigkeit der einzelnen Features (Bar-Chart Input)"""
    importance = ai.get_feature_importance(model_type)
    if not importance:
        raise HTTPException(status_code=400, detail="Modell nicht trainiert")
    return importance

@router.get("/confusion_matrix")
def confusion_route(model_type: str = "scout"):
    metrics = joblib.load("models/metrics.pkl")
    return {
        "labels": ["Geringes Risiko", "Hohes Risiko"],
        "matrix": metrics[model_type]
    }

@router.get("/sample_data")
def sample_data_route(model_type: str = "scout"):
    try:
        if not os.path.exists(DATA_FILE):
            raise HTTPException(status_code=404, detail="Datenbasis fehlt.")
        
        df_all = pd.read_csv(DATA_FILE)

        if model_type == "scout":
            # Wählt einen zufälligen einzelnen Lieferanten
            sample = df_all[ai.scout_features].sample(1).iloc[0].to_dict()
            return sample

        elif model_type == "judge":
            # Wir simulieren eine komplette Kette (25 Teile)
            # Wir wählen für jede part_id (1-25) zufällig einen Lieferanten
            random_chain = []
            for p_id in range(1, 26):
                part_suppliers = df_all[df_all['part_id'] == p_id]
                if not part_suppliers.empty:
                    random_chain.append(part_suppliers.sample(1).iloc[0])
            
            chain_df = pd.DataFrame(random_chain)
            
            # Jetzt lassen wir die Engine die Features für diese Kette berechnen
            # Das gibt uns exakt das Format, das der Judge für SHAP braucht
            chain_features = ai._calculate_judge_features(chain_df)
            return chain_features

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))