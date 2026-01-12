from app.core.data_gen import run_data_generation
from fastapi import APIRouter, HTTPException
from app.core.engine import SupplyChainAI
import pandas as pd
import os
import joblib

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
    if not os.path.exists(DATA_FILE) or ai.scout_model is None:
        raise HTTPException(status_code=400, detail="Modelle nicht trainiert oder Daten fehlen")
        
    df = pd.read_csv(DATA_FILE)
    all_part_ids = sorted(df['part_id'].unique().tolist())
    
    # 1. Scout-Phase: Top 5 pro Teil finden
    candidates_map = {}
    for p_id in all_part_ids:
        part_df = df[df['part_id'] == p_id].copy()
        X = part_df[ai.scout_features]
        part_df['scout_score'] = ai.scout_model.predict_proba(X)[:, 1]
        top_5 = part_df.sort_values('scout_score', ascending=False).head(5).to_dict(orient='records')
        candidates_map[int(p_id)] = top_5
        
    # 2. Optimizer-Phase: Synergien prüfen
    results = ai.optimize(candidates_map)
    return results

@router.post("/evaluate")
def evaluate_route(suppliers: list):
    """Für manuelle Änderungen im Frontend"""
    return ai.evaluate(suppliers)

@router.post("/generate_data")
def generate_data():
    try:
        msg = run_data_generation()
        return {"status": "success", "message": msg}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Fehler bei der Datengenerierung: {str(e)}")
    
@router.get("/proposals/{part_id}")
def scout_route(part_id: int):
    if not os.path.exists(DATA_FILE):
        raise HTTPException(status_code=404, detail="Datenbasis fehlt.")
        
    try:
        df_all = pd.read_csv(DATA_FILE)
        proposals = ai.scout(part_id, df_all)
        
        if not proposals:
            raise HTTPException(status_code=404, detail=f"Keine Lieferanten für Part {part_id} gefunden.")
            
        return {
            "part_id": part_id,
            "proposals": proposals
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    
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