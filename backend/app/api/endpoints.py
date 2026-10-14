from fastapi import APIRouter, HTTPException, UploadFile, File, Body

from app.core.supply_chain.data_generation import run_data_generation
from app.core.supply_chain.bootstrap import ensure_runtime_artifacts
from app.core.supply_chain import SupplyChainAI
from app.core.supply_chain.paths import supply_chain_paths

import pandas as pd
import os
import joblib
import shutil
import yaml
import threading
from pydantic import BaseModel
import traceback

router = APIRouter()
ensure_runtime_artifacts()
ai = SupplyChainAI()
_APP_PATHS = supply_chain_paths()
DATA_FILE = _APP_PATHS["data_path"]
SETTINGS_FILE = _APP_PATHS["settings_path"]
SETTINGS_DEFAULT_FILE = _APP_PATHS["settings_default_path"]
_progress_lock = threading.Lock()
_operation_progress = {
    "train": {"state": "idle", "progress": 0, "message": "Idle"},
    "generate_data": {"state": "idle", "progress": 0, "message": "Idle"}
}

def _set_operation_progress(operation: str, state: str, progress: int, message: str):
    with _progress_lock:
        _operation_progress[operation] = {
            "state": state,
            "progress": int(max(0, min(100, progress))),
            "message": message
        }

def _get_operation_progress(operation: str):
    with _progress_lock:
        return _operation_progress.get(operation, {"state": "unknown", "progress": 0, "message": "Unknown operation"}).copy()

class Settings(BaseModel):
    default_order_quantity: int

def load_config(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

@router.post("/train")
def train_route():
    if not os.path.exists(DATA_FILE):
        raise HTTPException(status_code=404, detail="CSV nicht gefunden")
    try:
        _set_operation_progress("train", "running", 1, "Starting model training")
        msg = ai.train(
            DATA_FILE,
            progress_callback=lambda p, m: _set_operation_progress("train", "running", p, m)
        )
        _set_operation_progress("train", "completed", 100, "Training completed")
        return {"status": "success", "message": msg}
    except Exception as e:
        _set_operation_progress("train", "error", 100, f"Training failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Training fehlgeschlagen: {str(e)}")

@router.post("/optimize")
def optimize_route():

    df = pd.read_csv(DATA_FILE)
    all_part_ids = sorted(df['part_id'].unique().tolist())
    
    candidates_map = {p_id: get_stable_top_5(p_id, df, ai) for p_id in all_part_ids}

    return ai.optimize(candidates_map)

@router.post("/evaluate")
def evaluate_route(suppliers: list = Body(...)):
    try:
        # Leere Auswahl -> neutrale Metriken, damit UI nicht crasht
        if not suppliers or len(suppliers) == 0:
            return {
                "calculator": {"total_cost": 0, "total_co2": 0, "max_lead_time": 0},
                "judge": {"risk_score": 0, "status": "Unknown"}
            }
        
        return ai.evaluate(suppliers)
    except Exception as e:
        print(f"Evaluation Error: {e}")
        return {"error": str(e), "status": "Error"}

@router.post("/generate_data")
def generate_data():
    try:
        _set_operation_progress("generate_data", "running", 1, "Starting data generation")
        msg = run_data_generation(
            progress_callback=lambda p, m: _set_operation_progress("generate_data", "running", p, m)
        )
        _set_operation_progress("generate_data", "completed", 100, "Dataset generation completed")
        return {"status": "success", "message": msg}
    except Exception as e:
        _set_operation_progress("generate_data", "error", 100, f"Data generation failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Fehler bei der Datengenerierung: {str(e)}")

@router.get("/progress/{operation}")
def operation_progress(operation: str):
    if operation not in ["train", "generate_data"]:
        raise HTTPException(status_code=404, detail="Operation nicht gefunden")
    return {"status": "success", "operation": operation, **_get_operation_progress(operation)}

@router.post("/shap_values")
def shap_route(data: dict, model_type: str = "scout", part_id: int = 1):
    try:
        input_df = pd.DataFrame([data])
        return ai.get_shap_values(input_df, model_type, part_id=part_id)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.post("/explainlocal")
def local_explanation_route(data: dict, model_type: str = "scout", part_id: int = 1):
    try:
        input_df = pd.DataFrame([data])
        
        explanation = ai.get_local_sensitivity_tree(input_df, model_type, part_id=part_id)

        r2 = explanation.get("fidelity_r2", 0)
        status = "OK" if r2 >= 0.5 else "UNSTABLE"
        print(f"API Call /explain-local: {model_type} (ID {part_id}) -> Fidelity: {r2:.4f} [{status}]")
            
        return explanation
    except Exception as e:
        print(f"ERROR in /explain-local: {str(e)}")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))
    
@router.post("/guide/local")
def guide_local_route(payload: dict = Body(...)):
    try:
        return ai.guide_local(payload)
    except Exception as e:
        print(f"ERROR in /guide/local: {str(e)}")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/guide/global")
def guide_global_route(scope: str = "part", part_id: int = 1):
    try:
        if scope not in ("part", "chain"):
            raise HTTPException(status_code=400, detail="scope must be 'part' or 'chain'")
        return ai.guide_global(scope, part_id)
    except HTTPException:
        raise
    except Exception as e:
        print(f"ERROR in /guide/global: {str(e)}")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/explain_anchors")
def anchor_explanation_route(data: dict, model_type: str = "scout", part_id: int = 1):
    try:
        if model_type not in ["scout", "judge"]:
            raise HTTPException(status_code=400, detail="model_type must be 'scout' or 'judge'")

        input_df = pd.DataFrame([data])
        explanation = ai.get_anchor_explanation(input_df, model_type, part_id=part_id)
        return explanation
    except HTTPException:
        raise
    except Exception as e:
        print(f"ERROR in /explain_anchors: {str(e)}")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))
    
def get_stable_top_5(p_id, df, ai_model, quantity=None):
    part_df = df[df['part_id'] == p_id].copy()
    if part_df.empty: 
        return []

    # Compliance ist Hard-Gate vor Ranking rausfiltern
    part_df = part_df[part_df.apply(ai_model.is_compliant, axis=1)]
    
    if part_df.empty:
        return []

    if quantity is None:
        quantity = ai_model._get_quantity_for_part(p_id)

    part_df = _with_effective_total_cost(part_df, ai_model, quantity)
    part_df = _with_scout_score(part_df, p_id, ai_model)
    
    return part_df.sort_values(
        by=['scout_score', 'effective_total_cost'], 
        ascending=[False, True]
    ).head(5).to_dict(orient='records')


def _with_effective_total_cost(part_df, ai_model, quantity):
    eff_costs = []
    for _, row in part_df.iterrows():
        c = ai_model._calculate_effective_costs(pd.DataFrame([row]), order_quantity=quantity)
        eff_costs.append(c)
    part_df['effective_total_cost'] = eff_costs
    return part_df


def _with_scout_score(part_df, p_id, ai_model):
    part_df_prepared = ai_model._prepare_scout_features(part_df)
    model = ai_model.scout_models.get(int(p_id))
    if model:
        X = part_df_prepared[ai_model.scout_features]
        part_df['scout_score'] = model.predict_proba(X)[:, 1]
    else:
        part_df['scout_score'] = 0.0
    return part_df

@router.post("/upload_csv")
async def upload_csv(file: UploadFile = File(...)):
    target_path = DATA_FILE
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
        
        data = yaml.safe_load(raw_content)
        
        # raw + parsed Editor soll Formatierung/Kommentare behalten
        return {"data": data, "raw": raw_content}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Fehler beim Laden der Settings: {str(e)}")

@router.post("/settings")
def update_settings(payload: dict = Body(...)):
    raw_content = payload.get("raw_content")
    
    if not raw_content:
        raise HTTPException(status_code=400, detail="Kein Inhalt empfangen")

    try:
        yaml.safe_load(raw_content)
    except yaml.YAMLError as e:
        raise HTTPException(status_code=400, detail=f"YAML-Syntax-Fehler: {str(e)}")
    
    with open(SETTINGS_FILE, "w", encoding="utf-8") as f:
        f.write(raw_content)
        
    return {"status": "success"}
    
@router.get("/settings/defaults")
def get_default_settings():
    return {"data": load_config(SETTINGS_DEFAULT_FILE)}

@router.get("/proposals/{part_id}")
def get_proposals(part_id: int):
    df = pd.read_csv(DATA_FILE)
    return {"part_id": part_id, "proposals": get_stable_top_5(part_id, df, ai)}
    
@router.get("/feature_importance")
def feature_importance_route(model_type: str = "scout", part_id: int = 1):
    importance = ai.get_feature_importance(model_type, part_id=part_id)
    if not importance:
        raise HTTPException(status_code=400, detail="Modell nicht gefunden")
    return importance

@router.get("/analysis_data")
def analysis_data_route(feature_name: str, model_type: str = "scout", part_id: int = 1):
    X_background = ai._get_background_data(model_type, part_id)

    if X_background is None or len(X_background) == 0:
        raise HTTPException(status_code=404, detail="Analysis could not be generated.")

    data = ai.get_feature_effect_data(X_background, feature_name, model_type, part_id)

    if not data:
        raise HTTPException(status_code=404, detail="Analysis could not be generated.")

    if isinstance(data, dict) and data.get("error"):
        raise HTTPException(status_code=400, detail=str(data["error"]))

    return data

@router.get("/confusion_matrix")
def confusion_route(model_type: str = "scout", part_id: int = 1):
    metrics_path = os.path.join(_APP_PATHS["model_dir"], "metrics.pkl")
    metrics = joblib.load(metrics_path)

    if model_type == "scout":
        # Fallback Part 1 für alte metrics.pkl ohne per-part Scout-Matrizen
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
        
        shutil.copy2(SETTINGS_DEFAULT_FILE, SETTINGS_FILE)

        with open(SETTINGS_FILE, "r", encoding="utf-8") as f:
            raw_content = f.read()

        data = yaml.safe_load(raw_content)

        return {
            "status": "reset", 
            "data": data,
            "raw": raw_content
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
            df_prepared = ai._prepare_scout_features(df_all)

            cols = list(ai.scout_features) + ['part_id', 'part_name']
            valid_cols = [c for c in cols if c in df_prepared.columns]
            
            sample_row = df_prepared[valid_cols].sample(1).iloc[0]
            return sample_row.to_dict()

        elif model_type == "judge":
            all_part_ids = df_all['part_id'].unique()
            random_chain = []
            for p_id in all_part_ids:
                part_suppliers = df_all[df_all['part_id'] == p_id]
                if not part_suppliers.empty:
                    random_chain.append(part_suppliers.sample(1).iloc[0])
            
            chain_df = pd.DataFrame(random_chain)

            return ai._calculate_judge_features(chain_df)

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    
@router.get("/gpi_data")
def get_gpi_data():
    csv_file = os.path.join(_APP_PATHS["base_path"], "global_peace_index_2023.csv")

    if not os.path.exists(csv_file):
        raise HTTPException(status_code=404, detail="GPI CSV Datei nicht gefunden")
    
    try:
        df = pd.read_csv(csv_file, usecols=['Country', 'Overall Scores', 'iso3c'])
        # GPI vs. GeoJSON: Ländernamen matchen nicht 1:1
        name_mapping = {
            "United States of America": "United States",
            "Czech Republic": "Czechia",
            "Bosnia and Herzegovina": "Bosnia and Herz.",
            "Dominican Republic": "Dominican Rep.",
            "Central African Republic": "Central African Rep."
        }
        
        gpi_results = {}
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