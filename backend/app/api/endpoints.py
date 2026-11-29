from fastapi import APIRouter, HTTPException, UploadFile, File, Body

from app.core.supply_chain.data_generation import run_data_generation
from app.core.supply_chain.bootstrap import ensure_runtime_artifacts
from app.core.supply_chain import SupplyChainAI
from app.core.supply_chain.map_basemap import basemap_tile_url
from app.core.supply_chain.paths import supply_chain_paths
from app.core.supply_chain.runtime_cache import (
    clear_runtime_caches,
    file_mtime,
    load_csv_frame,
    model_generation,
    remember,
    remember_copy,
    settings_mtime,
)

import pandas as pd
import os
import joblib
import shutil
import yaml
import threading
from pydantic import BaseModel
import traceback

router = APIRouter()
# Runs at import so the first request already finds settings, data and trained models.
ensure_runtime_artifacts()
ai = SupplyChainAI()
_APP_PATHS = supply_chain_paths()
DATA_FILE = _APP_PATHS["data_path"]
SETTINGS_FILE = _APP_PATHS["settings_path"]
SETTINGS_DEFAULT_FILE = _APP_PATHS["settings_default_path"]
SETTINGS_LOCAL_FILE = _APP_PATHS["settings_local_path"]
# FastAPI runs sync routes in a thread pool, so training writes progress while polling reads it.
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
    """Minimal settings payload with the default order quantity in pieces."""

    default_order_quantity: int

def load_config(file_path):
    """Read a YAML file and return its parsed content.

    Raises:
        OSError: If the file cannot be opened.
        yaml.YAMLError: If the content is not valid YAML.
    """
    with open(file_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

@router.post("/train")
def train_route():
    """Retrain all scout models and the judge on the current dataset.

    Progress can be polled at ``/progress/train`` while this request runs.

    Raises:
        HTTPException: 404 if the dataset is missing, 500 if training fails.
    """
    if not os.path.exists(DATA_FILE):
        raise HTTPException(status_code=404, detail="CSV nicht gefunden")
    try:
        _set_operation_progress("train", "running", 1, "Starting model training")
        msg = ai.train(
            DATA_FILE,
            progress_callback=lambda p, m: _set_operation_progress("train", "running", p, m)
        )
        _set_operation_progress("train", "completed", 100, "Training completed")
        clear_runtime_caches()
        return {"status": "success", "message": msg}
    except Exception as e:
        _set_operation_progress("train", "error", 100, f"Training failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Training fehlgeschlagen: {str(e)}")

@router.post("/optimize")
def optimize_route():
    """Return the recommended chain built from the top five suppliers of every part.

    See ``evaluation.optimize_candidates`` for the result shape.
    """
    df = load_csv_frame(DATA_FILE)
    all_part_ids = sorted(df['part_id'].unique().tolist())
    
    candidates_map = {part_id: get_stable_top_5(part_id, df, ai) for part_id in all_part_ids}

    return ai.optimize(candidates_map)

@router.post("/evaluate")
def evaluate_route(suppliers: list = Body(...)):
    """Score the chain formed by the posted supplier rows.

    Returns:
        The ``evaluate_bundle`` result. An empty selection returns zero metrics
        with status Unknown; a failure returns ``{"error", "status": "Error"}``
        with HTTP 200 so the dashboard keeps rendering.
    """
    try:
        # Empty selection returns neutral metrics so the dashboard does not crash.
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
    """Regenerate the synthetic supplier dataset; progress is at ``/progress/generate_data``.

    Raises:
        HTTPException: 500 if generation fails.
    """
    try:
        _set_operation_progress("generate_data", "running", 1, "Starting data generation")
        msg = run_data_generation(
            progress_callback=lambda p, m: _set_operation_progress("generate_data", "running", p, m)
        )
        _set_operation_progress("generate_data", "completed", 100, "Dataset generation completed")
        clear_runtime_caches()
        return {"status": "success", "message": msg}
    except Exception as e:
        _set_operation_progress("generate_data", "error", 100, f"Data generation failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Fehler bei der Datengenerierung: {str(e)}")

@router.get("/progress/{operation}")
def operation_progress(operation: str):
    """Return state, percent and message of ``train`` or ``generate_data``.

    Raises:
        HTTPException: 404 for any other operation name.
    """
    if operation not in ["train", "generate_data"]:
        raise HTTPException(status_code=404, detail="Operation nicht gefunden")
    return {"status": "success", "operation": operation, **_get_operation_progress(operation)}

@router.post("/shap_values")
def shap_route(data: dict, model_type: str = "scout", part_id: int = 1):
    """Return SHAP values for one posted supplier or chain feature row.

    Raises:
        HTTPException: 400 if the explanation fails.
    """
    try:
        input_df = pd.DataFrame([data])
        return ai.get_shap_values(input_df, model_type, part_id=part_id)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.post("/explainlocal")
def local_explanation_route(data: dict, model_type: str = "scout", part_id: int = 1):
    """Return the local surrogate tree for one posted supplier or chain feature row.

    Raises:
        HTTPException: 500 if the explanation fails.
    """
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
    """Explain the posted chain for the My Chain page.

    Args:
        payload: ``{"chain": [supplier rows], "candidates": {part_id: [rows]}}``.

    Raises:
        HTTPException: 500 if the explanation fails.
    """
    try:
        return ai.guide_local(payload)
    except Exception as e:
        print(f"ERROR in /guide/local: {str(e)}")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/guide/global")
def guide_global_route(scope: str = "part", part_id: int = 1):
    """Explain how one part (``scope=part``) or full chains (``scope=chain``) are judged.

    Raises:
        HTTPException: 400 for an unknown scope, 500 if the explanation fails.
    """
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
    """Return the Anchors rule for one posted supplier or chain feature row.

    Raises:
        HTTPException: 400 for an unknown model type, 500 if the explanation fails.
    """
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
    
def _compliant_part_frame(part_id: int, df: pd.DataFrame, ai_model: SupplyChainAI) -> pd.DataFrame:
    part_df = df[df["part_id"] == part_id].copy()
    if part_df.empty:
        return part_df
    # Compliance is a hard gate, so non-compliant suppliers are removed before ranking.
    return part_df[part_df.apply(ai_model.is_compliant, axis=1)]


def _with_effective_total_cost(
    part_df: pd.DataFrame,
    ai_model: SupplyChainAI,
    quantity: int | float | None,
) -> pd.DataFrame:
    eff_costs = []
    for _, row in part_df.iterrows():
        cost = ai_model._calculate_effective_costs(pd.DataFrame([row]), order_quantity=quantity)
        eff_costs.append(cost)
    part_df['effective_total_cost'] = eff_costs
    return part_df


def _with_scout_score(part_df: pd.DataFrame, part_id: int, ai_model: SupplyChainAI) -> pd.DataFrame:
    part_df_prepared = ai_model._prepare_scout_features(part_df)
    model = ai_model.scout_models.get(int(part_id))
    if model:
        feature_frame = part_df_prepared[ai_model.scout_features]
        part_df['scout_score'] = model.predict_proba(feature_frame)[:, 1]
    else:
        part_df['scout_score'] = 0.0
    return part_df


def _rank_top_suppliers(
    part_id: int,
    df: pd.DataFrame,
    ai_model: SupplyChainAI,
    quantity: int | float | None,
) -> list[dict]:
    part_df = _compliant_part_frame(part_id, df, ai_model)
    if part_df.empty:
        return []

    resolved_quantity = quantity if quantity is not None else ai_model._get_quantity_for_part(part_id)
    part_df = _with_effective_total_cost(part_df, ai_model, resolved_quantity)
    part_df = _with_scout_score(part_df, part_id, ai_model)
    return part_df.sort_values(
        by=['scout_score', 'effective_total_cost'],
        ascending=[False, True]
    ).head(5).to_dict(orient='records')


def get_stable_top_5(
    part_id: int,
    df: pd.DataFrame,
    ai_model: SupplyChainAI,
    quantity: int | float | None = None,
) -> list[dict]:
    """Return the five best compliant suppliers of one part.

    Args:
        part_id: Part identifier.
        df: Full supplier dataset.
        ai_model: The ``SupplyChainAI`` instance.
        quantity: Order quantity for the cost column, or ``None`` for the
            configured quantity of the part.

    Returns:
        Up to five supplier dicts with ``scout_score`` and
        ``effective_total_cost`` added, sorted by score and then by lower cost.
        Empty if the part has no compliant suppliers. Repeated calls with the
        same dataset, settings and models reuse the ranking.
    """
    # Optimize and the five proposal routes run together and would each rank the part.
    cache_key = ("top5", file_mtime(DATA_FILE), settings_mtime(), model_generation(), int(part_id), quantity)
    return remember_copy(cache_key, lambda: _rank_top_suppliers(part_id, df, ai_model, quantity))

@router.post("/upload_csv")
async def upload_csv(file: UploadFile = File(...)):
    """Replace the supplier dataset with the uploaded CSV; retrain afterwards to use it.

    Raises:
        HTTPException: 500 if the file cannot be written.
    """
    target_path = DATA_FILE
    try:
        with open(target_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        clear_runtime_caches()
        return {"status": "success", "message": f"Datei erfolgreich nach {target_path} kopiert."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Upload fehlgeschlagen: {str(e)}")
    
@router.get("/settings")
def get_settings():
    """Return the settings parsed (``data``) and as the raw YAML text (``raw``).

    Raises:
        HTTPException: 500 if the file cannot be read or parsed.
    """
    try:
        with open(SETTINGS_FILE, "r", encoding="utf-8") as f:
            raw_content = f.read()

        # The editor shows the raw text so the user's formatting survives a save.
        data = yaml.safe_load(raw_content)
        
        return {"data": data, "raw": raw_content}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Fehler beim Laden der Settings: {str(e)}")

@router.post("/settings")
def update_settings(payload: dict = Body(...)):
    """Overwrite ``settings.yaml`` with ``payload["raw_content"]`` after a syntax check.

    Raises:
        HTTPException: 400 if the content is empty or not valid YAML.
    """
    raw_content = payload.get("raw_content")
    
    if not raw_content:
        raise HTTPException(status_code=400, detail="Kein Inhalt empfangen")

    try:
        yaml.safe_load(raw_content)
    except yaml.YAMLError as e:
        raise HTTPException(status_code=400, detail=f"YAML-Syntax-Fehler: {str(e)}")
    
    with open(SETTINGS_FILE, "w", encoding="utf-8") as f:
        f.write(raw_content)
    clear_runtime_caches()
    return {"status": "success"}
    
@router.get("/settings/defaults")
def get_default_settings():
    """Return the parsed factory default settings."""
    return {"data": load_config(SETTINGS_DEFAULT_FILE)}

@router.get("/proposals/{part_id}")
def get_proposals(part_id: int):
    """Return the top five compliant suppliers of one part for the dashboard."""
    df = load_csv_frame(DATA_FILE)
    return {"part_id": part_id, "proposals": get_stable_top_5(part_id, df, ai)}
    
@router.get("/feature_importance")
def feature_importance_route(model_type: str = "scout", part_id: int = 1):
    """Return feature importances of a scout or the judge.

    Raises:
        HTTPException: 400 if the model is not loaded.
    """
    importance = ai.get_feature_importance(model_type, part_id=part_id)
    if not importance:
        raise HTTPException(status_code=400, detail="Modell nicht gefunden")
    return importance

@router.get("/analysis_data")
def analysis_data_route(feature_name: str, model_type: str = "scout", part_id: int = 1):
    """Return the feature-effect curve of one feature (ALE or per-value means).

    Raises:
        HTTPException: 404 if no background data or result exists, 400 for an
            unknown feature.
    """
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
    """Return the test-set confusion matrix of a scout or the judge from ``metrics.pkl``."""
    metrics_path = os.path.join(_APP_PATHS["model_dir"], "metrics.pkl")
    metrics = remember(("metrics", metrics_path, file_mtime(metrics_path)), lambda: joblib.load(metrics_path))

    if model_type == "scout":
        # Older metrics files stored a single scout matrix under part 1.
        matrix = metrics["scout"].get(int(part_id), metrics["scout"].get(1))
    else:
        matrix = metrics["judge"]
        
    return {
        "labels": ["Geringes Risiko", "Hohes Risiko"],
        "matrix": matrix
    }

@router.post("/settings/reset")
def reset_settings():
    """Copy the default settings over ``settings.yaml`` and return the new content.

    Raises:
        HTTPException: 404 if the default file is missing, 500 if the copy fails.
    """
    try:
        if not os.path.exists(SETTINGS_DEFAULT_FILE):
            raise HTTPException(status_code=404, detail="Default settings file not found")
        
        shutil.copy2(SETTINGS_DEFAULT_FILE, SETTINGS_FILE)
        clear_runtime_caches()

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

def _sample_scout_row(df_all):
    df_prepared = ai._prepare_scout_features(df_all)
    columns = list(ai.scout_features) + ["part_id", "part_name"]
    valid_columns = [column for column in columns if column in df_prepared.columns]
    return df_prepared[valid_columns].sample(1).iloc[0].to_dict()


def _sample_judge_features(df_all):
    random_chain = []
    for part_id in df_all["part_id"].unique():
        part_suppliers = df_all[df_all["part_id"] == part_id]
        if not part_suppliers.empty:
            random_chain.append(part_suppliers.sample(1).iloc[0])
    return ai._calculate_judge_features(pd.DataFrame(random_chain))


@router.get("/sample_data")
def sample_data_route(model_type: str = "scout"):
    """Return a random input for the expert views.

    Returns:
        One random supplier row with scout features for ``scout``, or the judge
        features of a random one-supplier-per-part chain for ``judge``.

    Raises:
        HTTPException: 404 if the dataset is missing, 500 on any other failure.
    """
    try:
        if not os.path.exists(DATA_FILE):
            raise HTTPException(status_code=404, detail="Datenbasis fehlt.")

        df_all = load_csv_frame(DATA_FILE)
        if model_type == "scout":
            return _sample_scout_row(df_all)
        if model_type == "judge":
            return _sample_judge_features(df_all)
        return None

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    
@router.get("/map/basemap")
def map_basemap_route():
    """Return the light CARTO tile template for the route map.

    The key is resolved outside the settings editor text, so saving settings
    does not copy a local development key into ``settings.yaml``.
    """
    return {"tileUrl": basemap_tile_url(SETTINGS_FILE, SETTINGS_LOCAL_FILE)}

@router.get("/gpi_data")
def get_gpi_data():
    """Return the Global Peace Index score and ISO3 code per country name.

    Raises:
        HTTPException: 404 if the GPI CSV is missing, 500 if it cannot be read.
    """
    csv_file = os.path.join(_APP_PATHS["base_path"], "global_peace_index_2023.csv")

    if not os.path.exists(csv_file):
        raise HTTPException(status_code=404, detail="GPI CSV Datei nicht gefunden")
    
    try:
        df = remember(
            ("gpi-frame", csv_file, file_mtime(csv_file)),
            lambda: pd.read_csv(csv_file, usecols=['Country', 'Overall Scores', 'iso3c']),
        )
        # The map GeoJSON uses shortened country names that do not match the GPI names.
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