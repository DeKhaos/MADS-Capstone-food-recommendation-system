"""
HTTP client used by the thin UI to reach the model-service (FastAPI).

Thin-UI mode activates when MODEL_SERVICE_URL is set: the UI then delegates all
model/data compute (recommendation pipeline, ingredient image classification,
recipe metadata) to the model-service instead of loading them in-process. When
the variable is unset the app runs in legacy local mode (models loaded at import
via in_memory_variables), which keeps single-process development working.
"""

import os
import requests

from colorama import Fore,Style

MODEL_SERVICE_URL = os.environ.get("MODEL_SERVICE_URL", "").rstrip("/")
THIN_MODE = bool(MODEL_SERVICE_URL) or os.environ.get("THIN_MODE", "").strip().lower() == "true"

if THIN_MODE:
    print(
        Fore.BLUE +
        "THIN UI MODE actived: model calculation delegated to model-service, if any."
        + Style.RESET_ALL
    )

# The recommendation pipeline (embedding + BM25 + reranking of up to a few
# hundred documents) can be slow if run CPU and not GPU; be generous with timeout.
_TIMEOUT = 120


def post_recommend(payload: dict) -> dict:
    """
    POST /recommend on the model-service.

    Parameters
    ----------
    payload: dict
        Pipeline request: query, filter_dict, profile_dict, model_type,
        pos/neg_rank_bias, feature_cols, n_candidate, n_recommendations,
        n_user, n_rank, n_top, n_bottom, profile_w, filters_w,
        ranker_bias_w, health_w, health_name.

    Returns
    -------
    dict:
        {"recipe_statistics": [...], "model_statistics": {...},
         "pipeline_info": {...}} or {"error": {"title":..., "message":...}}
    """
    response = requests.post(f"{MODEL_SERVICE_URL}/recommend", json=payload, timeout=_TIMEOUT)
    response.raise_for_status()
    return response.json()


def get_recipe_info(recipe_id) -> dict:
    """
    GET /recipe-info/{recipe_id} on the model-service.

    Returns
    -------
    dict:
        The recipe_df row for the requested recipe id.
    """
    response = requests.get(f"{MODEL_SERVICE_URL}/recipe-info/{recipe_id}", timeout=30)
    response.raise_for_status()
    return response.json()


def post_image_classify(contents: str, threshold: float, top_k: int) -> list:
    """
    POST /image-classify on the model-service.

    Returns
    -------
    list:
        List of [ingredient, confidence] pairs above threshold.
    """
    response = requests.post(
        f"{MODEL_SERVICE_URL}/image-classify",
        json={"contents": contents, "threshold": threshold, "top_k": top_k},
        timeout=_TIMEOUT,
    )
    response.raise_for_status()
    return response.json()