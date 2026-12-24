"""
model-service: FastAPI container hosting every model and dataset the
recommendation pipeline needs (embedding model, reranker, recommendation model, 
recipe/review CSVs).

Part of the container-split architecture (see docker-compose.yml):
    chroma (vector store) <- model-service (this) <- ui (thin Dash app)

Can also run standalone outside Docker: from the repo root run
`python -m service_app.main` (needs the root requirements installed).
"""
from dotenv import load_dotenv

load_dotenv()  # load .env when running standalone; container env vars take precedence

import ast
import os
from typing import Any

import numpy as np
import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException
from loguru import logger

from project_package.dash_utilities.in_memory_variables import _app_data
from project_package.config import to_native_path
from project_package.data_preprocessing.default import (
    ITEM, OPERATOR_MAPPING, TRAIT_MAPPING,
    DASH_ID_2_DATA_v2, USER_SEARCH_TEMPLATE,
)
from project_package.data_preprocessing.utils import chroma_filter_operator
from project_package.modeling.ingredient_predictor import (
    DEFAULT_THRESH, DEFAULT_TOPK, predict_from_base64,
)
from project_package.modeling.recommendation_utils import (
    recommendation_doc_id_pipeline, generate_recipe_statistic, calculate_ild,
)

app = FastAPI(title="model-service")

# in_memory_variables loads all models/data at import (see module docstring)
root_directory = to_native_path(os.environ.get("ROOT_DIRECTORY", os.getcwd()))
constraint_df = pd.read_csv(root_directory / "data/processed/ui_feature_constraints.csv")
constraint_df["value"] = constraint_df["value"].apply(ast.literal_eval)


def _json_safe(value: Any) -> Any:
    """Recursively convert numpy/pandas values to plain Python for JSON responses."""
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


@app.get("/health")
def health():
    return {"status": "ok", "in_memory_data": os.environ.get("IN_MEMORY_DATA", "full")}


@app.post("/recommend")
def recommend(payload: dict[str, Any]):
    """
    Run the full recommendation pipeline (Chroma retrieval -> recommendation
    model -> FlashRank reranking -> top/bottom slicing -> recipe cards) and
    return render-ready data for the thin UI.

    Mirrors the local-mode branch of dash_utilities/filters.py so both modes
    produce the same shapes: recipe_statistics, model_statistics, pipeline_info.
    """
    try:
        filter_dict = payload.get("filter_dict") or {}
        profile_dict = payload.get("profile_dict") or {}
        model_type = payload["model_type"]

        # Chunk test mode: limit to users present in the chunk dataset
        if _app_data["chunk_test"]:
            limit_user_ids = _app_data["user_reviews"]["user_id"].unique().tolist()
        else:
            limit_user_ids = None

        user_profile = USER_SEARCH_TEMPLATE.format(
            profile_dict.get("cuisine_select", []),
            profile_dict.get("cooking_method_select", []),
            profile_dict.get("difficulty_select", []),
            profile_dict.get("protein_select", []),
            profile_dict.get("fiber_select", []),
            profile_dict.get("fat_select", []),
            profile_dict.get("carbohydrate_select", []),
            profile_dict.get("sodium_select", [])
        )
        include_traits = [(user_profile, payload["profile_w"])]  # user profile bias
        exclude_traits = []
        if payload.get("neg_rank_bias"):
            exclude_traits.append((payload["neg_rank_bias"], payload["profile_w"]))

        # Check condition to limit amount of selected items
        filter_df = pd.DataFrame(filter_dict)
        if not filter_df.empty:
            if "like_ingredient" in filter_df["filter_name"].values:
                n = len(filter_df.loc[filter_df["filter_name"] == "like_ingredient", "filter_value"].values[0])
                if n > 20:
                    return {"error": {"title": "Memory overload",
                                      "message": "Please select less preferred ingredients, limit is 20."}}
            if "dislike_ingredient" in filter_df["filter_name"].values:
                n = len(filter_df.loc[filter_df["filter_name"] == "dislike_ingredient"].values[0])
                if n > 20:
                    return {"error": {"title": "Memory overload",
                                      "message": "Please select less preferred ingredients, limit is 20."}}

        # Create filter operators for Chroma vectorstore
        operator_type_mapping = dict(
            filter_name=list(OPERATOR_MAPPING.keys()),
            operator_type=list(OPERATOR_MAPPING.values())
        )
        if filter_df.empty:
            filter_operators = None
        else:
            filter_operators = chroma_filter_operator(filter_df, operator_type_mapping, DASH_ID_2_DATA_v2)
            filter_operators = None if filter_operators == {} else filter_operators

        # Logic to add extra priority trait to query embedding
        trait_df = filter_df
        if not trait_df.empty:
            trait_df = trait_df.loc[
                (~(filter_df["filter_value"].isin([None, []]))) &
                (filter_df["priority_type"] == "priority")
            ]
        for _, row in trait_df.iterrows():
            include_traits.append((
                TRAIT_MAPPING[row["filter_name"]].format(row["filter_value"]),
                payload["filters_w"]
            ))

        weighted_rank_config = None
        if payload["health_w"] > 0:  # weighted rerank score based on healthy score
            min_max = constraint_df.loc[constraint_df["feature"] == "who_score", "value"].tolist()[0]
            weighted_rank_config = {
                "ranker_weight": 1 - payload["health_w"],
                "feature_weight": payload["health_w"],
                "feature_name": payload["health_name"],
                "feature_min": min_max[0],
                "feature_max": min_max[1]
            }

        query_df, rank_df = recommendation_doc_id_pipeline(
            data_df=_app_data["recipe_df"],
            vectorstore=_app_data["vectorstore"],
            rank_model=_app_data["reranker"],
            query=payload["query"],
            filters=filter_operators,
            dataset=_app_data["dataset"],
            user_profile=user_profile,
            user_vectorstore=_app_data["user_vectorstore"],
            recommendation_model=_app_data[model_type],
            embedding_model=_app_data["embedding_model"],
            model_type=model_type,
            add_biases=include_traits,
            remove_biases=exclude_traits,
            candidate=payload["n_candidate"],
            n_recommendations=payload["n_recommendations"],
            n_user=payload["n_user"],
            n_rank=payload["n_rank"],
            features=payload.get("feature_cols"),
            pos_rank_bias=payload.get("pos_rank_bias"),
            neg_rank_bias=payload.get("neg_rank_bias"),
            ranker_bias_weight=payload["ranker_bias_w"],
            weighted_rank_config=weighted_rank_config,
            limit_user_ids=limit_user_ids,
            random_state=payload.get("random_state", 0)
        )

        if rank_df.shape[0] == 0:
            return {"error": {"title": "Search result",
                              "message": "No match found for the given query & filters"}}

        # Generate statistic for recipe cards and search summary
        n_top, n_bottom = payload["n_top"], payload["n_bottom"]
        if n_top + n_bottom >= rank_df.shape[0]:
            display_df = rank_df.copy()
        else:
            combined_indices = np.r_[0:n_top, -n_bottom:0]  # output top + bottom recommendation
            display_df = rank_df.iloc[combined_indices]

        recipe_statistics = generate_recipe_statistic(filter_dict, _app_data["recipe_df"], _app_data["url_df"], display_df)

        # Calculate some statistic for the all query recommendations
        metric_df = rank_df.merge(_app_data["recipe_df"][[ITEM, "fsa_score", "who_score"]], how="left", on=ITEM)
        rec_embeddings = rank_df["page_content"].apply(_app_data["embedding_model"].embed_query)
        rec_embeddings = np.array(rec_embeddings.tolist())

        diversity_score = np.round(calculate_ild(rec_embeddings), 4)
        avg_relevent_score = np.round(float(rank_df["relevance_score"].mean()), 4)
        avg_fsa_score = np.round(metric_df["fsa_score"].mean(), 4)
        avg_who_score = np.round(metric_df["who_score"].mean(), 4)

        return {
            "recipe_statistics": _json_safe(recipe_statistics),
            "model_statistics": {
                "avg_relevent_score": avg_relevent_score,
                "diversity_score": diversity_score,
                "avg_fsa_score": avg_fsa_score,
                "avg_who_score": avg_who_score,
            },
            "pipeline_info": _json_safe(query_df.to_dict()),
        }
    except Exception:
        logger.exception("Pipeline failure")
        return {"error": {"title": "Error", "message": "Something went wrong during the pipeline execution."}}


@app.post("/image-classify")
def image_classify(payload: dict[str, Any]):
    """Ingredient prediction for the thin UI's image search page."""
    predictions = predict_from_base64(
        payload["contents"],
        _app_data["image_model"],
        _app_data["idx_to_ingredient"],
        device=os.environ.get("DEVICE", "cpu"),
        threshold=payload.get("threshold", DEFAULT_THRESH),
        topk=payload.get("top_k", DEFAULT_TOPK),
    )
    return [list(p) for p in predictions]


@app.get("/recipe-info/{recipe_id}")
def recipe_info(recipe_id: int):
    """One recipe_df row as plain JSON (for the UI's recipe info modal)."""
    matches = _app_data["recipe_df"].loc[_app_data["recipe_df"]["recipe_id"] == recipe_id]
    if matches.shape[0] == 0:
        raise HTTPException(status_code=404, detail="Recipe not found")
    row = matches.iloc[0]
    return _json_safe({column: row[column] for column in matches.columns})


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8001)