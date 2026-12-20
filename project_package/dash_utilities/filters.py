import os,ast
from pathlib import Path
import json

import dash
from dash import html, Output, Input, State, ALL,MATCH, callback, ctx, dcc
import dash_mantine_components as dmc
import dash_bootstrap_components as dbc
import pandas as pd
import numpy as np
import plotly.express as px
import requests

from .modals import recommendation_card,recipe_info_modal,visualization_modal
from .model_client import THIN_MODE,MODEL_SERVICE_URL,post_recommend,get_recipe_info
from ..data_preprocessing.default import (
    USER_SEARCH_TEMPLATE,OPERATOR_MAPPING,TRAIT_MAPPING,DASH_ID_2_DATA_v2,ITEM,
    ITEM_CAT_FEATURES,EXPLODE_ITEM_FEATURES
)
from ..visualization import sankey_plot,keep_n_labels

if THIN_MODE:
    # Thin UI mode: all model/data compute happens in the model-service over HTTP.
    # None of the heavy packages (torch, rectools, chromadb, sklearn) are imported.
    _app_data = None
else:
    from ..data_preprocessing.utils import chroma_filter_operator
    from ..modeling.recommendation_utils import recommendation_doc_id_pipeline,generate_recipe_statistic,calculate_ild
    from .in_memory_variables import (
        _app_data
        )
    from ..aws.data_access import build_s3_client,fetch_s3_bytes

if os.environ.get('ROOT_DIRECTORY') is None:
    root_directory = Path(os.getcwd())
else:
    root_directory = Path(os.environ.get('ROOT_DIRECTORY'))

def shared_filters(trigger_id, store_id):
    """
    The list of filter components that each recommendation functionality should have.

    Parameters
    ----------

    trigger_id: str
        The trigger id of the button which will be connected to the dcc.Store for filters.

    store_id : str
        The custom id of the dcc.Store that will store the selected filter info.

    Returns
    ----------

    filters: dash component
        Return a list of filters wrapped in dbc.Card
    
    dcc.Store:
        The component that store the info of the filters.
    """
    #PLACEHOLDER: There should be a logic, function to retrieve all categorical options from database

    constraint_df = pd.read_csv(root_directory / 'data/processed/ui_feature_constraints.csv')  # get constraint info from processed csv
    constraint_df['value'] = constraint_df['value'].apply(ast.literal_eval)
    
    cuisine_list = constraint_df.loc[constraint_df['feature']=='cuisine','value'].tolist()[0]
    cooking_method_list = constraint_df.loc[constraint_df['feature']=='cooking_method','value'].tolist()[0]
    difficulty_list = constraint_df.loc[constraint_df['feature']=='difficulty','value'].tolist()[0]
    like_ingredients = constraint_df.loc[constraint_df['feature']=='ingredients','value'].tolist()[0]
    dislike_ingredients = constraint_df.loc[constraint_df['feature']=='ingredients','value'].tolist()[0]
    
    calorie_range = [100, 1000, 2000, 3000, 4000, 5000]
    calorie_marks = [str(item) for item in calorie_range]
    calorie_marks[0] = "≤" + calorie_marks[0]
    calorie_marks[-1] = "≥" + calorie_marks[-1]
    calorie_marks = dict(zip(calorie_range, calorie_marks))

    prepare_time = [60, 120, 720, 1440]
    prepare_marks = [str(item) for item in prepare_time]
    prepare_marks[0] = "≤" + prepare_marks[0]
    prepare_marks = dict(zip(prepare_time, prepare_marks))

    cooking_time = [60, 240, 1440, 4320]
    cook_marks = [str(item) for item in cooking_time]
    cook_marks[0] = "≤" + cook_marks[0]
    cook_marks = dict(zip(cooking_time, cook_marks))

    total_cook_time = [60, 240, 1440, 4320]
    total_cook_marks = [str(item) for item in total_cook_time]
    total_cook_marks[0] = "≤" + total_cook_marks[0]
    total_cook_marks = dict(zip(total_cook_time, total_cook_marks))

    who_score = constraint_df.loc[constraint_df['feature']=='who_score','value'].tolist()[0]
    fsa_score = constraint_df.loc[constraint_df['feature']=='fsa_score','value'].tolist()[0]

    protein_content_list = constraint_df.loc[constraint_df['feature']=='protein_content','value'].tolist()[0]
    fiber_content_list = constraint_df.loc[constraint_df['feature']=='fiber_content','value'].tolist()[0]
    fat_content_list = constraint_df.loc[constraint_df['feature']=='fat_content','value'].tolist()[0]
    carbohydrate_content_list = constraint_df.loc[constraint_df['feature']=='carbohydrate_content','value'].tolist()[0]
    sodium_content_list = constraint_df.loc[constraint_df['feature']=='sodium_content','value'].tolist()[0]

    #PLACEHOLDER: uncomment to enable macro/micro nutrient
    # macro_nutrients = {
    #     "cholesterol": ([0, 100], "mg"),
    #     "carbohydrates": ([10, 100], "g"),
    #     "protein": ([10, 100], "g"),
    #     "fat": ([10, 100], "g"),
    #     "saturated_fats": ([10, 100], "g"),
    #     "fiber": ([10, 100], "g"),
    #     "sugar": ([10, 100], "g"),
    # }

    # micro_nutrients = {
    #     "vitamins": {
    #         "A": ([0, 100], "mg"),
    #         "B1(thiamin)": ([0, 100], "mg"),
    #         "B3 (niacin)": ([0, 100], "mg"),
    #         "B6": ([0, 100], "mg"),
    #         "C": ([0, 100], "mg"),
    #     },
    #     "minerals": {
    #         "Sodium": ([0, 100], "mg"),
    #         "Calcium": ([0, 100], "mg"),
    #         "Copper": ([0, 100], "mg"),
    #         "Iron": ([0, 100], "mg"),
    #         "Magnesium": ([0, 100], "mg"),
    #         "Potassium": ([0, 100], "mg"),
    #     },
    # }
    ######

    # lambda function for creating filter header
    filter_header = lambda label,name,filter_type,exact="exact",disable_priority=False,label_desc='': dmc.Group(
        [   
            dbc.Switch(id={"name": name,"type":"filter_control","filter":filter_type},value=False),
            dmc.Text(label, fw=500, size="lg",id={"type":"filer_label","filter":filter_type,"name":name}),
            dbc.Tooltip(label_desc,target={"type":"filer_label","filter":filter_type,"name":name}) 
            if label_desc!='' else dbc.Tooltip(), 
            dbc.Collapse(
                [dbc.RadioItems(
                    options=[
                        {"label": "Exact filter", "value": "exact"},
                        {"label": "Priority filter", "value": "priority",'disabled':disable_priority},
                    ],
                    value=exact,
                    id={"type": "exact_switch", "name": name,"filter":filter_type},
                    inline=True,
                ),
                dbc.Tooltip(
                    """
                    If Exact, filter only those values from the vector database.
                    If Priority, guide the search directory toward the selected values.
                    """,
                    target={"type": "exact_switch", "name": name,"filter":filter_type}
                )
                ],
                is_open=False,
                id = {"name": name,"type":"filter_control","filter":filter_type,"collapse":0}
            )
        ],
        align="flex-end",gap="xs"
    )

    # lambda function for creating subslider for nutrients
    create_slider = lambda prefix,info,name,filter_type="filter_slider": dmc.Group([
        dbc.Label(prefix + info[0] + ':'),
        dcc.RangeSlider(
            min(info[1][0]),
            max(info[1][0]),
            value=[min(info[1][0]),max(info[1][0])],
            marks={
                min(info[1][0]): str(min(info[1][0])) + info[1][1],
                max(info[1][0]): str(max(info[1][0])) + info[1][1]
            },
            id={"filter": filter_type, "name": name, "sub_name":info[0]},
            className="w-60"
        )
    ],justify="space-between",className="mb-2")


    #NOTE: There are 3 type of filters: filter_checklist,filter_slider,filter_dropdown,
    
    filters = dbc.Card(
        html.Div(
            [   
                dmc.Text("Choose your filters:", size="xl", fw=700, td="underline"),
                dbc.Switch(id="enable_filters",label = "enable/disable all filters",value=False),
                html.Hr(
                    className="my-1"
                ),

                filter_header("Cuisine","cuisine_type","filter_checklist"),
                dbc.Collapse(
                    dbc.Checklist(
                        options=[{"label": item, "value": item} for item in cuisine_list],
                        inline=True,
                        id={"filter": "filter_checklist", "name": "cuisine_type"},
                    ),
                    is_open = False,
                    id = {"name": "cuisine_type","type":"filter_control","filter":"filter_checklist","collapse":1}
                ),
                html.Hr(),

                filter_header("Cooking method","cook_method","filter_checklist"),
                dbc.Collapse(
                    dbc.Checklist(
                        options=[{"label": item, "value": item} for item in cooking_method_list],
                        inline=True,
                        id={"filter": "filter_checklist", "name": "cook_method"},
                    ),
                    is_open = False,
                    id = {"name": "cook_method","type":"filter_control","filter": "filter_checklist","collapse":1}
                ),
                html.Hr(),

                filter_header("Difficulty level","difficulty_level","filter_checklist"),
                dbc.Collapse(
                    dbc.Checklist(
                        options=[{"label": item, "value": item} for item in difficulty_list],
                        inline=True,
                        id={"filter": "filter_checklist", "name": "difficulty_level"},
                    ),
                    is_open = False,
                    id = {"name": "difficulty_level","type":"filter_control","filter": "filter_checklist","collapse":1}
                ),
                html.Hr(),

                filter_header(
                    "Preferred ingredients","like_ingredient","filter_dropdown",
                    label_desc="If Exact filter, try to find any recipes that have at least one of select ingredients."),
                dbc.Collapse(
                    dcc.Dropdown(
                        like_ingredients,
                        value = [],
                        id={"filter": "filter_dropdown", "name": "like_ingredient"},
                        multi=True,
                        maxHeight=300,
                        className="w-75",
                    ),
                    is_open = False,
                    id = {"name": "like_ingredient","type":"filter_control","filter": "filter_dropdown","collapse":1}
                ),
                html.Hr(),

                filter_header(
                    "Dislike ingredients","dislike_ingredient","filter_dropdown",disable_priority=True,
                    label_desc="If Exact filter, try to find recipes that don't have any of select ingredients."
                ),
                dbc.Collapse(
                    dcc.Dropdown(
                        dislike_ingredients,
                        value = [],
                        id={"filter": "filter_dropdown", "name": "dislike_ingredient"},
                        multi=True,
                        maxHeight=300,
                        className="w-75",
                    ),
                    is_open = False,
                    id = {"name": "dislike_ingredient","type":"filter_control","filter": "filter_dropdown","collapse":1}
                ),
                html.Hr(),

                filter_header("Calorie range (kcal)","calorie","filter_slider",disable_priority=True),
                dbc.Collapse(
                    dcc.RangeSlider(
                        min(calorie_range),
                        max(calorie_range),
                        value=[min(calorie_range),max(calorie_range)],
                        marks=calorie_marks,
                        id={"filter": "filter_slider", "name": "calorie"},
                        className="w-75",
                    ),
                    is_open = False,
                    id = {"name": "calorie","type":"filter_control","filter": "filter_slider","collapse":1}
                ),
                html.Hr(),

                filter_header("Preparation time (min)","prepare_time","filter_slider",disable_priority=True),
                dbc.Collapse(
                    dcc.RangeSlider(
                        min(prepare_time),
                        max(prepare_time),
                        step=5,
                        value=[min(cooking_time),max(prepare_time)],
                        marks=prepare_marks,
                        id={"filter": "filter_slider", "name": "prepare_time"},
                        className="w-75",
                    ),
                    is_open = False,
                    id = {"name": "prepare_time","type":"filter_control","filter": "filter_slider","collapse":1}
                ),
                html.Hr(),

                filter_header("Cooking time (min)","cooking_time","filter_slider",disable_priority=True),
                dbc.Collapse(
                    dcc.RangeSlider(
                        min(cooking_time),
                        max(cooking_time),
                        step=5,
                        value=[min(cooking_time),max(cooking_time)],
                        marks=cook_marks,
                        id={"filter": "filter_slider", "name": "cooking_time"},
                        className="w-75",
                    ),
                    is_open = False,
                    id = {"name": "cooking_time","type":"filter_control","filter": "filter_slider","collapse":1}
                ),
                html.Hr(),

                filter_header("Total time (min)","total_cook_time","filter_slider",disable_priority=True),
                dbc.Collapse(
                    dcc.RangeSlider(
                        min(total_cook_time),
                        max(total_cook_time),
                        step=5,
                        value=[min(total_cook_time),max(total_cook_time)],
                        marks=total_cook_marks,
                        id={"filter": "filter_slider", "name": "total_cook_time"},
                        className="w-75",
                    ),
                    is_open = False,
                    id = {"name": "total_cook_time","type":"filter_control","filter": "filter_slider","collapse":1}
                ),
                html.Hr(),
                
                filter_header(
                    "WHO health score","who_score","filter_slider",disable_priority=True,
                    label_desc="Recipes consider to be healthy if WHO score >= 2"
                ),
                dbc.Collapse(
                    dcc.RangeSlider(
                        min(who_score),
                        max(who_score),
                        step=1,
                        value=[min(who_score),max(who_score)],
                        id={"filter": "filter_slider", "name": "who_score"},
                        className="w-75",
                    ),
                    is_open = False,
                    id = {"name": "who_score","type":"filter_control","filter": "filter_slider","collapse":1}
                ),
                html.Hr(),

                filter_header(
                    "FSA health score","fsa_score","filter_slider",disable_priority=True,
                    label_desc="Recipes consider to be healthy if FSA score <= 4"
                ),
                dbc.Collapse(
                    dcc.RangeSlider(
                        min(fsa_score),
                        max(fsa_score),
                        step=1,
                        value=[min(fsa_score),max(fsa_score)],
                        id={"filter": "filter_slider", "name": "fsa_score"},
                        className="w-75",
                    ),
                    is_open = False,
                    id = {"name": "fsa_score","type":"filter_control","filter": "filter_slider","collapse":1}
                ),
                html.Hr(),

                filter_header("Protein content","protein_content","filter_checklist"),
                dbc.Collapse(
                    dbc.Checklist(
                        options=[{"label": item, "value": item} for item in protein_content_list],
                        inline=True,
                        id={"filter": "filter_checklist", "name": "protein_content"},
                    ),
                    is_open = False,
                    id = {"name": "protein_content","type":"filter_control","filter":"filter_checklist","collapse":1}
                ),
                html.Hr(),

                filter_header("Fiber content","fiber_content","filter_checklist"),
                dbc.Collapse(
                    dbc.Checklist(
                        options=[{"label": item, "value": item} for item in fiber_content_list],
                        inline=True,
                        id={"filter": "filter_checklist", "name": "fiber_content"},
                    ),
                    is_open = False,
                    id = {"name": "fiber_content","type":"filter_control","filter":"filter_checklist","collapse":1}
                ),
                html.Hr(),

                filter_header("Fat content","fat_content","filter_checklist"),
                dbc.Collapse(
                    dbc.Checklist(
                        options=[{"label": item, "value": item} for item in fat_content_list],
                        inline=True,
                        id={"filter": "filter_checklist", "name": "fat_content"},
                    ),
                    is_open = False,
                    id = {"name": "fat_content","type":"filter_control","filter":"filter_checklist","collapse":1}
                ),
                html.Hr(),

                filter_header("Carbohydrate content","cab_content","filter_checklist"),
                dbc.Collapse(
                    dbc.Checklist(
                        options=[{"label": item, "value": item} for item in carbohydrate_content_list],
                        inline=True,
                        id={"filter": "filter_checklist", "name": "cab_content"},
                    ),
                    is_open = False,
                    id = {"name": "cab_content","type":"filter_control","filter":"filter_checklist","collapse":1}
                ),
                html.Hr(),

                filter_header("Sodium content","sodium_content","filter_checklist"),
                dbc.Collapse(
                    dbc.Checklist(
                        options=[{"label": item, "value": item} for item in sodium_content_list],
                        inline=True,
                        id={"filter": "filter_checklist", "name": "sodium_content"},
                    ),
                    is_open = False,
                    id = {"name": "sodium_content","type":"filter_control","filter":"filter_checklist","collapse":1}
                ),
                html.Hr(),

                #PLACEHOLDER: uncomment to enable macro/micro nutrient
                # html.Hr(),
                # filter_header("Macro-nutrients","macro_nutrient","filter_slider","priority"),
                # dbc.Collapse(
                #     html.Div([
                #         create_slider('',info,'macro_nutrient') for info in macro_nutrients.items()
                #     ]),
                #     is_open = False,
                #     id = {"name": "macro_nutrient","type":"filter_control","filter": "filter_slider","collapse":1}
                # ),
                # html.Hr(),

                # filter_header("Micro-nutrients: Vitamins","vitamin_nutrient","filter_slider","priority"),
                # dbc.Collapse(
                #     html.Div([
                #         create_slider("Vitamin ",info,"vitamin_nutrient") 
                #         for info in micro_nutrients['vitamins'].items()
                #     ]),
                #     is_open = False,
                #     id = {"name": "vitamin_nutrient","type":"filter_control","filter": "filter_slider","collapse":1}
                # ),
                # html.Hr(),

                # filter_header("Micro-nutrients: Minerals","mineral_nutrient","filter_slider","priority"),
                # dbc.Collapse(
                #     html.Div([
                #         create_slider('',info,'mineral_nutrient') 
                #         for info in micro_nutrients["minerals"].items()
                #     ]),
                #     is_open = False,
                #     id = {"name": "mineral_nutrient","type":"filter_control","filter": "filter_slider","collapse":1}
                # )


            ],
            className="m-2 dbc",
        )
    )

    # store the output of filters
    store_component = dcc.Store(id=store_id,data={})

    @callback(
        Output({"name": ALL,"type":"filter_control","filter":ALL},"value"),
        Input("enable_filters","value"),
        prevent_intial_call = True
    )
    def enable_disable_filters(trigger_bool):
        """
        Enable/disable all filters
        """
        output_len = len(ctx.outputs_list)
        return [trigger_bool]*output_len
    
    @callback(
        Output({"name": MATCH,"filter":MATCH,"type":"filter_control","collapse":ALL},"is_open"),
        Input({"name": MATCH,"filter":MATCH,"type":"filter_control"},"value"),
        prevent_intial_call = True
    )
    def open_filter_content(trigger_bool):
        """
        Sync open/close collapse component with filter activation switch.
        """
        output_len = len(ctx.outputs_list)
        return [trigger_bool]*output_len

    @callback(
        Output(store_id,"data"),
        inputs = dict(click = Input(trigger_id,"n_clicks")),
        state = dict(
            enable_switches = State({"type":"filter_control", "name": ALL,"filter":ALL},"value"),
            priority_types = State({"type": "exact_switch", "name": ALL,"filter":ALL},"value"),
            checklists = State({"filter": "filter_checklist", "name": ALL},"value"),
            dropdowns = State({"filter": "filter_dropdown", "name": ALL},"value"),
            sliders = State({"filter": "filter_slider", "name": ALL},"value"),
            sub_sliders = State({"filter": "filter_slider", "name": ALL, "sub_name":ALL},"value"),
        ),
        prevent_intial_call = True
    )
    def store_filters_info(click,enable_switches,priority_types,checklists,dropdowns,sliders,sub_sliders):
        """
        Store filter information into a dictionary.

        Returns
        ----------
        dict:
            Contain filter information in a nested dictionary, where the first level is the 
            filter type: [filter_checklist,filter_dropdown,filter_slider,filter_sub_slider]
        """
        if click>0:
            filter_dict = dict()

            context_dict = ctx.args_grouping

            switch_df = pd.json_normalize(context_dict["enable_switches"])
            priority_df = pd.json_normalize(context_dict["priority_types"])
            checklists_df = pd.json_normalize(context_dict["checklists"])
            dropdowns_df = pd.json_normalize(context_dict["dropdowns"])
            sliders_df = pd.json_normalize(context_dict["sliders"])
            # sub_sliders_df = pd.json_normalize(context_dict["sub_sliders"])  #PLACEHOLDER: uncomment to enable macro/micro nutrient

            switch_df = switch_df.loc[switch_df['value']==True]  #get only filter that turned on
            switch_df = pd.merge(
                switch_df[['id.filter','id.name']],
                priority_df[['id.filter','id.name','value']],
                how='inner',on=['id.filter','id.name']
            )
            switch_df.rename(columns={'value':'priority_type'},inplace=True)

            filter_df = pd.DataFrame()

            if switch_df.shape[0] == 0:
                return filter_dict
            else:
                if switch_df['id.filter'].eq("filter_checklist").any():  # Handle checklist data
                    check_df = pd.merge(
                        switch_df[['id.filter','id.name','priority_type']],
                        checklists_df[['id.filter','id.name','value']],
                        how='inner',on=['id.filter','id.name']
                    )
                    filter_df = pd.concat([filter_df,check_df])

                if switch_df['id.filter'].eq("filter_dropdown").any():  # Handle dropdown data
                    check_df = pd.merge(
                        switch_df[['id.filter','id.name','priority_type']],
                        dropdowns_df[['id.filter','id.name','value']],
                        how='inner',on=['id.filter','id.name']
                    )
                    filter_df = pd.concat([filter_df,check_df])

                if switch_df['id.filter'].eq("filter_slider").any():  # Handle slider data  
                    # normal slider
                    check_df = pd.merge(
                        switch_df[['id.filter','id.name','priority_type']],
                        sliders_df[['id.filter','id.name','value']],
                        how='inner',on=['id.filter','id.name']
                    )
                    if check_df.shape[0] >0:
                        filter_df = pd.concat([filter_df,check_df])

                    # nutrient slider  #PLACEHOLDER: uncomment to enable macro/micro nutrient
                    # check_df = pd.merge(
                    #     switch_df[['id.filter','id.name','priority_type']],
                    #     sub_sliders_df[['id.filter','id.name','id.sub_name','value']],
                    #     how='inner',on=['id.filter','id.name']
                    # )
                    # if check_df.shape[0] >0:
                    #     filter_df = pd.concat([filter_df,check_df])

                filter_df.rename(columns = {
                    "id.filter":"filter_type",
                    "id.name":"filter_name",
                    "id.sub_name":"filter_sub_name",
                    "value":"filter_value"},
                    inplace=True
                    )
                filter_df.reset_index(drop=True,inplace=True)
                filter_dict = filter_df.to_dict()

            return filter_dict
        else:
            return dash.no_update
    
    return filters,store_component


def recommendation_filters(search_id,profile_store_id,filter_store_id):
    """
    Recommendation settings and output layout.

    Parameters
    ----------

    search_id: str
        The id of the search button.

    profile_store_id : str
        The id of the dcc.Store that store profile preferences.

    filter_store_id : str
        The id of the dcc.Store that store filter values.

    Returns
    ----------

    output_components: dash component
        Return a list of parameters for generating output
    """

    output_components = html.Div(
        [   
            # Store recommendation data
            dcc.Store(data = {},id = f"{search_id}_recommendation_store"),
            
            # Recommendation output modals
            recipe_info_modal(search_id),
            visualization_modal(search_id),
            # recipe_statistic_modal(search_id),
            
            html.Hr(),
            dmc.Text("Search pipeline settings:", size="xl", fw=700, td="underline"),
            dbc.Row(
                [
                    dbc.Col(
                        [
                            dmc.NumberInput(
                                label = "Number of candidate:",
                                id = f"{search_id}_candidate",
                                min=200, max=500,value=200, className="w-75"
                            ),
                            dbc.Tooltip(
                                "Number of candidate retrieved from Chroma vectorstore",
                                target=f"{search_id}_candidate"
                            )
                        ],
                        width=4,
                    ),
                    dbc.Col(
                        [
                            dmc.NumberInput(
                                label = "Number of recommendations:",
                                id = f"{search_id}_n_recommendations",
                                min=10, max=200,value=50, className="w-75"
                            ),
                            dbc.Tooltip(
                                "Number of recipes generated from the recommendation model",
                                target=f"{search_id}_n_recommendations"
                            )
                        ],
                        width=4,
                    ),
                    dbc.Col(
                        [
                            dmc.NumberInput(
                                label = "Number of similar users:",
                                id = f"{search_id}_n_user",
                                min=5, max=30,value=10, className="w-75"
                            ),
                            dbc.Tooltip(
                                """Number of users similar to the profile to retrieve. 
                                This is used for collaboration and hybrid models""",
                                target=f"{search_id}_n_user"
                            )
                        ],
                        width=4,
                    )
                ],align="end"
            ),
            dbc.Row(
                [   
                    dbc.Col(
                        [
                            dmc.NumberInput(
                                label = "Number of item to rank:",
                                id = f"{search_id}_n_rank",
                                min=10, max=200,value=20, className="w-75"
                            ),
                            dbc.Tooltip(
                                "Number of recipes to rank from the recommendation model output",
                                target=f"{search_id}_n_rank"
                            )
                        ],
                        width=4,
                    ),
                    dbc.Col(
                        [
                            dmc.NumberInput(
                                label = "Top n to retrieve:",
                                id = f"{search_id}_n_top",
                                min=1, max=50,value=5, className="w-75"
                            ),
                            dbc.Tooltip(
                                """Retrieve n top recipe from the list of ranked 
                                recommendations which have the highest scores""",
                                target=f"{search_id}_n_top"
                            )
                        ],
                        width=4,
                    ),
                    dbc.Col(
                        [
                            dmc.NumberInput(
                                label = "Bottom n to retrieve:",
                                id = f"{search_id}_n_bottom",
                                min=1, max=20,value=3, className="w-75"
                            ),
                            dbc.Tooltip(
                                """Retrieve n bottom recipe from the list of ranked 
                                recommendations which have the lowest scores""",
                                target=f"{search_id}_n_bottom"
                            )
                        ],
                        width=4,
                    )
                ],align="end"
            ),
            dbc.Row(
                [
                    dbc.Col(
                        [   
                            dmc.Text("Recommendation model:", fw=500, size="lg",className="mt-1"),
                            dbc.RadioItems(
                                options=[
                                    {"label": "BM25", "value": "item-content",
                                     "label_id":f"{search_id}_item-content_tooltip"},
                                    {"label": "SVD", "value": "collab",
                                     "label_id":f"{search_id}_collab_tooltip"},
                                    {"label": "LightFM", "value": "hybrid",
                                     "label_id":f"{search_id}_hybrid_tooltip"}
                                ],
                                value="item-content",
                                id=f"{search_id}_rec_model_switch",
                                inline=True,
                                className="mb-1"
                            ),
                            dbc.Tooltip(
                                "BM25 is a item-content filtering model.",
                                target=f"{search_id}_item-content_tooltip"
                            ),
                            dbc.Tooltip(
                                "SVD is a user-item interaction filtering model.",
                                target=f"{search_id}_collab_tooltip"
                            ),
                            dbc.Tooltip(
                                """LightFM is a hybrid model which takes into account the
                                context of item content and user.""",
                                target=f"{search_id}_hybrid_tooltip"
                            )
                        ],
                        width=4,
                    )
                ],align="end"
            ),
            dbc.Row(
                [
                    dbc.Col(
                        [
                            dmc.NumberInput(
                                label = "Profile weight:",
                                id = f"{search_id}_profile_w",
                                min=0, max=10,value=1.5, 
                                decimalScale=2,step=0.1,
                                className="w-75"
                            ),
                            dbc.Tooltip(
                                """The bias weight use to pull the Chroma retrieval results toward user profile. 
                                Should be higher than filter weight.""",
                                target=f"{search_id}_profile_w"
                            )
                        ],
                        width=4,
                    ),
                    dbc.Col(
                        [
                            dmc.NumberInput(
                                label = "Filters weight:",
                                id = f"{search_id}_filters_w",
                                min=0, max=10,value=0.75,
                                decimalScale=2,step=0.1,
                                className="w-75"
                            ),
                            dbc.Tooltip(
                                """The bias weight use to pull the Chroma retrieval results toward the chosen filter with
                                'Priority filter' option. Should be lower than Profile weight.""",
                                target=f"{search_id}_filters_w"
                            )
                        ],
                        width=4,
                    )
                ],align="end"
            ),  
            dbc.Row(
                [
                    dbc.Col(
                        [
                            dmc.NumberInput(
                                label = "ReRanker pull force:",
                                id = f"{search_id}_ranker_bias_w",
                                min=0, max=5,value=0.35, 
                                decimalScale=2,step=0.05,
                                className="w-75"
                            ),
                            dbc.Tooltip(
                                """When reranking the recommendation, we are also taking into account the context
                                of bias used in Chroma vectorstore retrieval step by introducing the bias pull force.
                                This will penalize the ranking score for negative bias, and increase score for positive
                                bias when evaluating the retrieved recipes. The recommended value is [0,1] but can
                                go higher for stronger bias effect.
                                """,
                                target=f"{search_id}_ranker_bias_w"
                            )
                        ],
                        width=4,
                    ),
                    dbc.Col(
                        [
                            dmc.NumberInput(
                                label = "Health score weight:",
                                id = f"{search_id}_health_w",
                                min=0, max=1,value=0,
                                decimalScale=2,step=0.05,
                                className="w-75"
                            ),
                            dbc.Tooltip(
                                """
                                Rescale the ranking result to prioritize healthy recipes by introducing
                                the health score to it. The higher the stronger the effect, at 0 there is no rescale.
                                """,
                                target=f"{search_id}_health_w"
                            )
                        ],
                        width=4,
                    ),
                    dbc.Col(
                        [   
                            dmc.Text("Healthy recipe criteria:", fw=500, size="lg",className="mt-1"),
                            dbc.RadioItems(
                                options=[
                                    {"label": "WHO", "value": "who_score"},
                                    {"label": "FSA", "value": "fsa_score"}
                                ],
                                value="who_score",
                                id=f"{search_id}_health_score_switch",
                                inline=True,
                                className="mb-1"
                            ),
                            dbc.Tooltip(
                                "Choose the type of score for ranking. Only have an effect if health score weight >0",
                                target=f"{search_id}_health_score_switch"
                            ),
                        ],
                        width=4,
                    )
                ],align="end"
            ),


            dbc.Button("Search", id = search_id, color="primary", className="mt-3 w-25",n_clicks = 0),
            html.Hr(),
            dmc.Text('Legend:', fw=700,size="lg"),
            dmc.Group(
                [dmc.Badge("Prioritize filter condition",variant="outline",color = 'lime'),
                 dmc.Text("A match"),
                 dmc.Badge("Prioritize filter condition",variant="outline",color = 'red'),
                 dmc.Text("Not a match")
                 ]
            ),
            #PLACEHOLDER: uncomment to enable macro/micro nutrient
            # dmc.Group(
            #     [dmc.Badge("No. of nutrient match",variant="outline",color = 'lime'),
            #      dmc.Text("High match (>80%)"),
            #      dmc.Badge("No. of nutrient match",variant="outline",color = 'yellow'),
            #      dmc.Text("Medium match (35-80%)")
            #      ]
            # ),
            dmc.Group(
                [
                #  dmc.Badge("No. of nutrient match",variant="outline",color = 'red'),
                #  dmc.Text("Low match (<35%)"),
                 dmc.Badge("Exact filter condition",variant="filled",color = 'lime'),
                 dmc.Text("A match")
                 ]
            ),

            html.Hr(),
            dcc.Loading(
                html.Div(id=f'{search_id}_recommendation_outputs'),
                custom_spinner = html.Div(
                    [
                        dbc.Spinner(color="primary", type="grow"),
                        dbc.Spinner(color="secondary", type="grow"),
                        dbc.Spinner(color="success", type="grow"),
                        dbc.Spinner(color="warning", type="grow"),
                        dbc.Spinner(color="danger", type="grow"),
                        dbc.Spinner(color="info", type="grow"),
                        dbc.Spinner(color="dark", type="grow"),
                        dbc.Spinner(color="light", type="grow"),
                    ]
                )
            ),
            html.Br()
        ],
        className="m-2 dbc",
    )

    @callback(
        [
            Output(f"{search_id}_recommendation_outputs","children"),
            Output(f"{search_id}_recommendation_store","data"),
            Output("notification-container", "sendNotifications",  allow_duplicate=True)
         ],
        inputs = dict(
            search = Input(search_id,"n_clicks"),
            # filter_dict must be Input to sync when click Search button
            filter_dict = Input(filter_store_id,"data")  
        ),
        state = dict(
            url = State("url","pathname"),
            #page stores
            page_stores = State({"page":ALL,"type":"input_store"},"data"),
            #Profile info
            profile_dict = State(profile_store_id,"data"),
            # Pipeline settings
            n_candidate = State(f"{search_id}_candidate","value"),
            n_recommendations = State(f"{search_id}_n_recommendations","value"),
            n_user = State(f"{search_id}_n_user","value"),
            n_rank = State(f"{search_id}_n_rank","value"),
            n_top = State(f"{search_id}_n_top","value"),
            n_bottom = State(f"{search_id}_n_bottom","value"),
            rec_model = State(f"{search_id}_rec_model_switch","value"),
            profile_w = State(f"{search_id}_profile_w","value"),
            filters_w = State(f"{search_id}_filters_w","value"),
            ranker_bias_w = State(f"{search_id}_ranker_bias_w","value"),
            health_w = State(f"{search_id}_health_w","value"),
            health_name = State(f"{search_id}_health_score_switch","value")
        ),
        prevent_initial_call = True
    )
    def generate_recommendation(
            search,filter_dict,url,
            page_stores,profile_dict,
            n_candidate,n_recommendations,n_user,n_rank,
            n_top,n_bottom,rec_model,profile_w,
            filters_w,ranker_bias_w,health_w,health_name
        ):
        """
        Generating recommendations based on parameters,profile and filters. This callback
        function is shared between pages, but perhaps we can customize different function for each page later.
        """
        # Popup message template
        message_pop = lambda title,message:[dict(
            title=title,
            message=message,
            color="red",
            action="show",
            autoClose=2500,
            withCloseButton=True
        )]

        try:
            url = url[1:]

            context_dict = ctx.args_grouping
            page_df = pd.json_normalize(context_dict["page_stores"])
            idx = page_df.loc[page_df['id.page']==url].index[0]

            #constraint information to use
            constraint_df = pd.read_csv(root_directory / 'data/processed/ui_feature_constraints.csv')
            constraint_df['value'] = constraint_df['value'].apply(ast.literal_eval)

            recommendation_data = {}
            include_traits = []
            exclude_traits = []
            pos_rank_bias = None
            neg_rank_bias = None

            # Handle input query and bias logics when switching pages ---------------------------
            if url == "text_search":

                # Check if there is input data before running the pipeline
                page_data = page_stores[idx]
                recipe_name = page_data["recipe_name"]
                recipe_descript = page_data["recipe_description"]
                recipe_dislike = page_data["recipe_dislike"]

                if (recipe_name in ["",None]) and (recipe_descript in ["",None]) and (recipe_dislike in ["",None]):
                    notifi = message_pop("Requirement","Please input recipe name/description for processing.")

                    return None,recommendation_data,notifi
                
                if recipe_descript not in [None,'']:  # Add positive bias to ranking step
                    pos_rank_bias = recipe_descript

                if recipe_dislike not in [None,'']:  # Add negative bias to ranking step
                    exclude_traits.append((recipe_dislike,profile_w))
                    neg_rank_bias = recipe_dislike

                # Create search query
                query = """
                The recipe name:{}.
                Extra info:
                {}
                """
                query = query.format(recipe_name,recipe_descript)
                
            elif url == "image_search":
                page_data = page_stores[idx]
                recipe_ingredients = page_data["ingredient_predictions"]

                if recipe_ingredients == []:
                    notifi = message_pop("Error","No ingredient found from model prediction.")
                    return None,recommendation_data,notifi
                
                else:
                    ingre_list = [name for name, _ in recipe_ingredients]

                    query = f"Ingredient list:\n{ingre_list}"
            else:
                notifi = message_pop("Not supported","Current URL isn't supported, please switch page")
                return None,recommendation_data,notifi
            
            # Handle all reamining shared filters input to the pipeline ---------------------------

            if THIN_MODE:
                # All pipeline compute happens in the model-service. The UI sends raw
                # inputs and receives render-ready results.
                try:
                    result = post_recommend({
                        "query": query,
                        "filter_dict": filter_dict,
                        "profile_dict": profile_dict or {},
                        "model_type": rec_model,
                        "pos_rank_bias": pos_rank_bias,
                        "neg_rank_bias": neg_rank_bias,
                        "feature_cols": ITEM_CAT_FEATURES,
                        "n_candidate": n_candidate,
                        "n_recommendations": n_recommendations,
                        "n_user": n_user,
                        "n_rank": n_rank,
                        "n_top": n_top,
                        "n_bottom": n_bottom,
                        "profile_w": profile_w,
                        "filters_w": filters_w,
                        "ranker_bias_w": ranker_bias_w,
                        "health_w": health_w,
                        "health_name": health_name,
                    })
                except requests.exceptions.RequestException:
                    # model-service unreachable: popup instead of a dead button
                    notifi = message_pop(
                        "Model service unavailable",
                        f"Could not reach the model-service. "
                        "Check MODEL_SERVICE_URL and make sure the model-service is running."
                    )
                    return None,{},notifi
                if "error" in result:
                    notifi = message_pop(result["error"]["title"],result["error"]["message"])
                    return None,{},notifi

                recipe_statistics = result["recipe_statistics"]
                diversity_score = result["model_statistics"]["diversity_score"]
                avg_relevent_score = result["model_statistics"]["avg_relevent_score"]
                avg_fsa_score = result["model_statistics"]["avg_fsa_score"]
                avg_who_score = result["model_statistics"]["avg_who_score"]
                recommendation_data = {
                    "recipe_statistics": recipe_statistics,
                    "pipeline_info": result["pipeline_info"],
                }
                rank_list = list(range(len(recipe_statistics)))
            else:
                # Check whether we are testing chunk data only, then we need to filter the list of recipe ID
                # and user ID in related chunk data, as as Chroma vectorstore might return ID out of ID mapping
                # of testing models.
                if _app_data['chunk_test']:
                    limit_user_ids = _app_data['user_reviews']["user_id"].unique().tolist()
                else:
                    limit_user_ids = None

                user_profile = USER_SEARCH_TEMPLATE.format(
                    profile_dict.get("cuisine_select",[]),
                    profile_dict.get("cooking_method_select",[]),
                    profile_dict.get("difficulty_select",[]),
                    profile_dict.get("protein_select",[]),
                    profile_dict.get("fiber_select",[]),
                    profile_dict.get("fat_select",[]),
                    profile_dict.get("carbohydrate_select",[]),
                    profile_dict.get("sodium_select",[])
                )
                include_traits.append(
                    (user_profile,profile_w)  # Add User Profile bias for collaboration search
                )

                # Logic to add Chroma search operator based on exact filters
                filter_df = pd.DataFrame(filter_dict)

                # Check condition to limit amount of selected items
                if not filter_df.empty:
                    if 'like_ingredient' in filter_df['filter_name'].values:
                        n = len(filter_df.loc[filter_df['filter_name']=='like_ingredient','filter_value'].values[0])
                        if n > 20:
                            notifi = message_pop("Memory overload","Please select less preferred ingredients, limit is 20.")
                            return None,recommendation_data,notifi
                    if 'dislike_ingredient' in filter_df['filter_name'].values:
                        n = len(filter_df.loc[filter_df['filter_name']=='dislike_ingredient'].values[0])
                        if n > 20:
                            notifi = message_pop("Memory overload","Please select less preferred ingredients, limit is 20.")
                            return None,recommendation_data,notifi

                # Create filter operators for Chroma vectorstore
                operator_type_mapping = dict(
                    filter_name = list(OPERATOR_MAPPING.keys()),
                    operator_type = list(OPERATOR_MAPPING.values())
                )
                if filter_df.empty:
                    filter_operators = None
                else:
                    filter_operators = chroma_filter_operator(filter_df,operator_type_mapping,DASH_ID_2_DATA_v2)
                    filter_operators = None if filter_operators == {} else filter_operators

                # Logic to add extra priority trait to query embedding
                trait_df = filter_df
                if not trait_df.empty:
                    trait_df = trait_df.loc[
                        (~(filter_df['filter_value'].isin([None,[]]))) & 
                        (filter_df['priority_type']=='priority')
                    ]
                for _,row in trait_df.iterrows():  
                    include_traits.append((
                        TRAIT_MAPPING[row['filter_name']].format(row['filter_value']),
                        filters_w
                    ))

                if health_w > 0: # weighted rerank score based on healthy score
                    min_max = constraint_df.loc[constraint_df['feature']=='who_score','value'].tolist()[0]
                    weighted_rank_config = {
                        "ranker_weight": 1-health_w,
                        "feature_weight": health_w,
                        "feature_name": health_name,
                        "feature_min": min_max[0],
                        "feature_max": min_max[1]
                    }

                query_df,rank_df = recommendation_doc_id_pipeline(
                    data_df = _app_data["recipe_df"],
                    vectorstore = _app_data["vectorstore"],
                    rank_model = _app_data["reranker"],
                    query = query,
                    filters = filter_operators,
                    dataset = _app_data['dataset'],
                    user_profile = user_profile,
                    user_vectorstore = _app_data["user_vectorstore"],
                    recommendation_model = _app_data[rec_model],
                    embedding_model = _app_data["embedding_model"],
                    model_type = rec_model,
                    add_biases = include_traits,
                    remove_biases = exclude_traits,
                    candidate = n_candidate,
                    n_recommendations = n_recommendations,
                    n_user = n_user,
                    n_rank = n_rank,
                    pos_rank_bias = pos_rank_bias,
                    neg_rank_bias = neg_rank_bias,
                    ranker_bias_weight = ranker_bias_w,
                    weighted_rank_config = weighted_rank_config if health_w > 0 else None,
                    limit_user_ids = limit_user_ids,
                    random_state = 0
                )

                if rank_df.shape[0] == 0:
                    notifi = message_pop("Search result","No match found for the given query & filters")
                    return None,recommendation_data,notifi

                # Generate statistic for recipe cards and search summary
                if n_top + n_bottom >= rank_df.shape[0]:
                    display_df = rank_df.copy()
                else:
                    combined_indices = np.r_[0:n_top, -n_bottom:0]  # Output top + bottom recommendation
                    display_df = rank_df.iloc[combined_indices]

                recipe_statistics = generate_recipe_statistic(filter_dict,_app_data['recipe_df'],_app_data['url_df'],display_df)
                rank_list = list(display_df.index)
                recommendation_data["recipe_statistics"] = recipe_statistics

                recommendation_data['pipeline_info'] = query_df.to_dict()  # save pipeline info for visualization

                # Calculate some statistic for the all query recommendations

                metric_df = rank_df.merge(_app_data['recipe_df'][[ITEM,'fsa_score','who_score']],how='left',on=ITEM)
                rec_embeddings = rank_df['page_content'].apply(_app_data["embedding_model"].embed_query)
                rec_embeddings = np.array(rec_embeddings.tolist())

                diversity_score = np.round(calculate_ild(rec_embeddings),4)
                avg_relevent_score = np.round(float(rank_df['relevance_score'].mean()),4)
                avg_fsa_score = np.round(metric_df['fsa_score'].mean(),4)
                avg_who_score = np.round(metric_df['who_score'].mean(),4)

                recommendation_data["model_statistics"] = {
                    "avg_relevent_score":avg_relevent_score,
                    "diversity_score":diversity_score,
                    "avg_fsa_score":avg_fsa_score,
                    "avg_who_score":avg_who_score
                }
                ###

            rec_output_template = html.Div([
                dmc.Text('Recommendation statistics', fw=700,size="lg"),
                dmc.Text(f'Diversity score: {diversity_score}'),
                dmc.Text(f'Average FSA health score: {avg_fsa_score}'),
                dmc.Text(f'Average WHO health score: {avg_who_score}'),
                dmc.Text(f'Average document score: {avg_relevent_score}'),
                
                # Visualization settings
                dmc.Divider(label="Visualization setting",size="sm"),
                dbc.Row([
                    dbc.Col(
                        [   
                            dmc.Text('Choose feature to plot'),
                            dcc.Dropdown(
                                ITEM_CAT_FEATURES,
                                value = ITEM_CAT_FEATURES[0],
                                id=f"{search_id}_plot_feature",
                                className="w-75")
                        ],
                        width=4
                    ),
                    dbc.Col(
                        [   
                            dmc.Text('Choose plot type'),
                            dcc.Dropdown(
                                ['sankey','bar'],
                                value = 'bar',
                                id=f"{search_id}_plot_type",
                                className="w-75")
                        ],
                        width=4
                    ),
                    dbc.Col(
                        [   
                            dmc.NumberInput(
                                label = "Number of top label to keep",
                                id = f"{search_id}_plot_keep",
                                min=2, max=20,value=10, className="w-75"
                            )
                        ],
                        width=4
                    )
                ]),
                dbc.Switch(
                    id=f"{search_id}_plot_log",
                    label="Log the count value",
                    value=False,
                ),
                dbc.Button("Visualize", id = f"{search_id}_plot", color="primary", className="my-3 w-25",n_clicks = 0),
                dbc.Tooltip(
                    "Visualiza how the labels change through each step in the pipeline",
                    target=f"{search_id}_plot"
                ),

                html.Hr(),
                # Recipe cards
                dmc.Group(
                    children=[recommendation_card(item,rank) for rank,item in zip(rank_list,recipe_statistics)],
                    gap="xs",     
                    wrap="wrap",
                    justify="flex-start"
                )
            ])

            return rec_output_template,recommendation_data,dash.no_update
        
        except Exception as error:
            # print('ERROR during recommendation pipeline...')
            # print(error)
            notifi = message_pop("Error","Something went wrong during the pipeline execution.")
            rec_output_template = dmc.Center(
                style={"height": 200, "width": "100%"},
                children=[
                    dmc.Badge("INFO",color='blue',className='me-1'),
                    dmc.Text("No recipe match search criteria found in database.", fw=600),
                ],
            )
            return rec_output_template,{},notifi

    @callback(
        Output(f"{search_id}_recommendation_outputs","children",allow_duplicate=True),
        Input('url',"pathname"),
        prevent_initial_call = True
    )
    def clear_when_switch_page(_):
        return []

    @callback(
        Output(f"{search_id}_visualization_modal","is_open"),
        Output(f"{search_id}_visualization_modal_body","children"),
        Input(f"{search_id}_plot","n_clicks"),
        State(f"{search_id}_info_modal","is_open"),
        State(f"{search_id}_plot_feature","value"),
        State(f"{search_id}_plot_type","value"),
        State(f"{search_id}_plot_keep","value"),
        State(f"{search_id}_plot_log","value"),
        State(f"{search_id}_recommendation_store","data"),
        prevent_initial_call = True
    )
    def plot_label_flow(click,is_open,feature,plot_type,n_keep,is_log,rec_data):
        """
        Support visualization to show how the pipeline label change after each step, good for bias checking.
        """
        if click == 0:  # handlle intial state of buttons
            return dash.no_update, dash.no_update
        else:
            plot_df = pd.DataFrame(rec_data['pipeline_info'])
            if _app_data is not None:  # thin mode: feature columns already come with pipeline_info
                plot_df = plot_df.merge(_app_data['recipe_df'][[ITEM,feature]],how='left',on=ITEM)
            explode = feature in EXPLODE_ITEM_FEATURES

            if plot_type == 'bar':
                fig = px.histogram(
                    keep_n_labels(plot_df,feature,explode,n_keep), 
                    x=feature,
                    color='pipeline_step', barmode='group',log_y=is_log,
                    height=600,
                    width=1000,
                    title=f'Top {n_keep} labels after recommendation pipeline'
                )
                fig.update_xaxes(categoryorder='total descending')

                return not is_open,dcc.Graph(figure=fig)
            else:
                fig = sankey_plot(
                    keep_n_labels(plot_df,feature,explode,n_keep),
                    feature,f"Sankey plot for top {n_keep} labels",is_log
                )
                return not is_open,dcc.Graph(figure=fig)
            
    @callback(
        Output(f"{search_id}_info_modal","is_open"),
        Output(f"{search_id}_info_modal_body","children"),
        Input({"recipe_id":ALL,"type":"recipe_info"},"n_clicks"),
        State(f"{search_id}_info_modal","is_open"),
        State(f"{search_id}_recommendation_store","data"),
        prevent_initial_call = True
    )
    def display_recipe_info(clicks,is_open,rec_data):
        """
        Generate recommended recipe info card.
        """

        if sum(clicks) == 0:  # handlle intial state of buttons
            return dash.no_update, dash.no_update
        else:
            recipe_id = dash.ctx.triggered_id["recipe_id"]

            #TODO: retrieve recipe information using recipe_id from database
            df = pd.DataFrame(rec_data["recipe_statistics"])

            df = df.loc[df["recipe_id"] == recipe_id]
            recipe_name = df['recipe_name'].values[0]

            s3_available = False
            if THIN_MODE:
                # Thin UI: recipe metadata is served by the model-service
                data_df = pd.DataFrame([get_recipe_info(recipe_id)])
            else:
                try: 
                    s3_client = build_s3_client(
                        os.environ['AWS_ACCESS_KEY'],
                        os.environ['AWS_SECRET_KEY'],
                        os.environ['AWS_SESSION_TOKEN']
                    )
                    s3_item = json.loads(fetch_s3_bytes(s3_client,f"recipes/{recipe_id}.json"))
                    data_df = pd.DataFrame([s3_item])
                    s3_available = True
                except:  # not S3 connection not available get default data from repository
                    data_df = _app_data['recipe_df'].loc[_app_data['recipe_df']['recipe_id']==recipe_id]

            combined_text = []

            combined_text.extend([
                dmc.Title(recipe_name),
                dmc.Text(f"ID: {data_df['recipe_id'].values[0]}",fw = 700, c="blue"),
                dmc.Divider(label="General information",color="red",size="sm"),
                dmc.Group([
                    dmc.Text('Cuisine:',fw=700),dmc.Text(data_df['cuisine'].values[0])
                ]),
                dmc.Group([
                    dmc.Text('Difficulty:',fw=700),dmc.Text(data_df['difficulty'].values[0])
                ])
            ])

            if s3_available:
                cook_methods = [dmc.Text('Cooking method:',fw=700)]
                cook_methods.extend([
                    dmc.Badge(item, variant="outline", color="violet") 
                    for item in data_df['cooking_methods'].values[0]
                ])
                combined_text.append(
                    dmc.Group(cook_methods)
                )
            else:
                add_list = [dmc.Text('Cooking method:',fw=700)]
                add_list.extend([
                    dmc.Badge(item, variant="outline", color="pink") 
                    for item in data_df['cooking_method'].values[0]
                ])
                combined_text.append(
                    dmc.Group(add_list)
                )

            if s3_available:
                add_list = [dmc.Text('Meal type:',fw=700)]
                meal_type = data_df['meal_type'].values[0]
                meal_type = [dmc.Badge(item, variant="outline", color="pink") for item in meal_type]
                add_list.extend(meal_type)
                combined_text.append(
                    dmc.Group(add_list),
                )

            if s3_available:
                add_list = [dmc.Text('Allergens:',fw=700)]
                allergens = data_df['allergens'].values[0]
                allergens = [dmc.Badge(item, variant="filled", color="red") for item in allergens]
                add_list.extend(allergens)
                combined_text.append(
                    dmc.Group(add_list),
                )

            combined_text.extend([
                dmc.Divider(label="Cooking details",color="red",size="sm"),
                dmc.Text("Instruction:",fw=700),
                dmc.List(
                    children = [dmc.ListItem(text) for text in data_df['instructions'].values[0] if text not in [',','',', ']],
                    type="unordered",
                    withPadding=False
                ),
                dmc.Text("Ingredients:",fw=700),
                dmc.Group(
                    children=[
                        dmc.Badge(item, variant="outline", color="blue") 
                        for item in data_df['ingredients'].values[0]['canonical']
                    ] if s3_available else
                    [
                        dmc.Badge(item, variant="outline", color="blue") 
                        for item in data_df['ingredients'].values[0]
                    ]
                ),
                dmc.Group([
                    dmc.Text('Preparation time:',fw=700),dmc.Text(str(data_df['prep_time'].values[0]) + ' minutes')
                ]),
                dmc.Group([
                    dmc.Text('Cooking time:',fw=700),dmc.Text(str(data_df['cook_time'].values[0]) + ' minutes')
                ]),
                dmc.Group([
                    dmc.Text('Total time:',fw=700),dmc.Text(str(data_df['total_time'].values[0]) + ' minutes')
                ]),

                dmc.Divider(label="Nutrients",color="red",size="sm"),
                dmc.Group([dmc.Text("Calorie:",fw=700),dmc.Text(str(data_df['calories'].values[0]) + ' kCal')]),
                dmc.Group([dmc.Text("Protein:",fw=700),dmc.Text(data_df['protein_content'].values[0])]),
                dmc.Group([dmc.Text("Fiber:",fw=700),dmc.Text(data_df['fiber_content'].values[0])]),
                dmc.Group([dmc.Text("Fat:",fw=700),dmc.Text(data_df['carbohydrate_content'].values[0])]),
                dmc.Group([dmc.Text("Carbon hydrate:",fw=700),dmc.Text(data_df['fat_content'].values[0])]),
                dmc.Group([dmc.Text("Sodium:",fw=700),dmc.Text(data_df['sodium_content'].values[0])])
            ])

            recipe_information = html.Div(combined_text)

            return not is_open,recipe_information
        
    #TODO: Currently there is no recipe statistic
    # @callback(
    #     Output(f"{search_id}_stat_modal","is_open"),
    #     Output(f"{search_id}_stat_modal_body","children"),
    #     Input({"recipe_id":ALL,"type":"recipe_statistic"},"n_clicks"),
    #     State(f"{search_id}_stat_modal","is_open"),
    #     State(f"{search_id}_recommendation_store","data"),
    #     prevent_initial_call = True
    # )
    # def display_recipe_statistic(clicks,is_open,rec_data):
    #     """
    #     Generate recommended recipe statistics card.
    #     """

    #     if sum(clicks) == 0:  # handlle intial state of buttons
    #         return dash.no_update, dash.no_update
    #     else:
    #         recipe_id = dash.ctx.triggered_id["recipe_id"]

    #         #TODO: retrieve recipe statistic using recipe_id from database
    #         df = pd.DataFrame(rec_data["recipe_statistics"])

    #         df = df.loc[df["recipe_id"] == recipe_id]
    #         recipe_name = df['recipe_name'].values[0]

    #         long_term = df['long_term'].values[0]
    #         short_term = df['short_term'].values[0]
    #         average_score = df['relevance_score'].values[0]

    #         recipe_information = dcc.Markdown(
    #             f"""
    #             ## {recipe_name} - ID: {recipe_id}
                
    #             Evaluation matching scores:

    #             Long-term preference score: {round(long_term,3)}

    #             Short-term filters score: {round(short_term,3)}

    #             Average score: {round(average_score,3)}

    #             ...
    #             """,
    #             className="card-text"
    #         )

    #         return not is_open,recipe_information

    return output_components
